/*!
 * \file quant_update_scatter_tiling.cpp
 * \brief QuantUpdateScatter 算子 Tiling 实现（Ascend 910B3 四路分层路由）
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/op_def_registry.h"
#include "../op_kernel/quant_update_scatter_tiling_data.h"
#include "../op_kernel/quant_update_scatter_tiling_key.h"

namespace optiling {

namespace {

constexpr size_t INPUT_IDX_VAR = 0U;
constexpr size_t INPUT_IDX_INDICES = 1U;
constexpr size_t INPUT_IDX_UPDATES = 2U;
constexpr size_t INPUT_IDX_QUANT_SCALES = 3U;
constexpr size_t INPUT_IDX_QUANT_ZERO_POINTS = 4U;
constexpr size_t OUTPUT_IDX_VAR_OUT = 0U;

constexpr size_t ATTR_IDX_REDUCE = 0U;
constexpr size_t ATTR_IDX_AXIS = 1U;
constexpr size_t ATTR_IDX_QUANT_AXIS = 2U;
constexpr size_t ATTR_IDX_RECIPROCAL_SCALE = 3U;

constexpr size_t MIN_VAR_RANK = 3U;
constexpr size_t MAX_VAR_RANK = 8U;

constexpr uint64_t RESERVED_UB_BYTES = 16384ULL;    // 16 KB 系统与栈安全余量
constexpr uint64_t QUANT_UB_BUDGET = 40960ULL;      // 40 KB LittleQuant 量化参数常驻上限
constexpr uint64_t MAX_INDICES_CACHE_BYTES = 8192ULL;
constexpr uint64_t MIN_BYTES_PER_CORE = 16384ULL;   // 16 KB 小 Shape 防空转粒度
constexpr int64_t MAX_PAD_BLOCK_COUNT = 4095;       // DataCopyPad blockCount 上限
constexpr int64_t MAX_LARGE_QUANT_TILE_L = 4096;    // LargeQuant 尾轴分片上限 (64 对齐)

inline int64_t AlignUpI64(int64_t val, int64_t align)
{
    if (align <= 0) {
        return val;
    }
    return ((val + align - 1) / align) * align;
}

inline int64_t AlignDownI64(int64_t val, int64_t align)
{
    if (align <= 0) {
        return val;
    }
    return (val / align) * align;
}

inline int64_t CeilDivI64(int64_t a, int64_t b)
{
    return (b <= 0) ? 0 : ((a + b - 1) / b);
}

inline bool SafeMulI64(int64_t lhs, int64_t rhs, int64_t& out)
{
    if (lhs < 0 || rhs < 0) {
        return false;
    }
    if (lhs == 0 || rhs == 0) {
        out = 0;
        return true;
    }
    if (lhs > std::numeric_limits<int64_t>::max() / rhs) {
        return false;
    }
    out = lhs * rhs;
    return true;
}

inline bool ComputeShapeNumel(const gert::Shape& shape, int64_t& outNumel)
{
    int64_t prod = 1;
    const size_t rank = shape.GetDimNum();
    for (size_t i = 0U; i < rank; ++i) {
        const int64_t d = shape.GetDim(i);
        if (d < 0) {
            return false;
        }
        if (!SafeMulI64(prod, d, prod)) {
            return false;
        }
    }
    outNumel = prod;
    return true;
}

inline uint32_t ComputeCopyCores(int64_t totalVarBytes, int64_t coreNum)
{
    if (totalVarBytes < 32 || coreNum <= 1) {
        return 1U;
    }
    int64_t maxUseful = std::max<int64_t>(1, totalVarBytes / static_cast<int64_t>(MIN_BYTES_PER_CORE));
    int64_t max32BBlocks = totalVarBytes / 32;
    int64_t cores = std::min<int64_t>(coreNum, std::min<int64_t>(maxUseful, max32BBlocks));
    return static_cast<uint32_t>(std::max<int64_t>(1, cores));
}

} // namespace

static ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum, size_t& sysWsSize)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum=%ld <= 0", coreNum), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize <= RESERVED_UB_BYTES + 4096ULL,
                OP_LOGE(context, "ubSize=%lu too small", ubSize), return ge::GRAPH_FAILED);
    sysWsSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetWorkspaceSize(gert::TilingContext* context, size_t wsBytes)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = wsBytes;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus QuantUpdateScatterTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0ULL;
    int64_t coreNum = 0;
    size_t sysWsSize = 0U;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum, sysWsSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    const int64_t ubBudget = static_cast<int64_t>(ubSize - RESERVED_UB_BYTES);

    const gert::StorageShape* varStorageShape = context->GetInputShape(INPUT_IDX_VAR);
    const gert::StorageShape* indicesStorageShape = context->GetInputShape(INPUT_IDX_INDICES);
    const gert::StorageShape* updatesStorageShape = context->GetInputShape(INPUT_IDX_UPDATES);
    const gert::StorageShape* scalesStorageShape = context->GetInputShape(INPUT_IDX_QUANT_SCALES);
    const gert::StorageShape* zpStorageShape = context->GetInputShape(INPUT_IDX_QUANT_ZERO_POINTS);

    const gert::CompileTimeTensorDesc* varDesc = context->GetInputDesc(INPUT_IDX_VAR);
    const gert::CompileTimeTensorDesc* indicesDesc = context->GetInputDesc(INPUT_IDX_INDICES);
    const gert::CompileTimeTensorDesc* updatesDesc = context->GetInputDesc(INPUT_IDX_UPDATES);
    const gert::CompileTimeTensorDesc* scalesDesc = context->GetInputDesc(INPUT_IDX_QUANT_SCALES);
    const gert::CompileTimeTensorDesc* zpDesc = context->GetInputDesc(INPUT_IDX_QUANT_ZERO_POINTS);
    const gert::CompileTimeTensorDesc* varOutDesc = context->GetOutputDesc(OUTPUT_IDX_VAR_OUT);
    const gert::RuntimeAttrs* attrs = context->GetAttrs();

    OP_CHECK_NULL_WITH_CONTEXT(context, varStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, updatesStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, scalesStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, varDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, updatesDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, scalesDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, varOutDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    // 1. 校验属性
    const char* reduceStr = attrs->GetStr(ATTR_IDX_REDUCE);
    OP_CHECK_IF(reduceStr == nullptr || std::strcmp(reduceStr, "update") != 0,
                OP_LOGE(context, "reduce attr must be 'update'"), return ge::GRAPH_FAILED);

    const int64_t* axisPtr = attrs->GetInt(ATTR_IDX_AXIS);
    const int64_t* quantAxisPtr = attrs->GetInt(ATTR_IDX_QUANT_AXIS);
    const bool* recipPtr = attrs->GetBool(ATTR_IDX_RECIPROCAL_SCALE);
    const int64_t rawAxis = (axisPtr != nullptr) ? *axisPtr : -2;
    const int64_t rawQuantAxis = (quantAxisPtr != nullptr) ? *quantAxisPtr : -1;
    const bool reciprocalScale = (recipPtr != nullptr) ? *recipPtr : false;

    // 2. 校验 dtype 组合并确定模板参数
    const ge::DataType varDtype = varDesc->GetDataType();
    const ge::DataType varOutDtype = varOutDesc->GetDataType();
    const ge::DataType indicesDtype = indicesDesc->GetDataType();
    const ge::DataType updatesDtype = updatesDesc->GetDataType();
    const ge::DataType scalesDtype = scalesDesc->GetDataType();
    const bool hasZp = (zpDesc != nullptr && zpStorageShape != nullptr);

    OP_CHECK_IF(varDtype != ge::DT_INT8 || varOutDtype != ge::DT_INT8,
                OP_LOGE(context, "var and var_out must be DT_INT8"), return ge::GRAPH_FAILED);

    uint32_t indicesMode = QUANTUPDATESCATTER_INDICES_INT32;
    int64_t idxElemBytes = 4;
    if (indicesDtype == ge::DT_INT32) {
        indicesMode = QUANTUPDATESCATTER_INDICES_INT32;
        idxElemBytes = 4;
    } else if (indicesDtype == ge::DT_INT64) {
        indicesMode = QUANTUPDATESCATTER_INDICES_INT64;
        idxElemBytes = 8;
    } else {
        OP_LOGE(context, "unsupported indices dtype=%d", static_cast<int>(indicesDtype));
        return ge::GRAPH_FAILED;
    }

    uint32_t dtypeMode = QUANTUPDATESCATTER_DTYPE_FP16_ZP;
    if (updatesDtype == ge::DT_FLOAT16) {
        OP_CHECK_IF(scalesDtype != ge::DT_FLOAT,
                    OP_LOGE(context, "FP16 updates requires FP32 quant_scales"), return ge::GRAPH_FAILED);
        if (hasZp) {
            OP_CHECK_IF(zpDesc->GetDataType() != ge::DT_INT32,
                        OP_LOGE(context, "FP16 updates requires INT32 quant_zero_points"), return ge::GRAPH_FAILED);
            dtypeMode = QUANTUPDATESCATTER_DTYPE_FP16_ZP;
        } else {
            dtypeMode = QUANTUPDATESCATTER_DTYPE_FP16_NOZP;
        }
    } else if (updatesDtype == ge::DT_BF16) {
        OP_CHECK_IF(scalesDtype != ge::DT_BF16,
                    OP_LOGE(context, "BF16 updates requires BF16 quant_scales"), return ge::GRAPH_FAILED);
        if (hasZp) {
            OP_CHECK_IF(zpDesc->GetDataType() != ge::DT_BF16,
                        OP_LOGE(context, "BF16 updates requires BF16 quant_zero_points"), return ge::GRAPH_FAILED);
            dtypeMode = QUANTUPDATESCATTER_DTYPE_BF16_ZP;
        } else {
            dtypeMode = QUANTUPDATESCATTER_DTYPE_BF16_NOZP;
        }
    } else {
        OP_LOGE(context, "unsupported updates dtype=%d", static_cast<int>(updatesDtype));
        return ge::GRAPH_FAILED;
    }

    const uint32_t divMode = reciprocalScale ? QUANTUPDATESCATTER_DIV_MODE_MUL : QUANTUPDATESCATTER_DIV_MODE_DIV;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(dtypeMode, indicesMode, divMode);

    // 3. 解析并校验 shape 与轴
    const gert::Shape& varShape = varStorageShape->GetStorageShape();
    const gert::Shape& indicesShape = indicesStorageShape->GetStorageShape();
    const gert::Shape& updatesShape = updatesStorageShape->GetStorageShape();
    const gert::Shape& scalesShape = scalesStorageShape->GetStorageShape();

    const size_t rank = varShape.GetDimNum();
    OP_CHECK_IF(rank < MIN_VAR_RANK || rank > MAX_VAR_RANK,
                OP_LOGE(context, "var rank=%zu out of [3, 8]", rank), return ge::GRAPH_FAILED);
    OP_CHECK_IF(updatesShape.GetDimNum() != rank,
                OP_LOGE(context, "updates rank=%zu != var rank=%zu", updatesShape.GetDimNum(), rank),
                return ge::GRAPH_FAILED);

    const size_t indicesRank = indicesShape.GetDimNum();
    OP_CHECK_IF(indicesRank != 1U && indicesRank != 2U,
                OP_LOGE(context, "indices rank=%zu must be 1 or 2", indicesRank), return ge::GRAPH_FAILED);
    if (indicesRank == 2U) {
        OP_CHECK_IF(indicesShape.GetDim(1) != 2,
                    OP_LOGE(context, "2D indices dim1=%ld must be 2", indicesShape.GetDim(1)),
                    return ge::GRAPH_FAILED);
    }

    const int64_t rankI64 = static_cast<int64_t>(rank);
    int64_t absAxis = (rawAxis < 0) ? (rawAxis + rankI64) : rawAxis;
    int64_t absQuantAxis = (rawQuantAxis < 0) ? (rawQuantAxis + rankI64) : rawQuantAxis;
    OP_CHECK_IF(absAxis < 1 || absAxis > rankI64 - 2,
                OP_LOGE(context, "axis=%ld (abs=%ld) out of [1, %ld]", rawAxis, absAxis, rankI64 - 2),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(absQuantAxis != rankI64 - 1,
                OP_LOGE(context, "quant_axis=%ld (abs=%ld) must be last dim %ld",
                        rawQuantAxis, absQuantAxis, rankI64 - 1),
                return ge::GRAPH_FAILED);

    int64_t totalVarBytes = 0;
    int64_t totalUpdateElems = 0;
    int64_t indexElements = 0;
    int64_t scalesElems = 0;
    OP_CHECK_IF(!ComputeShapeNumel(varShape, totalVarBytes) ||
                    !ComputeShapeNumel(updatesShape, totalUpdateElems) ||
                    !ComputeShapeNumel(indicesShape, indexElements) ||
                    !ComputeShapeNumel(scalesShape, scalesElems),
                OP_LOGE(context, "negative dim or numel overflow"), return ge::GRAPH_FAILED);

    const int64_t quantLastDim = updatesShape.GetDim(rank - 1U);
    OP_CHECK_IF(scalesElems != quantLastDim,
                OP_LOGE(context, "quant_scales numel=%ld != updates last dim=%ld", scalesElems, quantLastDim),
                return ge::GRAPH_FAILED);

    if (hasZp) {
        int64_t zpElems = 0;
        OP_CHECK_IF(!ComputeShapeNumel(zpStorageShape->GetStorageShape(), zpElems) || zpElems != quantLastDim,
                    OP_LOGE(context, "quant_zero_points numel=%ld != %ld", zpElems, quantLastDim),
                    return ge::GRAPH_FAILED);
    }

    for (size_t d = 1U; d < rank; ++d) {
        const int64_t vd = varShape.GetDim(d);
        const int64_t ud = updatesShape.GetDim(d);
        if (static_cast<int64_t>(d) == absAxis) {
            OP_CHECK_IF(totalVarBytes > 0 && totalUpdateElems > 0 && ud > vd,
                        OP_LOGE(context, "updates[%zu]=%ld > var[%zu]=%ld", d, ud, d, vd),
                        return ge::GRAPH_FAILED);
        } else {
            OP_CHECK_IF(ud != vd,
                        OP_LOGE(context, "updates[%zu]=%ld != var[%zu]=%ld", d, ud, d, vd),
                        return ge::GRAPH_FAILED);
        }
    }

    // 4. MergeDims 4D 逻辑视图
    const int64_t varDim0 = varShape.GetDim(0);
    int64_t varDim1 = 1;
    for (int64_t d = 1; d < absAxis; ++d) {
        varDim1 *= varShape.GetDim(static_cast<size_t>(d));
    }
    const int64_t varDim2 = varShape.GetDim(static_cast<size_t>(absAxis));
    int64_t varDim3 = 1;
    for (int64_t d = absAxis + 1; d < rankI64; ++d) {
        varDim3 *= varShape.GetDim(static_cast<size_t>(d));
    }

    const int64_t updateDim0 = updatesShape.GetDim(0);
    const int64_t updateDim1 = varDim1;
    const int64_t updateDim2 = updatesShape.GetDim(static_cast<size_t>(absAxis));
    const int64_t indicesDim0 = indicesShape.GetDim(0);
    const int64_t repeatK = (quantLastDim > 0) ? (varDim3 / quantLastDim) : 0;

    if (totalVarBytes > 0 && totalUpdateElems > 0 && indexElements > 0) {
        OP_CHECK_IF(indicesDim0 < updateDim0,
                    OP_LOGE(context, "indices dim0=%ld < updates dim0=%ld", indicesDim0, updateDim0),
                    return ge::GRAPH_FAILED);
        if (indicesRank == 1U) {
            OP_CHECK_IF(updateDim0 > varDim0,
                        OP_LOGE(context, "1D indices: updates dim0=%ld > var dim0=%ld", updateDim0, varDim0),
                        return ge::GRAPH_FAILED);
        }
    }

    QuantUpdateScatterTilingData* tiling = context->GetTilingData<QuantUpdateScatterTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    *tiling = QuantUpdateScatterTilingData{};

    tiling->indicesRank = static_cast<uint32_t>(indicesRank);
    tiling->hasZeroPoint = hasZp ? 1U : 0U;
    tiling->isLastDim32BAligned = (quantLastDim > 0 && (quantLastDim % 32 == 0)) ? 1U : 0U;
    tiling->totalVarBytes = totalVarBytes;
    tiling->totalUpdateElems = totalUpdateElems;
    tiling->indexElements = indexElements;
    tiling->indicesDim0 = indicesDim0;
    tiling->varDim0 = varDim0;
    tiling->varDim1 = varDim1;
    tiling->varDim2 = varDim2;
    tiling->varDim3 = varDim3;
    tiling->updateDim0 = updateDim0;
    tiling->updateDim1 = updateDim1;
    tiling->updateDim2 = updateDim2;
    tiling->quantLastDim = quantLastDim;
    tiling->repeatK = repeatK;
    tiling->ubBudgetBytes = ubBudget;

    // 5. 空张量安全早退 -> ROUTE_COPY_ONLY (0)
    if (totalVarBytes == 0 || totalUpdateElems == 0 || indexElements == 0) {
        tiling->routeMode = ROUTE_COPY_ONLY;
        tiling->usedCores = (totalVarBytes == 0) ? 1U : ComputeCopyCores(totalVarBytes, coreNum);
        tiling->scatterCores = 0U;
        tiling->quantLastDimAlign = 32;
        tiling->batchRows = 1;
        tiling->tileL = 64;
        tiling->totalTasks = 0;

        OP_CHECK_IF(SetWorkspaceSize(context, 0U) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "SetWorkspaceSize failed"), return ge::GRAPH_FAILED);
        context->SetBlockDim(tiling->usedCores);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    // 6. 非空四路路由与多核切分决策
    const int64_t lAlign32 = AlignUpI64(quantLastDim, 32);
    const int64_t totalBs = updateDim0 * updateDim1;
    const int64_t rowsPerBs = updateDim2 * repeatK;
    const int64_t totalWorkRows = totalBs * rowsPerBs;

    int64_t totalWorkBytes = 0;
    if (!SafeMulI64(totalUpdateElems, 3, totalWorkBytes)) {
        totalWorkBytes = std::numeric_limits<int64_t>::max();
    }
    const int64_t maxUsefulCores = std::max<int64_t>(1, totalWorkBytes / static_cast<int64_t>(MIN_BYTES_PER_CORE));
    const uint32_t copyCores = ComputeCopyCores(totalVarBytes, coreNum);

    const int64_t rawIdxBytes = AlignUpI64(indexElements * idxElemBytes, 32);
    const int64_t indicesBufBytes =
        (rawIdxBytes <= static_cast<int64_t>(MAX_INDICES_CACHE_BYTES)) ? rawIdxBytes : 32;

    const int64_t scalesF32Bytes = lAlign32 * 4;
    const int64_t zpF32Bytes = hasZp ? (lAlign32 * 4) : 0;
    const int64_t quantParamBytes = scalesF32Bytes + zpF32Bytes;

    bool selectedLittleQuant = false;
    if (quantParamBytes <= static_cast<int64_t>(QUANT_UB_BUDGET) &&
        ubBudget > quantParamBytes + indicesBufBytes) {
        const int64_t availWorkUb = ubBudget - quantParamBytes - indicesBufBytes;
        // LittleQuant 每行 UB 占用: inQue(2*2) + outQue(2*1) + fp32Work(4) + fp32Tmp(4) = 14B * lAlign32
        const int64_t rowUbBytes = 14 * lAlign32;
        const int64_t maxBatchRows = availWorkUb / rowUbBytes;
        if (maxBatchRows >= 1) {
            selectedLittleQuant = true;
            const int64_t clampedBatchRows = std::min<int64_t>(maxBatchRows, MAX_PAD_BLOCK_COUNT);
            tiling->quantLastDimAlign = lAlign32;
            tiling->batchRows = clampedBatchRows;
            tiling->tileL = 0;

            const int64_t targetCores = std::min<int64_t>(coreNum, maxUsefulCores);
            if (tiling->isLastDim32BAligned == 1U && totalBs < targetCores && totalWorkRows > totalBs) {
                // ROUTE_ROW_LITTLE_QUANT (2)
                tiling->routeMode = ROUTE_ROW_LITTLE_QUANT;
                const int64_t sc = std::max<int64_t>(1, std::min<int64_t>(targetCores, totalWorkRows));
                tiling->scatterCores = static_cast<uint32_t>(sc);
                tiling->totalTasks = totalWorkRows;
            } else {
                // ROUTE_BS_LITTLE_QUANT (1)
                tiling->routeMode = ROUTE_BS_LITTLE_QUANT;
                int64_t sc = std::max<int64_t>(1, std::min<int64_t>(targetCores, totalBs));
                // 非 32B 对齐尾轴时防跨核写同一 32B GM 块竞争
                const bool slab32BAligned = ((varDim2 * varDim3) % 32 == 0);
                if (tiling->isLastDim32BAligned == 0U && (indicesRank == 2U || !slab32BAligned)) {
                    sc = 1;
                }
                tiling->scatterCores = static_cast<uint32_t>(sc);
                tiling->totalTasks = totalBs;
            }
        }
    }

    if (!selectedLittleQuant) {
        // ROUTE_LARGE_QUANT_2D (3)
        tiling->routeMode = ROUTE_LARGE_QUANT_2D;
        OP_CHECK_IF(ubBudget <= indicesBufBytes + 2048,
                    OP_LOGE(context, "ubBudget=%ld insufficient for LargeQuant", ubBudget),
                    return ge::GRAPH_FAILED);
        const int64_t avail2D = ubBudget - indicesBufBytes;
        // LargeQuant 每元素 UB 占用: inQue(4) + outQue(2) + fp32Work(4) + fp32Tmp(4) + scalesF32(4) + [zpF32(4)]
        const int64_t bytesPerElem2D = hasZp ? 22 : 18;
        int64_t tileL = AlignDownI64(avail2D / bytesPerElem2D, 64);
        tileL = std::min<int64_t>(tileL, MAX_LARGE_QUANT_TILE_L);
        OP_CHECK_IF(tileL < 64, OP_LOGE(context, "tileL=%ld < 64", tileL), return ge::GRAPH_FAILED);

        const int64_t colTiles = CeilDivI64(quantLastDim, tileL);
        int64_t totalTasks = 0;
        OP_CHECK_IF(!SafeMulI64(totalWorkRows, colTiles, totalTasks),
                    OP_LOGE(context, "totalTasks overflow"), return ge::GRAPH_FAILED);

        int64_t sc = std::max<int64_t>(1, std::min<int64_t>(std::min<int64_t>(coreNum, maxUsefulCores), totalTasks));
        if (tiling->isLastDim32BAligned == 0U) {
            // 行首非 32B 对齐时收敛至单核，彻底杜绝行边界跨核写竞争
            sc = 1;
        }
        tiling->quantLastDimAlign = tileL;
        tiling->batchRows = 1;
        tiling->tileL = tileL;
        tiling->scatterCores = static_cast<uint32_t>(sc);
        tiling->totalTasks = totalTasks;
    }

    const uint32_t usedCores = std::min<uint32_t>(
        static_cast<uint32_t>(coreNum),
        std::max<uint32_t>(1U, std::max<uint32_t>(tiling->scatterCores, copyCores)));
    tiling->usedCores = usedCores;

    // 当 usedCores > 1 且 Phase B 非空时，Phase A (var != var_out) 需执行 SyncAll()，配置系统 workspace 与并发调度模式
    if (usedCores > 1U) {
        OP_CHECK_IF(SetWorkspaceSize(context, sysWsSize) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "SetWorkspaceSize failed"), return ge::GRAPH_FAILED);
        context->SetScheduleMode(1U);
    } else {
        OP_CHECK_IF(SetWorkspaceSize(context, 0U) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "SetWorkspaceSize failed"), return ge::GRAPH_FAILED);
    }

    context->SetBlockDim(usedCores);
    context->SetTilingKey(tilingKey);

    OP_LOGD(context,
            "QuantUpdateScatter tiling: route=%u dtypeMode=%u idxMode=%u divMode=%u usedCores=%u "
            "scatterCores=%u L=%ld L_align=%ld K=%ld batchRows=%ld tileL=%ld totalTasks=%ld",
            tiling->routeMode, dtypeMode, indicesMode, divMode, tiling->usedCores,
            tiling->scatterCores, tiling->quantLastDim, tiling->quantLastDimAlign,
            tiling->repeatK, tiling->batchRows, tiling->tileL, tiling->totalTasks);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForQuantUpdateScatter([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct QuantUpdateScatterCompileInfo {};

IMPL_OP_OPTILING(QuantUpdateScatter)
    .Tiling(QuantUpdateScatterTilingFunc)
    .TilingParse<QuantUpdateScatterCompileInfo>(TilingParseForQuantUpdateScatter);

} // namespace optiling
