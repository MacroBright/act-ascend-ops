/*!
 * \file multilabel_margin_loss_tiling.cpp
 * \brief MultilabelMarginLoss 算子 Tiling 实现 (Ascend 910B3, CANN 9.0.0)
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
#include "../op_kernel/multilabel_margin_loss_tiling_data.h"
#include "../op_kernel/multilabel_margin_loss_tiling_key.h"

namespace optiling {

namespace {

constexpr size_t INPUT_IDX_X = 0U;
constexpr size_t INPUT_IDX_TARGET = 1U;
constexpr size_t OUTPUT_IDX_Y = 0U;
constexpr size_t OUTPUT_IDX_IS_TARGET = 1U;
constexpr size_t ATTR_IDX_REDUCTION = 0U;

constexpr uint32_t BATCH_MODE_SCHEDULE = 1U;
constexpr uint64_t RESERVED_UB_BYTES = 16384ULL;   // 8KB Select 内部占用 + 8KB 安全余量
constexpr uint64_t FIXED_MISC_UB_BYTES = 1024ULL;  // scalarFetch/reduceOut/lossBuf/outYQue/对齐余量
constexpr uint64_t MIN_WORK_PER_CORE = 16384ULL;   // 小 Shape 防多核空转阈值
constexpr uint32_t DEFAULT_UB_FACTOR = 64U;        // 逐行损失批量写回/收集粒度 (16/8 对齐)
constexpr uint32_t DEFAULT_LABEL_BLOCK = 16U;      // 正标签分块重归约粒度
constexpr uint32_t MAX_TILED_C_FACTOR = 4096U;     // LargeCTiled 单段最大元素数 (64 对齐)
constexpr uint32_t MIN_TILED_C_FACTOR = 64U;       // Compares 256B 对齐最小段长
constexpr uint32_t MIN_REDUCE_TMP_BYTES = 4096U;

inline uint64_t CeilDivU64(uint64_t a, uint64_t b)
{
    return (b == 0ULL) ? 0ULL : ((a + b - 1ULL) / b);
}

inline uint64_t AlignUpU64(uint64_t val, uint64_t align)
{
    return (align == 0ULL) ? val : (((val + align - 1ULL) / align) * align);
}

inline uint64_t AlignDownU64(uint64_t val, uint64_t align)
{
    return (align == 0ULL) ? val : ((val / align) * align);
}

inline uint64_t ComputeRowAlignStep(uint64_t cLen)
{
    if ((cLen & 7ULL) == 0ULL) {
        return 1ULL;
    }
    if ((cLen & 3ULL) == 0ULL) {
        return 2ULL;
    }
    if ((cLen & 1ULL) == 0ULL) {
        return 4ULL;
    }
    return 8ULL;
}

inline bool ResolveDtypeCombo(
    ge::DataType xType,
    ge::DataType targetType,
    uint64_t& xElemBytes,
    uint64_t& targetElemBytes,
    uint64_t& tilingKey)
{
    if (targetType == ge::DT_INT32) {
        targetElemBytes = 4ULL;
        if (xType == ge::DT_FLOAT) {
            xElemBytes = 4ULL;
            tilingKey = GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_0);
            return true;
        }
        if (xType == ge::DT_FLOAT16) {
            xElemBytes = 2ULL;
            tilingKey = GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_1);
            return true;
        }
        if (xType == ge::DT_BF16) {
            xElemBytes = 2ULL;
            tilingKey = GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_2);
            return true;
        }
    } else if (targetType == ge::DT_INT64) {
        targetElemBytes = 8ULL;
        if (xType == ge::DT_FLOAT) {
            xElemBytes = 4ULL;
            tilingKey = GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_3);
            return true;
        }
        if (xType == ge::DT_FLOAT16) {
            xElemBytes = 2ULL;
            tilingKey = GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_4);
            return true;
        }
        if (xType == ge::DT_BF16) {
            xElemBytes = 2ULL;
            tilingKey = GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_5);
            return true;
        }
    }
    return false;
}

inline uint32_t ComputeReduceTmpBytes(uint64_t elemCount)
{
    const uint64_t blocks = CeilDivU64(elemCount, 64ULL);
    const uint64_t needBytes = AlignUpU64(blocks * 4ULL, 32ULL);
    return static_cast<uint32_t>(std::max<uint64_t>(MIN_REDUCE_TMP_BYTES, needBytes));
}

inline uint64_t CalcFullRowUbBytes(
    uint64_t cLen,
    uint64_t kLen,
    uint64_t xElemBytes,
    uint64_t targetElemBytes,
    uint64_t partialsBytes,
    uint32_t reduceTmpBytes)
{
    const uint64_t cAlign64 = AlignUpU64(cLen, 64ULL);
    const uint64_t cAlign8 = AlignUpU64(cLen, 8ULL);
    const uint64_t xInBytes = AlignUpU64(cLen * xElemBytes, 32ULL);
    const uint64_t tgtInBytes = AlignUpU64(kLen * targetElemBytes, 32ULL);
    const uint64_t isTgtOutBytes = cAlign8 * 4ULL;
    const uint64_t posIdxBytes = cAlign8 * 4ULL;
    const uint64_t fourFp32VecBytes = 4ULL * cAlign64 * 4ULL; // xRow, isTgtF, acc, tmp
    const uint64_t cmpMaskBytes = AlignUpU64(cAlign64 / 8ULL, 32ULL);
    return xInBytes + tgtInBytes + isTgtOutBytes + posIdxBytes + fourFp32VecBytes +
           cmpMaskBytes + static_cast<uint64_t>(reduceTmpBytes) + partialsBytes + FIXED_MISC_UB_BYTES;
}

inline uint64_t CalcTiledUbBytes(
    uint64_t cFactor,
    uint64_t xElemBytes,
    uint64_t targetElemBytes,
    uint64_t partialsBytes,
    uint32_t reduceTmpBytes)
{
    const uint64_t xInBytes = AlignUpU64(cFactor * xElemBytes, 32ULL);
    const uint64_t tgtInBytes = AlignUpU64(cFactor * targetElemBytes, 32ULL);
    const uint64_t fiveVecBytes = 5ULL * cFactor * 4ULL; // isTargetOut, xRow, isTgtF, acc, tmp
    const uint64_t cmpMaskBytes = AlignUpU64(cFactor / 8ULL, 32ULL);
    return xInBytes + tgtInBytes + fiveVecBytes + cmpMaskBytes +
           static_cast<uint64_t>(reduceTmpBytes) + partialsBytes + FIXED_MISC_UB_BYTES;
}

ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context,
    uint64_t& ubSize,
    uint64_t& coreNum,
    size_t& sysWsSize)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    const uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(aivNum == 0U, OP_LOGE(context, "coreNumAiv is 0."), return ge::GRAPH_FAILED);
    coreNum = static_cast<uint64_t>(aivNum);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize <= RESERVED_UB_BYTES + FIXED_MISC_UB_BYTES + MIN_REDUCE_TMP_BYTES,
                OP_LOGE(context, "ubSize %lu is too small.", ubSize),
                return ge::GRAPH_FAILED);
    sysWsSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

} // namespace

static ge::graphStatus MultilabelMarginLossTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0ULL;
    uint64_t coreNum = 0ULL;
    size_t sysWsSize = 0U;
    if (GetPlatformInfo(context, ubSize, coreNum, sysWsSize) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "GetPlatformInfo failed.");
        return ge::GRAPH_FAILED;
    }
    const uint64_t ubBudget = ubSize - RESERVED_UB_BYTES;

    const gert::StorageShape* xStorage = context->GetInputShape(INPUT_IDX_X);
    const gert::StorageShape* targetStorage = context->GetInputShape(INPUT_IDX_TARGET);
    const gert::CompileTimeTensorDesc* xDesc = context->GetInputDesc(INPUT_IDX_X);
    const gert::CompileTimeTensorDesc* targetDesc = context->GetInputDesc(INPUT_IDX_TARGET);
    const gert::CompileTimeTensorDesc* yDesc = context->GetOutputDesc(OUTPUT_IDX_Y);
    const gert::CompileTimeTensorDesc* isTargetDesc = context->GetOutputDesc(OUTPUT_IDX_IS_TARGET);
    OP_CHECK_NULL_WITH_CONTEXT(context, xStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, isTargetDesc);

    const ge::DataType xType = xDesc->GetDataType();
    const ge::DataType targetType = targetDesc->GetDataType();
    if (yDesc->GetDataType() != xType) {
        OP_LOGE(context, "output y dtype mismatch with input x.");
        return ge::GRAPH_FAILED;
    }
    if (isTargetDesc->GetDataType() != ge::DT_INT32) {
        OP_LOGE(context, "output is_target dtype must be DT_INT32.");
        return ge::GRAPH_FAILED;
    }

    uint64_t xElemBytes = 0ULL;
    uint64_t targetElemBytes = 0ULL;
    uint64_t tilingKey = 0ULL;
    if (!ResolveDtypeCombo(xType, targetType, xElemBytes, targetElemBytes, tilingKey)) {
        OP_LOGE(context, "unsupported dtype combo: x=%d, target=%d.",
                static_cast<int>(xType), static_cast<int>(targetType));
        return ge::GRAPH_FAILED;
    }

    // 读取 OPTIONAL 属性 reduction
    const char* reductionStr = "mean";
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const char* attrStr = attrs->GetStr(ATTR_IDX_REDUCTION);
        if (attrStr != nullptr) {
            reductionStr = attrStr;
        }
    }
    int32_t reductionMode = RED_MEAN;
    if (std::strcmp(reductionStr, "none") == 0) {
        reductionMode = RED_NONE;
    } else if (std::strcmp(reductionStr, "mean") == 0) {
        reductionMode = RED_MEAN;
    } else if (std::strcmp(reductionStr, "sum") == 0) {
        reductionMode = RED_SUM;
    } else {
        OP_LOGE(context, "invalid reduction attr: %s.", reductionStr);
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& xShape = xStorage->GetStorageShape();
    const gert::Shape& targetShape = targetStorage->GetStorageShape();
    const size_t xRank = xShape.GetDimNum();
    if ((xRank != 1U && xRank != 2U) || (targetShape.GetDimNum() != xRank)) {
        OP_LOGE(context, "invalid ranks in tiling: x=%zu, target=%zu.", xRank, targetShape.GetDimNum());
        return ge::GRAPH_FAILED;
    }

    int64_t nDim = 1;
    int64_t cDim = 0;
    int64_t kDim = 0;
    if (xRank == 1U) {
        nDim = 1;
        cDim = xShape.GetDim(0);
        kDim = targetShape.GetDim(0);
    } else {
        nDim = xShape.GetDim(0);
        cDim = xShape.GetDim(1);
        if (targetShape.GetDim(0) != nDim) {
            OP_LOGE(context, "batch dim mismatch: x=%ld, target=%ld.", nDim, targetShape.GetDim(0));
            return ge::GRAPH_FAILED;
        }
        kDim = targetShape.GetDim(1);
    }

    if (nDim < 0 || cDim <= 0 || kDim <= 0 || kDim != cDim) {
        OP_LOGE(context, "invalid dims: N=%ld, C=%ld, K=%ld.", nDim, cDim, kDim);
        return ge::GRAPH_FAILED;
    }
    if (static_cast<uint64_t>(nDim) > std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(cDim) > std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(kDim) > std::numeric_limits<uint32_t>::max()) {
        OP_LOGE(context, "dims exceed uint32_t limit: N=%ld, C=%ld, K=%ld.", nDim, cDim, kDim);
        return ge::GRAPH_FAILED;
    }

    const uint64_t nLen = static_cast<uint64_t>(nDim);
    const uint64_t cLen = static_cast<uint64_t>(cDim);
    const uint64_t kLen = static_cast<uint64_t>(kDim);

    MultilabelMarginLossTilingData* tiling = context->GetTilingData<MultilabelMarginLossTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0U;

    tiling->N = static_cast<uint32_t>(nLen);
    tiling->C = static_cast<uint32_t>(cLen);
    tiling->K = static_cast<uint32_t>(kLen);
    tiling->reduction = reductionMode;
    tiling->ubFactor = DEFAULT_UB_FACTOR;
    tiling->wsCoreStride = 8U;
    tiling->reduceTmpBytes = MIN_REDUCE_TMP_BYTES;
    tiling->labelBlock = DEFAULT_LABEL_BLOCK;
    tiling->reserved = 0U;

    // Route 0: 空 batch 安全早退 (N == 0, C >= 1)
    if (nLen == 0ULL) {
        tiling->routeMode = ROUTE_EMPTY_BATCH;
        tiling->usedCoreNum = 1U;
        tiling->basePerCore = 0U;
        tiling->pivot = 0U;
        tiling->cFactor = 0U;
        context->SetBlockDim(1U);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    // 多核切分与小 Shape 防空转 + is_target 跨核 32B 边界严格互斥
    const uint64_t cAlign64 = AlignUpU64(cLen, 64ULL);
    const uint64_t workPerRow = cAlign64 * 16ULL;
    uint64_t totalWork = std::numeric_limits<uint64_t>::max();
    if (nLen <= std::numeric_limits<uint64_t>::max() / workPerRow) {
        totalWork = nLen * workPerRow;
    }
    const uint64_t maxUsefulCores = std::max<uint64_t>(1ULL, totalWork / MIN_WORK_PER_CORE);

    // 保证相邻核的 is_target 起始地址严格 32B 对齐
    const uint64_t rowAlignStep = ComputeRowAlignStep(cLen);
    const uint64_t totalRowGroups = nLen / rowAlignStep;

    uint64_t usedCores = 1ULL;
    if (totalRowGroups >= 2ULL) {
        usedCores = std::min<uint64_t>({coreNum, totalRowGroups, maxUsefulCores});
        usedCores = std::max<uint64_t>(1ULL, usedCores);
    }

    uint64_t basePerCore = nLen;
    uint64_t pivot = 0ULL;
    uint64_t maxRowsPerCore = nLen;
    if (usedCores > 1ULL) {
        const uint64_t gBase = totalRowGroups / usedCores;
        const uint64_t gPivot = totalRowGroups % usedCores;
        const uint64_t tailExtra = nLen - totalRowGroups * rowAlignStep;
        basePerCore = gBase * rowAlignStep;
        pivot = gPivot;
        const uint64_t frontMax = (gBase + ((gPivot > 0ULL) ? 1ULL : 0ULL)) * rowAlignStep;
        const uint64_t lastCoreRows = gBase * rowAlignStep + tailExtra;
        maxRowsPerCore = std::max<uint64_t>(frontMax, lastCoreRows);
    }

    // partialsBuf 仅在 mean/sum 多核归约时使用，统一按 usedCores * 32B 预留（至少 64B）
    const uint64_t partialsBytes = std::max<uint64_t>(64ULL, AlignUpU64(usedCores * 32ULL, 32ULL));

    // 路由决策：优先 ROUTE_ROW_FULL_UB，超出 UB 预算自动切换 ROUTE_LARGE_C_TILED
    const uint32_t fullReduceTmpBytes = ComputeReduceTmpBytes(cLen);
    const uint64_t fullRowUbBytes = CalcFullRowUbBytes(
        cLen, kLen, xElemBytes, targetElemBytes, partialsBytes, fullReduceTmpBytes);

    if (fullRowUbBytes <= ubBudget) {
        tiling->routeMode = ROUTE_ROW_FULL_UB;
        tiling->cFactor = static_cast<uint32_t>(cLen);
        tiling->reduceTmpBytes = fullReduceTmpBytes;
    } else {
        // ROUTE_LARGE_C_TILED: 求解满足 ubBudget 的最大 64 对齐 cFactor
        const uint32_t tiledReduceTmpBytes = ComputeReduceTmpBytes(MAX_TILED_C_FACTOR);
        uint64_t cFactor = MAX_TILED_C_FACTOR;
        while (cFactor >= MIN_TILED_C_FACTOR) {
            const uint64_t needBytes = CalcTiledUbBytes(
                cFactor, xElemBytes, targetElemBytes, partialsBytes, tiledReduceTmpBytes);
            if (needBytes <= ubBudget) {
                break;
            }
            cFactor = AlignDownU64(cFactor - 64ULL, 64ULL);
        }
        OP_CHECK_IF(cFactor < MIN_TILED_C_FACTOR,
                    OP_LOGE(context, "UB budget %lu too small even for min cFactor=64.", ubBudget),
                    return ge::GRAPH_FAILED);

        tiling->routeMode = ROUTE_LARGE_C_TILED;
        tiling->cFactor = static_cast<uint32_t>(cFactor);
        tiling->reduceTmpBytes = ComputeReduceTmpBytes(cFactor);
    }

    tiling->usedCoreNum = static_cast<uint32_t>(usedCores);
    tiling->basePerCore = static_cast<uint32_t>(basePerCore);
    tiling->pivot = static_cast<uint32_t>(pivot);

    // 多核 Workspace 与 BATCH_MODE 调度配置（单核零 Workspace、零 SyncAll）
    if (usedCores > 1ULL) {
        uint64_t wsCoreStrideFloats = 8ULL; // mean/sum: 每核独占 32B (8 floats)
        if (reductionMode == RED_NONE) {
            wsCoreStrideFloats = AlignUpU64(maxRowsPerCore, 8ULL);
        }
        OP_CHECK_IF(wsCoreStrideFloats > std::numeric_limits<uint32_t>::max(),
                    OP_LOGE(context, "wsCoreStride overflow."),
                    return ge::GRAPH_FAILED);
        tiling->wsCoreStride = static_cast<uint32_t>(wsCoreStrideFloats);

        const size_t userWsBytes = static_cast<size_t>(usedCores * wsCoreStrideFloats * sizeof(float));
        currentWorkspace[0] = userWsBytes + sysWsSize;

        // 核间 SyncAll 必须配置 BATCH_MODE(1)，确保物理核同时驻留防死锁
        const auto schRet = context->SetScheduleMode(BATCH_MODE_SCHEDULE);
        OP_CHECK_IF(schRet != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "SetScheduleMode(1) failed."),
                    return ge::GRAPH_FAILED);
    } else {
        tiling->wsCoreStride = 8U;
        currentWorkspace[0] = 0U;
    }

    context->SetBlockDim(tiling->usedCoreNum);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMultilabelMarginLoss([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct MultilabelMarginLossCompileInfo {};

IMPL_OP_OPTILING(MultilabelMarginLoss)
    .Tiling(MultilabelMarginLossTilingFunc)
    .TilingParse<MultilabelMarginLossCompileInfo>(TilingParseForMultilabelMarginLoss);

} // namespace optiling
