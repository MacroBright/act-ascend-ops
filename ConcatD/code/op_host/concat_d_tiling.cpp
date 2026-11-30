/*!
 * \file concat_d_tiling.cpp
 * \brief ConcatD 算子 Tiling 实现（任务网格 2D 搬运）
 *
 * 权威契约：ConcatD/DESIGN_THOUGHTS.md §7
 *   字节级三维视图：O / I / W_k / W_out，全部以字节为单位，dtype 无关。
 *   任务网格：(k, rb, cb)，Kernel 顺序扫描 K 段解码。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/concat_d_tiling_data.h"
#include "../op_kernel/concat_d_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorDiv;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t CONCATD_UB_RESERVE_BYTES = 16 * 1024;
constexpr int64_t CONCATD_MAX_TILE_BYTES = 64 * 1024; // 保持 64KB 安全上限，兼容全平台/仿真器 UB 限制
constexpr int64_t CONCATD_MIN_BYTES_PER_CORE = 16 * 1024; // 最小单核搬运粒度，避免小张量多核空转
constexpr int64_t CONCATD_MAX_RANK = 8;
constexpr size_t CONCATD_INPUT_IDX = 0;
constexpr size_t CONCATD_ATTR_IDX = 0;

static inline int64_t AlignUp32(int64_t value)
{
    return (value + 31) & ~static_cast<int64_t>(31);
}

static inline int64_t AlignDown32(int64_t value)
{
    return value & ~static_cast<int64_t>(31);
}

static inline bool SafeMul(int64_t lhs, int64_t rhs, int64_t& out)
{
    if (lhs == 0 || rhs == 0) {
        out = 0;
        return true;
    }
    if (lhs > INT64_MAX / rhs) {
        return false;
    }
    out = lhs * rhs;
    return true;
}

static inline bool SafeAdd(int64_t lhs, int64_t rhs, int64_t& out)
{
    if (lhs > INT64_MAX - rhs) {
        return false;
    }
    out = lhs + rhs;
    return true;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        OP_LOGE(context, "platform info is null.");
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    if (coreNum <= 0) {
        OP_LOGE(context, "coreNum is %ld, must be > 0.", coreNum);
        return ge::GRAPH_FAILED;
    }
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize == 0) {
        OP_LOGE(context, "ubSize is 0.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    // 即使 workspace 为 0，也必须声明 slot，运行时才会传入合法指针
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        OP_LOGE(context, "workspace ptr is null.");
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// 读取 K / rank / axis / dtype / dims[K][R]
static ge::graphStatus GetShapeAttrsInfo(
    gert::TilingContext* context, int64_t& tensorNum, int64_t& rank, int64_t& axis,
    int64_t& elemBytes, int64_t* dims)
{
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE(context, "attrs is null.");
        return ge::GRAPH_FAILED;
    }
    const int64_t* concatDimPtr = attrs->GetAttrPointer<int64_t>(CONCATD_ATTR_IDX);
    if (concatDimPtr == nullptr) {
        OP_LOGE(context, "concat_dim attr is null.");
        return ge::GRAPH_FAILED;
    }

    auto computeNodeInfo = context->GetComputeNodeInfo();
    if (computeNodeInfo == nullptr) {
        OP_LOGE(context, "compute node info is null.");
        return ge::GRAPH_FAILED;
    }
    auto anchorInfo = computeNodeInfo->GetInputInstanceInfo(CONCATD_INPUT_IDX);
    if (anchorInfo == nullptr) {
        OP_LOGE(context, "input instance info is null.");
        return ge::GRAPH_FAILED;
    }
    tensorNum = static_cast<int64_t>(anchorInfo->GetInstanceNum());
    if (tensorNum <= 0 || tensorNum > CONCATD_MAX_INPUTS) {
        OP_LOGE(context, "dynamic input num %ld is out of (0, %ld].", tensorNum, CONCATD_MAX_INPUTS);
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape* firstShape = context->GetDynamicInputShape(CONCATD_INPUT_IDX, 0);
    auto firstDesc = context->GetDynamicInputDesc(CONCATD_INPUT_IDX, 0);
    if (firstShape == nullptr || firstDesc == nullptr) {
        OP_LOGE(context, "input[0] shape/desc is null.");
        return ge::GRAPH_FAILED;
    }
    elemBytes = static_cast<int64_t>(ge::GetSizeByDataType(firstDesc->GetDataType()));
    if (elemBytes <= 0) {
        OP_LOGE(context, "input dtype size is invalid.");
        return ge::GRAPH_FAILED;
    }
    auto outputDesc = context->GetOutputDesc(0);
    if (outputDesc != nullptr && outputDesc->GetDataType() != firstDesc->GetDataType()) {
        OP_LOGE(context, "output dtype differs from input[0].");
        return ge::GRAPH_FAILED;
    }

    rank = static_cast<int64_t>(firstShape->GetStorageShape().GetDimNum());
    if (rank <= 0 || rank > CONCATD_MAX_RANK) {
        OP_LOGE(context, "input rank %ld is out of (0, %ld].", rank, CONCATD_MAX_RANK);
        return ge::GRAPH_FAILED;
    }

    axis = *concatDimPtr;
    if (axis < 0) {
        axis += rank;
    }
    if (axis < 0 || axis >= rank) {
        OP_LOGE(context, "concat_dim %ld is out of range for rank %ld.", *concatDimPtr, rank);
        return ge::GRAPH_FAILED;
    }

    for (int64_t k = 0; k < tensorNum; ++k) {
        const gert::StorageShape* shapeK = context->GetDynamicInputShape(CONCATD_INPUT_IDX, k);
        auto descK = context->GetDynamicInputDesc(CONCATD_INPUT_IDX, k);
        if (shapeK == nullptr || descK == nullptr) {
            OP_LOGE(context, "input[%ld] shape/desc is null.", k);
            return ge::GRAPH_FAILED;
        }
        if (descK->GetDataType() != firstDesc->GetDataType()) {
            OP_LOGE(context, "input[%ld] dtype differs from input[0].", k);
            return ge::GRAPH_FAILED;
        }
        if (static_cast<int64_t>(shapeK->GetStorageShape().GetDimNum()) != rank) {
            OP_LOGE(context, "input[%ld] rank differs from input[0].", k);
            return ge::GRAPH_FAILED;
        }
        for (int64_t i = 0; i < rank; ++i) {
            const int64_t dimValue = shapeK->GetStorageShape().GetDim(i);
            if (dimValue < 0) {
                OP_LOGE(context, "input[%ld] dim[%ld]=%ld is not supported (dynamic shape).", k, i, dimValue);
                return ge::GRAPH_FAILED;
            }
            if (i != axis && dimValue != firstShape->GetStorageShape().GetDim(i)) {
                OP_LOGE(context, "input[%ld] dim[%ld]=%ld differs from input[0]=%ld.",
                        k, i, dimValue, firstShape->GetStorageShape().GetDim(i));
                return ge::GRAPH_FAILED;
            }
            dims[k * rank + i] = dimValue;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ConcatDTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    if (GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (GetWorkspaceSize(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    int64_t tensorNum = 0;
    int64_t rank = 0;
    int64_t axis = 0;
    int64_t elemBytes = 0;
    int64_t dims[CONCATD_MAX_INPUTS * CONCATD_MAX_RANK] = {};
    if (GetShapeAttrsInfo(context, tensorNum, rank, axis, elemBytes, dims) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // ---- 字节级三维视图 ----
    int64_t outer = 1;
    int64_t inner = 1;
    for (int64_t i = 0; i < axis; ++i) {
        if (!SafeMul(outer, dims[i], outer)) {
            OP_LOGE(context, "outer overflow at dim %ld.", i);
            return ge::GRAPH_FAILED;
        }
    }
    for (int64_t i = axis + 1; i < rank; ++i) {
        if (!SafeMul(inner, dims[i], inner)) {
            OP_LOGE(context, "inner overflow at dim %ld.", i);
            return ge::GRAPH_FAILED;
        }
    }
    int64_t innerBytes = 0;
    if (!SafeMul(inner, elemBytes, innerBytes)) {
        OP_LOGE(context, "innerBytes overflow.");
        return ge::GRAPH_FAILED;
    }

    int64_t inputRowBytes[CONCATD_MAX_INPUTS] = {};
    int64_t outputRowBytes = 0;
    int64_t maxRowBytes = 0;
    for (int64_t k = 0; k < tensorNum; ++k) {
        if (!SafeMul(dims[k * rank + axis], innerBytes, inputRowBytes[k])) {
            OP_LOGE(context, "input[%ld] rowBytes overflow.", k);
            return ge::GRAPH_FAILED;
        }
        if (!SafeAdd(outputRowBytes, inputRowBytes[k], outputRowBytes)) {
            OP_LOGE(context, "outputRowBytes overflow at input[%ld].", k);
            return ge::GRAPH_FAILED;
        }
        if (inputRowBytes[k] > maxRowBytes) {
            maxRowBytes = inputRowBytes[k];
        }
    }
    int64_t totalBytes = 0;
    if (!SafeMul(outer, outputRowBytes, totalBytes)) {
        OP_LOGE(context, "totalBytes overflow.");
        return ge::GRAPH_FAILED;
    }

    // ---- 空张量短路：输出 0 元素时不下发搬运（允许 dim=0 的合法输入）----
    if (innerBytes == 0 || totalBytes == 0) {
        ConcatDTilingData* emptyTiling = context->GetTilingData<ConcatDTilingData>();
        if (emptyTiling == nullptr) {
            OP_LOGE(context, "tiling data ptr is null.");
            return ge::GRAPH_FAILED;
        }
        emptyTiling->tensorNum = tensorNum;
        emptyTiling->outerCount = outer;
        emptyTiling->outputRowBytes = outputRowBytes;
        for (int64_t i = 0; i < CONCATD_MAX_INPUTS; ++i) {
            emptyTiling->inputRowBytes[i] = (i < tensorNum) ? inputRowBytes[i] : 0;
        }
        emptyTiling->rowsPerBatch = 1;
        emptyTiling->rowBlockCount = 0;
        emptyTiling->colChunk = 32;
        emptyTiling->taskCount = 0;
        emptyTiling->tileBytes = 32;
        emptyTiling->blockDim = 1;
        context->SetBlockDim(1);
        context->SetTilingKey(GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_0));
        return ge::GRAPH_SUCCESS;
    }

    // ---- UB 预算（双缓冲 TBuf，运行时取值，禁止写死）----
    int64_t tileBytes = static_cast<int64_t>(ubSize) > CONCATD_UB_RESERVE_BYTES ?
                            static_cast<int64_t>(ubSize) - CONCATD_UB_RESERVE_BYTES : 0;
    tileBytes = FloorDiv(tileBytes, static_cast<int64_t>(2)); // 双缓冲
    tileBytes = AlignDown32(tileBytes);
    if (tileBytes > CONCATD_MAX_TILE_BYTES) {
        tileBytes = CONCATD_MAX_TILE_BYTES;
    }
    if (tileBytes < 32) {
        OP_LOGE(context, "tileBytes %ld is too small.", tileBytes);
        return ge::GRAPH_FAILED;
    }

    // ---- 任务网格切分（按最小核粒度收敛有效核数，避免小张量多核空转）----
    int64_t effectiveCores = CeilDiv(totalBytes, CONCATD_MIN_BYTES_PER_CORE);
    if (effectiveCores < 1) {
        effectiveCores = 1;
    }
    if (effectiveCores > coreNum) {
        effectiveCores = coreNum;
    }

    int64_t rowsPerBatch = 1;
    int64_t colChunk = 0;
    // 整行宽度上限：块长允许非 32B 对齐（DataCopyPad 语义），只受 UB 约束
    int64_t chunkCap = (maxRowBytes < tileBytes) ? maxRowBytes : tileBytes;
    if (chunkCap < 1) {
        chunkCap = tileBytes;
    }

    if (tensorNum * outer >= effectiveCores) {
        // 行方向任务已够多：整行 2D 搬运
        colChunk = chunkCap;
        rowsPerBatch = FloorDiv(tileBytes, AlignUp32(colChunk));
        if (rowsPerBatch < 1) {
            rowsPerBatch = 1;
        }
        if (rowsPerBatch > CONCATD_MAX_BLOCK_COUNT) {
            rowsPerBatch = CONCATD_MAX_BLOCK_COUNT;
        }
        // 把任务数补到 effectiveCores 附近
        int64_t wantRows = CeilDiv(outer, CeilDiv(effectiveCores, tensorNum));
        if (wantRows < 1) {
            wantRows = 1;
        }
        if (wantRows < rowsPerBatch) {
            rowsPerBatch = wantRows;
        }
        // 核间负载均衡微调：下限收紧至 ceil(3/4 * rowsPerBatch)，避免腰斩引发 MTE3 高频短突发反压
        if (rowsPerBatch > 1 && effectiveCores > 1) {
            const int64_t minCandRows = ((rowsPerBatch * 3 + 3) / 4 > 1) ? ((rowsPerBatch * 3 + 3) / 4) : 1;
            const int64_t initRowBlocks = CeilDiv(outer, rowsPerBatch);
            int64_t bestRows = rowsPerBatch;
            int64_t bestWorkload = 0;
            int64_t initTasks = 0;
            int64_t maxCandTasks = 0;
            if (SafeMul(tensorNum, initRowBlocks, initTasks) &&
                SafeMul(CeilDiv(initTasks, effectiveCores), rowsPerBatch, bestWorkload) &&
                SafeMul(CONCATD_MAX_BLOCK_COUNT, tensorNum, maxCandTasks)) {
                int64_t checked = 0;
                for (int64_t candRows = rowsPerBatch; candRows >= minCandRows && checked < 16; --candRows, ++checked) {
                    const int64_t candRowBlocks = CeilDiv(outer, candRows);
                    int64_t candTasks = 0;
                    int64_t candWorkload = 0;
                    if (!SafeMul(tensorNum, candRowBlocks, candTasks) || candTasks > maxCandTasks) {
                        continue;
                    }
                    const int64_t maxTasksPerCore = CeilDiv(candTasks, effectiveCores);
                    if (!SafeMul(maxTasksPerCore, candRows, candWorkload)) {
                        continue;
                    }
                    // 从大到小遍历，严格小于时才更新，保证同等负载下优先选更大 candRows
                    if (candWorkload < bestWorkload) {
                        bestWorkload = candWorkload;
                        bestRows = candRows;
                    }
                }
                rowsPerBatch = bestRows;
            }
        }
    } else {
        // 行方向任务不足（典型 d=0 大 1D）：用列块补并行度
        rowsPerBatch = 1;
        colChunk = AlignDown32(CeilDiv(totalBytes, effectiveCores));
        if (colChunk < 32) {
            colChunk = 32;
        }
        if (colChunk > tileBytes) {
            colChunk = tileBytes; // 单次 chunk 不得超过 UB 预算
        }
        int64_t tilePerPassBytes = 0;
        if (outer == 1 && colChunk == tileBytes && effectiveCores > 1 &&
            SafeMul(tileBytes, effectiveCores, tilePerPassBytes) && totalBytes > tilePerPassBytes) {
            int64_t baseTasks = 0;
            bool baseOk = true;
            for (int64_t k = 0; k < tensorNum; ++k) {
                const int64_t kBlocks = (inputRowBytes[k] > 0) ? CeilDiv(inputRowBytes[k], tileBytes) : 0;
                if (!SafeAdd(baseTasks, kBlocks, baseTasks)) {
                    baseOk = false;
                    break;
                }
            }
            int64_t bestMaxBytes = 0;
            if (baseOk && baseTasks > 0 &&
                SafeMul(CeilDiv(baseTasks, effectiveCores), tileBytes, bestMaxBytes)) {
                const int64_t minRounds = CeilDiv(baseTasks, effectiveCores);
                int64_t bestChunk = colChunk;
                for (int64_t rounds = minRounds; rounds <= minRounds + 2; ++rounds) {
                    int64_t targetTotalTasks = 0;
                    if (!SafeMul(rounds, effectiveCores, targetTotalTasks)) {
                        continue;
                    }
                    const int64_t targetTasksPerInput = CeilDiv(targetTotalTasks, tensorNum);
                    if (targetTasksPerInput <= 0) {
                        continue;
                    }
                    const int64_t candChunk = AlignUp32(CeilDiv(maxRowBytes, targetTasksPerInput));
                    if (candChunk < 32 || candChunk > tileBytes) {
                        continue;
                    }
                    int64_t candTasks = 0;
                    bool candOk = true;
                    for (int64_t k = 0; k < tensorNum; ++k) {
                        const int64_t kBlocks = (inputRowBytes[k] > 0) ? CeilDiv(inputRowBytes[k], candChunk) : 0;
                        if (!SafeAdd(candTasks, kBlocks, candTasks)) {
                            candOk = false;
                            break;
                        }
                    }
                    int64_t candMaxBytes = 0;
                    if (candOk && candTasks > 0 &&
                        SafeMul(CeilDiv(candTasks, effectiveCores), candChunk, candMaxBytes) &&
                        candMaxBytes < bestMaxBytes) {
                        bestMaxBytes = candMaxBytes;
                        bestChunk = candChunk;
                    }
                }
                colChunk = bestChunk;
            }
        }
    }

    const int64_t rowBlocks = CeilDiv(outer, rowsPerBatch);
    int64_t taskCount = 0;
    int64_t blocksPerK = 0;
    for (int64_t k = 0; k < tensorNum; ++k) {
        const int64_t kColBlocks = (inputRowBytes[k] > 0) ? CeilDiv(inputRowBytes[k], colChunk) : 0;
        if (!SafeMul(rowBlocks, kColBlocks, blocksPerK) ||
            !SafeAdd(taskCount, blocksPerK, taskCount)) {
            OP_LOGE(context, "taskCount overflow.");
            return ge::GRAPH_FAILED;
        }
    }
    int64_t blockDim = (taskCount < effectiveCores) ? taskCount : effectiveCores;
    if (blockDim < 1) {
        blockDim = 1;
    }

    // ---- 输出形状一致性校验（防止 InferShape 漂移）----
    // 输出 axis 维的期望元素数 = W_out / (I * E)，不是 W_out / E
    const int64_t expectedAxisDim = (innerBytes > 0) ? FloorDiv(outputRowBytes, innerBytes) : 0;
    const gert::StorageShape* outShape = context->GetOutputShape(0);
    if (innerBytes > 0 && outShape != nullptr &&
        static_cast<int64_t>(outShape->GetStorageShape().GetDimNum()) == rank &&
        outShape->GetStorageShape().GetDim(axis) != expectedAxisDim) {
        OP_LOGE(context, "output axis dim %ld != concat sum %ld.",
                outShape->GetStorageShape().GetDim(axis), expectedAxisDim);
        return ge::GRAPH_FAILED;
    }

    // ---- 落盘 TilingData（41×int64 = 328B）----
    ConcatDTilingData* tiling = context->GetTilingData<ConcatDTilingData>();
    if (tiling == nullptr) {
        OP_LOGE(context, "tiling data ptr is null.");
        return ge::GRAPH_FAILED;
    }
    tiling->tensorNum = tensorNum;
    tiling->outerCount = outer;
    tiling->outputRowBytes = outputRowBytes;
    for (int64_t i = 0; i < CONCATD_MAX_INPUTS; ++i) {
        tiling->inputRowBytes[i] = (i < tensorNum) ? inputRowBytes[i] : 0;
    }
    tiling->rowsPerBatch = rowsPerBatch;
    tiling->rowBlockCount = rowBlocks;
    tiling->colChunk = colChunk;
    tiling->taskCount = taskCount;
    tiling->tileBytes = tileBytes;
    tiling->blockDim = blockDim;

    bool allAligned32 = ((colChunk & 31) == 0) && ((colChunk >> 5) <= 65535LL);
    if (allAligned32) {
        for (int64_t k = 0; k < tensorNum; ++k) {
            if ((inputRowBytes[k] & 31) != 0) {
                allAligned32 = false;
                break;
            }
        }
    }
    if (allAligned32 && rowsPerBatch > 1 && ((outputRowBytes >> 5) > 65535LL)) {
        allAligned32 = false;
    }

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(allAligned32 ? GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_0)
                                       : GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_1));

    OP_LOGD(context, "ConcatD tiling: K=%ld O=%ld Wout=%ld tile=%ld rowsPerBatch=%ld colChunk=%ld tasks=%ld blockDim=%ld aligned32=%d",
            tensorNum, outer, outputRowBytes, tileBytes, rowsPerBatch, colChunk, taskCount, blockDim, allAligned32 ? 1 : 0);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConcatD([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ConcatDCompileInfo {};

IMPL_OP_OPTILING(ConcatD).Tiling(ConcatDTilingFunc).TilingParse<ConcatDCompileInfo>(TilingParseForConcatD);

} // namespace optiling