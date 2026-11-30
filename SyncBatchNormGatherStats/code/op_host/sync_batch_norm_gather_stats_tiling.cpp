/*!
 * \file sync_batch_norm_gather_stats_tiling.cpp
 * \brief SyncBatchNormGatherStats 算子 Tiling 实现 (Ascend 910B3, CANN 9.0.0)
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/op_def_registry.h"
#include "../op_kernel/sync_batch_norm_gather_stats_tiling_data.h"
#include "../op_kernel/sync_batch_norm_gather_stats_tiling_key.h"

namespace optiling {

namespace {

constexpr uint32_t BATCH_MODE_SCHEDULE = 1U;
constexpr uint64_t RESERVED_UB_BYTES = 16384ULL;    // 16 KB 安全保留区
constexpr uint64_t MIN_BYTES_PER_CORE = 16384ULL;   // 16 KB 最小单核工作量
constexpr uint64_t C_ALIGN_ELEMS = 16ULL;           // 16 元素同时满足 half(32B) 与 float(64B) 对齐
constexpr uint64_t MAX_PAD_BLOCK_COUNT = 4095ULL;   // 910B DataCopyPad blockCount 安全上限
constexpr uint64_t COUNT_UB_BYTES_ROUTE1 = 32ULL;
constexpr uint64_t COUNT_UB_BYTES_MULTI = 2048ULL;  // 256 * sizeof(int64_t)
constexpr uint64_t GROUP_REDUCE_MIN_N = 256ULL;
constexpr uint64_t GROUP_REDUCE_MIN_ROWS_PER_GROUP = 64ULL;
constexpr float DEFAULT_MOMENTUM = 0.1f;
constexpr float DEFAULT_EPS = 1e-5f;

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

inline bool ResolveDtypesAndKey(
    ge::DataType mainType, ge::DataType countType,
    uint64_t& elemBytes, uint64_t& tilingKey)
{
    if (mainType == ge::DT_FLOAT && countType == ge::DT_INT32) {
        elemBytes = 4ULL;
        tilingKey = GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_0);
        return true;
    }
    if (mainType == ge::DT_FLOAT && countType == ge::DT_INT64) {
        elemBytes = 4ULL;
        tilingKey = GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_1);
        return true;
    }
    if (mainType == ge::DT_FLOAT16 && countType == ge::DT_INT32) {
        elemBytes = 2ULL;
        tilingKey = GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_2);
        return true;
    }
    if (mainType == ge::DT_FLOAT16 && countType == ge::DT_INT64) {
        elemBytes = 2ULL;
        tilingKey = GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_3);
        return true;
    }
    return false;
}

ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context, uint64_t& ubSize, uint64_t& coreNum, uint64_t& sysWorkspaceSize)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    const uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(aivNum == 0U, OP_LOGE(context, "coreNumAiv is 0."), return ge::GRAPH_FAILED);
    coreNum = static_cast<uint64_t>(aivNum);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize <= RESERVED_UB_BYTES, OP_LOGE(context, "ubSize %lu <= reserved.", ubSize),
                return ge::GRAPH_FAILED);
    sysWorkspaceSize = static_cast<uint64_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

void ComputeCSplit(
    uint64_t cLen, uint64_t requestedBlocks,
    uint64_t& cBlocks, uint64_t& cPerCore, uint64_t& cLastCore)
{
    const uint64_t totalChunks16 = CeilDivU64(cLen, C_ALIGN_ELEMS);
    uint64_t blocks = std::max<uint64_t>(1ULL, std::min<uint64_t>(requestedBlocks, totalChunks16));
    const uint64_t chunksPerCore = CeilDivU64(totalChunks16, blocks);
    blocks = CeilDivU64(totalChunks16, chunksPerCore);
    cBlocks = blocks;
    cPerCore = chunksPerCore * C_ALIGN_ELEMS;
    cLastCore = cLen - (cBlocks - 1ULL) * cPerCore;
}

bool SolveMultiRankTile(
    uint64_t ubBudget, uint64_t elemBytes, uint64_t nLimit, uint64_t targetC,
    uint32_t& outNFactor, uint32_t& outCFactor)
{
    if (ubBudget <= COUNT_UB_BYTES_MULTI) {
        return false;
    }
    const uint64_t avail = ubBudget - COUNT_UB_BYTES_MULTI;
    const uint64_t matBytesPerElem = (elemBytes == 4ULL) ? 10ULL : 8ULL;
    const uint64_t vecBytesPerC = 4ULL * elemBytes + 48ULL;
    const uint64_t clampedNLimit = std::max<uint64_t>(1ULL, std::min<uint64_t>(nLimit, MAX_PAD_BLOCK_COUNT));
    const uint64_t alignedTargetC = std::max<uint64_t>(C_ALIGN_ELEMS, AlignUpU64(targetC, C_ALIGN_ELEMS));
    const uint64_t minPreferredC = std::min<uint64_t>(alignedTargetC, 64ULL);

    // 1. 优先尝试 FullLoad（一次搬入全部 clampedNLimit 行）
    const uint64_t fullDenom = matBytesPerElem * clampedNLimit + vecBytesPerC;
    const uint64_t fullCFit = AlignDownU64(avail / fullDenom, C_ALIGN_ELEMS);
    if (fullCFit >= minPreferredC) {
        outNFactor = static_cast<uint32_t>(clampedNLimit);
        outCFactor = static_cast<uint32_t>(std::min<uint64_t>(fullCFit, alignedTargetC));
        return true;
    }

    // 2. RowSplit：按候选 nTile 递减搜索，兼顾大 C 连续搬运带宽与 N 归约批度
    constexpr uint64_t kNCandidates[] = {256ULL, 128ULL, 64ULL, 32ULL, 16ULL, 8ULL, 4ULL, 2ULL, 1ULL};
    for (uint64_t nCand : kNCandidates) {
        if (nCand > clampedNLimit) {
            continue;
        }
        const uint64_t denom = matBytesPerElem * nCand + vecBytesPerC;
        const uint64_t cFit = AlignDownU64(avail / denom, C_ALIGN_ELEMS);
        if (cFit >= minPreferredC) {
            outNFactor = static_cast<uint32_t>(nCand);
            outCFactor = static_cast<uint32_t>(std::min<uint64_t>(cFit, alignedTargetC));
            return true;
        }
    }

    // 3. 兜底：nFactor = 1，至少保留 C_ALIGN_ELEMS = 16
    const uint64_t minDenom = matBytesPerElem + vecBytesPerC;
    const uint64_t minCFit = AlignDownU64(avail / minDenom, C_ALIGN_ELEMS);
    if (minCFit < C_ALIGN_ELEMS) {
        return false;
    }
    outNFactor = 1U;
    outCFactor = static_cast<uint32_t>(std::min<uint64_t>(minCFit, alignedTargetC));
    return true;
}

} // namespace

static ge::graphStatus SyncBatchNormGatherStatsTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0ULL;
    uint64_t coreNum = 0ULL;
    uint64_t sysWorkspaceSize = 0ULL;
    if (GetPlatformInfo(context, ubSize, coreNum, sysWorkspaceSize) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "GetPlatformInfo failed.");
        return ge::GRAPH_FAILED;
    }
    const uint64_t ubBudget = ubSize - RESERVED_UB_BYTES;

    // 校验输入/输出描述符与形状
    const gert::StorageShape* sumStorage = context->GetInputShape(0);
    const gert::StorageShape* sqStorage = context->GetInputShape(1);
    const gert::StorageShape* cntStorage = context->GetInputShape(2);
    const gert::StorageShape* meanStorage = context->GetInputShape(3);
    const gert::StorageShape* varStorage = context->GetInputShape(4);
    if (sumStorage == nullptr || sqStorage == nullptr || cntStorage == nullptr ||
        meanStorage == nullptr || varStorage == nullptr) {
        OP_LOGE(context, "one or more input storage shapes are null.");
        return ge::GRAPH_FAILED;
    }

    const gert::CompileTimeTensorDesc* sumDesc = context->GetInputDesc(0);
    const gert::CompileTimeTensorDesc* sqDesc = context->GetInputDesc(1);
    const gert::CompileTimeTensorDesc* cntDesc = context->GetInputDesc(2);
    const gert::CompileTimeTensorDesc* meanDesc = context->GetInputDesc(3);
    const gert::CompileTimeTensorDesc* varDesc = context->GetInputDesc(4);
    if (sumDesc == nullptr || sqDesc == nullptr || cntDesc == nullptr ||
        meanDesc == nullptr || varDesc == nullptr) {
        OP_LOGE(context, "one or more input descs are null.");
        return ge::GRAPH_FAILED;
    }

    const ge::DataType mainType = sumDesc->GetDataType();
    const ge::DataType countType = cntDesc->GetDataType();
    if (sqDesc->GetDataType() != mainType || meanDesc->GetDataType() != mainType ||
        varDesc->GetDataType() != mainType) {
        OP_LOGE(context, "input dtypes mismatch with total_sum dtype.");
        return ge::GRAPH_FAILED;
    }

    uint64_t elemBytes = 0ULL;
    uint64_t tilingKey = 0ULL;
    if (!ResolveDtypesAndKey(mainType, countType, elemBytes, tilingKey)) {
        OP_LOGE(context, "unsupported dtype combination: main=%d, count=%d.",
                static_cast<int>(mainType), static_cast<int>(countType));
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& sumShape = sumStorage->GetStorageShape();
    const gert::Shape& sqShape = sqStorage->GetStorageShape();
    const gert::Shape& cntShape = cntStorage->GetStorageShape();
    const gert::Shape& meanShape = meanStorage->GetStorageShape();
    const gert::Shape& varShape = varStorage->GetStorageShape();

    if (sumShape.GetDimNum() != 2U || sqShape.GetDimNum() != 2U ||
        cntShape.GetDimNum() != 1U || meanShape.GetDimNum() != 1U || varShape.GetDimNum() != 1U) {
        OP_LOGE(context, "invalid input ranks in tiling.");
        return ge::GRAPH_FAILED;
    }

    const int64_t nDim = sumShape.GetDim(0);
    const int64_t cDim = sumShape.GetDim(1);
    if (nDim <= 0 || cDim < 0) {
        OP_LOGE(context, "invalid shape dims: N=%ld, C=%ld.", nDim, cDim);
        return ge::GRAPH_FAILED;
    }
    if (sqShape.GetDim(0) != nDim || sqShape.GetDim(1) != cDim ||
        cntShape.GetDim(0) != nDim || meanShape.GetDim(0) != cDim || varShape.GetDim(0) != cDim) {
        OP_LOGE(context, "input shapes are inconsistent.");
        return ge::GRAPH_FAILED;
    }

    const uint64_t nLen = static_cast<uint64_t>(nDim);
    const uint64_t cLen = static_cast<uint64_t>(cDim);

    // 读取 OPTIONAL 属性 momentum 与 eps
    float momentum = DEFAULT_MOMENTUM;
    float eps = DEFAULT_EPS;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* momentumPtr = attrs->GetAttrPointer<float>(0);
        if (momentumPtr != nullptr) {
            momentum = *momentumPtr;
        }
        const float* epsPtr = attrs->GetAttrPointer<float>(1);
        if (epsPtr != nullptr) {
            eps = *epsPtr;
        }
    }

    SyncBatchNormGatherStatsTilingData* tiling = context->GetTilingData<SyncBatchNormGatherStatsTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0U;

    // 恢复短十进制动量双精度值（如 0.1/0.9/0.99/0.999），消除 float(1-m) 截断导致的 1-FP16-ULP 翻转
    double mom64 = static_cast<double>(momentum);
    if (momentum >= 0.0f && momentum <= 1.0f) {
        static constexpr double kDecimalScales[] = {10.0, 100.0, 1000.0, 10000.0};
        for (double scale : kDecimalScales) {
            const double cand = std::round(mom64 * scale) / scale;
            if (static_cast<float>(cand) == momentum) {
                mom64 = cand;
                break;
            }
        }
    }
    const double oneMinusMom64 = 1.0 - mom64;
    const float momHi = static_cast<float>(mom64);
    const float momLo = static_cast<float>(mom64 - static_cast<double>(momHi));
    const float oneMinusMomHi = static_cast<float>(oneMinusMom64);
    const float oneMinusMomLo = static_cast<float>(oneMinusMom64 - static_cast<double>(oneMinusMomHi));

    tiling->nLen = nLen;
    tiling->cLen = cLen;
    tiling->momentum = momHi;
    tiling->eps = eps;
    tiling->oneMinusMom = oneMinusMomHi;
    tiling->momLo = momLo;
    tiling->oneMinusMomLo = oneMinusMomLo;
    tiling->pad0 = 0.0f;
    // 默认对齐 reference.py：启用首尾 FP16 量化，count==1 保持 IEEE inf/nan
    tiling->flags = SYNC_BN_FLAG_QUANTIZE_FP16;
    tiling->cBlocks = 1U;
    tiling->groupR = 1U;
    tiling->wsSlotBytes = 0U;

    // Route 0: 空通道早退
    if (cLen == 0ULL) {
        tiling->routeMode = ROUTE_EMPTY;
        tiling->blockDim = 1U;
        tiling->cFactor = 0U;
        tiling->nFactor = 0U;
        tiling->cPerCore = 0ULL;
        tiling->cLastCore = 0ULL;
        context->SetBlockDim(1U);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    // 估算单通道总 GM I/O 字节数，应用小通道保护 MIN_BYTES_PER_CORE = 16 KB
    const uint64_t bytesPerChannel = (2ULL * nLen + 4ULL) * elemBytes + 8ULL;
    uint64_t totalWorkBytes = std::numeric_limits<uint64_t>::max();
    if (cLen <= std::numeric_limits<uint64_t>::max() / bytesPerChannel) {
        totalWorkBytes = cLen * bytesPerChannel;
    }
    const uint64_t maxUsefulCores = std::max<uint64_t>(1ULL, totalWorkBytes / MIN_BYTES_PER_CORE);
    const uint64_t maxCChunks = CeilDivU64(cLen, C_ALIGN_ELEMS);

    // Route 1: 单卡极速路径 (N_ranks == 1)
    if (nLen == 1ULL) {
        const uint64_t desiredBlocks = std::min<uint64_t>({coreNum, maxUsefulCores, maxCChunks});
        uint64_t cBlocks = 1ULL;
        uint64_t cPerCore = 0ULL;
        uint64_t cLastCore = 0ULL;
        ComputeCSplit(cLen, desiredBlocks, cBlocks, cPerCore, cLastCore);

        const uint64_t perCBytes = 12ULL * elemBytes + 56ULL;
        const uint64_t maxCFactor = AlignDownU64((ubBudget - COUNT_UB_BYTES_ROUTE1) / perCBytes, C_ALIGN_ELEMS);
        OP_CHECK_IF(maxCFactor < C_ALIGN_ELEMS, OP_LOGE(context, "UB too small for Route 1."),
                    return ge::GRAPH_FAILED);

        const uint64_t maxCThisOp = (cBlocks > 1ULL) ? cPerCore : cLastCore;
        const uint64_t alignedTargetC = std::max<uint64_t>(C_ALIGN_ELEMS, AlignUpU64(maxCThisOp, C_ALIGN_ELEMS));
        const uint32_t cFactor = static_cast<uint32_t>(std::min<uint64_t>(maxCFactor, alignedTargetC));

        tiling->routeMode = ROUTE_SINGLE_RANK_FAST;
        tiling->blockDim = static_cast<uint32_t>(cBlocks);
        tiling->cFactor = cFactor;
        tiling->nFactor = 1U;
        tiling->cPerCore = cPerCore;
        tiling->cLastCore = cLastCore;
        tiling->cBlocks = static_cast<uint32_t>(cBlocks);
        tiling->groupR = 1U;
        tiling->wsSlotBytes = 0U;

        context->SetBlockDim(tiling->blockDim);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    // 判定 Route 3 (超大 N + 极小 C) vs Route 2 (主力多卡 C 切分)
    const uint64_t cOnlyBlocks = std::min<uint64_t>({coreNum, maxUsefulCores, maxCChunks});
    bool useGroupReduce = false;
    uint64_t grCBlocks = 1ULL;
    uint64_t grCPerCore = 0ULL;
    uint64_t grCLastCore = 0ULL;
    uint64_t grGroupR = 1ULL;
    uint64_t grWsSlotBytes = 0ULL;

    if (nLen >= GROUP_REDUCE_MIN_N && cOnlyBlocks < (coreNum / 2ULL)) {
        ComputeCSplit(cLen, cOnlyBlocks, grCBlocks, grCPerCore, grCLastCore);
        const uint64_t maxGroupsByCore = coreNum / grCBlocks;
        const uint64_t maxGroupsByN = CeilDivU64(nLen, GROUP_REDUCE_MIN_ROWS_PER_GROUP);
        grGroupR = std::min<uint64_t>(maxGroupsByCore, maxGroupsByN);
        if (grGroupR >= 2ULL) {
            const uint64_t maxCPerBlk = (grCBlocks > 1ULL) ? grCPerCore : grCLastCore;
            const uint64_t cSlotBytes = AlignUpU64(maxCPerBlk * 4ULL, 64ULL);
            const uint64_t slotBytes = 2ULL * cSlotBytes + 64ULL;
            if (slotBytes <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
                grWsSlotBytes = slotBytes;
                useGroupReduce = true;
            }
        }
    }

    if (useGroupReduce) {
        const uint64_t nPerGroup = CeilDivU64(nLen, grGroupR);
        const uint64_t maxCPerBlk = (grCBlocks > 1ULL) ? grCPerCore : grCLastCore;
        uint32_t nFactor = 1U;
        uint32_t cFactor = 16U;
        OP_CHECK_IF(
            !SolveMultiRankTile(ubBudget, elemBytes, nPerGroup, maxCPerBlk, nFactor, cFactor),
            OP_LOGE(context, "SolveMultiRankTile failed for Route 3."),
            return ge::GRAPH_FAILED);

        const uint32_t usedCores = static_cast<uint32_t>(grCBlocks * grGroupR);
        tiling->routeMode = ROUTE_LARGE_N_GROUP_REDUCE;
        tiling->blockDim = usedCores;
        tiling->cFactor = cFactor;
        tiling->nFactor = nFactor;
        tiling->cPerCore = grCPerCore;
        tiling->cLastCore = grCLastCore;
        tiling->cBlocks = static_cast<uint32_t>(grCBlocks);
        tiling->groupR = static_cast<uint32_t>(grGroupR);
        tiling->wsSlotBytes = static_cast<uint32_t>(grWsSlotBytes);

        const size_t userWsBytes = static_cast<size_t>(usedCores) * static_cast<size_t>(grWsSlotBytes);
        currentWorkspace[0] = userWsBytes + static_cast<size_t>(sysWorkspaceSize);
        // 核间 SyncAll 必须配置批调度模式，保证全核同批驻留防多流死锁
        auto schRet = context->SetScheduleMode(BATCH_MODE_SCHEDULE);
        OP_CHECK_IF(schRet != ge::GRAPH_SUCCESS, OP_LOGE(context, "SetScheduleMode failed."),
                    return ge::GRAPH_FAILED);
        context->SetBlockDim(usedCores);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    // Route 2: 标准多卡沿 C 切分 (ARA-FullLoad / ARA-RowSplit)
    uint64_t cBlocks = 1ULL;
    uint64_t cPerCore = 0ULL;
    uint64_t cLastCore = 0ULL;
    ComputeCSplit(cLen, cOnlyBlocks, cBlocks, cPerCore, cLastCore);

    const uint64_t maxCPerBlk = (cBlocks > 1ULL) ? cPerCore : cLastCore;
    uint32_t nFactor = 1U;
    uint32_t cFactor = 16U;
    OP_CHECK_IF(
        !SolveMultiRankTile(ubBudget, elemBytes, nLen, maxCPerBlk, nFactor, cFactor),
        OP_LOGE(context, "SolveMultiRankTile failed for Route 2."),
        return ge::GRAPH_FAILED);

    tiling->routeMode = ROUTE_MULTI_RANK_C_SPLIT;
    tiling->blockDim = static_cast<uint32_t>(cBlocks);
    tiling->cFactor = cFactor;
    tiling->nFactor = nFactor;
    tiling->cPerCore = cPerCore;
    tiling->cLastCore = cLastCore;
    tiling->cBlocks = static_cast<uint32_t>(cBlocks);
    tiling->groupR = 1U;
    tiling->wsSlotBytes = 0U;

    context->SetBlockDim(tiling->blockDim);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSyncBatchNormGatherStats([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SyncBatchNormGatherStatsCompileInfo {};

IMPL_OP_OPTILING(SyncBatchNormGatherStats)
    .Tiling(SyncBatchNormGatherStatsTilingFunc)
    .TilingParse<SyncBatchNormGatherStatsCompileInfo>(TilingParseForSyncBatchNormGatherStats);

} // namespace optiling
