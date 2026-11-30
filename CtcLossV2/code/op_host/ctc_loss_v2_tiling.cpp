/*!
 * \file ctc_loss_v2_tiling.cpp
 * \brief CtcLossV2 算子 Tiling 实现 (Ascend 910B3, CANN 9.0.0)
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/op_def_registry.h"
#include "../op_kernel/ctc_loss_v2_tiling_data.h"
#include "../op_kernel/ctc_loss_v2_tiling_key.h"

namespace optiling {

namespace {

constexpr size_t IDX_LOG_PROBS = 0U;
constexpr size_t IDX_TARGETS = 1U;
constexpr size_t IDX_INPUT_LENGTHS = 2U;
constexpr size_t IDX_TARGET_LENGTHS = 3U;
constexpr size_t OUT_NEG_LOG_LIKELIHOOD = 0U;
constexpr size_t OUT_LOG_ALPHA = 1U;
constexpr size_t ATTR_BLANK = 0U;
constexpr size_t ATTR_ZERO_INFINITY = 2U;

constexpr uint64_t RESERVED_UB_BYTES = 16384ULL;       // 16 KB 系统与栈安全保留区
constexpr uint64_t MIN_BYTES_PER_CORE = 16384ULL;      // 16 KB 最小单核工作量，抑制小形状空核开销
constexpr uint64_t MAX_SMALL_U_PAD = 2048ULL;          // Route 0 最大 64 对齐状态数
constexpr uint64_t LARGE_S_TILE_S = 512ULL;            // Route 1 固定分块长度 (64 倍数)
constexpr uint64_t MAX_PAD_BLOCK_COUNT = 4095ULL;      // 910B DataCopyPad blockCount 上限
constexpr uint64_t LENGTHS_CHUNK_UB_BYTES = 4096ULL;   // 1D target_lengths 分块扫描 UB
constexpr uint64_t LOSS_AUX_UB_BYTES = 512ULL;         // lossScalarVec(256B) + lossOut(64B) + 余量
constexpr uint64_t MIN_PROB_IO_BUDGET = 16384ULL;      // Route 0 至少为 probInQue 预留 16 KB
constexpr uint64_t MAX_PROB_BATCH_T = 64ULL;           // 批量 CopyIn 时间步上限 (<= 4095)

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

inline bool SafeMulU64(uint64_t lhs, uint64_t rhs, uint64_t& out)
{
    if (lhs == 0ULL || rhs == 0ULL) {
        out = 0ULL;
        return true;
    }
    if (lhs > std::numeric_limits<uint64_t>::max() / rhs) {
        return false;
    }
    out = lhs * rhs;
    return true;
}

inline bool ResolveDtypesAndKey(
    ge::DataType probType,
    ge::DataType idxType,
    uint64_t& probElemBytes,
    uint64_t& idxElemBytes,
    uint64_t& tilingKey)
{
    if (idxType == ge::DT_INT32) {
        idxElemBytes = 4ULL;
    } else if (idxType == ge::DT_INT64) {
        idxElemBytes = 8ULL;
    } else {
        return false;
    }

    if (probType == ge::DT_FLOAT) {
        probElemBytes = 4ULL;
        tilingKey = (idxType == ge::DT_INT32)
                        ? GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_0)
                        : GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_1);
        return true;
    }
    if (probType == ge::DT_FLOAT16) {
        probElemBytes = 2ULL;
        tilingKey = (idxType == ge::DT_INT32)
                        ? GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_2)
                        : GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_3);
        return true;
    }
    if (probType == ge::DT_BF16) {
        probElemBytes = 2ULL;
        tilingKey = (idxType == ge::DT_INT32)
                        ? GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_4)
                        : GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_5);
        return true;
    }
    return false;
}

inline bool TryReadMaxTargetLength(
    const gert::Tensor* tgtLenTensor,
    int64_t batchSize,
    ge::DataType idxType,
    int64_t& maxTargetLen)
{
    if (tgtLenTensor == nullptr || batchSize <= 0) {
        return false;
    }
    const auto placement = tgtLenTensor->GetPlacement();
    if (placement != gert::kOnHost && placement != gert::kFollowing) {
        return false;
    }
    if (tgtLenTensor->GetAddr() == nullptr) {
        return false;
    }
    maxTargetLen = 0;
    if (idxType == ge::DT_INT32) {
        const auto* ptr = tgtLenTensor->GetData<int32_t>();
        if (ptr == nullptr) {
            return false;
        }
        for (int64_t i = 0; i < batchSize; ++i) {
            if (ptr[i] < 0) {
                return false;
            }
            if (static_cast<int64_t>(ptr[i]) > maxTargetLen) {
                maxTargetLen = static_cast<int64_t>(ptr[i]);
            }
        }
        return true;
    }
    if (idxType == ge::DT_INT64) {
        const auto* ptr = tgtLenTensor->GetData<int64_t>();
        if (ptr == nullptr) {
            return false;
        }
        for (int64_t i = 0; i < batchSize; ++i) {
            if (ptr[i] < 0) {
                return false;
            }
            if (ptr[i] > maxTargetLen) {
                maxTargetLen = ptr[i];
            }
        }
        return true;
    }
    return false;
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
    OP_CHECK_IF(ubSize <= RESERVED_UB_BYTES + MIN_PROB_IO_BUDGET,
                OP_LOGE(context, "ubSize=%lu too small.", ubSize),
                return ge::GRAPH_FAILED);
    sysWsSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

// 精确计算 Route 0 静态状态区 UB 占用 (不含 probInQue / probFp32Row / large-C slice 缓冲)
uint64_t ComputeRoute0StateBytes(
    uint64_t uLen,
    uint64_t sMax,
    uint64_t probElemBytes,
    uint64_t idxElemBytes)
{
    const uint64_t uPad = AlignUpU64(std::max<uint64_t>(uLen, 1ULL), 64ULL);
    const uint64_t lPad = AlignUpU64(sMax + 1ULL, 64ULL);
    const uint64_t maskUBytes = AlignUpU64(uPad / 8ULL, 32ULL);

    // prevAlpha(U_pad+8), curAlpha(U_pad+8), la2, la3, maxAlpha, emitLogProb,
    // shift1Off, shift2Off, stateCharOff, idxVec = 10 * U_pad * 4 + 64
    uint64_t total = 10ULL * uPad * 4ULL + 64ULL;
    // 5 masks: haveThree, notNegInf, winStart, winEnd, reserved
    total += 5ULL * maskUBytes;
    // targets raw + targets int32 + s_inc + e_inc
    total += AlignUpU64(std::max<uint64_t>(sMax, 1ULL) * idxElemBytes, 32ULL);
    total += lPad * 4ULL;
    total += 2ULL * AlignUpU64(uLen * 4ULL, 32ULL);
    // lengthsChunk + lossAux
    total += LENGTHS_CHUNK_UB_BYTES + LOSS_AUX_UB_BYTES;
    // alphaOutQue (double buffer)
    total += 2ULL * AlignUpU64(uLen * probElemBytes, 32ULL);
    return total;
}

// 精确计算 Route 1 固定状态区 UB 占用 (不含 probInQue / probFp32Row / large-C slice 缓冲)
uint64_t ComputeRoute1FixedBytes(uint64_t probElemBytes, uint64_t idxElemBytes)
{
    const uint64_t tileS = LARGE_S_TILE_S;
    const uint64_t maskBytes = AlignUpU64(tileS / 8ULL, 32ULL);
    const uint64_t lTilePad = AlignUpU64(tileS / 2ULL + 16ULL, 64ULL);

    // prevHalo(tileS+16), curAlpha(tileS), la1(tileS), la2(tileS), la3(tileS),
    // maxAlpha(tileS), emitLogProb(tileS), shift0Off, shift1Off, shift2Off,
    // stateCharOff, idxVec = 12 * tileS * 4 + 64
    uint64_t total = 12ULL * tileS * 4ULL + 64ULL;
    // 5 masks
    total += 5ULL * maskBytes;
    // chunk targets raw + chunk targets int32
    total += AlignUpU64(lTilePad * idxElemBytes, 32ULL);
    total += lTilePad * 4ULL;
    // lengthsChunk + lossAux + alphaOutQue(double buffer)
    total += LENGTHS_CHUNK_UB_BYTES + LOSS_AUX_UB_BYTES;
    total += 2ULL * AlignUpU64(tileS * probElemBytes, 32ULL);
    return total;
}

bool SolveProbIoTiling(
    uint64_t remBudget,
    uint64_t numClasses,
    uint64_t timeStep,
    uint64_t probElemBytes,
    uint64_t lPadForSlice,
    int64_t& outProbBatchT,
    int64_t& outProbSliceLen,
    int64_t& outProbSliceNum)
{
    const uint64_t elemAlign = (probElemBytes == 2ULL) ? 16ULL : 8ULL;
    const uint64_t cAlign = AlignUpU64(numClasses, elemAlign);
    const uint64_t rowBytes = cAlign * probElemBytes;
    const uint64_t fp32RowBytes = (probElemBytes == 2ULL) ? (AlignUpU64(numClasses, 64ULL) * 4ULL) : 0ULL;

    // 尝试整行装入 UB (probSliceNum == 1)，并尽量多步批量 CopyIn (probBatchT >= 1)
    if (remBudget >= fp32RowBytes + 2ULL * rowBytes) {
        const uint64_t availForQue = remBudget - fp32RowBytes;
        uint64_t maxBatchT = availForQue / (2ULL * rowBytes);
        maxBatchT = std::max<uint64_t>(1ULL, std::min<uint64_t>({maxBatchT, timeStep, MAX_PROB_BATCH_T, MAX_PAD_BLOCK_COUNT}));
        outProbBatchT = static_cast<int64_t>(maxBatchT);
        outProbSliceLen = static_cast<int64_t>(cAlign);
        outProbSliceNum = 1;
        return true;
    }

    // 大词表 C 切片路径 (probSliceNum > 1, probBatchT == 1)
    // 额外需要 resProb(lPad+8), partProb(lPad), sliceOff(lPad), floatTgt(lPad), 2*maskL
    const uint64_t maskLBytes = AlignUpU64(lPadForSlice / 8ULL, 32ULL);
    const uint64_t sliceAuxBytes = (4ULL * lPadForSlice + 8ULL) * 4ULL + 2ULL * maskLBytes;
    if (remBudget <= sliceAuxBytes) {
        return false;
    }
    const uint64_t sliceAvail = remBudget - sliceAuxBytes;
    const uint64_t bytesPerSliceElem = 2ULL * probElemBytes + ((probElemBytes == 2ULL) ? 4ULL : 0ULL);
    uint64_t sliceLen = AlignDownU64(sliceAvail / bytesPerSliceElem, 64ULL);
    if (sliceLen < 64ULL) {
        return false;
    }
    sliceLen = std::min<uint64_t>(sliceLen, AlignUpU64(numClasses, 64ULL));
    outProbBatchT = 1;
    outProbSliceLen = static_cast<int64_t>(sliceLen);
    outProbSliceNum = static_cast<int64_t>(CeilDivU64(numClasses, sliceLen));
    return true;
}

} // namespace

static ge::graphStatus CtcLossV2TilingFunc(gert::TilingContext* context)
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

    const gert::StorageShape* lpStorage = context->GetInputShape(IDX_LOG_PROBS);
    const gert::StorageShape* tgtStorage = context->GetInputShape(IDX_TARGETS);
    const gert::StorageShape* inLenStorage = context->GetInputShape(IDX_INPUT_LENGTHS);
    const gert::StorageShape* tgtLenStorage = context->GetInputShape(IDX_TARGET_LENGTHS);
    const gert::StorageShape* alphaOutStorage = context->GetOutputShape(OUT_LOG_ALPHA);
    if (lpStorage == nullptr || tgtStorage == nullptr || inLenStorage == nullptr || tgtLenStorage == nullptr) {
        OP_LOGE(context, "one or more input shapes are null.");
        return ge::GRAPH_FAILED;
    }

    const gert::CompileTimeTensorDesc* lpDesc = context->GetInputDesc(IDX_LOG_PROBS);
    const gert::CompileTimeTensorDesc* tgtDesc = context->GetInputDesc(IDX_TARGETS);
    const gert::CompileTimeTensorDesc* inLenDesc = context->GetInputDesc(IDX_INPUT_LENGTHS);
    const gert::CompileTimeTensorDesc* tgtLenDesc = context->GetInputDesc(IDX_TARGET_LENGTHS);
    const gert::CompileTimeTensorDesc* lossOutDesc = context->GetOutputDesc(OUT_NEG_LOG_LIKELIHOOD);
    const gert::CompileTimeTensorDesc* alphaOutDesc = context->GetOutputDesc(OUT_LOG_ALPHA);
    if (lpDesc == nullptr || tgtDesc == nullptr || inLenDesc == nullptr || tgtLenDesc == nullptr ||
        lossOutDesc == nullptr || alphaOutDesc == nullptr) {
        OP_LOGE(context, "one or more tensor descs are null.");
        return ge::GRAPH_FAILED;
    }

    const ge::DataType probType = lpDesc->GetDataType();
    const ge::DataType idxType = tgtDesc->GetDataType();
    const ge::DataType inLenType = inLenDesc->GetDataType();
    const ge::DataType tgtLenType = tgtLenDesc->GetDataType();
    const bool validInLenType = (inLenType == ge::DT_INT32 || inLenType == ge::DT_INT64);
    const bool validTgtLenType = (tgtLenType == ge::DT_INT32 || tgtLenType == ge::DT_INT64);
    if (!validInLenType || !validTgtLenType ||
        lossOutDesc->GetDataType() != probType || alphaOutDesc->GetDataType() != probType) {
        OP_LOGE(context, "tensor dtypes inconsistent: prob=%d, idx=%d, inLen=%d, tgtLen=%d.",
                static_cast<int>(probType), static_cast<int>(idxType),
                static_cast<int>(inLenType), static_cast<int>(tgtLenType));
        return ge::GRAPH_FAILED;
    }

    uint64_t probElemBytes = 0ULL;
    uint64_t idxElemBytes = 0ULL;
    uint64_t tilingKey = 0ULL;
    if (!ResolveDtypesAndKey(probType, idxType, probElemBytes, idxElemBytes, tilingKey)) {
        OP_LOGE(context, "unsupported dtype combination: prob=%d, idx=%d.",
                static_cast<int>(probType), static_cast<int>(idxType));
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& lpShape = lpStorage->GetStorageShape();
    const gert::Shape& tgtShape = tgtStorage->GetStorageShape();
    const gert::Shape& inLenShape = inLenStorage->GetStorageShape();
    const gert::Shape& tgtLenShape = tgtLenStorage->GetStorageShape();

    const size_t lpRank = lpShape.GetDimNum();
    if (lpRank != 3U && lpRank != 2U) {
        OP_LOGE(context, "log_probs rank must be 2 or 3, got %zu.", lpRank);
        return ge::GRAPH_FAILED;
    }
    const bool is2DLogProbs = (lpRank == 2U);
    const int64_t timeStep = lpShape.GetDim(0);
    const int64_t batchSize = is2DLogProbs ? 1 : lpShape.GetDim(1);
    const int64_t numClasses = is2DLogProbs ? lpShape.GetDim(1) : lpShape.GetDim(2);
    const bool isEmptyBatchOrTime = (batchSize == 0 || timeStep == 0);
    if (timeStep < 0 || batchSize < 0 || numClasses < 0 || (!isEmptyBatchOrTime && numClasses == 0)) {
        OP_LOGE(context, "invalid log_probs dims: T=%ld, N=%ld, C=%ld.", timeStep, batchSize, numClasses);
        return ge::GRAPH_FAILED;
    }

    const size_t tgtRank = tgtShape.GetDimNum();
    if (tgtRank != 1U && tgtRank != 2U) {
        OP_LOGE(context, "targets rank must be 1 or 2, got %zu.", tgtRank);
        return ge::GRAPH_FAILED;
    }
    if (tgtRank == 2U && tgtShape.GetDim(0) != batchSize) {
        OP_LOGE(context, "2D targets dim0 (%ld) != N (%ld).", tgtShape.GetDim(0), batchSize);
        return ge::GRAPH_FAILED;
    }
    const int64_t targetsDimLen = (tgtRank == 2U) ? tgtShape.GetDim(1) : tgtShape.GetDim(0);
    if (targetsDimLen < 0) {
        OP_LOGE(context, "invalid targetsDimLen=%ld.", targetsDimLen);
        return ge::GRAPH_FAILED;
    }

    const bool inLenShapeOk = (inLenShape.GetDimNum() == 1U && inLenShape.GetDim(0) == batchSize) ||
                              (inLenShape.GetDimNum() == 0U && batchSize == 1);
    const bool tgtLenShapeOk = (tgtLenShape.GetDimNum() == 1U && tgtLenShape.GetDim(0) == batchSize) ||
                               (tgtLenShape.GetDimNum() == 0U && batchSize == 1);
    if (!inLenShapeOk || !tgtLenShapeOk) {
        OP_LOGE(context, "input_lengths / target_lengths shape mismatch with batchSize=%ld.", batchSize);
        return ge::GRAPH_FAILED;
    }

    int64_t blank = 0;
    bool zeroInfinity = false;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* blankPtr = attrs->GetInt(ATTR_BLANK);
        if (blankPtr != nullptr) {
            blank = *blankPtr;
        }
        const bool* zeroInfPtr = attrs->GetBool(ATTR_ZERO_INFINITY);
        if (zeroInfPtr != nullptr) {
            zeroInfinity = *zeroInfPtr;
        }
    }
    if (blank < 0 || (!isEmptyBatchOrTime && blank >= numClasses)) {
        OP_LOGE(context, "blank (%ld) out of range [0, %ld).", blank, numClasses);
        return ge::GRAPH_FAILED;
    }

    // 优先从 log_alpha 输出形状反推 U = 2 * s_max + 1，避免 aclnn 设备张量空指针
    int64_t alphaLen = -1;
    int64_t maxTargetLength = -1;
    if (alphaOutStorage != nullptr) {
        const gert::Shape& alphaShape = alphaOutStorage->GetStorageShape();
        if (alphaShape.GetDimNum() == 3U && alphaShape.GetDim(2) >= 1) {
            alphaLen = alphaShape.GetDim(2);
            maxTargetLength = (alphaLen - 1) / 2;
        } else if (alphaShape.GetDimNum() == 2U && alphaShape.GetDim(1) >= 1) {
            alphaLen = alphaShape.GetDim(1);
            maxTargetLength = (alphaLen - 1) / 2;
        }
    }

    int64_t hostMaxTargetLen = -1;
    if (TryReadMaxTargetLength(context->GetInputTensor(IDX_TARGET_LENGTHS), batchSize, tgtLenType, hostMaxTargetLen)) {
        if (alphaLen < 0) {
            maxTargetLength = hostMaxTargetLen;
            alphaLen = 2 * maxTargetLength + 1;
        }
    }

    if (alphaLen < 0) {
        maxTargetLength = targetsDimLen;
        alphaLen = 2 * maxTargetLength + 1;
    }
    if (alphaLen < 1 || maxTargetLength < 0) {
        OP_LOGE(context, "invalid alphaLen=%ld or maxTargetLength=%ld.", alphaLen, maxTargetLength);
        return ge::GRAPH_FAILED;
    }

    CtcLossV2TilingData* tiling = context->GetTilingData<CtcLossV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0U;

    tiling->batchSize = batchSize;
    tiling->timeStep = timeStep;
    tiling->numClasses = numClasses;
    tiling->maxTargetLength = maxTargetLength;
    tiling->alphaLen = alphaLen;
    tiling->targetsDimNum = static_cast<int64_t>(tgtRank);
    tiling->targetsDimLen = targetsDimLen;
    tiling->blank = blank;
    tiling->zeroInfinity = zeroInfinity ? 1 : 0;
    tiling->is2DLogProbs = is2DLogProbs ? 1 : 0;
    tiling->ubBudgetBytes = static_cast<int64_t>(ubBudget);
    tiling->inLenIsInt64 = (inLenType == ge::DT_INT64) ? 1 : 0;
    tiling->tgtLenIsInt64 = (tgtLenType == ge::DT_INT64) ? 1 : 0;

    // 空张量安全早退
    if (batchSize == 0 || timeStep == 0) {
        tiling->routeMode = ROUTE_SMALL_S_UB_DP;
        tiling->usedCores = 1;
        tiling->tileS = 64;
        tiling->probBatchT = 1;
        tiling->probSliceLen = 64;
        tiling->probSliceNum = 1;
        tiling->wsPerCoreFloats = 0;
        context->SetBlockDim(1U);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    // 多核分配：按 32B 写所有权粒度 batchAlign = 32 / probElemBytes 分组，确保核间零 32B 写冲突
    const uint64_t batchAlign = 32ULL / probElemBytes; // fp32: 8, fp16/bf16: 16
    const uint64_t numBatchGroups = CeilDivU64(static_cast<uint64_t>(batchSize), batchAlign);

    uint64_t totalWorkBytes = std::numeric_limits<uint64_t>::max();
    uint64_t tmp1 = 0ULL;
    uint64_t tmp2 = 0ULL;
    if (SafeMulU64(static_cast<uint64_t>(batchSize), static_cast<uint64_t>(timeStep), tmp1) &&
        SafeMulU64(tmp1, static_cast<uint64_t>(numClasses + alphaLen), tmp2) &&
        SafeMulU64(tmp2, probElemBytes, totalWorkBytes)) {
        // valid
    } else {
        totalWorkBytes = std::numeric_limits<uint64_t>::max();
    }
    const uint64_t maxUsefulCores = std::max<uint64_t>(1ULL, totalWorkBytes / MIN_BYTES_PER_CORE);
    const uint64_t usedCores = std::max<uint64_t>(1ULL, std::min<uint64_t>({coreNum, numBatchGroups, maxUsefulCores}));

    const uint64_t uLenU64 = static_cast<uint64_t>(alphaLen);
    const uint64_t sMaxU64 = static_cast<uint64_t>(maxTargetLength);
    const uint64_t uPad = AlignUpU64(uLenU64, 64ULL);
    const uint64_t lPad = AlignUpU64(sMaxU64 + 1ULL, 64ULL);

    // 尝试 Route 0: ROUTE_SMALL_S_UB_DP
    bool useRoute0 = false;
    int64_t probBatchT = 1;
    int64_t probSliceLen = 64;
    int64_t probSliceNum = 1;

    if (uPad <= MAX_SMALL_U_PAD) {
        const uint64_t stateBytes = ComputeRoute0StateBytes(uLenU64, sMaxU64, probElemBytes, idxElemBytes);
        if (ubBudget > stateBytes + MIN_PROB_IO_BUDGET) {
            const uint64_t remBudget = ubBudget - stateBytes;
            if (SolveProbIoTiling(remBudget, static_cast<uint64_t>(numClasses),
                                  static_cast<uint64_t>(timeStep), probElemBytes, lPad,
                                  probBatchT, probSliceLen, probSliceNum)) {
                useRoute0 = true;
            }
        }
    }

    if (useRoute0) {
        tiling->routeMode = ROUTE_SMALL_S_UB_DP;
        tiling->usedCores = static_cast<int64_t>(usedCores);
        tiling->tileS = static_cast<int64_t>(uPad);
        tiling->probBatchT = probBatchT;
        tiling->probSliceLen = probSliceLen;
        tiling->probSliceNum = probSliceNum;
        tiling->wsPerCoreFloats = 0;

        context->SetBlockDim(static_cast<uint32_t>(usedCores));
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    // Route 1: ROUTE_LARGE_S_GM_CHUNK (超长目标序列分块 Workspace 兜底)
    const uint64_t r1FixedBytes = ComputeRoute1FixedBytes(probElemBytes, idxElemBytes);
    OP_CHECK_IF(ubBudget <= r1FixedBytes + 4096ULL,
                OP_LOGE(context, "UB budget (%lu) too small for Route 1 fixed bytes (%lu).", ubBudget, r1FixedBytes),
                return ge::GRAPH_FAILED);

    const uint64_t r1RemBudget = ubBudget - r1FixedBytes;
    const uint64_t r1LPad = AlignUpU64(LARGE_S_TILE_S / 2ULL + 16ULL, 64ULL);
    OP_CHECK_IF(
        !SolveProbIoTiling(r1RemBudget, static_cast<uint64_t>(numClasses),
                           static_cast<uint64_t>(timeStep), probElemBytes, r1LPad,
                           probBatchT, probSliceLen, probSliceNum),
        OP_LOGE(context, "SolveProbIoTiling failed for Route 1."),
        return ge::GRAPH_FAILED);

    // Route 1 每核 2 行 Ping-Pong float Workspace
    const uint64_t uAlign8 = AlignUpU64(uLenU64, 8ULL);
    const uint64_t wsPerCoreFloats = 2ULL * uAlign8;
    uint64_t userWsBytes = 0ULL;
    OP_CHECK_IF(!SafeMulU64(usedCores, wsPerCoreFloats * sizeof(float), userWsBytes),
                OP_LOGE(context, "workspace size overflow."),
                return ge::GRAPH_FAILED);

    tiling->routeMode = ROUTE_LARGE_S_GM_CHUNK;
    tiling->usedCores = static_cast<int64_t>(usedCores);
    tiling->tileS = static_cast<int64_t>(LARGE_S_TILE_S);
    tiling->probBatchT = 1; // Route 1 按单步 t 推进各 chunk
    tiling->probSliceLen = probSliceLen;
    tiling->probSliceNum = probSliceNum;
    tiling->wsPerCoreFloats = static_cast<int64_t>(wsPerCoreFloats);

    currentWorkspace[0] = static_cast<size_t>(userWsBytes) + sysWsSize;
    context->SetBlockDim(static_cast<uint32_t>(usedCores));
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForCtcLossV2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct CtcLossV2CompileInfo {};

IMPL_OP_OPTILING(CtcLossV2)
    .Tiling(CtcLossV2TilingFunc)
    .TilingParse<CtcLossV2CompileInfo>(TilingParseForCtcLossV2)
    .TilingInputsDataDependency({IDX_INPUT_LENGTHS, IDX_TARGET_LENGTHS});

} // namespace optiling
