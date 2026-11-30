/*!
 * \file ctc_loss_v2.h
 * \brief CtcLossV2 算子 kernel 实现 (Ascend 910B3, CANN 9.0.0)
 *
 * 两级分层路由:
 * - Route 0 (ROUTE_SMALL_S_UB_DP): 前向 DP 状态全驻留 UB Ping-Pong，支持批量 B_t CopyIn、
 *   UB Gather 发射概率与位移、大词表 C 切片 Gather、1D targets 分块前缀扫描，零 Workspace。
 * - Route 1 (ROUTE_LARGE_S_GM_CHUNK): 超长目标序列按 tileS=512 分块，每核独占 2 行 float
 *   Workspace Ping-Pong，流式计算 [start(t), end(t)) 窗口，支持任意大 s_max。
 */

#ifndef CTCLOSSV2_H
#define CTCLOSSV2_H

#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "ctc_loss_v2_tiling_data.h"
#include "ctc_loss_v2_tiling_key.h"

namespace NsCtcLossV2 {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t MAX_PAD_BLOCK_COUNT = 4095U;
constexpr uint64_t MAX_DATACOPY_BLOCKS = 65535ULL;
constexpr uint64_t MAX_U32_STRIDE = 0xFFFFFFFFULL;
constexpr uint32_t LENGTHS_CHUNK_BYTES = 4096U;
constexpr uint32_t LOSS_AUX_BYTES = 512U;

template <typename TProb, typename TIdx>
class CtcLossV2 {
public:
    __aicore__ inline CtcLossV2() {}

    __aicore__ inline void Init(
        GM_ADDR log_probs,
        GM_ADDR targets,
        GM_ADDR input_lengths,
        GM_ADDR target_lengths,
        GM_ADDR neg_log_likelihood,
        GM_ADDR log_alpha,
        GM_ADDR userWorkspace,
        const CtcLossV2TilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline uint64_t AlignUp32(uint64_t val) const
    {
        return (val + 31ULL) & ~static_cast<uint64_t>(31ULL);
    }

    __aicore__ inline uint32_t AlignUpU32(uint32_t val, uint32_t align) const
    {
        return (align == 0U) ? val : (((val + align - 1U) / align) * align);
    }

    __aicore__ inline float MakePosInf() const
    {
        union {
            uint32_t u;
            float f;
        } bits;
        bits.u = 0x7F800000U;
        return bits.f;
    }

    __aicore__ inline float MakeNegInf() const
    {
        union {
            uint32_t u;
            float f;
        } bits;
        bits.u = 0xFF800000U;
        return bits.f;
    }

    __aicore__ inline void SyncMTE2ToS() const
    {
        event_t evtId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(evtId);
        WaitFlag<HardEvent::MTE2_S>(evtId);
    }

    __aicore__ inline void SyncSToMTE2() const
    {
        event_t evtId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE2));
        SetFlag<HardEvent::S_MTE2>(evtId);
        WaitFlag<HardEvent::S_MTE2>(evtId);
    }

    __aicore__ inline void SyncSToV() const
    {
        event_t evtId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(evtId);
        WaitFlag<HardEvent::S_V>(evtId);
    }

    __aicore__ inline void SyncVToS() const
    {
        event_t evtId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(evtId);
        WaitFlag<HardEvent::V_S>(evtId);
    }

    __aicore__ inline void SyncSToMTE3() const
    {
        event_t evtId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(evtId);
        WaitFlag<HardEvent::S_MTE3>(evtId);
    }

    __aicore__ inline void SyncMTE3ToS() const
    {
        event_t evtId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
        SetFlag<HardEvent::MTE3_S>(evtId);
        WaitFlag<HardEvent::MTE3_S>(evtId);
    }

    __aicore__ inline void SyncVToMTE3() const
    {
        event_t evtId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(evtId);
        WaitFlag<HardEvent::V_MTE3>(evtId);
    }

    __aicore__ inline void SyncMTE3ToV() const
    {
        event_t evtId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(evtId);
        WaitFlag<HardEvent::MTE3_V>(evtId);
    }

    __aicore__ inline void SyncMTE2ToV() const
    {
        event_t evtId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(evtId);
        WaitFlag<HardEvent::MTE2_V>(evtId);
    }

    __aicore__ inline void SyncVToMTE2() const
    {
        event_t evtId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(evtId);
        WaitFlag<HardEvent::V_MTE2>(evtId);
    }

    __aicore__ inline void CopyGmToUbBytes(
        __gm__ uint8_t* srcPtr,
        uint32_t rows,
        uint64_t rowBytes,
        uint64_t srcGapBytes,
        const LocalTensor<int8_t>& localBuf) const;

    __aicore__ inline void CopyUbToGmBytes(
        __gm__ uint8_t* dstPtr,
        uint32_t rows,
        uint64_t rowBytes,
        uint64_t dstGapBytes,
        const LocalTensor<int8_t>& localBuf) const;

    __aicore__ inline int64_t ReadSingleIndex(__gm__ uint8_t* basePtr, int64_t index);
    __aicore__ inline int64_t ReadSingleLength(__gm__ uint8_t* basePtr, int64_t index, bool isInt64);
    __aicore__ inline int64_t AdvanceTargetOffset1D(int64_t targetBatch);
    __aicore__ inline float ReadSingleLogProb(int64_t t, int64_t n, int64_t c);
    __aicore__ inline float ComputeTailLoss(float a, float b);

    __aicore__ inline void WriteAlphaRowToGm(
        const LocalTensor<float>& srcFp32,
        __gm__ uint8_t* dstPtr,
        uint32_t elemCount);

    __aicore__ inline void FillNegInfAlphaRange(
        int64_t n,
        int64_t tStart,
        int64_t tEnd,
        const LocalTensor<float>& negInfTile,
        uint32_t tileCap);

    __aicore__ inline void WriteLossGroupToGm(int64_t nStart, uint32_t groupCount);

    __aicore__ inline void GatherEmitLogProbsSmallC(
        const LocalTensor<TProb>& probRowT,
        const LocalTensor<uint32_t>& stateCharOff,
        const LocalTensor<float>& emitLogProb,
        uint32_t activeAlign);

    __aicore__ inline void GatherEmitLogProbsLargeC(
        int64_t t,
        int64_t n,
        const LocalTensor<int32_t>& targetsI32,
        uint32_t numTargets,
        const LocalTensor<uint32_t>& stateCharOff,
        const LocalTensor<float>& emitLogProb,
        uint32_t activeAlign);

    __aicore__ inline void ProcessSmallSUbDp();
    __aicore__ inline void ProcessLargeSGmChunk();

private:
    TPipe pipe_;

    // IO 队列 (独立双缓冲，严禁 TQueBind)
    TQue<QuePosition::VECIN, BUFFER_NUM> probInQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> alphaOutQue_;

    // 状态与计算缓冲
    TBuf<TPosition::VECCALC> prevAlphaBuf_;
    TBuf<TPosition::VECCALC> curAlphaBuf_;
    TBuf<TPosition::VECCALC> la1Buf_;          // Route 1 使用
    TBuf<TPosition::VECCALC> la2Buf_;
    TBuf<TPosition::VECCALC> la3Buf_;
    TBuf<TPosition::VECCALC> maxAlphaBuf_;
    TBuf<TPosition::VECCALC> emitLogProbBuf_;
    TBuf<TPosition::VECCALC> shift0OffBuf_;    // Route 1 使用
    TBuf<TPosition::VECCALC> shift1OffBuf_;
    TBuf<TPosition::VECCALC> shift2OffBuf_;
    TBuf<TPosition::VECCALC> stateCharOffBuf_;
    TBuf<TPosition::VECCALC> idxVecBuf_;
    TBuf<TPosition::VECCALC> masksBuf_;
    TBuf<TPosition::VECCALC> targetsRawBuf_;
    TBuf<TPosition::VECCALC> targetsI32Buf_;
    TBuf<TPosition::VECCALC> sIncBuf_;         // Route 0 使用
    TBuf<TPosition::VECCALC> eIncBuf_;         // Route 0 使用
    TBuf<TPosition::VECCALC> lengthsChunkBuf_;
    TBuf<TPosition::VECCALC> lossAuxBuf_;
    TBuf<TPosition::VECCALC> probFp32RowBuf_;  // FP16/BF16 升精专用
    TBuf<TPosition::VECCALC> resProbBuf_;      // 大 C 切片专用
    TBuf<TPosition::VECCALC> partProbBuf_;     // 大 C 切片专用
    TBuf<TPosition::VECCALC> sliceOffBuf_;     // 大 C 切片专用
    TBuf<TPosition::VECCALC> floatTgtBuf_;     // 大 C 切片专用
    TBuf<TPosition::VECCALC> sliceMaskBuf_;    // 大 C 切片专用

    __gm__ uint8_t* logProbsPtr_ = nullptr;
    __gm__ uint8_t* targetsPtr_ = nullptr;
    __gm__ uint8_t* inputLengthsPtr_ = nullptr;
    __gm__ uint8_t* targetLengthsPtr_ = nullptr;
    __gm__ uint8_t* negLogLikelihoodPtr_ = nullptr;
    __gm__ uint8_t* logAlphaPtr_ = nullptr;
    __gm__ uint8_t* userWorkspacePtr_ = nullptr;

    int64_t routeMode_ = 0;
    int64_t usedCores_ = 1;
    int64_t batchSize_ = 0;
    int64_t timeStep_ = 0;
    int64_t numClasses_ = 0;
    int64_t maxTargetLength_ = 0;
    int64_t alphaLen_ = 0;
    int64_t targetsDimNum_ = 2;
    int64_t targetsDimLen_ = 0;
    int64_t blank_ = 0;
    int64_t zeroInfinity_ = 0;
    int64_t tileS_ = 64;
    int64_t probBatchT_ = 1;
    int64_t probSliceLen_ = 64;
    int64_t probSliceNum_ = 1;
    int64_t wsPerCoreFloats_ = 0;
    int64_t inLenIsInt64_ = 0;
    int64_t tgtLenIsInt64_ = 0;

    int64_t blockIdx_ = 0;
    uint32_t maskBytes_ = 32U;
    uint32_t lPad_ = 64U;
    uint32_t maskLBytes_ = 32U;

    // 1D targets 增量前缀和游标
    int64_t scannedBatch_ = 0;
    int64_t scannedTargetOffset_ = 0;
};

template <typename TProb, typename TIdx>
__aicore__ inline void CtcLossV2<TProb, TIdx>::Init(
    GM_ADDR log_probs,
    GM_ADDR targets,
    GM_ADDR input_lengths,
    GM_ADDR target_lengths,
    GM_ADDR neg_log_likelihood,
    GM_ADDR log_alpha,
    GM_ADDR userWorkspace,
    const CtcLossV2TilingData* tilingData)
{
    blockIdx_ = static_cast<int64_t>(GetBlockIdx());

    routeMode_ = tilingData->routeMode;
    usedCores_ = tilingData->usedCores;
    batchSize_ = tilingData->batchSize;
    timeStep_ = tilingData->timeStep;
    numClasses_ = tilingData->numClasses;
    maxTargetLength_ = tilingData->maxTargetLength;
    alphaLen_ = tilingData->alphaLen;
    targetsDimNum_ = tilingData->targetsDimNum;
    targetsDimLen_ = tilingData->targetsDimLen;
    blank_ = tilingData->blank;
    zeroInfinity_ = tilingData->zeroInfinity;
    tileS_ = tilingData->tileS;
    probBatchT_ = tilingData->probBatchT;
    probSliceLen_ = tilingData->probSliceLen;
    probSliceNum_ = tilingData->probSliceNum;
    wsPerCoreFloats_ = tilingData->wsPerCoreFloats;
    inLenIsInt64_ = tilingData->inLenIsInt64;
    tgtLenIsInt64_ = tilingData->tgtLenIsInt64;

    logProbsPtr_ = reinterpret_cast<__gm__ uint8_t*>(log_probs);
    targetsPtr_ = reinterpret_cast<__gm__ uint8_t*>(targets);
    inputLengthsPtr_ = reinterpret_cast<__gm__ uint8_t*>(input_lengths);
    targetLengthsPtr_ = reinterpret_cast<__gm__ uint8_t*>(target_lengths);
    negLogLikelihoodPtr_ = reinterpret_cast<__gm__ uint8_t*>(neg_log_likelihood);
    logAlphaPtr_ = reinterpret_cast<__gm__ uint8_t*>(log_alpha);
    userWorkspacePtr_ = reinterpret_cast<__gm__ uint8_t*>(userWorkspace);

    if (batchSize_ <= 0 || timeStep_ <= 0 || blockIdx_ >= usedCores_) {
        return;
    }

    const uint32_t tileSU32 = static_cast<uint32_t>(tileS_);
    maskBytes_ = AlignUpU32(tileSU32 / 8U, 32U);

    if (routeMode_ == ROUTE_SMALL_S_UB_DP) {
        const uint32_t uLenU32 = static_cast<uint32_t>(alphaLen_);
        const uint32_t sMaxU32 = static_cast<uint32_t>(maxTargetLength_);
        lPad_ = AlignUpU32(sMaxU32 + 1U, 64U);
        maskLBytes_ = AlignUpU32(lPad_ / 8U, 32U);

        pipe_.InitBuffer(prevAlphaBuf_, (tileSU32 + 8U) * sizeof(float));
        pipe_.InitBuffer(curAlphaBuf_, (tileSU32 + 8U) * sizeof(float));
        pipe_.InitBuffer(la2Buf_, tileSU32 * sizeof(float));
        pipe_.InitBuffer(la3Buf_, tileSU32 * sizeof(float));
        pipe_.InitBuffer(maxAlphaBuf_, tileSU32 * sizeof(float));
        pipe_.InitBuffer(emitLogProbBuf_, tileSU32 * sizeof(float));
        pipe_.InitBuffer(shift1OffBuf_, tileSU32 * sizeof(uint32_t));
        pipe_.InitBuffer(shift2OffBuf_, tileSU32 * sizeof(uint32_t));
        pipe_.InitBuffer(stateCharOffBuf_, tileSU32 * sizeof(uint32_t));
        pipe_.InitBuffer(idxVecBuf_, tileSU32 * sizeof(float));
        pipe_.InitBuffer(masksBuf_, 5U * maskBytes_);

        const uint32_t rawTgtElems = (sMaxU32 > 0U) ? sMaxU32 : 1U;
        pipe_.InitBuffer(targetsRawBuf_, AlignUpU32(rawTgtElems * static_cast<uint32_t>(sizeof(TIdx)), 32U));
        pipe_.InitBuffer(targetsI32Buf_, lPad_ * sizeof(int32_t));
        pipe_.InitBuffer(sIncBuf_, AlignUpU32(uLenU32 * sizeof(int32_t), 32U));
        pipe_.InitBuffer(eIncBuf_, AlignUpU32(uLenU32 * sizeof(int32_t), 32U));
        pipe_.InitBuffer(lengthsChunkBuf_, LENGTHS_CHUNK_BYTES);
        pipe_.InitBuffer(lossAuxBuf_, LOSS_AUX_BYTES);

        const uint32_t alphaOutBytes = AlignUpU32(uLenU32 * static_cast<uint32_t>(sizeof(TProb)), 32U);
        pipe_.InitBuffer(alphaOutQue_, BUFFER_NUM, alphaOutBytes);
    } else {
        lPad_ = AlignUpU32(tileSU32 / 2U + 16U, 64U);
        maskLBytes_ = AlignUpU32(lPad_ / 8U, 32U);

        pipe_.InitBuffer(prevAlphaBuf_, (tileSU32 + 16U) * sizeof(float));
        pipe_.InitBuffer(curAlphaBuf_, tileSU32 * sizeof(float));
        pipe_.InitBuffer(la1Buf_, tileSU32 * sizeof(float));
        pipe_.InitBuffer(la2Buf_, tileSU32 * sizeof(float));
        pipe_.InitBuffer(la3Buf_, tileSU32 * sizeof(float));
        pipe_.InitBuffer(maxAlphaBuf_, tileSU32 * sizeof(float));
        pipe_.InitBuffer(emitLogProbBuf_, tileSU32 * sizeof(float));
        pipe_.InitBuffer(shift0OffBuf_, tileSU32 * sizeof(uint32_t));
        pipe_.InitBuffer(shift1OffBuf_, tileSU32 * sizeof(uint32_t));
        pipe_.InitBuffer(shift2OffBuf_, tileSU32 * sizeof(uint32_t));
        pipe_.InitBuffer(stateCharOffBuf_, tileSU32 * sizeof(uint32_t));
        pipe_.InitBuffer(idxVecBuf_, tileSU32 * sizeof(float));
        pipe_.InitBuffer(masksBuf_, 5U * maskBytes_);

        pipe_.InitBuffer(targetsRawBuf_, AlignUpU32(lPad_ * static_cast<uint32_t>(sizeof(TIdx)), 32U));
        pipe_.InitBuffer(targetsI32Buf_, lPad_ * sizeof(int32_t));
        pipe_.InitBuffer(lengthsChunkBuf_, LENGTHS_CHUNK_BYTES);
        pipe_.InitBuffer(lossAuxBuf_, LOSS_AUX_BYTES);

        const uint32_t alphaOutBytes = AlignUpU32(tileSU32 * static_cast<uint32_t>(sizeof(TProb)), 32U);
        pipe_.InitBuffer(alphaOutQue_, BUFFER_NUM, alphaOutBytes);
    }

    const uint32_t probRowBytes = AlignUpU32(
        static_cast<uint32_t>(probSliceLen_) * static_cast<uint32_t>(sizeof(TProb)), 32U);
    const uint32_t probQueBytes = static_cast<uint32_t>(probBatchT_) * probRowBytes;
    pipe_.InitBuffer(probInQue_, BUFFER_NUM, probQueBytes);

    if constexpr (!std::is_same<TProb, float>::value) {
        const uint32_t fp32RowElems = AlignUpU32(static_cast<uint32_t>(probSliceLen_), 64U);
        pipe_.InitBuffer(probFp32RowBuf_, fp32RowElems * sizeof(float));
    }

    if (probSliceNum_ > 1) {
        pipe_.InitBuffer(resProbBuf_, (lPad_ + 8U) * sizeof(float));
        pipe_.InitBuffer(partProbBuf_, lPad_ * sizeof(float));
        pipe_.InitBuffer(sliceOffBuf_, lPad_ * sizeof(uint32_t));
        pipe_.InitBuffer(floatTgtBuf_, lPad_ * sizeof(float));
        pipe_.InitBuffer(sliceMaskBuf_, 2U * maskLBytes_);
    }
}

template <typename TProb, typename TIdx>
__aicore__ inline void CtcLossV2<TProb, TIdx>::CopyGmToUbBytes(
    __gm__ uint8_t* srcPtr,
    uint32_t rows,
    uint64_t rowBytes,
    uint64_t srcGapBytes,
    const LocalTensor<int8_t>& localBuf) const
{
    if (rows == 0U || rowBytes == 0ULL) {
        return;
    }

    const uint64_t effGap = (rows > 1U) ? srcGapBytes : 0ULL;
    const uint64_t ubPitchBytes = AlignUp32(rowBytes);
    const bool splitSingleRow = (rows > 1U && effGap > MAX_U32_STRIDE);
    const uint32_t maxChunkRows = splitSingleRow ? 1U : MAX_PAD_BLOCK_COUNT;

    uint32_t rowOff = 0U;
    while (rowOff < rows) {
        const uint32_t remain = rows - rowOff;
        const uint32_t curRows = (remain > maxChunkRows) ? maxChunkRows : remain;
        const uint64_t curGap = (curRows > 1U) ? effGap : 0ULL;
        __gm__ uint8_t* curSrc = srcPtr + static_cast<uint64_t>(rowOff) * (rowBytes + effGap);
        LocalTensor<int8_t> dstSlice = localBuf[static_cast<uint32_t>(static_cast<uint64_t>(rowOff) * ubPitchBytes)];

        const uint64_t span = rowBytes * static_cast<uint64_t>(curRows) + curGap * static_cast<uint64_t>(curRows - 1U);
        GlobalTensor<int8_t> srcGm;
        srcGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int8_t*>(curSrc),
            static_cast<uint32_t>((span > MAX_U32_STRIDE) ? MAX_U32_STRIDE : span));

        const bool canFastCopy =
            ((reinterpret_cast<uint64_t>(curSrc) & 31ULL) == 0ULL) &&
            ((rowBytes & 31ULL) == 0ULL) &&
            ((curGap & 31ULL) == 0ULL) &&
            ((rowBytes >> 5) <= MAX_DATACOPY_BLOCKS) &&
            ((curGap >> 5) <= MAX_DATACOPY_BLOCKS);

        if (canFastCopy) {
            DataCopyParams inParams;
            inParams.blockCount = static_cast<uint16_t>(curRows);
            inParams.blockLen = static_cast<uint16_t>(rowBytes >> 5);
            inParams.srcStride = static_cast<uint16_t>(curGap >> 5);
            inParams.dstStride = 0U;
            DataCopy(dstSlice, srcGm, inParams);
        } else {
            DataCopyExtParams inParams;
            inParams.blockCount = static_cast<uint16_t>(curRows);
            inParams.blockLen = static_cast<uint32_t>(rowBytes);
            inParams.srcStride = static_cast<uint32_t>(curGap);
            inParams.dstStride = 0U;
            inParams.rsv = 0U;
            const uint8_t rightPadBytes = static_cast<uint8_t>(ubPitchBytes - rowBytes);
            DataCopyPadExtParams<int8_t> padParams{rightPadBytes > 0U, 0U, rightPadBytes, 0};
            DataCopyPad(dstSlice, srcGm, inParams, padParams);
        }
        rowOff += curRows;
    }
}

template <typename TProb, typename TIdx>
__aicore__ inline void CtcLossV2<TProb, TIdx>::CopyUbToGmBytes(
    __gm__ uint8_t* dstPtr,
    uint32_t rows,
    uint64_t rowBytes,
    uint64_t dstGapBytes,
    const LocalTensor<int8_t>& localBuf) const
{
    if (rows == 0U || rowBytes == 0ULL) {
        return;
    }

    const uint64_t effGap = (rows > 1U) ? dstGapBytes : 0ULL;
    const uint64_t ubPitchBytes = AlignUp32(rowBytes);
    const bool splitSingleRow = (rows > 1U && effGap > MAX_U32_STRIDE);
    const uint32_t maxChunkRows = splitSingleRow ? 1U : MAX_PAD_BLOCK_COUNT;

    uint32_t rowOff = 0U;
    while (rowOff < rows) {
        const uint32_t remain = rows - rowOff;
        const uint32_t curRows = (remain > maxChunkRows) ? maxChunkRows : remain;
        const uint64_t curGap = (curRows > 1U) ? effGap : 0ULL;
        __gm__ uint8_t* curDst = dstPtr + static_cast<uint64_t>(rowOff) * (rowBytes + effGap);
        LocalTensor<int8_t> srcSlice = localBuf[static_cast<uint32_t>(static_cast<uint64_t>(rowOff) * ubPitchBytes)];

        const uint64_t span = rowBytes * static_cast<uint64_t>(curRows) + curGap * static_cast<uint64_t>(curRows - 1U);
        GlobalTensor<int8_t> dstGm;
        dstGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int8_t*>(curDst),
            static_cast<uint32_t>((span > MAX_U32_STRIDE) ? MAX_U32_STRIDE : span));

        const bool canFastCopy =
            ((reinterpret_cast<uint64_t>(curDst) & 31ULL) == 0ULL) &&
            ((rowBytes & 31ULL) == 0ULL) &&
            ((curGap & 31ULL) == 0ULL) &&
            ((rowBytes >> 5) <= MAX_DATACOPY_BLOCKS) &&
            ((curGap >> 5) <= MAX_DATACOPY_BLOCKS);

        if (canFastCopy) {
            DataCopyParams outParams;
            outParams.blockCount = static_cast<uint16_t>(curRows);
            outParams.blockLen = static_cast<uint16_t>(rowBytes >> 5);
            outParams.srcStride = 0U;
            outParams.dstStride = static_cast<uint16_t>(curGap >> 5);
            DataCopy(dstGm, srcSlice, outParams);
        } else {
            DataCopyExtParams outParams;
            outParams.blockCount = static_cast<uint16_t>(curRows);
            outParams.blockLen = static_cast<uint32_t>(rowBytes);
            outParams.srcStride = 0U;
            outParams.dstStride = static_cast<uint32_t>(curGap);
            outParams.rsv = 0U;
            DataCopyPad(dstGm, srcSlice, outParams);
        }
        rowOff += curRows;
    }
}

template <typename TProb, typename TIdx>
__aicore__ inline int64_t CtcLossV2<TProb, TIdx>::ReadSingleIndex(__gm__ uint8_t* basePtr, int64_t index)
{
    LocalTensor<int8_t> chunkI8 = lengthsChunkBuf_.Get<int8_t>();
    __gm__ uint8_t* srcPtr = basePtr + static_cast<uint64_t>(index) * sizeof(TIdx);
    SyncSToMTE2();
    CopyGmToUbBytes(srcPtr, 1U, sizeof(TIdx), 0ULL, chunkI8);
    SyncMTE2ToS();
    LocalTensor<TIdx> chunkIdx = lengthsChunkBuf_.Get<TIdx>();
    return static_cast<int64_t>(chunkIdx.GetValue(0));
}

template <typename TProb, typename TIdx>
__aicore__ inline int64_t CtcLossV2<TProb, TIdx>::ReadSingleLength(
    __gm__ uint8_t* basePtr,
    int64_t index,
    bool isInt64)
{
    LocalTensor<int8_t> chunkI8 = lengthsChunkBuf_.Get<int8_t>();
    if (isInt64) {
        __gm__ uint8_t* srcPtr = basePtr + static_cast<uint64_t>(index) * sizeof(int64_t);
        SyncSToMTE2();
        CopyGmToUbBytes(srcPtr, 1U, sizeof(int64_t), 0ULL, chunkI8);
        SyncMTE2ToS();
        LocalTensor<int64_t> chunkIdx = lengthsChunkBuf_.Get<int64_t>();
        return chunkIdx.GetValue(0);
    }
    __gm__ uint8_t* srcPtr = basePtr + static_cast<uint64_t>(index) * sizeof(int32_t);
    SyncSToMTE2();
    CopyGmToUbBytes(srcPtr, 1U, sizeof(int32_t), 0ULL, chunkI8);
    SyncMTE2ToS();
    LocalTensor<int32_t> chunkIdx = lengthsChunkBuf_.Get<int32_t>();
    return static_cast<int64_t>(chunkIdx.GetValue(0));
}

template <typename TProb, typename TIdx>
__aicore__ inline int64_t CtcLossV2<TProb, TIdx>::AdvanceTargetOffset1D(int64_t targetBatch)
{
    if (targetsDimNum_ != 1) {
        return targetBatch * targetsDimLen_;
    }
    LocalTensor<int8_t> chunkI8 = lengthsChunkBuf_.Get<int8_t>();
    const uint64_t elemBytes = (tgtLenIsInt64_ != 0) ? sizeof(int64_t) : sizeof(int32_t);
    const int64_t chunkCap = static_cast<int64_t>(LENGTHS_CHUNK_BYTES / elemBytes);

    while (scannedBatch_ < targetBatch) {
        const int64_t remain = targetBatch - scannedBatch_;
        const int64_t curCnt = (remain > chunkCap) ? chunkCap : remain;
        __gm__ uint8_t* srcPtr = targetLengthsPtr_ + static_cast<uint64_t>(scannedBatch_) * elemBytes;
        SyncSToMTE2();
        CopyGmToUbBytes(srcPtr, 1U, static_cast<uint64_t>(curCnt) * elemBytes, 0ULL, chunkI8);
        SyncMTE2ToS();
        if (tgtLenIsInt64_ != 0) {
            LocalTensor<int64_t> chunkIdx = lengthsChunkBuf_.Get<int64_t>();
            for (int64_t i = 0; i < curCnt; ++i) {
                const int64_t lenVal = chunkIdx.GetValue(static_cast<uint32_t>(i));
                if (lenVal > 0) {
                    scannedTargetOffset_ += lenVal;
                }
            }
        } else {
            LocalTensor<int32_t> chunkIdx = lengthsChunkBuf_.Get<int32_t>();
            for (int64_t i = 0; i < curCnt; ++i) {
                const int64_t lenVal = static_cast<int64_t>(chunkIdx.GetValue(static_cast<uint32_t>(i)));
                if (lenVal > 0) {
                    scannedTargetOffset_ += lenVal;
                }
            }
        }
        scannedBatch_ += curCnt;
    }
    return scannedTargetOffset_;
}

template <typename TProb, typename TIdx>
__aicore__ inline float CtcLossV2<TProb, TIdx>::ReadSingleLogProb(int64_t t, int64_t n, int64_t c)
{
    LocalTensor<int8_t> chunkI8 = lengthsChunkBuf_.Get<int8_t>();
    const uint64_t elemOff = (static_cast<uint64_t>(t) * static_cast<uint64_t>(batchSize_) +
                              static_cast<uint64_t>(n)) * static_cast<uint64_t>(numClasses_) +
                             static_cast<uint64_t>(c);
    __gm__ uint8_t* srcPtr = logProbsPtr_ + elemOff * sizeof(TProb);
    SyncSToMTE2();
    CopyGmToUbBytes(srcPtr, 1U, sizeof(TProb), 0ULL, chunkI8);
    if constexpr (std::is_same<TProb, float>::value) {
        SyncMTE2ToS();
        LocalTensor<float> valF32 = lengthsChunkBuf_.Get<float>();
        return valF32.GetValue(0);
    } else {
        SyncMTE2ToV();
        LocalTensor<TProb> valT = lengthsChunkBuf_.Get<TProb>();
        LocalTensor<float> scalarVec = lossAuxBuf_.Get<float>();
        Cast(scalarVec, valT, RoundMode::CAST_NONE, 16U);
        PipeBarrier<PIPE_V>();
        SyncVToS();
        return scalarVec.GetValue(0);
    }
}

template <typename TProb, typename TIdx>
__aicore__ inline float CtcLossV2<TProb, TIdx>::ComputeTailLoss(float a, float b)
{
    const float negInf = MakeNegInf();
    const float posInf = MakePosInf();

    float val = 0.0f;
    // NaN 传播 (不归零)
    if (a != a || b != b) {
        return a + b;
    }
    if (a == negInf && b == negInf) {
        val = posInf;
    } else if (a == negInf) {
        val = -b;
    } else if (b == negInf) {
        val = -a;
    } else {
        const float mx = (a > b) ? a : b;
        const float diff = (a > b) ? (b - a) : (a - b);
        LocalTensor<float> scalarVec = lossAuxBuf_.Get<float>();
        Duplicate(scalarVec, 0.0f, 8U);
        PipeBarrier<PIPE_V>();
        SyncVToS();
        scalarVec.SetValue(0, diff);
        SyncSToV();
        Exp(scalarVec, scalarVec, 8U);
        PipeBarrier<PIPE_V>();
        Adds(scalarVec, scalarVec, 1.0f, 8U);
        PipeBarrier<PIPE_V>();
        Ln(scalarVec, scalarVec, 8U);
        PipeBarrier<PIPE_V>();
        SyncVToS();
        val = -(mx + scalarVec.GetValue(0));
    }

    if (zeroInfinity_ != 0 && val == posInf) {
        return 0.0f;
    }
    return val;
}

template <typename TProb, typename TIdx>
__aicore__ inline void CtcLossV2<TProb, TIdx>::WriteAlphaRowToGm(
    const LocalTensor<float>& srcFp32,
    __gm__ uint8_t* dstPtr,
    uint32_t elemCount)
{
    if (elemCount == 0U) {
        return;
    }
    LocalTensor<TProb> outAlpha = alphaOutQue_.AllocTensor<TProb>();
    if constexpr (std::is_same<TProb, float>::value) {
        const uint32_t copyElems = AlignUpU32(elemCount, 8U);
        DataCopy(outAlpha, srcFp32, copyElems);
    } else if constexpr (std::is_same<TProb, half>::value) {
        const uint32_t castElems = AlignUpU32(elemCount, 16U);
        Cast(outAlpha, srcFp32, RoundMode::CAST_ROUND, castElems);
    } else {
        const uint32_t castElems = AlignUpU32(elemCount, 16U);
        Cast(outAlpha, srcFp32, RoundMode::CAST_RINT, castElems);
    }
    PipeBarrier<PIPE_V>();
    alphaOutQue_.EnQue(outAlpha);

    outAlpha = alphaOutQue_.DeQue<TProb>();
    CopyUbToGmBytes(dstPtr, 1U, static_cast<uint64_t>(elemCount) * sizeof(TProb), 0ULL,
                    outAlpha.template ReinterpretCast<int8_t>());
    alphaOutQue_.FreeTensor(outAlpha);
}

template <typename TProb, typename TIdx>
__aicore__ inline void CtcLossV2<TProb, TIdx>::FillNegInfAlphaRange(
    int64_t n,
    int64_t tStart,
    int64_t tEnd,
    const LocalTensor<float>& negInfTile,
    uint32_t tileCap)
{
    if (tStart >= tEnd || alphaLen_ <= 0) {
        return;
    }
    const uint64_t baseOffset = static_cast<uint64_t>(n) * static_cast<uint64_t>(timeStep_) *
                                static_cast<uint64_t>(alphaLen_);
    for (int64_t t = tStart; t < tEnd; ++t) {
        const uint64_t rowBase = baseOffset + static_cast<uint64_t>(t) * static_cast<uint64_t>(alphaLen_);
        int64_t sOff = 0;
        while (sOff < alphaLen_) {
            const uint32_t curLen = static_cast<uint32_t>(
                ((alphaLen_ - sOff) > static_cast<int64_t>(tileCap)) ? static_cast<int64_t>(tileCap) : (alphaLen_ - sOff));
            __gm__ uint8_t* dstPtr = logAlphaPtr_ + (rowBase + static_cast<uint64_t>(sOff)) * sizeof(TProb);
            WriteAlphaRowToGm(negInfTile, dstPtr, curLen);
            sOff += static_cast<int64_t>(curLen);
        }
    }
}

template <typename TProb, typename TIdx>
__aicore__ inline void CtcLossV2<TProb, TIdx>::WriteLossGroupToGm(int64_t nStart, uint32_t groupCount)
{
    if (groupCount == 0U) {
        return;
    }
    LocalTensor<float> lossFp32 = lossAuxBuf_.Get<float>()[64];
    __gm__ uint8_t* dstPtr = negLogLikelihoodPtr_ + static_cast<uint64_t>(nStart) * sizeof(TProb);

    if constexpr (std::is_same<TProb, float>::value) {
        SyncSToMTE3();
        CopyUbToGmBytes(dstPtr, 1U, static_cast<uint64_t>(groupCount) * sizeof(float), 0ULL,
                        lossFp32.ReinterpretCast<int8_t>());
        SyncMTE3ToS();
    } else {
        LocalTensor<TProb> lossOutT = lossAuxBuf_.Get<TProb>()[160];
        for (uint32_t i = groupCount; i < 16U; ++i) {
            lossFp32.SetValue(i, 0.0f);
        }
        SyncSToV();
        if constexpr (std::is_same<TProb, half>::value) {
            Cast(lossOutT, lossFp32, RoundMode::CAST_ROUND, 16U);
        } else {
            Cast(lossOutT, lossFp32, RoundMode::CAST_RINT, 16U);
        }
        PipeBarrier<PIPE_V>();
        SyncVToMTE3();
        CopyUbToGmBytes(dstPtr, 1U, static_cast<uint64_t>(groupCount) * sizeof(TProb), 0ULL,
                        lossOutT.template ReinterpretCast<int8_t>());
        SyncMTE3ToV();
        SyncMTE3ToS();
    }
}

template <typename TProb, typename TIdx>
__aicore__ inline void CtcLossV2<TProb, TIdx>::GatherEmitLogProbsSmallC(
    const LocalTensor<TProb>& probRowT,
    const LocalTensor<uint32_t>& stateCharOff,
    const LocalTensor<float>& emitLogProb,
    uint32_t activeAlign)
{
    if constexpr (std::is_same<TProb, float>::value) {
        Gather(emitLogProb, probRowT, stateCharOff, 0U, activeAlign);
    } else {
        LocalTensor<float> probFp32Row = probFp32RowBuf_.Get<float>();
        Cast(probFp32Row, probRowT, RoundMode::CAST_NONE, static_cast<uint32_t>(probSliceLen_));
        PipeBarrier<PIPE_V>();
        Gather(emitLogProb, probFp32Row, stateCharOff, 0U, activeAlign);
    }
    PipeBarrier<PIPE_V>();
}

template <typename TProb, typename TIdx>
__aicore__ inline void CtcLossV2<TProb, TIdx>::GatherEmitLogProbsLargeC(
    int64_t t,
    int64_t n,
    const LocalTensor<int32_t>& targetsI32,
    uint32_t numTargets,
    const LocalTensor<uint32_t>& stateCharOff,
    const LocalTensor<float>& emitLogProb,
    uint32_t activeAlign)
{
    const uint32_t tgtAlign = AlignUpU32((numTargets > 0U) ? numTargets : 1U, 64U);
    LocalTensor<float> resProb = resProbBuf_.Get<float>();
    LocalTensor<float> partProb = partProbBuf_.Get<float>();
    LocalTensor<uint32_t> sliceOff = sliceOffBuf_.Get<uint32_t>();
    LocalTensor<float> floatTgt = floatTgtBuf_.Get<float>();
    LocalTensor<uint8_t> downMask = sliceMaskBuf_.Get<uint8_t>();
    LocalTensor<uint8_t> upMask = sliceMaskBuf_.Get<uint8_t>()[maskLBytes_];

    Duplicate(resProb, 0.0f, tgtAlign);
    Cast(floatTgt, targetsI32, RoundMode::CAST_NONE, tgtAlign);
    PipeBarrier<PIPE_V>();

    float blankProb = 0.0f;
    const uint64_t rowBaseElems = (static_cast<uint64_t>(t) * static_cast<uint64_t>(batchSize_) +
                                   static_cast<uint64_t>(n)) * static_cast<uint64_t>(numClasses_);

    for (int64_t sl = 0; sl < probSliceNum_; ++sl) {
        const int64_t cStart = sl * probSliceLen_;
        const int64_t cEnd = ((cStart + probSliceLen_) > numClasses_) ? numClasses_ : (cStart + probSliceLen_);
        const uint32_t curSliceElems = static_cast<uint32_t>(cEnd - cStart);

        LocalTensor<TProb> probIn = probInQue_.AllocTensor<TProb>();
        __gm__ uint8_t* srcPtr = logProbsPtr_ + (rowBaseElems + static_cast<uint64_t>(cStart)) * sizeof(TProb);
        CopyGmToUbBytes(srcPtr, 1U, static_cast<uint64_t>(curSliceElems) * sizeof(TProb), 0ULL,
                        probIn.template ReinterpretCast<int8_t>());
        probInQue_.EnQue(probIn);

        probIn = probInQue_.DeQue<TProb>();
        LocalTensor<float> probFp32;
        if constexpr (std::is_same<TProb, float>::value) {
            probFp32 = probIn;
        } else {
            probFp32 = probFp32RowBuf_.Get<float>();
            Cast(probFp32, probIn, RoundMode::CAST_NONE, AlignUpU32(curSliceElems, 16U));
            PipeBarrier<PIPE_V>();
        }

        if (blank_ >= cStart && blank_ < cEnd) {
            if constexpr (std::is_same<TProb, float>::value) {
                SyncMTE2ToS();
                blankProb = probFp32.GetValue(static_cast<uint32_t>(blank_ - cStart));
                SyncSToMTE2();
            } else {
                SyncVToS();
                blankProb = probFp32.GetValue(static_cast<uint32_t>(blank_ - cStart));
                SyncSToV();
            }
        }

        if (numTargets > 0U) {
            CompareScalar(downMask, floatTgt, static_cast<float>(cStart), CMPMODE::GE, tgtAlign);
            CompareScalar(upMask, floatTgt, static_cast<float>(cEnd), CMPMODE::LT, tgtAlign);
            PipeBarrier<PIPE_V>();

            // localIdx = clamp_in_slice(floatTgt - cStart) -> byte offset = localIdx * 4
            Adds(partProb, floatTgt, -static_cast<float>(cStart), tgtAlign);
            PipeBarrier<PIPE_V>();
            Select(partProb, downMask, partProb, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, tgtAlign);
            PipeBarrier<PIPE_V>();
            Select(partProb, upMask, partProb, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, tgtAlign);
            PipeBarrier<PIPE_V>();
            Muls(partProb, partProb, 4.0f, tgtAlign);
            PipeBarrier<PIPE_V>();
            Cast(sliceOff.ReinterpretCast<int32_t>(), partProb, RoundMode::CAST_RINT, tgtAlign);
            PipeBarrier<PIPE_V>();

            Gather(partProb, probFp32, sliceOff, 0U, tgtAlign);
            PipeBarrier<PIPE_V>();
            Select(partProb, downMask, partProb, resProb, SELMODE::VSEL_TENSOR_TENSOR_MODE, tgtAlign);
            PipeBarrier<PIPE_V>();
            Select(resProb, upMask, partProb, resProb, SELMODE::VSEL_TENSOR_TENSOR_MODE, tgtAlign);
            PipeBarrier<PIPE_V>();
        }

        probInQue_.FreeTensor(probIn);
    }

    // 末槽 resProb[numTargets] 存放 blankProb，经单次 UB Gather 展开到 emitLogProb
    SyncVToS();
    resProb.SetValue(numTargets, blankProb);
    SyncSToV();
    Gather(emitLogProb, resProb, stateCharOff, 0U, activeAlign);
    PipeBarrier<PIPE_V>();
}

template <typename TProb, typename TIdx>
__aicore__ inline void CtcLossV2<TProb, TIdx>::ProcessSmallSUbDp()
{
    const float negInf = MakeNegInf();
    const float posInf = MakePosInf();
    const uint32_t uPad = static_cast<uint32_t>(tileS_);
    const uint32_t padIdx = uPad;

    LocalTensor<float> prevAlpha = prevAlphaBuf_.Get<float>();
    LocalTensor<float> curAlpha = curAlphaBuf_.Get<float>();
    LocalTensor<float> la2 = la2Buf_.Get<float>();
    LocalTensor<float> la3 = la3Buf_.Get<float>();
    LocalTensor<float> maxAlpha = maxAlphaBuf_.Get<float>();
    LocalTensor<float> emitLogProb = emitLogProbBuf_.Get<float>();
    LocalTensor<uint32_t> shift1Off = shift1OffBuf_.Get<uint32_t>();
    LocalTensor<uint32_t> shift2Off = shift2OffBuf_.Get<uint32_t>();
    LocalTensor<uint32_t> stateCharOff = stateCharOffBuf_.Get<uint32_t>();
    LocalTensor<float> idxVec = idxVecBuf_.Get<float>();

    LocalTensor<uint8_t> haveThreeMask = masksBuf_.Get<uint8_t>();
    LocalTensor<uint8_t> notNegInfMask = masksBuf_.Get<uint8_t>()[maskBytes_];
    LocalTensor<uint8_t> winStartMask = masksBuf_.Get<uint8_t>()[2U * maskBytes_];
    LocalTensor<uint8_t> winEndMask = masksBuf_.Get<uint8_t>()[3U * maskBytes_];

    LocalTensor<TIdx> targetsRaw = targetsRawBuf_.Get<TIdx>();
    LocalTensor<int32_t> targetsI32 = targetsI32Buf_.Get<int32_t>();
    LocalTensor<int32_t> sInc = sIncBuf_.Get<int32_t>();
    LocalTensor<int32_t> eInc = eIncBuf_.Get<int32_t>();
    LocalTensor<float> lossFp32 = lossAuxBuf_.Get<float>()[64];

    // 静态初始化 idxVec, shift1Off, shift2Off 以及尾部 -INFINITY 填充槽
    for (uint32_t s = 0U; s < uPad; ++s) {
        idxVec.SetValue(s, static_cast<float>(static_cast<int32_t>(s)));
        shift1Off.SetValue(s, ((s == 0U) ? padIdx : (s - 1U)) * 4U);
        shift2Off.SetValue(s, ((s < 2U) ? padIdx : (s - 2U)) * 4U);
    }
    for (uint32_t k = 0U; k < 8U; ++k) {
        prevAlpha.SetValue(padIdx + k, negInf);
        curAlpha.SetValue(padIdx + k, negInf);
    }
    SyncSToV();

    const int64_t batchAlign = static_cast<int64_t>(32ULL / sizeof(TProb));
    const int64_t numGroups = (batchSize_ + batchAlign - 1) / batchAlign;
    const uint64_t rowBytesC = static_cast<uint64_t>(numClasses_) * sizeof(TProb);
    const uint64_t srcGapBytesT = static_cast<uint64_t>(batchSize_ - 1) * rowBytesC;

    for (int64_t g = blockIdx_; g < numGroups; g += usedCores_) {
        const int64_t nStart = g * batchAlign;
        const int64_t nEnd = ((nStart + batchAlign) > batchSize_) ? batchSize_ : (nStart + batchAlign);
        const uint32_t groupCount = static_cast<uint32_t>(nEnd - nStart);

        for (uint32_t localIdx = 0U; localIdx < groupCount; ++localIdx) {
            const int64_t n = nStart + static_cast<int64_t>(localIdx);
            const int64_t targetOffset = AdvanceTargetOffset1D(n);

            int64_t t_i = ReadSingleLength(inputLengthsPtr_, n, inLenIsInt64_ != 0);
            int64_t s_i = ReadSingleLength(targetLengthsPtr_, n, tgtLenIsInt64_ != 0);
            if (t_i < 0) {
                t_i = 0;
            }
            if (t_i > timeStep_) {
                t_i = timeStep_;
            }
            if (s_i < 0) {
                s_i = 0;
            }
            if (s_i > maxTargetLength_) {
                s_i = maxTargetLength_;
            }

            // 边界 1: T_n == 0 或 T_n < L_n
            if (t_i == 0 || t_i < s_i) {
                Duplicate(curAlpha, negInf, uPad);
                PipeBarrier<PIPE_V>();
                FillNegInfAlphaRange(n, 0, timeStep_, curAlpha, uPad);
                float sampleLoss = (t_i == 0 && s_i == 0) ? 0.0f : ((zeroInfinity_ != 0) ? 0.0f : posInf);
                lossFp32.SetValue(localIdx, sampleLoss);
                continue;
            }

            // 读取当前样本的 targets[0 .. s_i - 1]
            if (s_i > 0) {
                __gm__ uint8_t* tgtSrc = targetsPtr_ + static_cast<uint64_t>(targetOffset) * sizeof(TIdx);
                SyncSToMTE2();
                CopyGmToUbBytes(tgtSrc, 1U, static_cast<uint64_t>(s_i) * sizeof(TIdx), 0ULL,
                                targetsRaw.template ReinterpretCast<int8_t>());
                SyncMTE2ToS();
                for (int64_t i = 0; i < s_i; ++i) {
                    const int64_t rawVal = static_cast<int64_t>(targetsRaw.GetValue(static_cast<uint32_t>(i)));
                    // 保留原始负值用于相邻相等判定与 t=0 blank 逻辑，t>=1 查表时负值映射 0
                    targetsI32.SetValue(static_cast<uint32_t>(i), static_cast<int32_t>(rawVal));
                }
            }
            for (uint32_t i = static_cast<uint32_t>(s_i); i < lPad_; ++i) {
                targetsI32.SetValue(i, 0);
            }

            // 构造 count_trace (repeats, s_inc, e_inc)
            int64_t repeats = 0;
            int64_t idxCounter = 1;
            sInc.SetValue(0, 1);
            if (s_i >= 1) {
                for (int64_t i = 1; i < s_i; ++i) {
                    const int32_t left = targetsI32.GetValue(static_cast<uint32_t>(i - 1));
                    const int32_t right = targetsI32.GetValue(static_cast<uint32_t>(i));
                    if (left == right) {
                        sInc.SetValue(static_cast<uint32_t>(idxCounter), 1);
                        eInc.SetValue(static_cast<uint32_t>(idxCounter - 1), 1);
                        sInc.SetValue(static_cast<uint32_t>(idxCounter + 1), 1);
                        eInc.SetValue(static_cast<uint32_t>(idxCounter), 1);
                        idxCounter += 2;
                        repeats += 1;
                    } else {
                        sInc.SetValue(static_cast<uint32_t>(idxCounter), 2);
                        eInc.SetValue(static_cast<uint32_t>(idxCounter - 1), 2);
                        idxCounter += 1;
                    }
                }
            }
            eInc.SetValue(static_cast<uint32_t>(idxCounter - 1), 1);

            const uint32_t activeU = static_cast<uint32_t>(2 * s_i + 1);
            const uint32_t activeAlign = AlignUpU32(activeU, 64U);

            // 预生成 stateCharOff 与 haveThreeMask (通过向量 CompareScalar 生成精确硬件位掩码)
            for (uint32_t s = 0U; s < activeAlign; ++s) {
                float canSkipVal = 0.0f;
                uint32_t charOff = 0U;
                if (s < activeU) {
                    if ((s & 1U) == 0U) {
                        charOff = (probSliceNum_ == 1)
                                      ? static_cast<uint32_t>(blank_ * 4)
                                      : static_cast<uint32_t>(s_i * 4);
                    } else {
                        const uint32_t k = s >> 1;
                        const int32_t ct = targetsI32.GetValue(k);
                        if (probSliceNum_ == 1) {
                            const int64_t safeCt = (ct >= 0 && ct < numClasses_) ? static_cast<int64_t>(ct) : 0;
                            charOff = static_cast<uint32_t>(safeCt * 4);
                        } else {
                            charOff = k * 4U;
                        }
                        if (s >= 3U) {
                            const int32_t prevTgt = targetsI32.GetValue(k - 1U);
                            if (ct != prevTgt) {
                                canSkipVal = 1.0f;
                            }
                        }
                    }
                } else {
                    charOff = (probSliceNum_ == 1) ? 0U : static_cast<uint32_t>(s_i * 4);
                }
                stateCharOff.SetValue(s, charOff);
                la3.SetValue(s, canSkipVal);
            }
            // 若大 C 切片，将 targetsI32 中的非法值 (<0 或 >=C) 规范为 0 以对齐 t>=1 语义
            int32_t tgt0Raw = (s_i > 0) ? targetsI32.GetValue(0) : 0;
            if (probSliceNum_ > 1) {
                for (int64_t i = 0; i < s_i; ++i) {
                    const int32_t ct = targetsI32.GetValue(static_cast<uint32_t>(i));
                    if (ct < 0 || ct >= numClasses_) {
                        targetsI32.SetValue(static_cast<uint32_t>(i), 0);
                    }
                }
            }
            SyncSToV();
            CompareScalar(haveThreeMask, la3, 0.5f, CMPMODE::GT, activeAlign);
            PipeBarrier<PIPE_V>();

            // 初始化 t = 0 的 prevAlpha
            Duplicate(prevAlpha, negInf, uPad);
            PipeBarrier<PIPE_V>();
            SyncVToS();

            const float lp0Blank = ReadSingleLogProb(0, n, blank_);
            prevAlpha.SetValue(0, lp0Blank);
            if (s_i > 0) {
                const int64_t c0 = (tgt0Raw >= 0 && tgt0Raw < numClasses_) ? static_cast<int64_t>(tgt0Raw) : blank_;
                const float lp0Tgt0 = ReadSingleLogProb(0, n, c0);
                prevAlpha.SetValue(1, lp0Tgt0);
            }
            SyncSToV();

            // 写出 t = 0 的 log_alpha[n, 0, 0 .. U-1]
            const uint64_t sampleAlphaBase = static_cast<uint64_t>(n) * static_cast<uint64_t>(timeStep_) *
                                             static_cast<uint64_t>(alphaLen_);
            WriteAlphaRowToGm(prevAlpha, logAlphaPtr_ + sampleAlphaBase * sizeof(TProb),
                              static_cast<uint32_t>(alphaLen_));

            // 推进 t = 1 .. t_i - 1
            int64_t start = (repeats < (t_i - s_i)) ? 0 : 1;
            int64_t end = 2;
            bool prevIsBufA = true;

            if (probSliceNum_ == 1) {
                // 小/中 C: 按 probBatchT_ 批量搬入 log_probs[t .. t+curBt-1, n, 0..C-1]
                int64_t tCur = 1;
                while (tCur < t_i) {
                    const int64_t remainT = t_i - tCur;
                    const uint32_t curBt = static_cast<uint32_t>(
                        (remainT > probBatchT_) ? probBatchT_ : remainT);

                    LocalTensor<TProb> probBatch = probInQue_.AllocTensor<TProb>();
                    const uint64_t startElem = (static_cast<uint64_t>(tCur) * static_cast<uint64_t>(batchSize_) +
                                                static_cast<uint64_t>(n)) * static_cast<uint64_t>(numClasses_);
                    CopyGmToUbBytes(logProbsPtr_ + startElem * sizeof(TProb), curBt, rowBytesC, srcGapBytesT,
                                    probBatch.template ReinterpretCast<int8_t>());
                    probInQue_.EnQue(probBatch);
                    probBatch = probInQue_.DeQue<TProb>();

                    for (uint32_t bt = 0U; bt < curBt; ++bt) {
                        const int64_t t = tCur + static_cast<int64_t>(bt);
                        const int64_t remain = s_i + repeats - t_i + t;
                        if (remain >= 0) {
                            start += static_cast<int64_t>(sInc.GetValue(static_cast<uint32_t>(remain)));
                        }
                        if (t <= s_i + repeats) {
                            end += static_cast<int64_t>(eInc.GetValue(static_cast<uint32_t>(t - 1)));
                        }
                        const int64_t effEnd = (end > static_cast<int64_t>(activeU)) ? static_cast<int64_t>(activeU) : end;

                        LocalTensor<float> srcA = prevIsBufA ? prevAlpha : curAlpha;
                        LocalTensor<float> dstA = prevIsBufA ? curAlpha : prevAlpha;
                        LocalTensor<TProb> probRowT = probBatch[bt * static_cast<uint32_t>(probSliceLen_)];

                        GatherEmitLogProbsSmallC(probRowT, stateCharOff, emitLogProb, activeAlign);

                        // 无 GM 往返状态右移
                        Gather(la2, srcA, shift1Off, 0U, activeAlign);
                        Gather(la3, srcA, shift2Off, 0U, activeAlign);
                        PipeBarrier<PIPE_V>();

                        // 三路跳步掩码屏蔽
                        Select(la3, haveThreeMask, la3, negInf, SELMODE::VSEL_TENSOR_SCALAR_MODE, activeAlign);
                        PipeBarrier<PIPE_V>();

                        // logadd3 + 全 -inf 保护
                        Max(maxAlpha, srcA, la2, activeAlign);
                        PipeBarrier<PIPE_V>();
                        Max(maxAlpha, maxAlpha, la3, activeAlign);
                        PipeBarrier<PIPE_V>();

                        CompareScalar(notNegInfMask, maxAlpha, negInf, CMPMODE::NE, activeAlign);
                        PipeBarrier<PIPE_V>();
                        Select(maxAlpha, notNegInfMask, maxAlpha, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, activeAlign);
                        PipeBarrier<PIPE_V>();

                        Sub(dstA, srcA, maxAlpha, activeAlign);
                        Sub(la2, la2, maxAlpha, activeAlign);
                        Sub(la3, la3, maxAlpha, activeAlign);
                        PipeBarrier<PIPE_V>();

                        Exp(dstA, dstA, activeAlign);
                        Exp(la2, la2, activeAlign);
                        Exp(la3, la3, activeAlign);
                        PipeBarrier<PIPE_V>();

                        Add(dstA, dstA, la2, activeAlign);
                        PipeBarrier<PIPE_V>();
                        Add(dstA, dstA, la3, activeAlign);
                        PipeBarrier<PIPE_V>();

                        Ln(dstA, dstA, activeAlign);
                        PipeBarrier<PIPE_V>();
                        Add(dstA, dstA, maxAlpha, activeAlign);
                        PipeBarrier<PIPE_V>();
                        Add(dstA, dstA, emitLogProb, activeAlign);
                        PipeBarrier<PIPE_V>();

                        Select(dstA, notNegInfMask, dstA, negInf, SELMODE::VSEL_TENSOR_SCALAR_MODE, activeAlign);
                        PipeBarrier<PIPE_V>();

                        // [start, effEnd) 剪枝窗口掩码
                        CompareScalar(winStartMask, idxVec, static_cast<float>(start), CMPMODE::GE, activeAlign);
                        CompareScalar(winEndMask, idxVec, static_cast<float>(effEnd), CMPMODE::LT, activeAlign);
                        PipeBarrier<PIPE_V>();
                        Select(dstA, winStartMask, dstA, negInf, SELMODE::VSEL_TENSOR_SCALAR_MODE, activeAlign);
                        PipeBarrier<PIPE_V>();
                        Select(dstA, winEndMask, dstA, negInf, SELMODE::VSEL_TENSOR_SCALAR_MODE, activeAlign);
                        PipeBarrier<PIPE_V>();

                        // 若 activeAlign < uPad，填充剩余部分 [activeAlign .. uPad-1] 为 -inf
                        if (activeAlign < uPad) {
                            Duplicate(dstA[activeAlign], negInf, uPad - activeAlign);
                            PipeBarrier<PIPE_V>();
                        }

                        __gm__ uint8_t* alphaDstPtr = logAlphaPtr_ +
                            (sampleAlphaBase + static_cast<uint64_t>(t) * static_cast<uint64_t>(alphaLen_)) * sizeof(TProb);
                        WriteAlphaRowToGm(dstA, alphaDstPtr, static_cast<uint32_t>(alphaLen_));

                        prevIsBufA = !prevIsBufA;
                    }

                    probInQue_.FreeTensor(probBatch);
                    tCur += static_cast<int64_t>(curBt);
                }
            } else {
                // 大词表 C 切片路径
                for (int64_t t = 1; t < t_i; ++t) {
                    const int64_t remain = s_i + repeats - t_i + t;
                    if (remain >= 0) {
                        start += static_cast<int64_t>(sInc.GetValue(static_cast<uint32_t>(remain)));
                    }
                    if (t <= s_i + repeats) {
                        end += static_cast<int64_t>(eInc.GetValue(static_cast<uint32_t>(t - 1)));
                    }
                    const int64_t effEnd = (end > static_cast<int64_t>(activeU)) ? static_cast<int64_t>(activeU) : end;

                    LocalTensor<float> srcA = prevIsBufA ? prevAlpha : curAlpha;
                    LocalTensor<float> dstA = prevIsBufA ? curAlpha : prevAlpha;

                    GatherEmitLogProbsLargeC(t, n, targetsI32, static_cast<uint32_t>(s_i),
                                             stateCharOff, emitLogProb, activeAlign);

                    Gather(la2, srcA, shift1Off, 0U, activeAlign);
                    Gather(la3, srcA, shift2Off, 0U, activeAlign);
                    PipeBarrier<PIPE_V>();

                    Select(la3, haveThreeMask, la3, negInf, SELMODE::VSEL_TENSOR_SCALAR_MODE, activeAlign);
                    PipeBarrier<PIPE_V>();

                    Max(maxAlpha, srcA, la2, activeAlign);
                    PipeBarrier<PIPE_V>();
                    Max(maxAlpha, maxAlpha, la3, activeAlign);
                    PipeBarrier<PIPE_V>();

                    CompareScalar(notNegInfMask, maxAlpha, negInf, CMPMODE::NE, activeAlign);
                    PipeBarrier<PIPE_V>();
                    Select(maxAlpha, notNegInfMask, maxAlpha, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, activeAlign);
                    PipeBarrier<PIPE_V>();

                    Sub(dstA, srcA, maxAlpha, activeAlign);
                    Sub(la2, la2, maxAlpha, activeAlign);
                    Sub(la3, la3, maxAlpha, activeAlign);
                    PipeBarrier<PIPE_V>();

                    Exp(dstA, dstA, activeAlign);
                    Exp(la2, la2, activeAlign);
                    Exp(la3, la3, activeAlign);
                    PipeBarrier<PIPE_V>();

                    Add(dstA, dstA, la2, activeAlign);
                    PipeBarrier<PIPE_V>();
                    Add(dstA, dstA, la3, activeAlign);
                    PipeBarrier<PIPE_V>();

                    Ln(dstA, dstA, activeAlign);
                    PipeBarrier<PIPE_V>();
                    Add(dstA, dstA, maxAlpha, activeAlign);
                    PipeBarrier<PIPE_V>();
                    Add(dstA, dstA, emitLogProb, activeAlign);
                    PipeBarrier<PIPE_V>();

                    Select(dstA, notNegInfMask, dstA, negInf, SELMODE::VSEL_TENSOR_SCALAR_MODE, activeAlign);
                    PipeBarrier<PIPE_V>();

                    CompareScalar(winStartMask, idxVec, static_cast<float>(start), CMPMODE::GE, activeAlign);
                    CompareScalar(winEndMask, idxVec, static_cast<float>(effEnd), CMPMODE::LT, activeAlign);
                    PipeBarrier<PIPE_V>();
                    Select(dstA, winStartMask, dstA, negInf, SELMODE::VSEL_TENSOR_SCALAR_MODE, activeAlign);
                    PipeBarrier<PIPE_V>();
                    Select(dstA, winEndMask, dstA, negInf, SELMODE::VSEL_TENSOR_SCALAR_MODE, activeAlign);
                    PipeBarrier<PIPE_V>();

                    if (activeAlign < uPad) {
                        Duplicate(dstA[activeAlign], negInf, uPad - activeAlign);
                        PipeBarrier<PIPE_V>();
                    }

                    __gm__ uint8_t* alphaDstPtr = logAlphaPtr_ +
                        (sampleAlphaBase + static_cast<uint64_t>(t) * static_cast<uint64_t>(alphaLen_)) * sizeof(TProb);
                    WriteAlphaRowToGm(dstA, alphaDstPtr, static_cast<uint32_t>(alphaLen_));

                    prevIsBufA = !prevIsBufA;
                }
            }

            // 读取尾部两状态计算样本 loss
            LocalTensor<float> finalAlpha = prevIsBufA ? prevAlpha : curAlpha;
            SyncVToS();
            const float a = finalAlpha.GetValue(static_cast<uint32_t>(2 * s_i));
            const float b = (s_i > 0) ? finalAlpha.GetValue(static_cast<uint32_t>(2 * s_i - 1)) : negInf;
            lossFp32.SetValue(localIdx, ComputeTailLoss(a, b));

            // 填充 t_i .. T-1 尾步 log_alpha 为 -INFINITY
            if (t_i < timeStep_) {
                LocalTensor<float> scratchNegInf = prevIsBufA ? curAlpha : prevAlpha;
                Duplicate(scratchNegInf, negInf, uPad);
                PipeBarrier<PIPE_V>();
                FillNegInfAlphaRange(n, t_i, timeStep_, scratchNegInf, uPad);
            }
        }

        // 将当前 32B 对齐 batch 组的 neg_log_likelihood 写回 GM
        WriteLossGroupToGm(nStart, groupCount);
    }
}

template <typename TProb, typename TIdx>
__aicore__ inline void CtcLossV2<TProb, TIdx>::ProcessLargeSGmChunk()
{
    const float negInf = MakeNegInf();
    const float posInf = MakePosInf();
    const uint32_t tileS = static_cast<uint32_t>(tileS_);
    const uint32_t padIdx = tileS + 8U;

    LocalTensor<float> prevHalo = prevAlphaBuf_.Get<float>();
    LocalTensor<float> curAlpha = curAlphaBuf_.Get<float>();
    LocalTensor<float> la1 = la1Buf_.Get<float>();
    LocalTensor<float> la2 = la2Buf_.Get<float>();
    LocalTensor<float> la3 = la3Buf_.Get<float>();
    LocalTensor<float> maxAlpha = maxAlphaBuf_.Get<float>();
    LocalTensor<float> emitLogProb = emitLogProbBuf_.Get<float>();
    LocalTensor<uint32_t> shift0Off = shift0OffBuf_.Get<uint32_t>();
    LocalTensor<uint32_t> shift1Off = shift1OffBuf_.Get<uint32_t>();
    LocalTensor<uint32_t> shift2Off = shift2OffBuf_.Get<uint32_t>();
    LocalTensor<uint32_t> stateCharOff = stateCharOffBuf_.Get<uint32_t>();
    LocalTensor<float> idxVec = idxVecBuf_.Get<float>();

    LocalTensor<uint8_t> haveThreeMask = masksBuf_.Get<uint8_t>();
    LocalTensor<uint8_t> notNegInfMask = masksBuf_.Get<uint8_t>()[maskBytes_];
    LocalTensor<uint8_t> winStartMask = masksBuf_.Get<uint8_t>()[2U * maskBytes_];
    LocalTensor<uint8_t> winEndMask = masksBuf_.Get<uint8_t>()[3U * maskBytes_];

    LocalTensor<TIdx> targetsRaw = targetsRawBuf_.Get<TIdx>();
    LocalTensor<int32_t> targetsI32 = targetsI32Buf_.Get<int32_t>();
    LocalTensor<float> lossFp32 = lossAuxBuf_.Get<float>()[64];

    for (uint32_t i = 0U; i < tileS; ++i) {
        idxVec.SetValue(i, static_cast<float>(static_cast<int32_t>(i)));
    }
    for (uint32_t k = 0U; k < 8U; ++k) {
        prevHalo.SetValue(padIdx + k, negInf);
    }
    SyncSToV();

    const uint64_t wsRowFloats = static_cast<uint64_t>(wsPerCoreFloats_ / 2);
    __gm__ uint8_t* coreWsBase = userWorkspacePtr_ +
                                 static_cast<uint64_t>(blockIdx_) * static_cast<uint64_t>(wsPerCoreFloats_) * sizeof(float);
    __gm__ uint8_t* wsRow0 = coreWsBase;
    __gm__ uint8_t* wsRow1 = coreWsBase + wsRowFloats * sizeof(float);

    const int64_t batchAlign = static_cast<int64_t>(32ULL / sizeof(TProb));
    const int64_t numGroups = (batchSize_ + batchAlign - 1) / batchAlign;
    const uint64_t rowBytesC = static_cast<uint64_t>(numClasses_) * sizeof(TProb);

    for (int64_t g = blockIdx_; g < numGroups; g += usedCores_) {
        const int64_t nStart = g * batchAlign;
        const int64_t nEnd = ((nStart + batchAlign) > batchSize_) ? batchSize_ : (nStart + batchAlign);
        const uint32_t groupCount = static_cast<uint32_t>(nEnd - nStart);

        for (uint32_t localIdx = 0U; localIdx < groupCount; ++localIdx) {
            const int64_t n = nStart + static_cast<int64_t>(localIdx);
            const int64_t targetOffset = AdvanceTargetOffset1D(n);

            int64_t t_i = ReadSingleLength(inputLengthsPtr_, n, inLenIsInt64_ != 0);
            int64_t s_i = ReadSingleLength(targetLengthsPtr_, n, tgtLenIsInt64_ != 0);
            if (t_i < 0) {
                t_i = 0;
            }
            if (t_i > timeStep_) {
                t_i = timeStep_;
            }
            if (s_i < 0) {
                s_i = 0;
            }
            if (s_i > maxTargetLength_) {
                s_i = maxTargetLength_;
            }

            if (t_i == 0 || t_i < s_i) {
                Duplicate(curAlpha, negInf, tileS);
                PipeBarrier<PIPE_V>();
                FillNegInfAlphaRange(n, 0, timeStep_, curAlpha, tileS);
                float sampleLoss = (t_i == 0 && s_i == 0) ? 0.0f : ((zeroInfinity_ != 0) ? 0.0f : posInf);
                lossFp32.SetValue(localIdx, sampleLoss);
                continue;
            }

            // 分块扫描 targets[0 .. s_i-1] 统计 repeats (无需 O(U) UB)
            int64_t repeats = 0;
            int64_t tgt0Raw = 0;
            if (s_i > 0) {
                const int64_t scanChunk = static_cast<int64_t>(LENGTHS_CHUNK_BYTES / sizeof(TIdx));
                LocalTensor<int8_t> chunkI8 = lengthsChunkBuf_.Get<int8_t>();
                LocalTensor<TIdx> chunkIdx = lengthsChunkBuf_.Get<TIdx>();
                int64_t prevVal = 0;
                for (int64_t off = 0; off < s_i; off += scanChunk) {
                    const int64_t curCnt = ((s_i - off) > scanChunk) ? scanChunk : (s_i - off);
                    __gm__ uint8_t* srcPtr = targetsPtr_ + static_cast<uint64_t>(targetOffset + off) * sizeof(TIdx);
                    SyncSToMTE2();
                    CopyGmToUbBytes(srcPtr, 1U, static_cast<uint64_t>(curCnt) * sizeof(TIdx), 0ULL, chunkI8);
                    SyncMTE2ToS();
                    for (int64_t i = 0; i < curCnt; ++i) {
                        const int64_t curVal = static_cast<int64_t>(chunkIdx.GetValue(static_cast<uint32_t>(i)));
                        if (off == 0 && i == 0) {
                            tgt0Raw = curVal;
                        } else if (curVal == prevVal) {
                            repeats += 1;
                        }
                        prevVal = curVal;
                    }
                }
            }

            const uint64_t sampleAlphaBase = static_cast<uint64_t>(n) * static_cast<uint64_t>(timeStep_) *
                                             static_cast<uint64_t>(alphaLen_);

            // 初始化 t = 0: 写 wsRow0 与 log_alpha[n, 0, :]
            const float lp0Blank = ReadSingleLogProb(0, n, blank_);
            float lp0Tgt0 = negInf;
            if (s_i > 0) {
                const int64_t c0 = (tgt0Raw >= 0 && tgt0Raw < numClasses_) ? tgt0Raw : blank_;
                lp0Tgt0 = ReadSingleLogProb(0, n, c0);
            }
            for (int64_t s0 = 0; s0 < alphaLen_; s0 += static_cast<int64_t>(tileS)) {
                const uint32_t curLen = static_cast<uint32_t>(
                    ((alphaLen_ - s0) > static_cast<int64_t>(tileS)) ? static_cast<int64_t>(tileS) : (alphaLen_ - s0));
                Duplicate(curAlpha, negInf, tileS);
                PipeBarrier<PIPE_V>();
                if (s0 == 0) {
                    SyncVToS();
                    curAlpha.SetValue(0, lp0Blank);
                    if (s_i > 0 && curLen > 1U) {
                        curAlpha.SetValue(1, lp0Tgt0);
                    }
                    SyncSToV();
                }
                SyncVToMTE3();
                CopyUbToGmBytes(wsRow0 + static_cast<uint64_t>(s0) * sizeof(float), 1U,
                                static_cast<uint64_t>(curLen) * sizeof(float), 0ULL,
                                curAlpha.ReinterpretCast<int8_t>());
                SyncMTE3ToV();
                __gm__ uint8_t* alphaDst = logAlphaPtr_ +
                    (sampleAlphaBase + static_cast<uint64_t>(s0)) * sizeof(TProb);
                WriteAlphaRowToGm(curAlpha, alphaDst, curLen);
            }

            // 流式窗口推进游标: s_inc = [1] + seq, e_inc = seq + [1]
            int64_t start = (repeats < (t_i - s_i)) ? 0 : 1;
            int64_t end = 2;
            int64_t sCursorIdx = 1;       // 下一个比较的 targets 索引 (1 .. s_i-1)
            bool sFirstPending = true;    // s_inc[0] = 1
            bool sSecondOnePending = false;
            int64_t eCursorIdx = 1;
            bool eSecondOnePending = false;

            // 若 t=1 时 initRemain = s_i + repeats - t_i + 1 > 0，快进 s_inc 游标对齐 s_inc[initRemain]
            const int64_t skipStart = s_i + repeats - t_i + 1;
            for (int64_t sk = 0; sk < skipStart; ++sk) {
                if (sFirstPending) {
                    sFirstPending = false;
                } else if (sSecondOnePending) {
                    sSecondOnePending = false;
                } else if (sCursorIdx < s_i) {
                    const int64_t lVal = ReadSingleIndex(targetsPtr_, targetOffset + sCursorIdx - 1);
                    const int64_t rVal = ReadSingleIndex(targetsPtr_, targetOffset + sCursorIdx);
                    sCursorIdx += 1;
                    if (lVal == rVal) {
                        sSecondOnePending = true;
                    }
                }
            }

            const int64_t activeU = 2 * s_i + 1;

            for (int64_t t = 1; t < t_i; ++t) {
                const int64_t remain = s_i + repeats - t_i + t;
                if (remain >= 0) {
                    int64_t incVal = 0;
                    if (sFirstPending) {
                        incVal = 1;
                        sFirstPending = false;
                    } else if (sSecondOnePending) {
                        incVal = 1;
                        sSecondOnePending = false;
                    } else if (sCursorIdx < s_i) {
                        const int64_t lVal = ReadSingleIndex(targetsPtr_, targetOffset + sCursorIdx - 1);
                        const int64_t rVal = ReadSingleIndex(targetsPtr_, targetOffset + sCursorIdx);
                        sCursorIdx += 1;
                        if (lVal == rVal) {
                            incVal = 1;
                            sSecondOnePending = true;
                        } else {
                            incVal = 2;
                        }
                    }
                    start += incVal;
                }
                if (t <= s_i + repeats) {
                    int64_t incVal = 1;
                    if (eSecondOnePending) {
                        incVal = 1;
                        eSecondOnePending = false;
                    } else if (eCursorIdx < s_i) {
                        const int64_t lVal = ReadSingleIndex(targetsPtr_, targetOffset + eCursorIdx - 1);
                        const int64_t rVal = ReadSingleIndex(targetsPtr_, targetOffset + eCursorIdx);
                        eCursorIdx += 1;
                        if (lVal == rVal) {
                            incVal = 1;
                            eSecondOnePending = true;
                        } else {
                            incVal = 2;
                        }
                    } else {
                        incVal = 1;
                    }
                    end += incVal;
                }
                const int64_t effEnd = (end > activeU) ? activeU : end;

                __gm__ uint8_t* wsPrev = ((t & 1) == 1) ? wsRow0 : wsRow1;
                __gm__ uint8_t* wsCur = ((t & 1) == 1) ? wsRow1 : wsRow0;

                // 若 probSliceNum_ == 1，预先加载当前步 t 的整行 log_probs[t, n, 0..C-1]
                LocalTensor<TProb> probRowIn;
                if (probSliceNum_ == 1) {
                    probRowIn = probInQue_.AllocTensor<TProb>();
                    const uint64_t rowOff = (static_cast<uint64_t>(t) * static_cast<uint64_t>(batchSize_) +
                                             static_cast<uint64_t>(n)) * static_cast<uint64_t>(numClasses_);
                    CopyGmToUbBytes(logProbsPtr_ + rowOff * sizeof(TProb), 1U, rowBytesC, 0ULL,
                                    probRowIn.template ReinterpretCast<int8_t>());
                    probInQue_.EnQue(probRowIn);
                    probRowIn = probInQue_.DeQue<TProb>();
                }

                for (int64_t s0 = 0; s0 < alphaLen_; s0 += static_cast<int64_t>(tileS)) {
                    const uint32_t curLen = static_cast<uint32_t>(
                        ((alphaLen_ - s0) > static_cast<int64_t>(tileS)) ? static_cast<int64_t>(tileS) : (alphaLen_ - s0));
                    const uint32_t curAlign = AlignUpU32(curLen, 64U);

                    // 若整块位于 [start, effEnd) 之外，直接输出 -INFINITY
                    if (s0 + static_cast<int64_t>(curLen) <= start || s0 >= effEnd) {
                        Duplicate(curAlpha, negInf, curAlign);
                        PipeBarrier<PIPE_V>();
                        SyncVToMTE3();
                        CopyUbToGmBytes(wsCur + static_cast<uint64_t>(s0) * sizeof(float), 1U,
                                        static_cast<uint64_t>(curLen) * sizeof(float), 0ULL,
                                        curAlpha.ReinterpretCast<int8_t>());
                        SyncMTE3ToV();
                        __gm__ uint8_t* alphaDst = logAlphaPtr_ +
                            (sampleAlphaBase + static_cast<uint64_t>(t) * static_cast<uint64_t>(alphaLen_) +
                             static_cast<uint64_t>(s0)) * sizeof(TProb);
                        WriteAlphaRowToGm(curAlpha, alphaDst, curLen);
                        continue;
                    }

                    // 加载该块所需的 targets (含左侧 1 个用于比较 prevTgt)
                    const int64_t kStart = (s0 / 2 > 0) ? (s0 / 2 - 1) : 0;
                    const int64_t kEndRaw = (s0 + static_cast<int64_t>(curLen)) / 2 + 1;
                    const int64_t kEnd = (kEndRaw > s_i) ? s_i : kEndRaw;
                    const uint32_t kCount = (kEnd > kStart) ? static_cast<uint32_t>(kEnd - kStart) : 0U;

                    if (kCount > 0U) {
                        __gm__ uint8_t* tgtSrc = targetsPtr_ +
                            static_cast<uint64_t>(targetOffset + kStart) * sizeof(TIdx);
                        SyncSToMTE2();
                        CopyGmToUbBytes(tgtSrc, 1U, static_cast<uint64_t>(kCount) * sizeof(TIdx), 0ULL,
                                        targetsRaw.template ReinterpretCast<int8_t>());
                        SyncMTE2ToS();
                        for (uint32_t i = 0U; i < kCount; ++i) {
                            targetsI32.SetValue(i, static_cast<int32_t>(targetsRaw.GetValue(i)));
                        }
                    }
                    for (uint32_t i = kCount; i < lPad_; ++i) {
                        targetsI32.SetValue(i, 0);
                    }

                    // 加载 prevAlpha 含左侧 2-element halo 到 prevHalo[0..]
                    const uint32_t haloOffset = (s0 == 0) ? 0U : 2U;
                    const uint32_t copyFloats = curLen + haloOffset;
                    __gm__ uint8_t* prevSrc = wsPrev + static_cast<uint64_t>(s0 - static_cast<int64_t>(haloOffset)) * sizeof(float);
                    SyncVToMTE2();
                    CopyGmToUbBytes(prevSrc, 1U, static_cast<uint64_t>(copyFloats) * sizeof(float), 0ULL,
                                    prevHalo.ReinterpretCast<int8_t>());
                    SyncMTE2ToV();

                    // 构建本块偏移表与 haveThreeMask
                    for (uint32_t i = 0U; i < curAlign; ++i) {
                        const int64_t sGlobal = s0 + static_cast<int64_t>(i);
                        uint32_t off0 = (i < curLen) ? (haloOffset + i) : padIdx;
                        uint32_t off1 = (sGlobal == 0 || i >= curLen) ? padIdx : (haloOffset + i - 1U);
                        uint32_t off2 = (sGlobal < 2 || i >= curLen) ? padIdx : (haloOffset + i - 2U);
                        shift0Off.SetValue(i, off0 * 4U);
                        shift1Off.SetValue(i, off1 * 4U);
                        shift2Off.SetValue(i, off2 * 4U);

                        float canSkipVal = 0.0f;
                        uint32_t charOff = 0U;
                        if (i < curLen && sGlobal < activeU) {
                            if ((sGlobal & 1) == 0) {
                                charOff = (probSliceNum_ == 1)
                                              ? static_cast<uint32_t>(blank_ * 4)
                                              : (kCount * 4U);
                            } else {
                                const int64_t kGlobal = sGlobal >> 1;
                                const uint32_t kLocal = static_cast<uint32_t>(kGlobal - kStart);
                                const int32_t ct = targetsI32.GetValue(kLocal);
                                if (probSliceNum_ == 1) {
                                    const int64_t safeCt = (ct >= 0 && ct < numClasses_) ? static_cast<int64_t>(ct) : 0;
                                    charOff = static_cast<uint32_t>(safeCt * 4);
                                } else {
                                    charOff = kLocal * 4U;
                                }
                                if (sGlobal >= 3 && kLocal > 0U) {
                                    const int32_t prevTgt = targetsI32.GetValue(kLocal - 1U);
                                    if (ct != prevTgt) {
                                        canSkipVal = 1.0f;
                                    }
                                }
                            }
                        } else {
                            charOff = (probSliceNum_ == 1) ? 0U : (kCount * 4U);
                        }
                        stateCharOff.SetValue(i, charOff);
                        la3.SetValue(i, canSkipVal);
                    }
                    if (probSliceNum_ > 1) {
                        for (uint32_t i = 0U; i < kCount; ++i) {
                            const int32_t ct = targetsI32.GetValue(i);
                            if (ct < 0 || ct >= numClasses_) {
                                targetsI32.SetValue(i, 0);
                            }
                        }
                    }
                    SyncSToV();
                    CompareScalar(haveThreeMask, la3, 0.5f, CMPMODE::GT, curAlign);
                    PipeBarrier<PIPE_V>();

                    if (probSliceNum_ == 1) {
                        GatherEmitLogProbsSmallC(probRowIn, stateCharOff, emitLogProb, curAlign);
                    } else {
                        GatherEmitLogProbsLargeC(t, n, targetsI32, kCount, stateCharOff, emitLogProb, curAlign);
                    }

                    Gather(la1, prevHalo, shift0Off, 0U, curAlign);
                    Gather(la2, prevHalo, shift1Off, 0U, curAlign);
                    Gather(la3, prevHalo, shift2Off, 0U, curAlign);
                    PipeBarrier<PIPE_V>();

                    Select(la3, haveThreeMask, la3, negInf, SELMODE::VSEL_TENSOR_SCALAR_MODE, curAlign);
                    PipeBarrier<PIPE_V>();

                    Max(maxAlpha, la1, la2, curAlign);
                    PipeBarrier<PIPE_V>();
                    Max(maxAlpha, maxAlpha, la3, curAlign);
                    PipeBarrier<PIPE_V>();

                    CompareScalar(notNegInfMask, maxAlpha, negInf, CMPMODE::NE, curAlign);
                    PipeBarrier<PIPE_V>();
                    Select(maxAlpha, notNegInfMask, maxAlpha, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, curAlign);
                    PipeBarrier<PIPE_V>();

                    Sub(curAlpha, la1, maxAlpha, curAlign);
                    Sub(la2, la2, maxAlpha, curAlign);
                    Sub(la3, la3, maxAlpha, curAlign);
                    PipeBarrier<PIPE_V>();

                    Exp(curAlpha, curAlpha, curAlign);
                    Exp(la2, la2, curAlign);
                    Exp(la3, la3, curAlign);
                    PipeBarrier<PIPE_V>();

                    Add(curAlpha, curAlpha, la2, curAlign);
                    PipeBarrier<PIPE_V>();
                    Add(curAlpha, curAlpha, la3, curAlign);
                    PipeBarrier<PIPE_V>();

                    Ln(curAlpha, curAlpha, curAlign);
                    PipeBarrier<PIPE_V>();
                    Add(curAlpha, curAlpha, maxAlpha, curAlign);
                    PipeBarrier<PIPE_V>();
                    Add(curAlpha, curAlpha, emitLogProb, curAlign);
                    PipeBarrier<PIPE_V>();

                    Select(curAlpha, notNegInfMask, curAlpha, negInf, SELMODE::VSEL_TENSOR_SCALAR_MODE, curAlign);
                    PipeBarrier<PIPE_V>();

                    // 局部窗口裁剪 [localStart, localEnd)
                    int64_t localStart = start - s0;
                    if (localStart < 0) {
                        localStart = 0;
                    }
                    int64_t localEnd = effEnd - s0;
                    if (localEnd > static_cast<int64_t>(curLen)) {
                        localEnd = static_cast<int64_t>(curLen);
                    }
                    if (localEnd < 0) {
                        localEnd = 0;
                    }
                    CompareScalar(winStartMask, idxVec, static_cast<float>(localStart), CMPMODE::GE, curAlign);
                    CompareScalar(winEndMask, idxVec, static_cast<float>(localEnd), CMPMODE::LT, curAlign);
                    PipeBarrier<PIPE_V>();
                    Select(curAlpha, winStartMask, curAlpha, negInf, SELMODE::VSEL_TENSOR_SCALAR_MODE, curAlign);
                    PipeBarrier<PIPE_V>();
                    Select(curAlpha, winEndMask, curAlpha, negInf, SELMODE::VSEL_TENSOR_SCALAR_MODE, curAlign);
                    PipeBarrier<PIPE_V>();

                    // 写回 Workspace 下一行与 log_alpha
                    SyncVToMTE3();
                    CopyUbToGmBytes(wsCur + static_cast<uint64_t>(s0) * sizeof(float), 1U,
                                    static_cast<uint64_t>(curLen) * sizeof(float), 0ULL,
                                    curAlpha.ReinterpretCast<int8_t>());
                    SyncMTE3ToV();

                    __gm__ uint8_t* alphaDst = logAlphaPtr_ +
                        (sampleAlphaBase + static_cast<uint64_t>(t) * static_cast<uint64_t>(alphaLen_) +
                         static_cast<uint64_t>(s0)) * sizeof(TProb);
                    WriteAlphaRowToGm(curAlpha, alphaDst, curLen);
                }

                if (probSliceNum_ == 1) {
                    probInQue_.FreeTensor(probRowIn);
                }
            }

            // 从最后一步所在 Workspace 行读取尾部两状态（先确保上一步 MTE3 写 GM 完成）
            SyncMTE3ToS();
            __gm__ uint8_t* wsFinal = (((t_i - 1) & 1) == 0) ? wsRow0 : wsRow1;
            LocalTensor<int8_t> chunkI8 = lengthsChunkBuf_.Get<int8_t>();
            LocalTensor<float> chunkF32 = lengthsChunkBuf_.Get<float>();
            float a = negInf;
            float b = negInf;
            if (s_i > 0) {
                SyncSToMTE2();
                CopyGmToUbBytes(wsFinal + static_cast<uint64_t>(2 * s_i - 1) * sizeof(float),
                                1U, 2ULL * sizeof(float), 0ULL, chunkI8);
                SyncMTE2ToS();
                b = chunkF32.GetValue(0);
                a = chunkF32.GetValue(1);
            } else {
                SyncSToMTE2();
                CopyGmToUbBytes(wsFinal, 1U, sizeof(float), 0ULL, chunkI8);
                SyncMTE2ToS();
                a = chunkF32.GetValue(0);
            }
            lossFp32.SetValue(localIdx, ComputeTailLoss(a, b));

            // 填充 t_i .. T-1 尾步 log_alpha 为 -INFINITY
            if (t_i < timeStep_) {
                Duplicate(curAlpha, negInf, tileS);
                PipeBarrier<PIPE_V>();
                FillNegInfAlphaRange(n, t_i, timeStep_, curAlpha, tileS);
            }
        }

        WriteLossGroupToGm(nStart, groupCount);
    }
}

template <typename TProb, typename TIdx>
__aicore__ inline void CtcLossV2<TProb, TIdx>::Process()
{
    if (batchSize_ <= 0 || timeStep_ <= 0 || blockIdx_ >= usedCores_) {
        return;
    }

    switch (routeMode_) {
        case ROUTE_SMALL_S_UB_DP:
            ProcessSmallSUbDp();
            break;
        case ROUTE_LARGE_S_GM_CHUNK:
            ProcessLargeSGmChunk();
            break;
        default:
            break;
    }
}

} // namespace NsCtcLossV2

#endif // CTCLOSSV2_H
