/*!
 * \file sync_batch_norm_gather_stats.h
 * \brief SyncBatchNormGatherStats 算子 kernel 类定义 (Ascend 910B3 四路分层路由实现)
 */

#ifndef SYNCBATCHNORMGATHERSTATS_H
#define SYNCBATCHNORMGATHERSTATS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sync_batch_norm_gather_stats_tiling_data.h"
#include "sync_batch_norm_gather_stats_tiling_key.h"

namespace NsSyncBatchNormGatherStats {

using namespace AscendC;

constexpr int32_t ROUTE1_BUFFER_NUM = 2;
constexpr uint32_t MAX_PAD_BLOCK_COUNT = 4095U;
constexpr uint64_t MAX_DATACOPY_BLOCKS = 65535ULL;
constexpr uint64_t MAX_U32_STRIDE = 0xFFFFFFFFULL;
constexpr uint32_t COUNT_TILE_ELEMS = 256U;
constexpr uint32_t COUNT_UB_BYTES_MULTI = 2048U;

template <typename T, typename CountT>
class SyncBatchNormGatherStats {
public:
    __aicore__ inline SyncBatchNormGatherStats() {}

    __aicore__ inline void Init(
        GM_ADDR total_sum, GM_ADDR total_square_sum, GM_ADDR sample_count,
        GM_ADDR mean, GM_ADDR variance,
        GM_ADDR batch_mean, GM_ADDR batch_invstd, GM_ADDR new_mean, GM_ADDR new_variance,
        GM_ADDR workspace, const SyncBatchNormGatherStatsTilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline uint64_t AlignUp32(uint64_t val) const
    {
        return (val + 31ULL) & ~static_cast<uint64_t>(31ULL);
    }

    __aicore__ inline uint32_t AlignUpElems32B(uint32_t elems, uint32_t elemBytes) const
    {
        const uint32_t alignElems = 32U / elemBytes;
        return (elems + alignElems - 1U) & ~(alignElems - 1U);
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

    __aicore__ inline void CopyGmToUbBytes(
        __gm__ uint8_t* srcPtr, uint32_t rows, uint64_t rowBytes, uint64_t srcGapBytes,
        const LocalTensor<int8_t>& localBuf) const;

    __aicore__ inline void CopyUbToGmBytes(
        __gm__ uint8_t* dstPtr, uint32_t rows, uint64_t rowBytes, uint64_t dstGapBytes,
        const LocalTensor<int8_t>& localBuf) const;

    __aicore__ inline void QuantizeFp16InPlace(
        const LocalTensor<float>& vecFp32, const LocalTensor<half>& tmpHalf, uint32_t count) const;

    __aicore__ inline void FoldRowsInPlace(
        const LocalTensor<float>& matFp32, uint32_t curN, uint32_t rowElems) const;

    __aicore__ inline int64_t SumSampleCountRange(uint64_t nStart, uint64_t nEnd);

    __aicore__ inline void AccumulateNRows(
        uint64_t nStart, uint64_t nEnd, uint64_t cGlobalOffset, uint32_t curC, uint32_t ubRowElems,
        const LocalTensor<float>& sumAcc, const LocalTensor<float>& sqAcc);

    __aicore__ inline void SplitScalarF32(float x, float& hi, float& lo) const
    {
        // 纯整数位掩码清零低 12 位尾数（保留精确 12 位有效数字），完全免疫编译器浮点重排优化
        union {
            float f;
            uint32_t u;
        } bits;
        bits.f = x;
        bits.u &= 0xFFFFF000U;
        hi = bits.f;
        lo = x - hi;
    }

    __aicore__ inline void TwoProdScalarF32(float a, float b, float& p, float& e) const
    {
        p = a * b;
        float aHi = 0.0f;
        float aLo = 0.0f;
        float bHi = 0.0f;
        float bLo = 0.0f;
        SplitScalarF32(a, aHi, aLo);
        SplitScalarF32(b, bHi, bLo);
        e = ((aHi * bHi - p) + aHi * bLo + aLo * bHi) + aLo * bLo;
    }

    __aicore__ inline void TwoSumScalarF32(float a, float b, float& s, float& e) const
    {
        s = a + b;
        const float v = s - a;
        e = (a - (s - v)) + (b - v);
    }

    __aicore__ inline void QuickTwoSumScalarF32(float a, float b, float& s, float& e) const
    {
        s = a + b;
        e = b - (s - a);
    }

    __aicore__ inline void SelectIfLessScalar(
        const LocalTensor<float>& dst, const LocalTensor<float>& condVec, float thresh,
        const LocalTensor<float>& trueVec, const LocalTensor<float>& falseVec,
        const LocalTensor<half>& maskBuf, uint32_t calcLen) const
    {
        LocalTensor<uint8_t> cmpMask = maskBuf.template ReinterpretCast<uint8_t>();
        const UnaryRepeatParams cmpParams{1U, 1U, 8U, 8U};
        const BinaryRepeatParams selParams{1U, 1U, 1U, 8U, 8U, 8U};
        for (uint32_t off = 0U; off < calcLen; off += 64U) {
            const uint32_t step = (calcLen - off >= 64U) ? 64U : (calcLen - off);
            CompareScalar(cmpMask, condVec[off], thresh, CMPMODE::LT, step, 1U, cmpParams);
            PipeBarrier<PIPE_V>();
            Select(dst[off], cmpMask, trueVec[off], falseVec[off],
                   SELMODE::VSEL_TENSOR_TENSOR_MODE, step, 1U, selParams);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void TwoProdScalarVecF32(
        const LocalTensor<float>& a, float b, float bHi, float bLo,
        const LocalTensor<float>& pHi, const LocalTensor<float>& pLo,
        const LocalTensor<float>& s1, const LocalTensor<float>& s2,
        const LocalTensor<float>& s3, uint32_t calcLen) const
    {
        // pHi = a * b
        Muls(pHi, a, b, calcLen);
        // Veltkamp split a -> s1=aHi, s2=aLo
        Muls(s1, a, 4097.0f, calcLen);
        PipeBarrier<PIPE_V>();
        Sub(s2, s1, a, calcLen);
        PipeBarrier<PIPE_V>();
        Sub(s1, s1, s2, calcLen);
        PipeBarrier<PIPE_V>();
        Sub(s2, a, s1, calcLen);
        PipeBarrier<PIPE_V>();
        // pLo = ((aHi * bHi - pHi) + aHi * bLo + aLo * bHi) + aLo * bLo
        Muls(pLo, s1, bHi, calcLen);
        Muls(s3, s1, bLo, calcLen);
        PipeBarrier<PIPE_V>();
        Sub(pLo, pLo, pHi, calcLen);
        PipeBarrier<PIPE_V>();
        Add(pLo, pLo, s3, calcLen);
        PipeBarrier<PIPE_V>();
        Muls(s3, s2, bHi, calcLen);
        PipeBarrier<PIPE_V>();
        Add(pLo, pLo, s3, calcLen);
        PipeBarrier<PIPE_V>();
        Muls(s3, s2, bLo, calcLen);
        PipeBarrier<PIPE_V>();
        Add(pLo, pLo, s3, calcLen);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ExactScalarDivFp32InPlace(
        const LocalTensor<float>& a, float d, float invD, float dHi, float dLo,
        const LocalTensor<float>& q0, const LocalTensor<float>& pHi,
        const LocalTensor<float>& pLo, const LocalTensor<float>& s1,
        const LocalTensor<float>& s2, const LocalTensor<float>& s3,
        const LocalTensor<half>& maskBuf, uint32_t calcLen) const
    {
        Muls(q0, a, invD, calcLen);
        PipeBarrier<PIPE_V>();
        TwoProdScalarVecF32(q0, d, dHi, dLo, pHi, pLo, s1, s2, s3, calcLen);
        // rem = (a - pHi) - pLo -> s1
        Sub(s1, a, pHi, calcLen);
        PipeBarrier<PIPE_V>();
        Sub(s1, s1, pLo, calcLen);
        PipeBarrier<PIPE_V>();
        // q1 = q0 + rem * invD -> s2; |rem| < 1e30f -> s3 (guards inf/NaN/overflow)
        Abs(s3, s1, calcLen);
        Muls(s2, s1, invD, calcLen);
        PipeBarrier<PIPE_V>();
        Add(s2, q0, s2, calcLen);
        PipeBarrier<PIPE_V>();
        SelectIfLessScalar(a, s3, 1.0e30f, s2, q0, maskBuf, calcLen);
    }

    __aicore__ inline void ComputeStatsAndFormatOutputs(
        const LocalTensor<float>& sumFp32, const LocalTensor<float>& sqFp32,
        const LocalTensor<float>& meanFp32, const LocalTensor<float>& varFp32,
        const LocalTensor<float>& tmp1, const LocalTensor<float>& tmp2,
        const LocalTensor<float>& tmp3, const LocalTensor<float>& tmp4,
        const LocalTensor<float>& tmp5, const LocalTensor<half>& q16Tmp,
        const LocalTensor<T>& outBatchMean, const LocalTensor<T>& outBatchInvstd,
        const LocalTensor<float>& outNewMean, const LocalTensor<float>& outNewVar,
        int64_t totalCount, uint32_t calcLen) const;

    __aicore__ inline void ProcessSingleRankFast();
    __aicore__ inline void ProcessMultiRankCSplit();
    __aicore__ inline void ProcessLargeNGroupReduce();

private:
    TPipe pipe_;

    // Route 1 双缓冲队列 (无 TQueBind)
    TQue<QuePosition::VECIN, ROUTE1_BUFFER_NUM> r1InQue_;
    TQue<QuePosition::VECOUT, ROUTE1_BUFFER_NUM> r1OutQue_;
    TBuf<TPosition::VECCALC> r1CalcBuf_;

    // Route 2 / Route 3 独立计算缓冲
    TBuf<TPosition::VECCALC> sumInBuf_;
    TBuf<TPosition::VECCALC> sqInBuf_;
    TBuf<TPosition::VECCALC> matAuxBuf_;
    TBuf<TPosition::VECCALC> vec1dBuf_;

    // sample_count 与 Route 3 workspace 计数搬运缓冲
    TBuf<TPosition::VECCALC> countBuf_;

    __gm__ uint8_t* sumPtr_ = nullptr;
    __gm__ uint8_t* sqSumPtr_ = nullptr;
    __gm__ uint8_t* countPtr_ = nullptr;
    __gm__ uint8_t* meanPtr_ = nullptr;
    __gm__ uint8_t* varPtr_ = nullptr;
    __gm__ uint8_t* batchMeanPtr_ = nullptr;
    __gm__ uint8_t* batchInvstdPtr_ = nullptr;
    __gm__ uint8_t* newMeanPtr_ = nullptr;
    __gm__ uint8_t* newVarPtr_ = nullptr;
    __gm__ uint8_t* wsPtr_ = nullptr;

    const SyncBatchNormGatherStatsTilingData* tiling_ = nullptr;
    uint32_t blockIdx_ = 0U;
    uint32_t cFactor_ = 0U;
    uint32_t nFactor_ = 0U;
    bool quantizeFp16_ = true;
    bool clampCountOne_ = false;
};

template <typename T, typename CountT>
__aicore__ inline void SyncBatchNormGatherStats<T, CountT>::Init(
    GM_ADDR total_sum, GM_ADDR total_square_sum, GM_ADDR sample_count,
    GM_ADDR mean, GM_ADDR variance,
    GM_ADDR batch_mean, GM_ADDR batch_invstd, GM_ADDR new_mean, GM_ADDR new_variance,
    GM_ADDR workspace, const SyncBatchNormGatherStatsTilingData* tilingData)
{
    tiling_ = tilingData;
    blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
    sumPtr_ = reinterpret_cast<__gm__ uint8_t*>(total_sum);
    sqSumPtr_ = reinterpret_cast<__gm__ uint8_t*>(total_square_sum);
    countPtr_ = reinterpret_cast<__gm__ uint8_t*>(sample_count);
    meanPtr_ = reinterpret_cast<__gm__ uint8_t*>(mean);
    varPtr_ = reinterpret_cast<__gm__ uint8_t*>(variance);
    batchMeanPtr_ = reinterpret_cast<__gm__ uint8_t*>(batch_mean);
    batchInvstdPtr_ = reinterpret_cast<__gm__ uint8_t*>(batch_invstd);
    newMeanPtr_ = reinterpret_cast<__gm__ uint8_t*>(new_mean);
    newVarPtr_ = reinterpret_cast<__gm__ uint8_t*>(new_variance);
    wsPtr_ = reinterpret_cast<__gm__ uint8_t*>(workspace);

    if (tiling_ == nullptr || tiling_->routeMode == ROUTE_EMPTY || tiling_->cLen == 0ULL) {
        return;
    }
    if (blockIdx_ >= tiling_->blockDim) {
        return;
    }

    cFactor_ = tiling_->cFactor;
    nFactor_ = tiling_->nFactor;
    quantizeFp16_ = ((tiling_->flags & SYNC_BN_FLAG_QUANTIZE_FP16) != 0U);
    clampCountOne_ = ((tiling_->flags & SYNC_BN_FLAG_CLAMP_COUNT_ONE) != 0U);

    if (tiling_->routeMode == ROUTE_SINGLE_RANK_FAST) {
        const uint32_t inSlotBytes = 4U * cFactor_ * static_cast<uint32_t>(sizeof(T));
        const uint32_t outSlotBytes = cFactor_ * (2U * static_cast<uint32_t>(sizeof(T)) + 8U);
        const uint32_t calcBytes = 10U * cFactor_ * 4U;
        pipe_.InitBuffer(r1InQue_, ROUTE1_BUFFER_NUM, inSlotBytes);
        pipe_.InitBuffer(r1OutQue_, ROUTE1_BUFFER_NUM, outSlotBytes);
        pipe_.InitBuffer(r1CalcBuf_, calcBytes);
        pipe_.InitBuffer(countBuf_, 32U);
    } else if (tiling_->routeMode == ROUTE_MULTI_RANK_C_SPLIT ||
               tiling_->routeMode == ROUTE_LARGE_N_GROUP_REDUCE) {
        const uint32_t matElems = nFactor_ * cFactor_;
        const uint32_t inMatBytes = matElems * static_cast<uint32_t>(sizeof(T));
        const uint32_t auxMatBytes = (sizeof(T) == 4U) ? (matElems * 2U) : (matElems * 4U);
        const uint32_t vec1dBytes = (4U * static_cast<uint32_t>(sizeof(T)) + 48U) * cFactor_;
        pipe_.InitBuffer(sumInBuf_, inMatBytes);
        pipe_.InitBuffer(sqInBuf_, inMatBytes);
        pipe_.InitBuffer(matAuxBuf_, auxMatBytes);
        pipe_.InitBuffer(vec1dBuf_, vec1dBytes);
        pipe_.InitBuffer(countBuf_, COUNT_UB_BYTES_MULTI);
    }
}

template <typename T, typename CountT>
__aicore__ inline void SyncBatchNormGatherStats<T, CountT>::CopyGmToUbBytes(
    __gm__ uint8_t* srcPtr, uint32_t rows, uint64_t rowBytes, uint64_t srcGapBytes,
    const LocalTensor<int8_t>& localBuf) const
{
    if (rows == 0U || rowBytes == 0ULL) {
        return;
    }

    const uint64_t effGap = (rows > 1U) ? srcGapBytes : 0ULL;
    const uint64_t ubPitchBytes = AlignUp32(rowBytes);

    // 非递归分块搬运：处理 rows > 4095 或超大 stride (> uint32_t)
    const bool singleRowMode = (rows > 1U && effGap > MAX_U32_STRIDE);
    const uint32_t maxStep = singleRowMode ? 1U : MAX_PAD_BLOCK_COUNT;
    const uint64_t stepGap = singleRowMode ? 0ULL : effGap;

    uint32_t rowOff = 0U;
    while (rowOff < rows) {
        const uint32_t curRows = ((rows - rowOff) > maxStep) ? maxStep : (rows - rowOff);
        __gm__ uint8_t* curSrc = srcPtr + static_cast<uint64_t>(rowOff) * (rowBytes + effGap);
        LocalTensor<int8_t> dstSlice = localBuf[static_cast<uint32_t>(static_cast<uint64_t>(rowOff) * ubPitchBytes)];
        const uint64_t curGap = (curRows > 1U) ? stepGap : 0ULL;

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

template <typename T, typename CountT>
__aicore__ inline void SyncBatchNormGatherStats<T, CountT>::CopyUbToGmBytes(
    __gm__ uint8_t* dstPtr, uint32_t rows, uint64_t rowBytes, uint64_t dstGapBytes,
    const LocalTensor<int8_t>& localBuf) const
{
    if (rows == 0U || rowBytes == 0ULL) {
        return;
    }

    const uint64_t effGap = (rows > 1U) ? dstGapBytes : 0ULL;
    const uint64_t ubPitchBytes = AlignUp32(rowBytes);

    const bool singleRowMode = (rows > 1U && effGap > MAX_U32_STRIDE);
    const uint32_t maxStep = singleRowMode ? 1U : MAX_PAD_BLOCK_COUNT;
    const uint64_t stepGap = singleRowMode ? 0ULL : effGap;

    uint32_t rowOff = 0U;
    while (rowOff < rows) {
        const uint32_t curRows = ((rows - rowOff) > maxStep) ? maxStep : (rows - rowOff);
        __gm__ uint8_t* curDst = dstPtr + static_cast<uint64_t>(rowOff) * (rowBytes + effGap);
        LocalTensor<int8_t> srcSlice = localBuf[static_cast<uint32_t>(static_cast<uint64_t>(rowOff) * ubPitchBytes)];
        const uint64_t curGap = (curRows > 1U) ? stepGap : 0ULL;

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

template <typename T, typename CountT>
__aicore__ inline void SyncBatchNormGatherStats<T, CountT>::QuantizeFp16InPlace(
    const LocalTensor<float>& vecFp32, const LocalTensor<half>& tmpHalf, uint32_t count) const
{
    Cast(tmpHalf, vecFp32, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Cast(vecFp32, tmpHalf, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
}

template <typename T, typename CountT>
__aicore__ inline void SyncBatchNormGatherStats<T, CountT>::FoldRowsInPlace(
    const LocalTensor<float>& matFp32, uint32_t curN, uint32_t rowElems) const
{
    if (curN <= 1U) {
        return;
    }
    uint32_t p2 = 1U;
    while ((p2 << 1U) <= curN) {
        p2 <<= 1U;
    }
    if (curN > p2) {
        const uint32_t rem = curN - p2;
        Add(matFp32[0], matFp32[0], matFp32[p2 * rowElems], rem * rowElems);
        PipeBarrier<PIPE_V>();
    }
    for (uint32_t step = (p2 >> 1U); step >= 1U; step >>= 1U) {
        Add(matFp32[0], matFp32[0], matFp32[step * rowElems], step * rowElems);
        PipeBarrier<PIPE_V>();
    }
}

template <typename T, typename CountT>
__aicore__ inline int64_t SyncBatchNormGatherStats<T, CountT>::SumSampleCountRange(uint64_t nStart, uint64_t nEnd)
{
    if (nStart >= nEnd) {
        return 0;
    }
    LocalTensor<int8_t> cntBytes = countBuf_.Get<int8_t>();
    LocalTensor<CountT> cntLocal = countBuf_.Get<CountT>();
    int64_t totalCount = 0;
    uint64_t pos = nStart;
    bool hasPrev = false;

    while (pos < nEnd) {
        const uint64_t remain = nEnd - pos;
        const uint32_t curCnt = (remain > COUNT_TILE_ELEMS) ? COUNT_TILE_ELEMS : static_cast<uint32_t>(remain);
        if (hasPrev) {
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        }
        CopyGmToUbBytes(
            countPtr_ + pos * static_cast<uint64_t>(sizeof(CountT)),
            1U,
            static_cast<uint64_t>(curCnt) * static_cast<uint64_t>(sizeof(CountT)),
            0ULL,
            cntBytes);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t i = 0U; i < curCnt; ++i) {
            totalCount += static_cast<int64_t>(cntLocal.GetValue(i));
        }
        pos += static_cast<uint64_t>(curCnt);
        if (pos < nEnd) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            hasPrev = true;
        }
    }
    return totalCount;
}

template <typename T, typename CountT>
__aicore__ inline void SyncBatchNormGatherStats<T, CountT>::AccumulateNRows(
    uint64_t nStart, uint64_t nEnd, uint64_t cGlobalOffset, uint32_t curC, uint32_t ubRowElems,
    const LocalTensor<float>& sumAcc, const LocalTensor<float>& sqAcc)
{
    Duplicate(sumAcc, 0.0f, ubRowElems);
    Duplicate(sqAcc, 0.0f, ubRowElems);
    PipeBarrier<PIPE_V>();

    if (nStart >= nEnd) {
        return;
    }

    const uint64_t rowBytes = static_cast<uint64_t>(curC) * static_cast<uint64_t>(sizeof(T));
    const uint64_t gmGapBytes = (tiling_->cLen - static_cast<uint64_t>(curC)) * static_cast<uint64_t>(sizeof(T));
    LocalTensor<int8_t> sumInBytes = sumInBuf_.Get<int8_t>();
    LocalTensor<int8_t> sqInBytes = sqInBuf_.Get<int8_t>();

    uint64_t nPos = nStart;
    bool hasPrevIter = false;
    while (nPos < nEnd) {
        const uint64_t remainN = nEnd - nPos;
        const uint32_t curN = (remainN > static_cast<uint64_t>(nFactor_))
                                  ? nFactor_
                                  : static_cast<uint32_t>(remainN);
        const uint64_t gmElemOff = nPos * tiling_->cLen + cGlobalOffset;
        const uint64_t gmByteOff = gmElemOff * static_cast<uint64_t>(sizeof(T));

        if (hasPrevIter) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        CopyGmToUbBytes(sumPtr_ + gmByteOff, curN, rowBytes, gmGapBytes, sumInBytes);
        CopyGmToUbBytes(sqSumPtr_ + gmByteOff, curN, rowBytes, gmGapBytes, sqInBytes);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        const uint32_t matElems = curN * ubRowElems;
        if constexpr (sizeof(T) == 4U) {
            LocalTensor<float> sumMat = sumInBuf_.Get<float>();
            LocalTensor<float> sqMat = sqInBuf_.Get<float>();
            if (quantizeFp16_) {
                LocalTensor<half> q16Mat = matAuxBuf_.Get<half>();
                QuantizeFp16InPlace(sumMat, q16Mat, matElems);
                QuantizeFp16InPlace(sqMat, q16Mat, matElems);
            }
            FoldRowsInPlace(sumMat, curN, ubRowElems);
            Add(sumAcc, sumAcc, sumMat[0], ubRowElems);
            FoldRowsInPlace(sqMat, curN, ubRowElems);
            Add(sqAcc, sqAcc, sqMat[0], ubRowElems);
            PipeBarrier<PIPE_V>();
        } else {
            LocalTensor<half> sumHalf = sumInBuf_.Get<half>();
            LocalTensor<half> sqHalf = sqInBuf_.Get<half>();
            LocalTensor<float> fp32Mat = matAuxBuf_.Get<float>();

            Cast(fp32Mat, sumHalf, RoundMode::CAST_NONE, matElems);
            PipeBarrier<PIPE_V>();
            FoldRowsInPlace(fp32Mat, curN, ubRowElems);
            Add(sumAcc, sumAcc, fp32Mat[0], ubRowElems);
            PipeBarrier<PIPE_V>();

            Cast(fp32Mat, sqHalf, RoundMode::CAST_NONE, matElems);
            PipeBarrier<PIPE_V>();
            FoldRowsInPlace(fp32Mat, curN, ubRowElems);
            Add(sqAcc, sqAcc, fp32Mat[0], ubRowElems);
            PipeBarrier<PIPE_V>();
        }

        nPos += static_cast<uint64_t>(curN);
        if (nPos < nEnd) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            hasPrevIter = true;
        }
    }
}

template <typename T, typename CountT>
__aicore__ inline void SyncBatchNormGatherStats<T, CountT>::ComputeStatsAndFormatOutputs(
    const LocalTensor<float>& sumFp32, const LocalTensor<float>& sqFp32,
    const LocalTensor<float>& meanFp32, const LocalTensor<float>& varFp32,
    const LocalTensor<float>& tmp1, const LocalTensor<float>& tmp2,
    const LocalTensor<float>& tmp3, const LocalTensor<float>& tmp4,
    const LocalTensor<float>& tmp5, const LocalTensor<half>& q16Tmp,
    const LocalTensor<T>& outBatchMean, const LocalTensor<T>& outBatchInvstd,
    const LocalTensor<float>& outNewMean, const LocalTensor<float>& outNewVar,
    int64_t totalCount, uint32_t calcLen) const
{
    const float countF = static_cast<float>(totalCount);
    const float momHi = tiling_->momentum;
    const float momLo = tiling_->momLo;
    const float oneMinusMomHi = tiling_->oneMinusMom;
    const float eps = tiling_->eps;

    // 1. 0-ULP 精确 IEEE FP32 除法: batch_mean = sum / count, sq_mean = sq_sum / count
    if (totalCount == 0) {
        Duplicate(tmp2, countF, calcLen);
        PipeBarrier<PIPE_V>();
        Div(sumFp32, sumFp32, tmp2, calcLen);
        Div(sqFp32, sqFp32, tmp2, calcLen);
        PipeBarrier<PIPE_V>();
    } else if (totalCount > 0 && ((totalCount & (totalCount - 1)) == 0)) {
        // 2 的幂次：倒数为精确指数移位，Muls 即 0-ULP 精确
        const float invCount = 1.0f / countF;
        Muls(sumFp32, sumFp32, invCount, calcLen);
        Muls(sqFp32, sqFp32, invCount, calcLen);
        PipeBarrier<PIPE_V>();
    } else {
        const float invCount = 1.0f / countF;
        float nHi = 0.0f;
        float nLo = 0.0f;
        SplitScalarF32(countF, nHi, nLo);
        ExactScalarDivFp32InPlace(sumFp32, countF, invCount, nHi, nLo,
                                  tmp1, tmp2, tmp3, tmp4, tmp5, outNewMean, q16Tmp, calcLen);
        ExactScalarDivFp32InPlace(sqFp32, countF, invCount, nHi, nLo,
                                  tmp1, tmp2, tmp3, tmp4, tmp5, outNewMean, q16Tmp, calcLen);
    }

    // 2. batch_var = sq_mean - batch_mean^2 (存入 sqFp32)
    Mul(tmp1, sumFp32, sumFp32, calcLen);
    PipeBarrier<PIPE_V>();
    Sub(sqFp32, sqFp32, tmp1, calcLen);
    PipeBarrier<PIPE_V>();

    // 3. batch_invstd = float32(1.0) / float32(sqrt(batch_var + eps))
    //    两步独立 0-ULP Dekker 残差修正：先精确收敛 s = sqrt(var_eps)，再精确收敛 y = 1.0 / s，
    //    严格匹配 reference.py 的两步 FP32 舍入语义，彻底消除 FP16 半值中点翻转
    Adds(tmp1, sqFp32, eps, calcLen);
    PipeBarrier<PIPE_V>();
    // 3a. 精确 s = sqrt(var_eps) -> 存入 tmp2
    Sqrt(tmp2, tmp1, calcLen);
    Duplicate(tmp3, 1.0f, calcLen);
    PipeBarrier<PIPE_V>();
    Div(tmp3, tmp3, tmp2, calcLen);
    PipeBarrier<PIPE_V>();
    // TwoProdSelf(s0=tmp2) -> pHi=tmp4, pLo=tmp5, aHi=outNewMean, aLo=outNewVar
    Mul(tmp4, tmp2, tmp2, calcLen);
    Muls(outNewMean, tmp2, 4097.0f, calcLen);
    PipeBarrier<PIPE_V>();
    Sub(outNewVar, outNewMean, tmp2, calcLen);
    PipeBarrier<PIPE_V>();
    Sub(outNewMean, outNewMean, outNewVar, calcLen);
    PipeBarrier<PIPE_V>();
    Sub(outNewVar, tmp2, outNewMean, calcLen);
    PipeBarrier<PIPE_V>();
    Mul(tmp5, outNewMean, outNewMean, calcLen);
    PipeBarrier<PIPE_V>();
    Mul(outNewMean, outNewMean, outNewVar, calcLen);
    Sub(tmp5, tmp5, tmp4, calcLen);
    PipeBarrier<PIPE_V>();
    Muls(outNewMean, outNewMean, 2.0f, calcLen);
    PipeBarrier<PIPE_V>();
    Add(tmp5, tmp5, outNewMean, calcLen);
    Mul(outNewVar, outNewVar, outNewVar, calcLen);
    PipeBarrier<PIPE_V>();
    Add(tmp5, tmp5, outNewVar, calcLen);
    PipeBarrier<PIPE_V>();
    // sRem = (var_eps - pHi) - pLo -> tmp4; sDelta = 0.5 * sRem * invS0 -> tmp4; s1 = s0 + sDelta -> tmp5
    Sub(tmp4, tmp1, tmp4, calcLen);
    PipeBarrier<PIPE_V>();
    Sub(tmp4, tmp4, tmp5, calcLen);
    PipeBarrier<PIPE_V>();
    Muls(tmp4, tmp4, 0.5f, calcLen);
    PipeBarrier<PIPE_V>();
    Mul(tmp4, tmp4, tmp3, calcLen);
    PipeBarrier<PIPE_V>();
    Add(tmp5, tmp2, tmp4, calcLen);
    Abs(outNewMean, tmp4, calcLen);
    Abs(outNewVar, tmp2, calcLen);
    PipeBarrier<PIPE_V>();
    Muls(outNewVar, outNewVar, 0.01f, calcLen);
    PipeBarrier<PIPE_V>();
    Sub(outNewMean, outNewMean, outNewVar, calcLen);
    PipeBarrier<PIPE_V>();
    SelectIfLessScalar(tmp2, outNewMean, 0.0f, tmp5, tmp2, q16Tmp, calcLen);

    // 3b. 精确 y = 1.0f / s (s 在 tmp2) -> 存入 tmp1
    Duplicate(tmp1, 1.0f, calcLen);
    PipeBarrier<PIPE_V>();
    Div(tmp1, tmp1, tmp2, calcLen);
    PipeBarrier<PIPE_V>();
    // TwoProdVec(y0=tmp1, s=tmp2): pHi=tmp3, yHi=tmp4, yLo=tmp5, sHi=outNewMean, sLo=outNewVar, pLo=tmp2 (s 复用)
    Mul(tmp3, tmp1, tmp2, calcLen);
    Muls(tmp4, tmp1, 4097.0f, calcLen);
    Muls(outNewMean, tmp2, 4097.0f, calcLen);
    PipeBarrier<PIPE_V>();
    Sub(tmp5, tmp4, tmp1, calcLen);
    Sub(outNewVar, outNewMean, tmp2, calcLen);
    PipeBarrier<PIPE_V>();
    Sub(tmp4, tmp4, tmp5, calcLen);
    Sub(outNewMean, outNewMean, outNewVar, calcLen);
    PipeBarrier<PIPE_V>();
    Sub(tmp5, tmp1, tmp4, calcLen);
    Sub(outNewVar, tmp2, outNewMean, calcLen);
    PipeBarrier<PIPE_V>();
    // pLo -> tmp2 = ((yHi * sHi - pHi) + yHi * sLo + yLo * sHi) + yLo * sLo
    Mul(tmp2, tmp4, outNewMean, calcLen);
    PipeBarrier<PIPE_V>();
    Mul(tmp4, tmp4, outNewVar, calcLen);
    Sub(tmp2, tmp2, tmp3, calcLen);
    PipeBarrier<PIPE_V>();
    Add(tmp2, tmp2, tmp4, calcLen);
    Mul(outNewMean, tmp5, outNewMean, calcLen);
    PipeBarrier<PIPE_V>();
    Add(tmp2, tmp2, outNewMean, calcLen);
    Mul(tmp5, tmp5, outNewVar, calcLen);
    PipeBarrier<PIPE_V>();
    Add(tmp2, tmp2, tmp5, calcLen);
    PipeBarrier<PIPE_V>();
    // yRem = (1.0 - pHi) - pLo -> tmp3; y1 = y0 + yRem * y0 -> tmp4; |yRem| < 0.01f -> tmp5
    Muls(tmp3, tmp3, -1.0f, calcLen);
    PipeBarrier<PIPE_V>();
    Adds(tmp3, tmp3, 1.0f, calcLen);
    PipeBarrier<PIPE_V>();
    Sub(tmp3, tmp3, tmp2, calcLen);
    PipeBarrier<PIPE_V>();
    Abs(tmp5, tmp3, calcLen);
    Mul(tmp4, tmp3, tmp1, calcLen);
    PipeBarrier<PIPE_V>();
    Add(tmp4, tmp1, tmp4, calcLen);
    PipeBarrier<PIPE_V>();
    SelectIfLessScalar(tmp1, tmp5, 0.01f, tmp4, tmp1, q16Tmp, calcLen);

    // 4. 写出 batch_mean (sumFp32) 与 batch_invstd (tmp1)
    if constexpr (sizeof(T) == 2U) {
        Cast(outBatchMean, sumFp32, RoundMode::CAST_RINT, calcLen);
        Cast(outBatchInvstd, tmp1, RoundMode::CAST_RINT, calcLen);
        PipeBarrier<PIPE_V>();
    } else {
        if (quantizeFp16_) {
            Cast(q16Tmp, sumFp32, RoundMode::CAST_RINT, calcLen);
            PipeBarrier<PIPE_V>();
            Cast(outBatchMean, q16Tmp, RoundMode::CAST_NONE, calcLen);
            PipeBarrier<PIPE_V>();

            Cast(q16Tmp, tmp1, RoundMode::CAST_RINT, calcLen);
            PipeBarrier<PIPE_V>();
            Cast(outBatchInvstd, q16Tmp, RoundMode::CAST_NONE, calcLen);
            PipeBarrier<PIPE_V>();
        } else {
            Adds(outBatchMean, sumFp32, 0.0f, calcLen);
            Adds(outBatchInvstd, tmp1, 0.0f, calcLen);
            PipeBarrier<PIPE_V>();
        }
    }

    // 5. new_mean = float32(1.0 - mom64) * mean + float32(mom64) * batch_mean (恒为 float32 输出)
    Muls(tmp1, meanFp32, oneMinusMomHi, calcLen);
    Muls(tmp2, sumFp32, momHi, calcLen);
    PipeBarrier<PIPE_V>();
    Add(outNewMean, tmp1, tmp2, calcLen);
    PipeBarrier<PIPE_V>();
    if (quantizeFp16_) {
        QuantizeFp16InPlace(outNewMean, q16Tmp, calcLen);
    }

    // 6. new_variance = float32((n/(n-1)) * mom64 * float64(batch_var) + (1.0 - mom64) * float64(variance))
    //    纯 FP32 双浮点（48-bit 精度）精确对齐 reference.py 的 FP64 表达式；sumFp32/meanFp32 此处已释放可作暂存
    if (totalCount == 1) {
        const float invUnbias = clampCountOne_ ? 1.0f : MakePosInf();
        Muls(tmp1, varFp32, oneMinusMomHi, calcLen);
        Muls(tmp2, sqFp32, invUnbias, calcLen);
        PipeBarrier<PIPE_V>();
        Muls(tmp2, tmp2, momHi, calcLen);
        PipeBarrier<PIPE_V>();
        Add(outNewVar, tmp1, tmp2, calcLen);
        PipeBarrier<PIPE_V>();
    } else {
        // 标量双浮点计算 c1 = (1 + 1/(n-1)) * (momHi, momLo) (若 clampCountOne_ 且 totalCount <= 1 则 u = 1)
        float uHi = 1.0f;
        float uLo = 0.0f;
        if (!clampCountOne_ || totalCount > 1) {
            const int64_t denom = totalCount - 1;
            const float dHi = static_cast<float>(denom);
            float dLo = 0.0f;
            if (denom > -9007199254740992LL && denom < 9007199254740992LL) {
                dLo = static_cast<float>(denom - static_cast<int64_t>(dHi));
            }
            float rHi = 1.0f / dHi;
            float rpHi = 0.0f;
            float rpLo = 0.0f;
            TwoProdScalarF32(rHi, dHi, rpHi, rpLo);
            const float rRem = ((1.0f - rpHi) - rpLo) - rHi * dLo;
            float rLo = rRem * rHi;
            QuickTwoSumScalarF32(rHi, rLo, rHi, rLo);
            TwoSumScalarF32(1.0f, rHi, uHi, uLo);
            uLo += rLo;
            QuickTwoSumScalarF32(uHi, uLo, uHi, uLo);
        }
        float c1Hi = 0.0f;
        float c1Lo = 0.0f;
        TwoProdScalarF32(uHi, momHi, c1Hi, c1Lo);
        c1Lo += uHi * momLo + uLo * momHi;
        QuickTwoSumScalarF32(c1Hi, c1Lo, c1Hi, c1Lo);

        float c1Hi_hi = 0.0f;
        float c1Hi_lo = 0.0f;
        SplitScalarF32(c1Hi, c1Hi_hi, c1Hi_lo);

        // t1 = (c1Hi, c1Lo) * batch_var -> (t1Hi=tmp1, t1Lo=tmp2) (精确对齐 reference.py FP64 Term 1)
        TwoProdScalarVecF32(sqFp32, c1Hi, c1Hi_hi, c1Hi_lo, tmp1, tmp2, tmp5, sumFp32, meanFp32, calcLen);
        Muls(tmp5, sqFp32, c1Lo, calcLen);
        PipeBarrier<PIPE_V>();
        Add(tmp2, tmp2, tmp5, calcLen);
        PipeBarrier<PIPE_V>();

        // t2 = float32(1.0 - mom64) * variance -> tmp3 (精确对齐 CANN 9.1.0 NumPy 1.26 reference.py 与 TBE FP32 Term 2)
        Muls(tmp3, varFp32, oneMinusMomHi, calcLen);
        PipeBarrier<PIPE_V>();

        // TwoSum(t1Hi=tmp1, t2=tmp3) -> sHi=outNewVar (兼作 inf/NaN 回退值), sLo=tmp5; nv = sHi + (sLo + t1Lo)
        Add(outNewVar, tmp1, tmp3, calcLen);
        PipeBarrier<PIPE_V>();
        Sub(sumFp32, outNewVar, tmp1, calcLen);
        PipeBarrier<PIPE_V>();
        Sub(meanFp32, outNewVar, sumFp32, calcLen);
        PipeBarrier<PIPE_V>();
        Sub(sumFp32, tmp3, sumFp32, calcLen);
        Sub(meanFp32, tmp1, meanFp32, calcLen);
        PipeBarrier<PIPE_V>();
        Add(tmp5, meanFp32, sumFp32, calcLen);
        PipeBarrier<PIPE_V>();
        Add(tmp5, tmp5, tmp2, calcLen);
        PipeBarrier<PIPE_V>();
        Add(sumFp32, outNewVar, tmp5, calcLen);
        PipeBarrier<PIPE_V>();
        Abs(meanFp32, sumFp32, calcLen);
        PipeBarrier<PIPE_V>();
        SelectIfLessScalar(outNewVar, meanFp32, 1.0e34f, sumFp32, outNewVar, q16Tmp, calcLen);
    }
    if (quantizeFp16_) {
        QuantizeFp16InPlace(outNewVar, q16Tmp, calcLen);
    }
}

template <typename T, typename CountT>
__aicore__ inline void SyncBatchNormGatherStats<T, CountT>::ProcessSingleRankFast()
{
    const uint64_t cBase = static_cast<uint64_t>(blockIdx_) * tiling_->cPerCore;
    const uint64_t myC = (blockIdx_ + 1U == tiling_->cBlocks) ? tiling_->cLastCore : tiling_->cPerCore;
    if (myC == 0ULL) {
        return;
    }

    // 一次性搬入标量 sample_count[0]
    const int64_t totalCount = SumSampleCountRange(0ULL, 1ULL);

    LocalTensor<float> calcAll = r1CalcBuf_.Get<float>();
    LocalTensor<float> sumFp32 = calcAll[0];
    LocalTensor<float> sqFp32 = calcAll[cFactor_];
    LocalTensor<float> meanFp32 = calcAll[2U * cFactor_];
    LocalTensor<float> varFp32 = calcAll[3U * cFactor_];
    LocalTensor<float> tmp1 = calcAll[4U * cFactor_];
    LocalTensor<float> tmp2 = calcAll[5U * cFactor_];
    LocalTensor<float> tmp3 = calcAll[6U * cFactor_];
    LocalTensor<float> tmp4 = calcAll[7U * cFactor_];
    LocalTensor<float> tmp5 = calcAll[8U * cFactor_];
    LocalTensor<half> q16Tmp = calcAll[9U * cFactor_].template ReinterpretCast<half>();

    const uint32_t outElemStride = cFactor_;
    const uint32_t outFloatBaseBytes = 2U * cFactor_ * static_cast<uint32_t>(sizeof(T));

    uint64_t cOff = 0ULL;
    while (cOff < myC) {
        const uint64_t remainC = myC - cOff;
        const uint32_t curC = (remainC > static_cast<uint64_t>(cFactor_))
                                  ? cFactor_
                                  : static_cast<uint32_t>(remainC);
        const uint32_t calcLen = AlignUpElems32B(curC, static_cast<uint32_t>(sizeof(T)));
        const uint64_t gOff = cBase + cOff;
        const uint64_t inByteOff = gOff * static_cast<uint64_t>(sizeof(T));
        const uint64_t inRowBytes = static_cast<uint64_t>(curC) * static_cast<uint64_t>(sizeof(T));
        const uint64_t outFp32ByteOff = gOff * 4ULL;
        const uint64_t outFp32RowBytes = static_cast<uint64_t>(curC) * 4ULL;

        // CopyIn -> VECIN 队列
        LocalTensor<T> inLocal = r1InQue_.AllocTensor<T>();
        CopyGmToUbBytes(sumPtr_ + inByteOff, 1U, inRowBytes, 0ULL,
                        inLocal[0].template ReinterpretCast<int8_t>());
        CopyGmToUbBytes(sqSumPtr_ + inByteOff, 1U, inRowBytes, 0ULL,
                        inLocal[cFactor_].template ReinterpretCast<int8_t>());
        CopyGmToUbBytes(meanPtr_ + inByteOff, 1U, inRowBytes, 0ULL,
                        inLocal[2U * cFactor_].template ReinterpretCast<int8_t>());
        CopyGmToUbBytes(varPtr_ + inByteOff, 1U, inRowBytes, 0ULL,
                        inLocal[3U * cFactor_].template ReinterpretCast<int8_t>());
        r1InQue_.EnQue(inLocal);

        // Compute
        LocalTensor<T> inReady = r1InQue_.DeQue<T>();
        if constexpr (sizeof(T) == 2U) {
            Cast(sumFp32, inReady[0], RoundMode::CAST_NONE, calcLen);
            Cast(sqFp32, inReady[cFactor_], RoundMode::CAST_NONE, calcLen);
            Cast(meanFp32, inReady[2U * cFactor_], RoundMode::CAST_NONE, calcLen);
            Cast(varFp32, inReady[3U * cFactor_], RoundMode::CAST_NONE, calcLen);
            PipeBarrier<PIPE_V>();
        } else {
            if (quantizeFp16_) {
                Cast(q16Tmp, inReady[0], RoundMode::CAST_RINT, calcLen);
                PipeBarrier<PIPE_V>();
                Cast(sumFp32, q16Tmp, RoundMode::CAST_NONE, calcLen);
                PipeBarrier<PIPE_V>();

                Cast(q16Tmp, inReady[cFactor_], RoundMode::CAST_RINT, calcLen);
                PipeBarrier<PIPE_V>();
                Cast(sqFp32, q16Tmp, RoundMode::CAST_NONE, calcLen);
                PipeBarrier<PIPE_V>();

                Cast(q16Tmp, inReady[2U * cFactor_], RoundMode::CAST_RINT, calcLen);
                PipeBarrier<PIPE_V>();
                Cast(meanFp32, q16Tmp, RoundMode::CAST_NONE, calcLen);
                PipeBarrier<PIPE_V>();

                Cast(q16Tmp, inReady[3U * cFactor_], RoundMode::CAST_RINT, calcLen);
                PipeBarrier<PIPE_V>();
                Cast(varFp32, q16Tmp, RoundMode::CAST_NONE, calcLen);
                PipeBarrier<PIPE_V>();
            } else {
                Adds(sumFp32, inReady[0], 0.0f, calcLen);
                Adds(sqFp32, inReady[cFactor_], 0.0f, calcLen);
                Adds(meanFp32, inReady[2U * cFactor_], 0.0f, calcLen);
                Adds(varFp32, inReady[3U * cFactor_], 0.0f, calcLen);
                PipeBarrier<PIPE_V>();
            }
        }
        r1InQue_.FreeTensor(inReady);

        LocalTensor<int8_t> outRaw = r1OutQue_.AllocTensor<int8_t>();
        LocalTensor<T> outBatchMean = outRaw[0].template ReinterpretCast<T>();
        LocalTensor<T> outBatchInvstd = outRaw[outElemStride * static_cast<uint32_t>(sizeof(T))].template ReinterpretCast<T>();
        LocalTensor<float> outNewMean = outRaw[outFloatBaseBytes].template ReinterpretCast<float>();
        LocalTensor<float> outNewVar = outRaw[outFloatBaseBytes + cFactor_ * 4U].template ReinterpretCast<float>();

        ComputeStatsAndFormatOutputs(
            sumFp32, sqFp32, meanFp32, varFp32, tmp1, tmp2, tmp3, tmp4, tmp5, q16Tmp,
            outBatchMean, outBatchInvstd, outNewMean, outNewVar,
            totalCount, calcLen);
        r1OutQue_.EnQue(outRaw);

        // CopyOut <- VECOUT 队列
        LocalTensor<int8_t> outReady = r1OutQue_.DeQue<int8_t>();
        CopyUbToGmBytes(batchMeanPtr_ + inByteOff, 1U, inRowBytes, 0ULL, outReady[0]);
        CopyUbToGmBytes(batchInvstdPtr_ + inByteOff, 1U, inRowBytes, 0ULL,
                        outReady[outElemStride * static_cast<uint32_t>(sizeof(T))]);
        CopyUbToGmBytes(newMeanPtr_ + outFp32ByteOff, 1U, outFp32RowBytes, 0ULL, outReady[outFloatBaseBytes]);
        CopyUbToGmBytes(newVarPtr_ + outFp32ByteOff, 1U, outFp32RowBytes, 0ULL,
                        outReady[outFloatBaseBytes + cFactor_ * 4U]);
        r1OutQue_.FreeTensor(outReady);

        cOff += static_cast<uint64_t>(curC);
    }
}

template <typename T, typename CountT>
__aicore__ inline void SyncBatchNormGatherStats<T, CountT>::ProcessMultiRankCSplit()
{
    const uint64_t cBase = static_cast<uint64_t>(blockIdx_) * tiling_->cPerCore;
    const uint64_t myC = (blockIdx_ + 1U == tiling_->cBlocks) ? tiling_->cLastCore : tiling_->cPerCore;
    if (myC == 0ULL) {
        return;
    }

    const int64_t totalCount = SumSampleCountRange(0ULL, tiling_->nLen);

    // 切分 vec1dBuf_ 全部 32B/64B 对齐子段
    LocalTensor<int8_t> vecBase = vec1dBuf_.Get<int8_t>();
    const uint32_t cF = cFactor_;
    const uint32_t tBytes = static_cast<uint32_t>(sizeof(T));
    uint32_t off = 0U;
    LocalTensor<float> sumAcc = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<float> sqAcc = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<int8_t> meanInBytes = vecBase[off];
    LocalTensor<T> meanIn = vecBase[off].template ReinterpretCast<T>();
    off += cF * tBytes;
    LocalTensor<int8_t> varInBytes = vecBase[off];
    LocalTensor<T> varIn = vecBase[off].template ReinterpretCast<T>();
    off += cF * tBytes;
    LocalTensor<float> meanFp32 = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<float> varFp32 = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<float> tmp1 = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<float> tmp2 = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<float> tmp3 = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<float> tmp4 = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<float> tmp5 = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<int8_t> outBatchMeanBytes = vecBase[off];
    LocalTensor<T> outBatchMean = vecBase[off].template ReinterpretCast<T>();
    off += cF * tBytes;
    LocalTensor<int8_t> outBatchInvstdBytes = vecBase[off];
    LocalTensor<T> outBatchInvstd = vecBase[off].template ReinterpretCast<T>();
    off += cF * tBytes;
    LocalTensor<int8_t> outNewMeanBytes = vecBase[off];
    LocalTensor<float> outNewMean = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<int8_t> outNewVarBytes = vecBase[off];
    LocalTensor<float> outNewVar = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<half> q16Tmp = vecBase[off].template ReinterpretCast<half>();

    uint64_t cOff = 0ULL;
    bool hasPrevTile = false;
    while (cOff < myC) {
        const uint64_t remainC = myC - cOff;
        const uint32_t curC = (remainC > static_cast<uint64_t>(cF)) ? cF : static_cast<uint32_t>(remainC);
        const uint32_t ubRowElems = AlignUpElems32B(curC, tBytes);
        const uint64_t gOff = cBase + cOff;
        const uint64_t inByteOff = gOff * static_cast<uint64_t>(tBytes);
        const uint64_t inRowBytes = static_cast<uint64_t>(curC) * static_cast<uint64_t>(tBytes);
        const uint64_t outFp32ByteOff = gOff * 4ULL;
        const uint64_t outFp32RowBytes = static_cast<uint64_t>(curC) * 4ULL;

        if (hasPrevTile) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }

        // 1. 沿 N 轴分块归约到 sumAcc / sqAcc
        AccumulateNRows(0ULL, tiling_->nLen, gOff, curC, ubRowElems, sumAcc, sqAcc);

        // 2. 搬入当前块 running mean / variance
        if (hasPrevTile) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        }
        CopyGmToUbBytes(meanPtr_ + inByteOff, 1U, inRowBytes, 0ULL, meanInBytes);
        CopyGmToUbBytes(varPtr_ + inByteOff, 1U, inRowBytes, 0ULL, varInBytes);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

        if constexpr (sizeof(T) == 2U) {
            Cast(meanFp32, meanIn, RoundMode::CAST_NONE, ubRowElems);
            Cast(varFp32, varIn, RoundMode::CAST_NONE, ubRowElems);
            PipeBarrier<PIPE_V>();
        } else {
            if (quantizeFp16_) {
                Cast(q16Tmp, meanIn, RoundMode::CAST_RINT, ubRowElems);
                PipeBarrier<PIPE_V>();
                Cast(meanFp32, q16Tmp, RoundMode::CAST_NONE, ubRowElems);
                PipeBarrier<PIPE_V>();

                Cast(q16Tmp, varIn, RoundMode::CAST_RINT, ubRowElems);
                PipeBarrier<PIPE_V>();
                Cast(varFp32, q16Tmp, RoundMode::CAST_NONE, ubRowElems);
                PipeBarrier<PIPE_V>();
            } else {
                Adds(meanFp32, meanIn, 0.0f, ubRowElems);
                Adds(varFp32, varIn, 0.0f, ubRowElems);
                PipeBarrier<PIPE_V>();
            }
        }
        if (cOff + static_cast<uint64_t>(curC) < myC) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        }

        // 3. 计算 4 路统计量输出
        ComputeStatsAndFormatOutputs(
            sumAcc, sqAcc, meanFp32, varFp32, tmp1, tmp2, tmp3, tmp4, tmp5, q16Tmp,
            outBatchMean, outBatchInvstd, outNewMean, outNewVar,
            totalCount, ubRowElems);

        // 4. 写出 4 路输出到 GM
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        CopyUbToGmBytes(batchMeanPtr_ + inByteOff, 1U, inRowBytes, 0ULL, outBatchMeanBytes);
        CopyUbToGmBytes(batchInvstdPtr_ + inByteOff, 1U, inRowBytes, 0ULL, outBatchInvstdBytes);
        CopyUbToGmBytes(newMeanPtr_ + outFp32ByteOff, 1U, outFp32RowBytes, 0ULL, outNewMeanBytes);
        CopyUbToGmBytes(newVarPtr_ + outFp32ByteOff, 1U, outFp32RowBytes, 0ULL, outNewVarBytes);

        cOff += static_cast<uint64_t>(curC);
        if (cOff < myC) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            hasPrevTile = true;
        }
    }
}

template <typename T, typename CountT>
__aicore__ inline void SyncBatchNormGatherStats<T, CountT>::ProcessLargeNGroupReduce()
{
    const uint32_t groupR = tiling_->groupR;
    const uint32_t cBlkIdx = blockIdx_ / groupR;
    const uint32_t gIdx = blockIdx_ % groupR;

    const uint64_t cBase = static_cast<uint64_t>(cBlkIdx) * tiling_->cPerCore;
    const uint64_t myC = (cBlkIdx + 1U == tiling_->cBlocks) ? tiling_->cLastCore : tiling_->cPerCore;

    const uint64_t nPerGroup = (tiling_->nLen + static_cast<uint64_t>(groupR) - 1ULL) / static_cast<uint64_t>(groupR);
    const uint64_t nStart = static_cast<uint64_t>(gIdx) * nPerGroup;
    const uint64_t nEnd = (nStart + nPerGroup > tiling_->nLen) ? tiling_->nLen : (nStart + nPerGroup);

    const uint64_t slotBytes = static_cast<uint64_t>(tiling_->wsSlotBytes);
    const uint64_t cSlotBytes = (slotBytes - 64ULL) / 2ULL;
    const uint64_t myWsBase = static_cast<uint64_t>(blockIdx_) * slotBytes;

    // 切分 vec1dBuf_
    LocalTensor<int8_t> vecBase = vec1dBuf_.Get<int8_t>();
    const uint32_t cF = cFactor_;
    const uint32_t tBytes = static_cast<uint32_t>(sizeof(T));
    uint32_t off = 0U;
    LocalTensor<int8_t> sumAccBytes = vecBase[off];
    LocalTensor<float> sumAcc = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<int8_t> sqAccBytes = vecBase[off];
    LocalTensor<float> sqAcc = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<int8_t> meanInBytes = vecBase[off];
    LocalTensor<T> meanIn = vecBase[off].template ReinterpretCast<T>();
    off += cF * tBytes;
    LocalTensor<int8_t> varInBytes = vecBase[off];
    LocalTensor<T> varIn = vecBase[off].template ReinterpretCast<T>();
    off += cF * tBytes;
    LocalTensor<float> meanFp32 = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<float> varFp32 = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<int8_t> tmp1Bytes = vecBase[off];
    LocalTensor<float> tmp1 = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<int8_t> tmp2Bytes = vecBase[off];
    LocalTensor<float> tmp2 = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<float> tmp3 = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<float> tmp4 = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<float> tmp5 = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<int8_t> outBatchMeanBytes = vecBase[off];
    LocalTensor<T> outBatchMean = vecBase[off].template ReinterpretCast<T>();
    off += cF * tBytes;
    LocalTensor<int8_t> outBatchInvstdBytes = vecBase[off];
    LocalTensor<T> outBatchInvstd = vecBase[off].template ReinterpretCast<T>();
    off += cF * tBytes;
    LocalTensor<int8_t> outNewMeanBytes = vecBase[off];
    LocalTensor<float> outNewMean = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<int8_t> outNewVarBytes = vecBase[off];
    LocalTensor<float> outNewVar = vecBase[off].template ReinterpretCast<float>();
    off += cF * 4U;
    LocalTensor<half> q16Tmp = vecBase[off].template ReinterpretCast<half>();

    // ========== Phase 1: 所有核计算各自 (cBlkIdx, gIdx) 局部和并写回 workspace ==========
    const int64_t partialCount = SumSampleCountRange(nStart, nEnd);
    {
        // 通过 UB DataCopy 写 32B partialCount 到 workspace，规避标量写 GM 一致性风险
        LocalTensor<int64_t> cntStage = countBuf_.Get<int64_t>();
        cntStage.SetValue(0, partialCount);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        CopyUbToGmBytes(wsPtr_ + myWsBase + 2ULL * cSlotBytes, 1U, 32ULL, 0ULL, countBuf_.Get<int8_t>());
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }

    uint64_t cOff = 0ULL;
    bool hasPrevTile = false;
    while (cOff < myC) {
        const uint64_t remainC = myC - cOff;
        const uint32_t curC = (remainC > static_cast<uint64_t>(cF)) ? cF : static_cast<uint32_t>(remainC);
        const uint32_t ubRowElems = AlignUpElems32B(curC, tBytes);
        const uint64_t wsWriteBytes = static_cast<uint64_t>(ubRowElems) * 4ULL;

        if (hasPrevTile) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        AccumulateNRows(nStart, nEnd, cBase + cOff, curC, ubRowElems, sumAcc, sqAcc);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        CopyUbToGmBytes(wsPtr_ + myWsBase + cOff * 4ULL, 1U, wsWriteBytes, 0ULL, sumAccBytes);
        CopyUbToGmBytes(wsPtr_ + myWsBase + cSlotBytes + cOff * 4ULL, 1U, wsWriteBytes, 0ULL, sqAccBytes);

        cOff += static_cast<uint64_t>(curC);
        if (cOff < myC) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            hasPrevTile = true;
        }
    }

    // 确保本核 MTE3 全部落盘至 GM 后再进入全核屏障
    SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);

    // ========== 全核同步屏障（每个核严格执行 1 次） ==========
    AscendC::SyncAll();

    // ========== Phase 2: 每组首核 (gIdx == 0) 归并全部 groupR 份局部和并写出最终结果 ==========
    if (gIdx != 0U || myC == 0ULL) {
        return;
    }

    int64_t totalCount = 0;
    {
        LocalTensor<int8_t> cntBytes = countBuf_.Get<int8_t>();
        LocalTensor<int64_t> cntLocal = countBuf_.Get<int64_t>();
        for (uint32_t g = 0U; g < groupR; ++g) {
            const uint64_t srcSlotBase = static_cast<uint64_t>(cBlkIdx * groupR + g) * slotBytes;
            if (g > 0U) {
                WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            }
            CopyGmToUbBytes(wsPtr_ + srcSlotBase + 2ULL * cSlotBytes, 1U, 32ULL, 0ULL, cntBytes);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            totalCount += cntLocal.GetValue(0);
            if (g + 1U < groupR) {
                SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            }
        }
    }

    cOff = 0ULL;
    hasPrevTile = false;
    while (cOff < myC) {
        const uint64_t remainC = myC - cOff;
        const uint32_t curC = (remainC > static_cast<uint64_t>(cF)) ? cF : static_cast<uint32_t>(remainC);
        const uint32_t ubRowElems = AlignUpElems32B(curC, tBytes);
        const uint64_t wsReadBytes = static_cast<uint64_t>(ubRowElems) * 4ULL;
        const uint64_t gOff = cBase + cOff;
        const uint64_t inByteOff = gOff * static_cast<uint64_t>(tBytes);
        const uint64_t inRowBytes = static_cast<uint64_t>(curC) * static_cast<uint64_t>(tBytes);
        const uint64_t outFp32ByteOff = gOff * 4ULL;
        const uint64_t outFp32RowBytes = static_cast<uint64_t>(curC) * 4ULL;

        if (hasPrevTile) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }

        Duplicate(sumAcc, 0.0f, ubRowElems);
        Duplicate(sqAcc, 0.0f, ubRowElems);
        PipeBarrier<PIPE_V>();

        for (uint32_t g = 0U; g < groupR; ++g) {
            const uint64_t srcSlotBase = static_cast<uint64_t>(cBlkIdx * groupR + g) * slotBytes;
            if (g > 0U) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            CopyGmToUbBytes(wsPtr_ + srcSlotBase + cOff * 4ULL, 1U, wsReadBytes, 0ULL, tmp1Bytes);
            CopyGmToUbBytes(wsPtr_ + srcSlotBase + cSlotBytes + cOff * 4ULL, 1U, wsReadBytes, 0ULL, tmp2Bytes);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            Add(sumAcc, sumAcc, tmp1, ubRowElems);
            Add(sqAcc, sqAcc, tmp2, ubRowElems);
            PipeBarrier<PIPE_V>();
            if (g + 1U < groupR) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
        }

        if (hasPrevTile) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        }
        CopyGmToUbBytes(meanPtr_ + inByteOff, 1U, inRowBytes, 0ULL, meanInBytes);
        CopyGmToUbBytes(varPtr_ + inByteOff, 1U, inRowBytes, 0ULL, varInBytes);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

        if constexpr (sizeof(T) == 2U) {
            Cast(meanFp32, meanIn, RoundMode::CAST_NONE, ubRowElems);
            Cast(varFp32, varIn, RoundMode::CAST_NONE, ubRowElems);
            PipeBarrier<PIPE_V>();
        } else {
            if (quantizeFp16_) {
                Cast(q16Tmp, meanIn, RoundMode::CAST_RINT, ubRowElems);
                PipeBarrier<PIPE_V>();
                Cast(meanFp32, q16Tmp, RoundMode::CAST_NONE, ubRowElems);
                PipeBarrier<PIPE_V>();

                Cast(q16Tmp, varIn, RoundMode::CAST_RINT, ubRowElems);
                PipeBarrier<PIPE_V>();
                Cast(varFp32, q16Tmp, RoundMode::CAST_NONE, ubRowElems);
                PipeBarrier<PIPE_V>();
            } else {
                Adds(meanFp32, meanIn, 0.0f, ubRowElems);
                Adds(varFp32, varIn, 0.0f, ubRowElems);
                PipeBarrier<PIPE_V>();
            }
        }
        if (cOff + static_cast<uint64_t>(curC) < myC) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        }

        ComputeStatsAndFormatOutputs(
            sumAcc, sqAcc, meanFp32, varFp32, tmp1, tmp2, tmp3, tmp4, tmp5, q16Tmp,
            outBatchMean, outBatchInvstd, outNewMean, outNewVar,
            totalCount, ubRowElems);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        CopyUbToGmBytes(batchMeanPtr_ + inByteOff, 1U, inRowBytes, 0ULL, outBatchMeanBytes);
        CopyUbToGmBytes(batchInvstdPtr_ + inByteOff, 1U, inRowBytes, 0ULL, outBatchInvstdBytes);
        CopyUbToGmBytes(newMeanPtr_ + outFp32ByteOff, 1U, outFp32RowBytes, 0ULL, outNewMeanBytes);
        CopyUbToGmBytes(newVarPtr_ + outFp32ByteOff, 1U, outFp32RowBytes, 0ULL, outNewVarBytes);

        cOff += static_cast<uint64_t>(curC);
        if (cOff < myC) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            hasPrevTile = true;
        }
    }
}

template <typename T, typename CountT>
__aicore__ inline void SyncBatchNormGatherStats<T, CountT>::Process()
{
    if (tiling_ == nullptr || tiling_->routeMode == ROUTE_EMPTY || tiling_->cLen == 0ULL) {
        return;
    }
    if (blockIdx_ >= tiling_->blockDim) {
        return;
    }

    switch (tiling_->routeMode) {
        case ROUTE_SINGLE_RANK_FAST:
            ProcessSingleRankFast();
            break;
        case ROUTE_MULTI_RANK_C_SPLIT:
            ProcessMultiRankCSplit();
            break;
        case ROUTE_LARGE_N_GROUP_REDUCE:
            ProcessLargeNGroupReduce();
            break;
        default:
            break;
    }
}

} // namespace NsSyncBatchNormGatherStats
#endif // SYNCBATCHNORMGATHERSTATS_H
