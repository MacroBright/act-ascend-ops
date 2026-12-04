/*!
 * \file layer_norm_v3.h
 * \brief LayerNormV3 算子 kernel 类定义（Ascend 910B3 四路分层路由 + Chan-Welford + 全路径 FP32 累加）
 */

#ifndef LAYERNORMV3_H
#define LAYERNORMV3_H

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "layer_norm_v3_tiling_data.h"
#include "layer_norm_v3_tiling_key.h"

namespace NsLayerNormV3 {

using namespace AscendC;

constexpr int32_t MAX_BUFFER_NUM = 2;
constexpr uint32_t MAX_PAD_BLOCK_COUNT = 4095U;
constexpr uint64_t MAX_DATACOPY_BLOCKS = 65535ULL;
constexpr uint32_t REDUCE_OUT_BYTES = 64U;
constexpr uint32_t MEAN_BUF_BYTES = 1024U;
constexpr uint64_t PARAM_SUBSET_SCRATCH_ELEMS = 1024ULL; // reduceTmpBuf_(4096B) / 4B

template <typename T, typename U, bool EnableAlignedBroadcastPrefix = false, bool EnableAlignedBroadcastDma = false, bool BatchRowStats = false>
class LayerNormV3 {
public:
    __aicore__ inline LayerNormV3() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gamma, GM_ADDR beta,
        GM_ADDR y, GM_ADDR mean, GM_ADDR rstd,
        GM_ADDR userWorkspace,
        const LayerNormV3TilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline uint64_t AlignUp32(uint64_t val) const
    {
        return (val + 31ULL) & ~static_cast<uint64_t>(31ULL);
    }

    __aicore__ inline void SyncV2S() const
    {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }

    __aicore__ inline void SyncS2V() const
    {
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

    template <typename ElemT>
    __aicore__ inline void CopyGmToUb1D(
        const LocalTensor<ElemT>& dstLocal,
        __gm__ ElemT* srcPtr,
        uint64_t count) const
    {
        if (count == 0ULL || srcPtr == nullptr) {
            return;
        }
        const uint64_t bytes = count * sizeof(ElemT);
        GlobalTensor<ElemT> srcGm;
        srcGm.SetGlobalBuffer(srcPtr, static_cast<uint32_t>(count));

        const bool aligned =
            ((reinterpret_cast<uint64_t>(srcPtr) & 31ULL) == 0ULL) &&
            ((bytes & 31ULL) == 0ULL) &&
            ((bytes >> 5) <= MAX_DATACOPY_BLOCKS);
        if (aligned) {
            DataCopy(dstLocal, srcGm, static_cast<uint32_t>(count));
        } else {
            DataCopyExtParams extParams;
            extParams.blockCount = 1U;
            extParams.blockLen = static_cast<uint32_t>(bytes);
            extParams.srcStride = 0U;
            extParams.dstStride = 0U;
            extParams.rsv = 0U;
            DataCopyPadExtParams<ElemT> padParams{};
            padParams.isPad = false;
            DataCopyPad(dstLocal, srcGm, extParams, padParams);
        }
    }

    template <typename ElemT>
    __aicore__ inline void CopyUbToGm1D(
        __gm__ ElemT* dstPtr,
        const LocalTensor<ElemT>& srcLocal,
        uint64_t count) const
    {
        if (count == 0ULL || dstPtr == nullptr) {
            return;
        }
        const uint64_t bytes = count * sizeof(ElemT);
        GlobalTensor<ElemT> dstGm;
        dstGm.SetGlobalBuffer(dstPtr, static_cast<uint32_t>(count));

        const bool aligned =
            ((reinterpret_cast<uint64_t>(dstPtr) & 31ULL) == 0ULL) &&
            ((bytes & 31ULL) == 0ULL) &&
            ((bytes >> 5) <= MAX_DATACOPY_BLOCKS);
        if (aligned) {
            DataCopy(dstGm, srcLocal, static_cast<uint32_t>(count));
        } else {
            DataCopyExtParams extParams;
            extParams.blockCount = 1U;
            extParams.blockLen = static_cast<uint32_t>(bytes);
            extParams.srcStride = 0U;
            extParams.dstStride = 0U;
            extParams.rsv = 0U;
            DataCopyPad(dstGm, srcLocal, extParams);
        }
    }

    template <typename ElemT>
    __aicore__ inline void CopyGmToUb2D(
        const LocalTensor<ElemT>& dstLocal,
        __gm__ ElemT* srcPtr,
        uint32_t rows,
        uint64_t cols,
        uint64_t ubRowPitchElems) const
    {
        if (rows == 0U || cols == 0ULL || srcPtr == nullptr) {
            return;
        }
        const uint64_t rowBytes = cols * sizeof(ElemT);
        const uint64_t totalElems = static_cast<uint64_t>(rows) * cols;
        const uint64_t totalBytes = totalElems * sizeof(ElemT);
        GlobalTensor<ElemT> srcGm;
        srcGm.SetGlobalBuffer(srcPtr, static_cast<uint32_t>(totalElems));

        const bool canFastCopy =
            ((reinterpret_cast<uint64_t>(srcPtr) & 31ULL) == 0ULL) &&
            ((rowBytes & 31ULL) == 0ULL) &&
            (ubRowPitchElems == cols) &&
            ((totalBytes >> 5) <= MAX_DATACOPY_BLOCKS);
        if (canFastCopy) {
            DataCopy(dstLocal, srcGm, static_cast<uint32_t>(totalElems));
        } else {
            const uint64_t ubRowBytes = AlignUp32(rowBytes);
            const uint8_t rightPadBytes = static_cast<uint8_t>(ubRowBytes - rowBytes);
            GlobalTensor<int8_t> srcBytes;
            srcBytes.SetGlobalBuffer(
                reinterpret_cast<__gm__ int8_t*>(srcPtr),
                static_cast<uint32_t>(totalBytes));
            LocalTensor<int8_t> dstBytes = dstLocal.template ReinterpretCast<int8_t>();
            DataCopyExtParams extParams;
            extParams.blockCount = static_cast<uint16_t>(rows);
            extParams.blockLen = static_cast<uint32_t>(rowBytes);
            extParams.srcStride = 0U;
            extParams.dstStride = 0U;
            extParams.rsv = 0U;
            DataCopyPadExtParams<int8_t> padParams{
                rightPadBytes > 0U, 0U, rightPadBytes, static_cast<int8_t>(0)};
            DataCopyPad(dstBytes, srcBytes, extParams, padParams);
        }
    }

    template <typename ElemT>
    __aicore__ inline void CopyUbToGm2D(
        __gm__ ElemT* dstPtr,
        const LocalTensor<ElemT>& srcLocal,
        uint32_t rows,
        uint64_t cols,
        uint64_t ubRowPitchElems) const
    {
        if (rows == 0U || cols == 0ULL || dstPtr == nullptr) {
            return;
        }
        const uint64_t rowBytes = cols * sizeof(ElemT);
        const uint64_t totalElems = static_cast<uint64_t>(rows) * cols;
        const uint64_t totalBytes = totalElems * sizeof(ElemT);
        GlobalTensor<ElemT> dstGm;
        dstGm.SetGlobalBuffer(dstPtr, static_cast<uint32_t>(totalElems));

        const bool canFastCopy =
            ((reinterpret_cast<uint64_t>(dstPtr) & 31ULL) == 0ULL) &&
            ((rowBytes & 31ULL) == 0ULL) &&
            (ubRowPitchElems == cols) &&
            ((totalBytes >> 5) <= MAX_DATACOPY_BLOCKS);
        if (canFastCopy) {
            DataCopy(dstGm, srcLocal, static_cast<uint32_t>(totalElems));
        } else {
            DataCopyExtParams extParams;
            extParams.blockCount = static_cast<uint16_t>(rows);
            extParams.blockLen = static_cast<uint32_t>(rowBytes);
            extParams.srcStride = 0U;
            extParams.dstStride = 0U;
            extParams.rsv = 0U;
            DataCopyPad(dstGm, srcLocal, extParams);
        }
    }

    __aicore__ inline bool IsFiniteF32(float val) const
    {
        return (val - val) == 0.0f;
    }

    __aicore__ inline bool IsInfF32(float val) const
    {
        return ((val - val) != 0.0f) && (val == val);
    }

    __aicore__ inline float RneBf16(float f) const
    {
        union {
            float f;
            uint32_t u;
        } conv;
        conv.f = f;
        const uint32_t u = conv.u;
        const uint32_t absU = u & 0x7FFFFFFFU;
        const uint32_t rb = 0x7FFFU + ((u >> 16) & 1U);
        const uint32_t rounded = (u + rb) & 0xFFFF0000U;
        const uint32_t quietNan = (u & 0xFFFF0000U) | 0x00400000U;
        const uint32_t nanMask = 0U - ((0x7F800000U - absU) >> 31);
        conv.u = rounded ^ ((rounded ^ quietNan) & nanMask);
        return conv.f;
    }

    __aicore__ inline float AccumulateBf16Chunk(
        const LocalTensor<float>& src, uint32_t count, float sum) const
    {
        uint32_t j = 0U;
        const uint32_t groupEnd = count & ~7U;
        for (; j < groupEnd; j += 8U) {
            const float v0 = src.GetValue(j);
            const float v1 = src.GetValue(j + 1U);
            const float v2 = src.GetValue(j + 2U);
            const float v3 = src.GetValue(j + 3U);
            const float v4 = src.GetValue(j + 4U);
            const float v5 = src.GetValue(j + 5U);
            const float v6 = src.GetValue(j + 6U);
            const float v7 = src.GetValue(j + 7U);
            sum = RneBf16(sum + v0);
            sum = RneBf16(sum + v1);
            sum = RneBf16(sum + v2);
            sum = RneBf16(sum + v3);
            sum = RneBf16(sum + v4);
            sum = RneBf16(sum + v5);
            sum = RneBf16(sum + v6);
            sum = RneBf16(sum + v7);
        }
        for (; j < count; ++j) {
            sum = RneBf16(sum + src.GetValue(j));
        }
        return sum;
    }

    __aicore__ inline void ComputeBf16SeqMeanVar(
        const LocalTensor<float>& xRow,
        const LocalTensor<float>& sqRow,
        const LocalTensor<bfloat16_t>& yRowTmp,
        uint32_t count,
        float hFloat,
        float& outMean,
        float& outVar)
    {
        SyncV2S();
        float sumBf = 0.0f;
        for (uint32_t j = 0U; j < count; ++j) {
            sumBf = RneBf16(sumBf + xRow.GetValue(j));
        }
        const float meanVal = RneBf16(sumBf / hFloat);
        SyncS2V();

        Adds(xRow, xRow, -meanVal, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        Cast(yRowTmp, xRow, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Cast(xRow, yRowTmp, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();

        Mul(sqRow, xRow, xRow, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        Cast(yRowTmp, sqRow, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Cast(sqRow, yRowTmp, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();

        SyncV2S();
        float varSumBf = 0.0f;
        for (uint32_t j = 0U; j < count; ++j) {
            varSumBf = RneBf16(varSumBf + sqRow.GetValue(j));
        }
        const float varVal = RneBf16(varSumBf / hFloat);
        SyncS2V();

        outMean = meanVal;
        outVar = (varVal < 0.0f) ? 0.0f : varVal;
    }

    __aicore__ inline float ReduceSumScalar(const LocalTensor<float>& src, uint32_t count)
    {
        LocalTensor<float> reduceOut = reduceOutBuf_.Get<float>();
        LocalTensor<float> reduceTmp = reduceTmpBuf_.Get<float>();
        ReduceSum<float>(reduceOut, src, reduceTmp, static_cast<int32_t>(count));
        SyncV2S();
        const float sumVal = reduceOut.GetValue(0);
        SyncS2V();
        return sumVal;
    }

    __aicore__ inline float ReduceMeanSafe(
        const LocalTensor<float>& src,
        const LocalTensor<float>& scratch,
        uint32_t count,
        float countF)
    {
        const float sumVal = ReduceSumScalar(src, count);
        if (IsInfF32(sumVal)) {
            Muls(scratch, src, 1.0f / countF, static_cast<int32_t>(count));
            PipeBarrier<PIPE_V>();
            return ReduceSumScalar(scratch, count);
        }
        return sumVal / countF;
    }

    __aicore__ inline float ComputeCenteredVarSafe(
        const LocalTensor<float>& centered,
        const LocalTensor<float>& sqBuf,
        uint32_t count,
        float countF,
        float meanVal)
    {
        Mul(sqBuf, centered, centered, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        const float sqSum = ReduceSumScalar(sqBuf, count);
        if (IsInfF32(sqSum) && IsFiniteF32(meanVal)) {
            Muls(sqBuf, sqBuf, 1.0f / countF, static_cast<int32_t>(count));
            PipeBarrier<PIPE_V>();
            const float scaledVar = ReduceSumScalar(sqBuf, count);
            return (scaledVar < 0.0f) ? 0.0f : scaledVar;
        }
        // NaN 必须透传，仅将负零/极小负舍入值夹紧为 0
        return (sqSum < 0.0f) ? 0.0f : (sqSum / countF);
    }

    __aicore__ inline void PrepareBatchedFp32Stats(
        const LocalTensor<float>& x, const LocalTensor<float>& squares,
        const LocalTensor<float>& means, const LocalTensor<float>& sums,
        uint32_t rows, uint32_t columns)
    {
        constexpr uint32_t elementsPerBlock = 8U;
        const int32_t count = static_cast<int32_t>(columns);
        const int32_t repeat = static_cast<int32_t>(rows);
        const int32_t stride = static_cast<int32_t>(columns / elementsPerBlock);
        const float countF = static_cast<float>(count);

        WholeReduceSum<float>(means, x, count, repeat, 1, 1, stride);
        SyncV2S();
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t offset = row * columns;
            const auto xRow = x[offset];
            const float sum = means.GetValue(row);
            const float mean = IsInfF32(sum) ? ReduceMeanSafe(xRow, squares[offset], columns, countF) : sum / countF;
            means.SetValue(row, mean);
            Adds(xRow, xRow, -mean, count);
        }
        PipeBarrier<PIPE_V>();

        WholeReduceSum<float>(sums, x, count, repeat, 1, 1, stride);
        SyncV2S();
        for (uint32_t row = 0; row < rows; ++row) {
            const float mean = means.GetValue(row);
            if (!IsFiniteF32(mean)) {
                continue;
            }
            const uint32_t offset = row * columns;
            const auto xRow = x[offset];
            const float sum = sums.GetValue(row);
            const float delta = IsInfF32(sum) ? ReduceMeanSafe(xRow, squares[offset], columns, countF) : sum / countF;
            if (IsFiniteF32(delta)) {
                means.SetValue(row, mean + delta);
                Adds(xRow, xRow, -delta, count);
            }
        }
        PipeBarrier<PIPE_V>();

        Mul(squares, x, x, static_cast<int32_t>(rows * columns));
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(sums, squares, count, repeat, 1, 1, stride);
        SyncV2S();
    }

    __aicore__ inline float ComputeRstd(float varPlusEps)
    {
        LocalTensor<float> scalarBuf = reduceOutBuf_.Get<float>();
        Duplicate<float>(scalarBuf, varPlusEps, 8);
        PipeBarrier<PIPE_V>();
        Sqrt(scalarBuf, scalarBuf, 8);
        SyncV2S();
        const float stdVal = scalarBuf.GetValue(0);
        SyncS2V();
        return 1.0f / stdVal;
    }

    __aicore__ inline void ChanWelfordMerge(
        uint64_t& countAcc, float& meanHi, float& meanLo, float& varAcc,
        uint64_t nCur, float muCurHi, float muCurLo, float varCur) const
    {
        if (nCur == 0ULL) {
            return;
        }
        if (countAcc == 0ULL) {
            countAcc = nCur;
            if (IsFiniteF32(muCurHi)) {
                const float s = muCurHi + muCurLo;
                meanLo = muCurLo - (s - muCurHi);
                meanHi = s;
                varAcc = varCur;
            } else {
                meanHi = muCurHi;
                meanLo = 0.0f;
                varAcc = muCurHi - muCurHi; // NaN
            }
            return;
        }
        if (!IsFiniteF32(meanHi) || !IsFiniteF32(muCurHi)) {
            meanHi = meanHi + muCurHi;
            meanLo = 0.0f;
            varAcc = meanHi - meanHi; // NaN
            countAcc += nCur;
            return;
        }
        const float nA = static_cast<float>(static_cast<int64_t>(countAcc));
        const float nB = static_cast<float>(static_cast<int64_t>(nCur));
        const float nNew = nA + nB;
        const float wA = nA / nNew;
        const float wB = nB / nNew;
        const float delta = (muCurHi - meanHi) + (muCurLo - meanLo);
        if (!IsFiniteF32(delta)) {
            const float halfA = meanHi * wA;
            const float halfB = muCurHi * wB;
            meanHi = halfA + halfB;
            meanLo = 0.0f;
            const float dA = (muCurHi * wA) - (meanHi * wA);
            const float dB = (muCurHi * wB) - (meanHi * wB);
            varAcc = (wA * varAcc + wB * varCur) + dA * dB;
            countAcc += nCur;
            return;
        }
        const float step = delta * wB;
        // TwoSum 补偿更新 (meanHi, meanLo) + step，在纯 FP32 下保持 ~48-bit 均值精度
        const float s = meanHi + step;
        const float v = s - meanHi;
        const float err = (meanHi - (s - v)) + (step - v);
        const float loSum = meanLo + err;
        const float s2 = s + loSum;
        meanLo = loSum - (s2 - s);
        meanHi = s2;
        // 直接按归一化方差合并，避免 H * var 在大值下溢出 FLT_MAX
        varAcc = (wA * varAcc + wB * varCur) + (delta * wA) * (delta * wB);
        countAcc += nCur;
    }

    __aicore__ inline uint64_t GeneralParamOffset(
        const uint64_t* strides, uint64_t linear, int32_t axis) const
    {
        uint64_t offset = 0ULL;
        for (int32_t d = axis; d >= 0; --d) {
            const uint64_t dim = tiling_->bcastDims[d];
            offset += (linear % dim) * strides[d];
            linear /= dim;
        }
        return offset;
    }

    __aicore__ inline void LoadParamGeneralBcast(
        const LocalTensor<float>& dstFp32,
        __gm__ U* paramPtr,
        const uint64_t* strides,
        uint64_t rowIdx,
        uint64_t colOff,
        uint64_t curLen)
    {
        const uint32_t rank = tiling_->bcastRank;
        const uint64_t baseLinear = rowIdx * tiling_->innerSize + colOff;
        const int32_t lastAxis = static_cast<int32_t>(rank) - 1;
        uint64_t repeatWidth = 1ULL;
        int32_t repeatAxis = lastAxis;
        while (repeatAxis >= 0 && strides[repeatAxis] == 0ULL) {
            const uint64_t extent = tiling_->bcastDims[repeatAxis];
            if (repeatWidth > 0xFFFFFFFFULL || extent > 0xFFFFFFFFULL) {
                break;
            }
            repeatWidth *= extent;
            --repeatAxis;
        }
        if (lastAxis >= 0 && strides[lastAxis] == 1ULL) {
            uint64_t contiguous = tiling_->bcastDims[lastAxis];
            for (int32_t d = lastAxis - 1; d >= 0; --d) {
                const uint64_t extent = tiling_->bcastDims[d];
                if (extent == 1ULL) {
                    continue;
                }
                if (strides[d] != contiguous || contiguous > 0xFFFFFFFFULL || extent > 0xFFFFFFFFULL) {
                    break;
                }
                contiguous *= extent;
            }
            if (curLen <= contiguous - baseLinear % contiguous) {
                const uint64_t pIdx = GeneralParamOffset(strides, baseLinear, lastAxis);
                LoadParamVectorToFp32(dstFp32, paramPtr + pIdx, curLen);
                return;
            }
        }

        LocalTensor<U> paramIn = paramInQue_.AllocTensor<U>();
        for (uint64_t j = 0ULL; j < curLen;) {
            uint64_t rem = baseLinear + j;
            uint64_t run = 1ULL;
            int32_t d = lastAxis;
            if (repeatAxis != lastAxis) {
                // Split at the end of the trailing broadcast dimensions.
                const uint64_t untilBoundary = repeatWidth - rem % repeatWidth;
                const uint64_t remaining = curLen - j;
                run = (remaining < untilBoundary) ? remaining : untilBoundary;
                rem /= repeatWidth;
                d = repeatAxis;
            }

            const uint64_t pIdx = GeneralParamOffset(strides, rem, d);
            GlobalTensor<U> gmElem;
            gmElem.SetGlobalBuffer(paramPtr + pIdx, 1U);
            const U value = gmElem.GetValue(0);
            const uint64_t end = j + run;
            uint64_t write = j;
            constexpr uint64_t elemsPerBlock = 32ULL / sizeof(U);
            constexpr uint64_t blockMask = elemsPerBlock - 1ULL;
            const uint64_t vectorBegin = (j + blockMask) & ~blockMask;
            const uint64_t vectorEnd = end & ~blockMask;
            if (vectorBegin < vectorEnd) {
                // Scalar edges and vector fills write to disjoint 32-byte blocks.
                for (; write < vectorBegin; ++write) {
                    paramIn.SetValue(static_cast<uint32_t>(write), value);
                }
                Duplicate<U>(paramIn[static_cast<uint32_t>(vectorBegin)], value,
                             static_cast<int32_t>(vectorEnd - vectorBegin));
                write = vectorEnd;
            }
            for (; write < end; ++write) {
                paramIn.SetValue(static_cast<uint32_t>(write), value);
            }
            j = end;
        }
        SyncS2V();
        if (repeatWidth >= 32ULL / sizeof(U)) {
            PipeBarrier<PIPE_V>();
        }
        if constexpr (std::is_same_v<U, float>) {
            Adds(dstFp32, paramIn, 0.0f, static_cast<int32_t>(curLen));
        } else {
            Cast(dstFp32, paramIn, RoundMode::CAST_NONE, static_cast<uint32_t>(curLen));
        }
        PipeBarrier<PIPE_V>();
        paramInQue_.FreeTensor(paramIn);
    }

    __aicore__ inline void ProcessEmptyInner()
    {
        if (blockIdx_ != 0U || (!hasMean_ && !hasRstd_)) {
            return;
        }
        union {
            uint32_t u;
            float f;
        } qnan;
        qnan.u = 0x7FC00000U;
        LocalTensor<float> meanFp32 = meanFp32Buf_.Get<float>();
        LocalTensor<float> rstdFp32 = rstdFp32Buf_.Get<float>();
        const uint64_t totalO = tiling_->outerSize;
        for (uint64_t off = 0ULL; off < totalO; off += 255ULL) {
            const uint32_t cur = static_cast<uint32_t>((totalO - off > 255ULL) ? 255ULL : (totalO - off));
            for (uint32_t i = 0U; i < cur; ++i) {
                if (hasMean_) {
                    meanFp32.SetValue(i, qnan.f);
                }
                if (hasRstd_) {
                    rstdFp32.SetValue(i, qnan.f);
                }
            }
            FlushMeanRstdBatch(off, cur);
        }
    }

    __aicore__ inline void LoadParamVectorToFp32(
        const LocalTensor<float>& dstFp32,
        __gm__ U* paramPtr,
        uint64_t count)
    {
        LocalTensor<U> paramIn = paramInQue_.AllocTensor<U>();
        CopyGmToUb1D<U>(paramIn, paramPtr, count);
        paramInQue_.EnQue(paramIn);
        paramIn = paramInQue_.DeQue<U>();
        if constexpr (std::is_same_v<U, float>) {
            Adds(dstFp32, paramIn, 0.0f, static_cast<int32_t>(count));
        } else {
            Cast(dstFp32, paramIn, RoundMode::CAST_NONE, static_cast<uint32_t>(count));
        }
        PipeBarrier<PIPE_V>();
        paramInQue_.FreeTensor(paramIn);
    }

    __aicore__ inline void LoadFullRowParams(
        const LocalTensor<float>& gammaFp32,
        const LocalTensor<float>& betaFp32,
        uint64_t supersetRowIdx);

    __aicore__ inline void LoadChunkParamToFp32(
        const LocalTensor<float>& dstFp32,
        __gm__ U* paramPtr,
        bool hasParam,
        float defaultVal,
        uint64_t rowIdx,
        uint64_t colOff,
        uint64_t curLen);

    __aicore__ inline void FlushMeanRstdBatch(uint64_t startRow, uint32_t count);

    __aicore__ inline void GetCoreRowRange(uint64_t& startRow, uint64_t& rowCount) const;

    __aicore__ inline void ProcessSingleRowFull();
    __aicore__ inline void ProcessMultiRowBatch();
    __aicore__ inline void ProcessLargeInnerChunk();
    __aicore__ inline void ProcessCrossCoreReduce();

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, MAX_BUFFER_NUM> xInQue_;
    TQue<QuePosition::VECOUT, MAX_BUFFER_NUM> yOutQue_;
    TQue<QuePosition::VECIN, 1> paramInQue_;
    TQue<QuePosition::VECOUT, 1> meanOutQue_;
    TQue<QuePosition::VECOUT, 1> rstdOutQue_;
    TQue<QuePosition::VECIN, 1> wsInQue_;

    TBuf<TPosition::VECCALC> xFp32Buf_;
    TBuf<TPosition::VECCALC> sqFp32Buf_;
    TBuf<TPosition::VECCALC> gammaFp32Buf_;
    TBuf<TPosition::VECCALC> betaFp32Buf_;
    TBuf<TPosition::VECCALC> reduceTmpBuf_;
    TBuf<TPosition::VECCALC> reduceOutBuf_;
    TBuf<TPosition::VECCALC> meanFp32Buf_;
    TBuf<TPosition::VECCALC> rstdFp32Buf_;

    __gm__ T* xPtr_ = nullptr;
    __gm__ U* gammaPtr_ = nullptr;
    __gm__ U* betaPtr_ = nullptr;
    __gm__ T* yPtr_ = nullptr;
    GM_ADDR meanPtr_ = nullptr;
    GM_ADDR rstdPtr_ = nullptr;
    __gm__ float* wsPtr_ = nullptr;

    const LayerNormV3TilingData* tiling_ = nullptr;
    uint32_t blockIdx_ = 0U;
    uint32_t usedCores_ = 1U;
    bool hasMean_ = false;
    bool hasRstd_ = false;
    bool hasGamma_ = false;
    bool hasBeta_ = false;
};

template <typename T, typename U, bool EnableAlignedBroadcastPrefix, bool EnableAlignedBroadcastDma, bool BatchRowStats>
__aicore__ inline void LayerNormV3<T, U, EnableAlignedBroadcastPrefix, EnableAlignedBroadcastDma, BatchRowStats>::Init(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR y, GM_ADDR mean, GM_ADDR rstd,
    GM_ADDR userWorkspace,
    const LayerNormV3TilingData* tilingData)
{
    tiling_ = tilingData;
    blockIdx_ = static_cast<uint32_t>(GetBlockIdx());

    if (tiling_ == nullptr || tiling_->outerSize == 0ULL) {
        return;
    }

    usedCores_ = (tiling_->usedCores > 0U) ? tiling_->usedCores : 1U;
    if (blockIdx_ >= usedCores_) {
        return;
    }

    xPtr_ = reinterpret_cast<__gm__ T*>(x);
    gammaPtr_ = reinterpret_cast<__gm__ U*>(gamma);
    betaPtr_ = reinterpret_cast<__gm__ U*>(beta);
    yPtr_ = reinterpret_cast<__gm__ T*>(y);
    meanPtr_ = mean;
    rstdPtr_ = rstd;
    wsPtr_ = reinterpret_cast<__gm__ float*>(userWorkspace);

    hasMean_ = (tiling_->hasMean != 0U) && (meanPtr_ != nullptr);
    hasRstd_ = (tiling_->hasRstd != 0U) && (rstdPtr_ != nullptr);
    hasGamma_ = (tiling_->hasGamma != 0U) && (gammaPtr_ != nullptr);
    hasBeta_ = (tiling_->hasBeta != 0U) && (betaPtr_ != nullptr);

    // 固定辅助缓冲初始化
    pipe_.InitBuffer(reduceTmpBuf_, tiling_->reduceTmpBytes);
    pipe_.InitBuffer(reduceOutBuf_, REDUCE_OUT_BYTES);
    pipe_.InitBuffer(meanFp32Buf_, MEAN_BUF_BYTES);
    pipe_.InitBuffer(rstdFp32Buf_, MEAN_BUF_BYTES);
    pipe_.InitBuffer(meanOutQue_, 1, MEAN_BUF_BYTES);
    pipe_.InitBuffer(rstdOutQue_, 1, MEAN_BUF_BYTES);

    if (tiling_->innerSize == 0ULL) {
        return;
    }

    const uint32_t bufNum = (tiling_->bufferNum == 2U) ? 2U : 1U;
    const uint64_t innerAlign = tiling_->innerAlign;

    if (tiling_->routeMode == ROUTE_MULTI_ROW_BATCH) {
        const uint64_t batchElems = static_cast<uint64_t>(tiling_->rowsPerBatch) * innerAlign;
        pipe_.InitBuffer(xInQue_, bufNum, static_cast<uint32_t>(batchElems * sizeof(T)));
        pipe_.InitBuffer(yOutQue_, bufNum, static_cast<uint32_t>(batchElems * sizeof(T)));
        if constexpr (!std::is_same_v<T, float>) {
            pipe_.InitBuffer(xFp32Buf_, static_cast<uint32_t>(batchElems * sizeof(float)));
        }
        pipe_.InitBuffer(sqFp32Buf_, static_cast<uint32_t>(batchElems * sizeof(float)));
        pipe_.InitBuffer(gammaFp32Buf_, static_cast<uint32_t>(innerAlign * sizeof(float)));
        pipe_.InitBuffer(betaFp32Buf_, static_cast<uint32_t>(innerAlign * sizeof(float)));
        pipe_.InitBuffer(paramInQue_, 1, static_cast<uint32_t>(AlignUp32(innerAlign * sizeof(U))));
    } else if (tiling_->routeMode == ROUTE_SINGLE_ROW_FULL) {
        pipe_.InitBuffer(xInQue_, bufNum, static_cast<uint32_t>(innerAlign * sizeof(T)));
        pipe_.InitBuffer(yOutQue_, bufNum, static_cast<uint32_t>(innerAlign * sizeof(T)));
        if constexpr (!std::is_same_v<T, float>) {
            pipe_.InitBuffer(xFp32Buf_, static_cast<uint32_t>(innerAlign * sizeof(float)));
        }
        pipe_.InitBuffer(sqFp32Buf_, static_cast<uint32_t>(innerAlign * sizeof(float)));
        pipe_.InitBuffer(gammaFp32Buf_, static_cast<uint32_t>(innerAlign * sizeof(float)));
        pipe_.InitBuffer(betaFp32Buf_, static_cast<uint32_t>(innerAlign * sizeof(float)));
        pipe_.InitBuffer(paramInQue_, 1, static_cast<uint32_t>(AlignUp32(innerAlign * sizeof(U))));
    } else {
        // ROUTE_LARGE_INNER_CHUNK / ROUTE_CROSS_CORE_REDUCE
        const uint64_t chunkCols = static_cast<uint64_t>(tiling_->chunkCols);
        pipe_.InitBuffer(xInQue_, bufNum, static_cast<uint32_t>(chunkCols * sizeof(T)));
        pipe_.InitBuffer(yOutQue_, bufNum, static_cast<uint32_t>(chunkCols * sizeof(T)));
        if constexpr (!std::is_same_v<T, float>) {
            pipe_.InitBuffer(xFp32Buf_, static_cast<uint32_t>(chunkCols * sizeof(float)));
        }
        pipe_.InitBuffer(sqFp32Buf_, static_cast<uint32_t>(chunkCols * sizeof(float)));
        pipe_.InitBuffer(betaFp32Buf_, static_cast<uint32_t>(chunkCols * sizeof(float)));
        pipe_.InitBuffer(paramInQue_, 1, static_cast<uint32_t>(AlignUp32(chunkCols * sizeof(U))));
        if (tiling_->routeMode == ROUTE_CROSS_CORE_REDUCE) {
            const uint32_t wsBytes = static_cast<uint32_t>(AlignUp32(static_cast<uint64_t>(tiling_->groupCores) * 32ULL));
            pipe_.InitBuffer(wsInQue_, 1, wsBytes);
        }
    }
}

template <typename T, typename U, bool EnableAlignedBroadcastPrefix, bool EnableAlignedBroadcastDma, bool BatchRowStats>
__aicore__ inline void LayerNormV3<T, U, EnableAlignedBroadcastPrefix, EnableAlignedBroadcastDma, BatchRowStats>::GetCoreRowRange(uint64_t& startRow, uint64_t& rowCount) const
{
    const uint64_t cid = static_cast<uint64_t>(blockIdx_);
    if (cid < tiling_->formerCores) {
        rowCount = tiling_->formerRows;
        startRow = cid * tiling_->formerRows;
    } else {
        rowCount = tiling_->tailRows;
        startRow = tiling_->formerCores * tiling_->formerRows + (cid - tiling_->formerCores) * tiling_->tailRows;
    }
    if (startRow >= tiling_->outerSize) {
        rowCount = 0ULL;
    } else if (startRow + rowCount > tiling_->outerSize) {
        rowCount = tiling_->outerSize - startRow;
    }
}

template <typename T, typename U, bool EnableAlignedBroadcastPrefix, bool EnableAlignedBroadcastDma, bool BatchRowStats>
__aicore__ inline void LayerNormV3<T, U, EnableAlignedBroadcastPrefix, EnableAlignedBroadcastDma, BatchRowStats>::LoadFullRowParams(
    const LocalTensor<float>& gammaFp32,
    const LocalTensor<float>& betaFp32,
    uint64_t supersetRowIdx)
{
    const uint64_t H = tiling_->innerSize;
    const uint32_t HAlign = static_cast<uint32_t>(tiling_->innerAlign);

    if (!hasGamma_) {
        Duplicate<float>(gammaFp32, 1.0f, static_cast<int32_t>(HAlign));
        PipeBarrier<PIPE_V>();
    } else if (tiling_->paramsMode == PARAMS_EQUAL) {
        LoadParamVectorToFp32(gammaFp32, gammaPtr_, H);
    } else if (tiling_->paramsMode == PARAMS_SUPERSET) {
        const uint64_t bIdx = supersetRowIdx % tiling_->paramsB;
        LoadParamVectorToFp32(gammaFp32, gammaPtr_ + bIdx * H, H);
    } else if (tiling_->paramsMode == PARAMS_GENERAL_BCAST) {
        LoadParamGeneralBcast(gammaFp32, gammaPtr_, tiling_->bcastGammaStrides, supersetRowIdx, 0ULL, H);
    } else {
        // PARAMS_SUBSET: gamma[R2] 沿 R1 展开为 gammaFp32[H]
        const uint64_t r1 = tiling_->paramsR1;
        const uint64_t r2 = tiling_->paramsR2;
        LoadParamVectorToFp32(gammaFp32, gammaPtr_, r2);
        if (r1 > 1ULL) {
            if ((r2 & 7ULL) == 0ULL) {
                for (uint64_t r = 1ULL; r < r1; ++r) {
                    Adds(gammaFp32[static_cast<uint32_t>(r * r2)], gammaFp32, 0.0f, static_cast<int32_t>(r2));
                }
                PipeBarrier<PIPE_V>();
            } else {
                SyncV2S();
                for (uint64_t r = 1ULL; r < r1; ++r) {
                    const uint64_t dstBase = r * r2;
                    for (uint64_t j = 0ULL; j < r2; ++j) {
                        gammaFp32.SetValue(static_cast<uint32_t>(dstBase + j),
                                           gammaFp32.GetValue(static_cast<uint32_t>(j)));
                    }
                }
                SyncS2V();
            }
        }
    }

    if (!hasBeta_) {
        Duplicate<float>(betaFp32, 0.0f, static_cast<int32_t>(HAlign));
        PipeBarrier<PIPE_V>();
    } else if (tiling_->paramsMode == PARAMS_EQUAL) {
        LoadParamVectorToFp32(betaFp32, betaPtr_, H);
    } else if (tiling_->paramsMode == PARAMS_SUPERSET) {
        const uint64_t bIdx = supersetRowIdx % tiling_->paramsB;
        LoadParamVectorToFp32(betaFp32, betaPtr_ + bIdx * H, H);
    } else if (tiling_->paramsMode == PARAMS_GENERAL_BCAST) {
        LoadParamGeneralBcast(betaFp32, betaPtr_, tiling_->bcastBetaStrides, supersetRowIdx, 0ULL, H);
    } else {
        const uint64_t r1 = tiling_->paramsR1;
        const uint64_t r2 = tiling_->paramsR2;
        LoadParamVectorToFp32(betaFp32, betaPtr_, r2);
        if (r1 > 1ULL) {
            if ((r2 & 7ULL) == 0ULL) {
                for (uint64_t r = 1ULL; r < r1; ++r) {
                    Adds(betaFp32[static_cast<uint32_t>(r * r2)], betaFp32, 0.0f, static_cast<int32_t>(r2));
                }
                PipeBarrier<PIPE_V>();
            } else {
                SyncV2S();
                for (uint64_t r = 1ULL; r < r1; ++r) {
                    const uint64_t dstBase = r * r2;
                    for (uint64_t j = 0ULL; j < r2; ++j) {
                        betaFp32.SetValue(static_cast<uint32_t>(dstBase + j),
                                          betaFp32.GetValue(static_cast<uint32_t>(j)));
                    }
                }
                SyncS2V();
            }
        }
    }
}

template <typename T, typename U, bool EnableAlignedBroadcastPrefix, bool EnableAlignedBroadcastDma, bool BatchRowStats>
__aicore__ inline void LayerNormV3<T, U, EnableAlignedBroadcastPrefix, EnableAlignedBroadcastDma, BatchRowStats>::LoadChunkParamToFp32(
    const LocalTensor<float>& dstFp32,
    __gm__ U* paramPtr,
    bool hasParam,
    float defaultVal,
    uint64_t rowIdx,
    uint64_t colOff,
    uint64_t curLen)
{
    if (!hasParam || paramPtr == nullptr) {
        Duplicate<float>(dstFp32, defaultVal, static_cast<int32_t>(curLen));
        PipeBarrier<PIPE_V>();
        return;
    }

    if (tiling_->paramsMode == PARAMS_EQUAL) {
        LoadParamVectorToFp32(dstFp32, paramPtr + colOff, curLen);
        return;
    }

    if (tiling_->paramsMode == PARAMS_SUPERSET) {
        const uint64_t base = (rowIdx % tiling_->paramsB) * tiling_->innerSize + colOff;
        LoadParamVectorToFp32(dstFp32, paramPtr + base, curLen);
        return;
    }

    if (tiling_->paramsMode == PARAMS_GENERAL_BCAST) {
        const uint64_t* strides = (paramPtr == gammaPtr_) ? tiling_->bcastGammaStrides : tiling_->bcastBetaStrides;
        LoadParamGeneralBcast(dstFp32, paramPtr, strides, rowIdx, colOff, curLen);
        return;
    }

    // PARAMS_SUBSET: 沿 R2 周期取模加载片段
    const uint64_t r2 = tiling_->paramsR2;
    if (r2 == 1ULL && curLen > 1ULL) {
        LoadParamVectorToFp32(dstFp32, paramPtr, 1ULL);
        SyncV2S();
        const float value = dstFp32.GetValue(0U);
        SyncS2V();
        Duplicate<float>(dstFp32, value, static_cast<int32_t>(curLen));
        PipeBarrier<PIPE_V>();
        return;
    }

    // Copy a complete aligned period once, then expand it inside UB.
    if (r2 >= 8ULL && r2 <= PARAM_SUBSET_SCRATCH_ELEMS && (r2 & (r2 - 1ULL)) == 0ULL &&
        curLen > r2 && ((colOff | curLen) & (r2 - 1ULL)) == 0ULL) {
        LoadParamVectorToFp32(dstFp32, paramPtr, r2);
        // Match the +0 normalization used by the existing aligned segment copy.
        Adds(dstFp32, dstFp32, 0.0f, static_cast<int32_t>(r2));
        PipeBarrier<PIPE_V>();
        uint64_t filled = r2;
        while (filled < curLen) {
            const uint64_t remaining = curLen - filled;
            const uint64_t copyLen = (remaining < filled) ? remaining : filled;
            Adds(dstFp32[static_cast<uint32_t>(filled)], dstFp32,
                 0.0f, static_cast<int32_t>(copyLen));
            PipeBarrier<PIPE_V>();
            filled += copyLen;
        }
        return;
    }

    if constexpr (EnableAlignedBroadcastDma) {
        constexpr uint64_t elemsPerBlock = 32ULL / sizeof(float);
        if (r2 >= elemsPerBlock && r2 <= 63ULL && (r2 & (r2 - 1ULL)) != 0ULL &&
            ((r2 | colOff | curLen) & (elemsPerBlock - 1ULL)) == 0ULL && curLen >= 2ULL * r2) {
            const uint64_t phase = colOff % r2;
            const uint64_t firstSpan = r2 - phase;
            LoadParamVectorToFp32(dstFp32, paramPtr + phase, firstSpan);
            if (phase != 0ULL) {
                LoadParamVectorToFp32(dstFp32[static_cast<uint32_t>(firstSpan)], paramPtr, phase);
            }
            uint64_t filled = r2;
            while (filled < curLen) {
                const uint64_t remaining = curLen - filled;
                const uint64_t copyLen = (remaining < filled) ? remaining : filled;
                Adds(dstFp32[static_cast<uint32_t>(filled)], dstFp32, 0.0f, static_cast<int32_t>(copyLen));
                PipeBarrier<PIPE_V>();
                filled += copyLen;
            }
            return;
        }
    }

    uint64_t written = 0ULL;
    LocalTensor<float> scratchFp32 = reduceTmpBuf_.Get<float>();
    if constexpr (EnableAlignedBroadcastPrefix && std::is_same_v<U, float>) {
        // The prefix must contain whole periods and start the next copy on a 32-byte boundary.
        constexpr uint64_t elemsPerBlock = 32ULL / sizeof(float);
        constexpr bool extendToEven = std::is_same_v<T, float>;
        const uint64_t periodsPerPrefix = !extendToEven || (r2 & 1ULL) != 0ULL ? 8ULL :
                                          (r2 & 2ULL) != 0ULL ? 4ULL : (r2 & 4ULL) != 0ULL ? 2ULL : 1ULL;
        const uint64_t seedLen = r2 * periodsPerPrefix;
        if (r2 >= 3ULL && r2 <= 63ULL &&
            (extendToEven ? (r2 & (r2 - 1ULL)) != 0ULL : (r2 & 1ULL) != 0ULL) && curLen >= seedLen * 2ULL) {
            LoadParamVectorToFp32(scratchFp32, paramPtr, r2);
            SyncV2S();
            const uint64_t alignedLen = curLen & ~(elemsPerBlock - 1ULL);
            uint32_t pos = static_cast<uint32_t>(colOff % r2);
            for (uint32_t i = 0U; i < seedLen; ++i) {
                dstFp32.SetValue(i, scratchFp32.GetValue(pos));
                if (++pos == r2) {
                    pos = 0U;
                }
            }
            pos = static_cast<uint32_t>((colOff + alignedLen) % r2);
            for (uint32_t i = static_cast<uint32_t>(alignedLen); i < curLen; ++i) {
                dstFp32.SetValue(i, scratchFp32.GetValue(pos));
                if (++pos == r2) {
                    pos = 0U;
                }
            }
            SyncS2V();
            uint64_t filled = seedLen;
            while (filled < alignedLen) {
                const uint64_t remaining = alignedLen - filled;
                const uint64_t copyLen = (remaining < filled) ? remaining : filled;
                Adds(dstFp32[static_cast<uint32_t>(filled)], dstFp32,
                     0.0f, static_cast<int32_t>(copyLen));
                PipeBarrier<PIPE_V>();
                filled += copyLen;
            }
            return;
        }
    }

    while (written < curLen) {
        const uint64_t pOff = (colOff + written) % r2;
        uint64_t segLen = curLen - written;
        if (segLen > r2 - pOff) {
            segLen = r2 - pOff;
        }
        // 快路径：整个 chunk 落在同一个连续 R2 区间内
        if (written == 0ULL && segLen == curLen) {
            LoadParamVectorToFp32(dstFp32, paramPtr + pOff, curLen);
            return;
        }
        // 分段借用 reduceTmpBuf_ (4096B = 1024 floats) 搬入并拷贝到 dstFp32[written..]
        if (segLen > PARAM_SUBSET_SCRATCH_ELEMS) {
            segLen = PARAM_SUBSET_SCRATCH_ELEMS;
        }
        LoadParamVectorToFp32(scratchFp32, paramPtr + pOff, segLen);
        if ((written & 7ULL) == 0ULL && segLen >= 8ULL) {
            const uint64_t vecLen = segLen & ~7ULL;
            Adds(dstFp32[static_cast<uint32_t>(written)], scratchFp32, 0.0f, static_cast<int32_t>(vecLen));
            PipeBarrier<PIPE_V>();
            if (vecLen < segLen) {
                SyncV2S();
                for (uint64_t j = vecLen; j < segLen; ++j) {
                    dstFp32.SetValue(static_cast<uint32_t>(written + j),
                                     scratchFp32.GetValue(static_cast<uint32_t>(j)));
                }
                SyncS2V();
            }
        } else {
            SyncV2S();
            for (uint64_t j = 0ULL; j < segLen; ++j) {
                dstFp32.SetValue(static_cast<uint32_t>(written + j),
                                 scratchFp32.GetValue(static_cast<uint32_t>(j)));
            }
            SyncS2V();
        }
        written += segLen;
    }
}

template <typename T, typename U, bool EnableAlignedBroadcastPrefix, bool EnableAlignedBroadcastDma, bool BatchRowStats>
__aicore__ inline void LayerNormV3<T, U, EnableAlignedBroadcastPrefix, EnableAlignedBroadcastDma, BatchRowStats>::FlushMeanRstdBatch(uint64_t startRow, uint32_t count)
{
    if (count == 0U || (!hasMean_ && !hasRstd_)) {
        return;
    }
    SyncS2V();

    if (hasMean_) {
        LocalTensor<float> meanFp32 = meanFp32Buf_.Get<float>();
        if (tiling_->meanDtype == 0U) {
            LocalTensor<float> meanOut = meanOutQue_.AllocTensor<float>();
            Adds(meanOut, meanFp32, 0.0f, static_cast<int32_t>(count));
            PipeBarrier<PIPE_V>();
            meanOutQue_.EnQue(meanOut);
            meanOut = meanOutQue_.DeQue<float>();
            CopyUbToGm1D<float>(reinterpret_cast<__gm__ float*>(meanPtr_) + startRow, meanOut, static_cast<uint64_t>(count));
            meanOutQue_.FreeTensor(meanOut);
        } else if (tiling_->meanDtype == 1U) {
            LocalTensor<half> meanOut = meanOutQue_.AllocTensor<half>();
            Cast(meanOut, meanFp32, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            meanOutQue_.EnQue(meanOut);
            meanOut = meanOutQue_.DeQue<half>();
            CopyUbToGm1D<half>(reinterpret_cast<__gm__ half*>(meanPtr_) + startRow, meanOut, static_cast<uint64_t>(count));
            meanOutQue_.FreeTensor(meanOut);
        } else {
            LocalTensor<bfloat16_t> meanOut = meanOutQue_.AllocTensor<bfloat16_t>();
            Cast(meanOut, meanFp32, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            meanOutQue_.EnQue(meanOut);
            meanOut = meanOutQue_.DeQue<bfloat16_t>();
            CopyUbToGm1D<bfloat16_t>(reinterpret_cast<__gm__ bfloat16_t*>(meanPtr_) + startRow, meanOut, static_cast<uint64_t>(count));
            meanOutQue_.FreeTensor(meanOut);
        }
    }

    if (hasRstd_) {
        LocalTensor<float> rstdFp32 = rstdFp32Buf_.Get<float>();
        if (tiling_->rstdDtype == 0U) {
            LocalTensor<float> rstdOut = rstdOutQue_.AllocTensor<float>();
            Adds(rstdOut, rstdFp32, 0.0f, static_cast<int32_t>(count));
            PipeBarrier<PIPE_V>();
            rstdOutQue_.EnQue(rstdOut);
            rstdOut = rstdOutQue_.DeQue<float>();
            CopyUbToGm1D<float>(reinterpret_cast<__gm__ float*>(rstdPtr_) + startRow, rstdOut, static_cast<uint64_t>(count));
            rstdOutQue_.FreeTensor(rstdOut);
        } else if (tiling_->rstdDtype == 1U) {
            LocalTensor<half> rstdOut = rstdOutQue_.AllocTensor<half>();
            Cast(rstdOut, rstdFp32, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            rstdOutQue_.EnQue(rstdOut);
            rstdOut = rstdOutQue_.DeQue<half>();
            CopyUbToGm1D<half>(reinterpret_cast<__gm__ half*>(rstdPtr_) + startRow, rstdOut, static_cast<uint64_t>(count));
            rstdOutQue_.FreeTensor(rstdOut);
        } else {
            LocalTensor<bfloat16_t> rstdOut = rstdOutQue_.AllocTensor<bfloat16_t>();
            Cast(rstdOut, rstdFp32, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            rstdOutQue_.EnQue(rstdOut);
            rstdOut = rstdOutQue_.DeQue<bfloat16_t>();
            CopyUbToGm1D<bfloat16_t>(reinterpret_cast<__gm__ bfloat16_t*>(rstdPtr_) + startRow, rstdOut, static_cast<uint64_t>(count));
            rstdOutQue_.FreeTensor(rstdOut);
        }
    }
}

template <typename T, typename U, bool EnableAlignedBroadcastPrefix, bool EnableAlignedBroadcastDma, bool BatchRowStats>
__aicore__ inline void LayerNormV3<T, U, EnableAlignedBroadcastPrefix, EnableAlignedBroadcastDma, BatchRowStats>::ProcessSingleRowFull()
{
    uint64_t startRow = 0ULL;
    uint64_t rowCount = 0ULL;
    GetCoreRowRange(startRow, rowCount);
    if (rowCount == 0ULL) {
        return;
    }

    const uint64_t H = tiling_->innerSize;
    const uint32_t H32 = static_cast<uint32_t>(H);
    const float eps = tiling_->epsilon;
    const uint32_t meanBatchMax = (tiling_->meanBatchSize > 0U && tiling_->meanBatchSize <= 255U)
                                      ? tiling_->meanBatchSize
                                      : 128U;

    LocalTensor<float> gammaFp32 = gammaFp32Buf_.Get<float>();
    LocalTensor<float> betaFp32 = betaFp32Buf_.Get<float>();
    LocalTensor<float> sqFp32 = sqFp32Buf_.Get<float>();
    LocalTensor<float> meanFp32 = meanFp32Buf_.Get<float>();
    LocalTensor<float> rstdFp32 = rstdFp32Buf_.Get<float>();

    uint64_t lastLoadedB = UINT64_MAX;
    if (tiling_->paramsMode != PARAMS_SUPERSET && tiling_->paramsMode != PARAMS_GENERAL_BCAST) {
        LoadFullRowParams(gammaFp32, betaFp32, 0ULL);
    }

    uint64_t batchStartRow = startRow;
    uint32_t batchCount = 0U;

    for (uint64_t r = 0ULL; r < rowCount; ++r) {
        const uint64_t rowIdx = startRow + r;
        if (tiling_->paramsMode == PARAMS_SUPERSET) {
            const uint64_t curB = rowIdx % tiling_->paramsB;
            if (curB != lastLoadedB) {
                LoadFullRowParams(gammaFp32, betaFp32, rowIdx);
                lastLoadedB = curB;
            }
        } else if (tiling_->paramsMode == PARAMS_GENERAL_BCAST) {
            LoadFullRowParams(gammaFp32, betaFp32, rowIdx);
        }

        // CopyIn x[rowIdx]
        LocalTensor<T> xIn = xInQue_.AllocTensor<T>();
        CopyGmToUb1D<T>(xIn, xPtr_ + rowIdx * H, H);
        xInQue_.EnQue(xIn);
        xIn = xInQue_.DeQue<T>();

        LocalTensor<T> yOut = yOutQue_.AllocTensor<T>();

        if constexpr (std::is_same_v<T, float>) {
            const float hFloat = static_cast<float>(static_cast<int32_t>(H32));
            const float mean0 = ReduceMeanSafe(xIn, sqFp32, H32, hFloat);
            Adds(xIn, xIn, -mean0, static_cast<int32_t>(H32));
            PipeBarrier<PIPE_V>();
            float meanVal = mean0;
            if (IsFiniteF32(mean0)) {
                const float deltaMean = ReduceMeanSafe(xIn, sqFp32, H32, hFloat);
                if (IsFiniteF32(deltaMean)) {
                    meanVal = mean0 + deltaMean;
                    Adds(xIn, xIn, -deltaMean, static_cast<int32_t>(H32));
                    PipeBarrier<PIPE_V>();
                }
            }
            const float varVal = ComputeCenteredVarSafe(xIn, sqFp32, H32, hFloat, meanVal);
            const float rstdVal = ComputeRstd(varVal + eps);

            Muls(xIn, xIn, rstdVal, static_cast<int32_t>(H32));
            PipeBarrier<PIPE_V>();
            if (hasGamma_) {
                Mul(xIn, xIn, gammaFp32, static_cast<int32_t>(H32));
                PipeBarrier<PIPE_V>();
            }
            if (hasBeta_) {
                Add(yOut, xIn, betaFp32, static_cast<int32_t>(H32));
            } else {
                Adds(yOut, xIn, 0.0f, static_cast<int32_t>(H32));
            }
            PipeBarrier<PIPE_V>();
            xInQue_.FreeTensor(xIn);

            if (hasMean_) {
                meanFp32.SetValue(batchCount, meanVal);
            }
            if (hasRstd_) {
                rstdFp32.SetValue(batchCount, rstdVal);
            }
        } else {
            LocalTensor<float> xFp32 = xFp32Buf_.Get<float>();
            Cast(xFp32, xIn, RoundMode::CAST_NONE, H32);
            PipeBarrier<PIPE_V>();
            xInQue_.FreeTensor(xIn);

            const float hFloat = static_cast<float>(static_cast<int32_t>(H32));
            float meanVal = 0.0f;
            float varVal = 0.0f;
            if constexpr (std::is_same_v<T, bfloat16_t>) {
                ComputeBf16SeqMeanVar(xFp32, sqFp32, yOut, H32, hFloat, meanVal, varVal);
            } else {
                const float mean0 = ReduceMeanSafe(xFp32, sqFp32, H32, hFloat);
                Adds(xFp32, xFp32, -mean0, static_cast<int32_t>(H32));
                PipeBarrier<PIPE_V>();
                meanVal = mean0;
                if (IsFiniteF32(mean0)) {
                    const float deltaMean = ReduceMeanSafe(xFp32, sqFp32, H32, hFloat);
                    if (IsFiniteF32(deltaMean)) {
                        meanVal = mean0 + deltaMean;
                        Adds(xFp32, xFp32, -deltaMean, static_cast<int32_t>(H32));
                        PipeBarrier<PIPE_V>();
                    }
                }
                varVal = ComputeCenteredVarSafe(xFp32, sqFp32, H32, hFloat, meanVal);
            }
            const float rstdVal = ComputeRstd(varVal + eps);

            Muls(xFp32, xFp32, rstdVal, static_cast<int32_t>(H32));
            PipeBarrier<PIPE_V>();
            if (hasGamma_) {
                Mul(xFp32, xFp32, gammaFp32, static_cast<int32_t>(H32));
                PipeBarrier<PIPE_V>();
            }
            if (hasBeta_) {
                Add(xFp32, xFp32, betaFp32, static_cast<int32_t>(H32));
                PipeBarrier<PIPE_V>();
            }
            Cast(yOut, xFp32, RoundMode::CAST_RINT, H32);
            PipeBarrier<PIPE_V>();

            if (hasMean_) {
                meanFp32.SetValue(batchCount, meanVal);
            }
            if (hasRstd_) {
                rstdFp32.SetValue(batchCount, rstdVal);
            }
        }

        // CopyOut y[rowIdx]
        yOutQue_.EnQue(yOut);
        yOut = yOutQue_.DeQue<T>();
        CopyUbToGm1D<T>(yPtr_ + rowIdx * H, yOut, H);
        yOutQue_.FreeTensor(yOut);

        ++batchCount;
        if (batchCount == meanBatchMax) {
            FlushMeanRstdBatch(batchStartRow, batchCount);
            batchStartRow = rowIdx + 1ULL;
            batchCount = 0U;
        }
    }

    if (batchCount > 0U) {
        FlushMeanRstdBatch(batchStartRow, batchCount);
    }
}

template <typename T, typename U, bool EnableAlignedBroadcastPrefix, bool EnableAlignedBroadcastDma, bool BatchRowStats>
__aicore__ inline void LayerNormV3<T, U, EnableAlignedBroadcastPrefix, EnableAlignedBroadcastDma, BatchRowStats>::ProcessMultiRowBatch()
{
    uint64_t startRow = 0ULL;
    uint64_t rowCount = 0ULL;
    GetCoreRowRange(startRow, rowCount);
    if (rowCount == 0ULL) {
        return;
    }

    const uint64_t H = tiling_->innerSize;
    const uint32_t H32 = static_cast<uint32_t>(H);
    const uint64_t HAlign = tiling_->innerAlign;
    const uint32_t HAlign32 = static_cast<uint32_t>(HAlign);
    const uint32_t rowsPerBatch = (tiling_->rowsPerBatch > 0U && tiling_->rowsPerBatch <= MAX_PAD_BLOCK_COUNT)
                                      ? tiling_->rowsPerBatch
                                      : 1U;
    const float eps = tiling_->epsilon;

    LocalTensor<float> gammaFp32 = gammaFp32Buf_.Get<float>();
    LocalTensor<float> betaFp32 = betaFp32Buf_.Get<float>();
    LocalTensor<float> sqFp32 = sqFp32Buf_.Get<float>();
    LocalTensor<float> meanFp32 = meanFp32Buf_.Get<float>();
    LocalTensor<float> rstdFp32 = rstdFp32Buf_.Get<float>();

    // 参数常驻 UB
    LoadFullRowParams(gammaFp32, betaFp32, 0ULL);

    uint64_t processed = 0ULL;
    while (processed < rowCount) {
        const uint64_t rem = rowCount - processed;
        const uint32_t curRows = static_cast<uint32_t>((rem > rowsPerBatch) ? rowsPerBatch : rem);
        const uint64_t curStartRow = startRow + processed;

        // 2D 批量搬入 curRows 行
        LocalTensor<T> xIn = xInQue_.AllocTensor<T>();
        CopyGmToUb2D<T>(xIn, xPtr_ + curStartRow * H, curRows, H, HAlign);
        xInQue_.EnQue(xIn);
        xIn = xInQue_.DeQue<T>();

        LocalTensor<T> yOut = yOutQue_.AllocTensor<T>();

        if constexpr (std::is_same_v<T, float>) {
            const bool batchStats = BatchRowStats && curRows >= 4U;
            if (batchStats) {
                PrepareBatchedFp32Stats(xIn, sqFp32, meanFp32, rstdFp32, curRows, H32);
            }
            const float hFloat = static_cast<float>(static_cast<int32_t>(H32));
            for (uint32_t r = 0U; r < curRows; ++r) {
                const uint32_t rowOff = r * HAlign32;
                LocalTensor<float> xRow = xIn[rowOff];
                LocalTensor<float> sqRow = sqFp32[rowOff];
                LocalTensor<float> yRow = yOut[rowOff];

                // 严格传入精确 H32，完全隔离 [H, HAlign) 填充区，两步补偿均值消除大均值抵消
                float meanVal;
                float varVal;
                if (batchStats) {
                    meanVal = meanFp32.GetValue(r);
                    const float sqSum = rstdFp32.GetValue(r);
                    varVal = IsInfF32(sqSum) && IsFiniteF32(meanVal)
                        ? ComputeCenteredVarSafe(xRow, sqRow, H32, hFloat, meanVal)
                        : (sqSum < 0.0f ? 0.0f : sqSum / hFloat);
                } else {
                    const float mean0 = ReduceMeanSafe(xRow, sqRow, H32, hFloat);
                    Adds(xRow, xRow, -mean0, static_cast<int32_t>(H32));
                    PipeBarrier<PIPE_V>();
                    meanVal = mean0;
                    if (IsFiniteF32(mean0)) {
                        const float deltaMean = ReduceMeanSafe(xRow, sqRow, H32, hFloat);
                        if (IsFiniteF32(deltaMean)) {
                            meanVal = mean0 + deltaMean;
                            Adds(xRow, xRow, -deltaMean, static_cast<int32_t>(H32));
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    varVal = ComputeCenteredVarSafe(xRow, sqRow, H32, hFloat, meanVal);
                }
                const float rstdVal = ComputeRstd(varVal + eps);

                Muls(xRow, xRow, rstdVal, static_cast<int32_t>(H32));
                PipeBarrier<PIPE_V>();
                if (hasGamma_) {
                    Mul(xRow, xRow, gammaFp32, static_cast<int32_t>(H32));
                    PipeBarrier<PIPE_V>();
                }
                if (hasBeta_) {
                    Add(yRow, xRow, betaFp32, static_cast<int32_t>(H32));
                } else {
                    Adds(yRow, xRow, 0.0f, static_cast<int32_t>(H32));
                }
                PipeBarrier<PIPE_V>();

                if (hasMean_) {
                    meanFp32.SetValue(r, meanVal);
                }
                if (hasRstd_) {
                    rstdFp32.SetValue(r, rstdVal);
                }
            }
            xInQue_.FreeTensor(xIn);
        } else {
            LocalTensor<float> xFp32 = xFp32Buf_.Get<float>();
            Cast(xFp32, xIn, RoundMode::CAST_NONE, curRows * HAlign32);
            PipeBarrier<PIPE_V>();
            xInQue_.FreeTensor(xIn);

            const float hFloat = static_cast<float>(static_cast<int32_t>(H32));
            for (uint32_t r = 0U; r < curRows; ++r) {
                const uint32_t rowOff = r * HAlign32;
                LocalTensor<float> xRow = xFp32[rowOff];
                LocalTensor<float> sqRow = sqFp32[rowOff];

                float meanVal = 0.0f;
                float varVal = 0.0f;
                if constexpr (std::is_same_v<T, bfloat16_t>) {
                    ComputeBf16SeqMeanVar(xRow, sqRow, yOut[rowOff], H32, hFloat, meanVal, varVal);
                } else {
                    const float mean0 = ReduceMeanSafe(xRow, sqRow, H32, hFloat);
                    Adds(xRow, xRow, -mean0, static_cast<int32_t>(H32));
                    PipeBarrier<PIPE_V>();
                    meanVal = mean0;
                    if (IsFiniteF32(mean0)) {
                        const float deltaMean = ReduceMeanSafe(xRow, sqRow, H32, hFloat);
                        if (IsFiniteF32(deltaMean)) {
                            meanVal = mean0 + deltaMean;
                            Adds(xRow, xRow, -deltaMean, static_cast<int32_t>(H32));
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    varVal = ComputeCenteredVarSafe(xRow, sqRow, H32, hFloat, meanVal);
                }
                const float rstdVal = ComputeRstd(varVal + eps);

                Muls(xRow, xRow, rstdVal, static_cast<int32_t>(H32));
                PipeBarrier<PIPE_V>();
                if (hasGamma_) {
                    Mul(xRow, xRow, gammaFp32, static_cast<int32_t>(H32));
                    PipeBarrier<PIPE_V>();
                }
                if (hasBeta_) {
                    Add(xRow, xRow, betaFp32, static_cast<int32_t>(H32));
                    PipeBarrier<PIPE_V>();
                }

                if (hasMean_) {
                    meanFp32.SetValue(r, meanVal);
                }
                if (hasRstd_) {
                    rstdFp32.SetValue(r, rstdVal);
                }
            }
            Cast(yOut, xFp32, RoundMode::CAST_RINT, curRows * HAlign32);
            PipeBarrier<PIPE_V>();
        }

        // 2D 批量写回 y
        yOutQue_.EnQue(yOut);
        yOut = yOutQue_.DeQue<T>();
        CopyUbToGm2D<T>(yPtr_ + curStartRow * H, yOut, curRows, H, HAlign);
        yOutQue_.FreeTensor(yOut);

        // 批量写回 mean / rstd
        FlushMeanRstdBatch(curStartRow, curRows);

        processed += static_cast<uint64_t>(curRows);
    }
}

template <typename T, typename U, bool EnableAlignedBroadcastPrefix, bool EnableAlignedBroadcastDma, bool BatchRowStats>
__aicore__ inline void LayerNormV3<T, U, EnableAlignedBroadcastPrefix, EnableAlignedBroadcastDma, BatchRowStats>::ProcessLargeInnerChunk()
{
    uint64_t startRow = 0ULL;
    uint64_t rowCount = 0ULL;
    GetCoreRowRange(startRow, rowCount);
    if (rowCount == 0ULL) {
        return;
    }

    const uint64_t H = tiling_->innerSize;
    const uint64_t chunkCols = static_cast<uint64_t>(tiling_->chunkCols);
    const float eps = tiling_->epsilon;

    LocalTensor<float> sqOrGammaFp32 = sqFp32Buf_.Get<float>();
    LocalTensor<float> betaFp32 = betaFp32Buf_.Get<float>();
    LocalTensor<float> meanFp32 = meanFp32Buf_.Get<float>();
    LocalTensor<float> rstdFp32 = rstdFp32Buf_.Get<float>();

    for (uint64_t r = 0ULL; r < rowCount; ++r) {
        const uint64_t rowIdx = startRow + r;
        const uint64_t rowBase = rowIdx * H;

        float meanVal = 0.0f;
        float meanLo = 0.0f;
        float varVal = 0.0f;

        if constexpr (std::is_same_v<T, bfloat16_t>) {
            const float hFullF = static_cast<float>(static_cast<int64_t>(H));
            LocalTensor<float> xFp32 = xFp32Buf_.Get<float>();
            LocalTensor<bfloat16_t> tmpBf16 = betaFp32Buf_.Get<bfloat16_t>();

            // Pass 1a: 严格左到右 bf16 顺序累加均值
            float sumBf = 0.0f;
            for (uint64_t off = 0ULL; off < H; off += chunkCols) {
                const uint64_t curLen = (H - off > chunkCols) ? chunkCols : (H - off);
                const uint32_t curLen32 = static_cast<uint32_t>(curLen);
                LocalTensor<T> xIn = xInQue_.AllocTensor<T>();
                CopyGmToUb1D<T>(xIn, xPtr_ + rowBase + off, curLen);
                xInQue_.EnQue(xIn);
                xIn = xInQue_.DeQue<T>();
                Cast(xFp32, xIn, RoundMode::CAST_NONE, curLen32);
                PipeBarrier<PIPE_V>();
                xInQue_.FreeTensor(xIn);
                SyncV2S();
                sumBf = AccumulateBf16Chunk(xFp32, curLen32, sumBf);
                SyncS2V();
            }
            meanVal = RneBf16(sumBf / hFullF);

            // Pass 1b: 严格左到右 bf16 顺序累加方差
            float varSumBf = 0.0f;
            for (uint64_t off = 0ULL; off < H; off += chunkCols) {
                const uint64_t curLen = (H - off > chunkCols) ? chunkCols : (H - off);
                const uint32_t curLen32 = static_cast<uint32_t>(curLen);
                LocalTensor<T> xIn = xInQue_.AllocTensor<T>();
                CopyGmToUb1D<T>(xIn, xPtr_ + rowBase + off, curLen);
                xInQue_.EnQue(xIn);
                xIn = xInQue_.DeQue<T>();
                Cast(xFp32, xIn, RoundMode::CAST_NONE, curLen32);
                PipeBarrier<PIPE_V>();
                xInQue_.FreeTensor(xIn);
                Adds(xFp32, xFp32, -meanVal, static_cast<int32_t>(curLen32));
                PipeBarrier<PIPE_V>();
                Cast(tmpBf16, xFp32, RoundMode::CAST_RINT, curLen32);
                PipeBarrier<PIPE_V>();
                Cast(xFp32, tmpBf16, RoundMode::CAST_NONE, curLen32);
                PipeBarrier<PIPE_V>();
                Mul(sqOrGammaFp32, xFp32, xFp32, static_cast<int32_t>(curLen32));
                PipeBarrier<PIPE_V>();
                Cast(tmpBf16, sqOrGammaFp32, RoundMode::CAST_RINT, curLen32);
                PipeBarrier<PIPE_V>();
                Cast(sqOrGammaFp32, tmpBf16, RoundMode::CAST_NONE, curLen32);
                PipeBarrier<PIPE_V>();
                SyncV2S();
                varSumBf = AccumulateBf16Chunk(sqOrGammaFp32, curLen32, varSumBf);
                SyncS2V();
            }
            const float rawVar = RneBf16(varSumBf / hFullF);
            varVal = (rawVar < 0.0f) ? 0.0f : rawVar;
        } else {
            // Pass 1: 分块向量化 Chan-Welford 规约（块内两步补偿均值 + TwoSum 补偿归一化方差合并）
            uint64_t countAcc = 0ULL;
            float meanHi = 0.0f;
            float varAcc = 0.0f;

            for (uint64_t off = 0ULL; off < H; off += chunkCols) {
                const uint64_t curLen = (H - off > chunkCols) ? chunkCols : (H - off);
                const uint32_t curLen32 = static_cast<uint32_t>(curLen);
                const float curLenF = static_cast<float>(static_cast<int32_t>(curLen32));

                LocalTensor<T> xIn = xInQue_.AllocTensor<T>();
                CopyGmToUb1D<T>(xIn, xPtr_ + rowBase + off, curLen);
                xInQue_.EnQue(xIn);
                xIn = xInQue_.DeQue<T>();

                if constexpr (std::is_same_v<T, float>) {
                    const float muC0 = ReduceMeanSafe(xIn, sqOrGammaFp32, curLen32, curLenF);
                    Adds(xIn, xIn, -muC0, static_cast<int32_t>(curLen32));
                    PipeBarrier<PIPE_V>();
                    float deltaC = 0.0f;
                    if (IsFiniteF32(muC0)) {
                        const float d = ReduceMeanSafe(xIn, sqOrGammaFp32, curLen32, curLenF);
                        if (IsFiniteF32(d)) {
                            deltaC = d;
                            Adds(xIn, xIn, -deltaC, static_cast<int32_t>(curLen32));
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    const float varC = ComputeCenteredVarSafe(xIn, sqOrGammaFp32, curLen32, curLenF, muC0);
                    xInQue_.FreeTensor(xIn);
                    ChanWelfordMerge(countAcc, meanHi, meanLo, varAcc, curLen, muC0, deltaC, varC);
                } else {
                    LocalTensor<float> xFp32 = xFp32Buf_.Get<float>();
                    Cast(xFp32, xIn, RoundMode::CAST_NONE, curLen32);
                    PipeBarrier<PIPE_V>();
                    xInQue_.FreeTensor(xIn);

                    const float muC0 = ReduceMeanSafe(xFp32, sqOrGammaFp32, curLen32, curLenF);
                    Adds(xFp32, xFp32, -muC0, static_cast<int32_t>(curLen32));
                    PipeBarrier<PIPE_V>();
                    float deltaC = 0.0f;
                    if (IsFiniteF32(muC0)) {
                        const float d = ReduceMeanSafe(xFp32, sqOrGammaFp32, curLen32, curLenF);
                        if (IsFiniteF32(d)) {
                            deltaC = d;
                            Adds(xFp32, xFp32, -deltaC, static_cast<int32_t>(curLen32));
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    const float varC = ComputeCenteredVarSafe(xFp32, sqOrGammaFp32, curLen32, curLenF, muC0);
                    ChanWelfordMerge(countAcc, meanHi, meanLo, varAcc, curLen, muC0, deltaC, varC);
                }
            }

            meanVal = meanHi;
            varVal = (varAcc < 0.0f) ? 0.0f : varAcc;
        }
        const float rstdVal = ComputeRstd(varVal + eps);

        if (hasMean_) {
            meanFp32.SetValue(0, meanVal);
        }
        if (hasRstd_) {
            rstdFp32.SetValue(0, rstdVal);
        }
        FlushMeanRstdBatch(rowIdx, 1U);

        // Pass 2: 归一化 + 仿射变换 + 写回 y
        for (uint64_t off = 0ULL; off < H; off += chunkCols) {
            const uint64_t curLen = (H - off > chunkCols) ? chunkCols : (H - off);
            const uint32_t curLen32 = static_cast<uint32_t>(curLen);

            if (hasGamma_) {
                LoadChunkParamToFp32(sqOrGammaFp32, gammaPtr_, true, 1.0f, rowIdx, off, curLen);
            }
            if (hasBeta_) {
                LoadChunkParamToFp32(betaFp32, betaPtr_, true, 0.0f, rowIdx, off, curLen);
            }

            LocalTensor<T> xIn = xInQue_.AllocTensor<T>();
            CopyGmToUb1D<T>(xIn, xPtr_ + rowBase + off, curLen);
            xInQue_.EnQue(xIn);
            xIn = xInQue_.DeQue<T>();

            LocalTensor<T> yOut = yOutQue_.AllocTensor<T>();

            if constexpr (std::is_same_v<T, float>) {
                Adds(xIn, xIn, -meanVal, static_cast<int32_t>(curLen32));
                PipeBarrier<PIPE_V>();
                if (IsFiniteF32(meanLo) && meanLo != 0.0f) {
                    Adds(xIn, xIn, -meanLo, static_cast<int32_t>(curLen32));
                    PipeBarrier<PIPE_V>();
                }
                Muls(xIn, xIn, rstdVal, static_cast<int32_t>(curLen32));
                PipeBarrier<PIPE_V>();
                if (hasGamma_) {
                    Mul(xIn, xIn, sqOrGammaFp32, static_cast<int32_t>(curLen32));
                    PipeBarrier<PIPE_V>();
                }
                if (hasBeta_) {
                    Add(yOut, xIn, betaFp32, static_cast<int32_t>(curLen32));
                } else {
                    Adds(yOut, xIn, 0.0f, static_cast<int32_t>(curLen32));
                }
                PipeBarrier<PIPE_V>();
                xInQue_.FreeTensor(xIn);
            } else {
                LocalTensor<float> xFp32 = xFp32Buf_.Get<float>();
                Cast(xFp32, xIn, RoundMode::CAST_NONE, curLen32);
                PipeBarrier<PIPE_V>();
                xInQue_.FreeTensor(xIn);

                Adds(xFp32, xFp32, -meanVal, static_cast<int32_t>(curLen32));
                PipeBarrier<PIPE_V>();
                if constexpr (std::is_same_v<T, bfloat16_t>) {
                    Cast(yOut, xFp32, RoundMode::CAST_RINT, curLen32);
                    PipeBarrier<PIPE_V>();
                    Cast(xFp32, yOut, RoundMode::CAST_NONE, curLen32);
                    PipeBarrier<PIPE_V>();
                } else if (IsFiniteF32(meanLo) && meanLo != 0.0f) {
                    Adds(xFp32, xFp32, -meanLo, static_cast<int32_t>(curLen32));
                    PipeBarrier<PIPE_V>();
                }
                Muls(xFp32, xFp32, rstdVal, static_cast<int32_t>(curLen32));
                PipeBarrier<PIPE_V>();
                if (hasGamma_) {
                    Mul(xFp32, xFp32, sqOrGammaFp32, static_cast<int32_t>(curLen32));
                    PipeBarrier<PIPE_V>();
                }
                if (hasBeta_) {
                    Add(xFp32, xFp32, betaFp32, static_cast<int32_t>(curLen32));
                    PipeBarrier<PIPE_V>();
                }
                Cast(yOut, xFp32, RoundMode::CAST_RINT, curLen32);
                PipeBarrier<PIPE_V>();
            }

            yOutQue_.EnQue(yOut);
            yOut = yOutQue_.DeQue<T>();
            CopyUbToGm1D<T>(yPtr_ + rowBase + off, yOut, curLen);
            yOutQue_.FreeTensor(yOut);
        }
    }
}

template <typename T, typename U, bool EnableAlignedBroadcastPrefix, bool EnableAlignedBroadcastDma, bool BatchRowStats>
__aicore__ inline void LayerNormV3<T, U, EnableAlignedBroadcastPrefix, EnableAlignedBroadcastDma, BatchRowStats>::ProcessCrossCoreReduce()
{
    const uint64_t groupCores = static_cast<uint64_t>(tiling_->groupCores);
    const uint64_t rowIdx = static_cast<uint64_t>(blockIdx_) / groupCores;
    const uint64_t localRank = static_cast<uint64_t>(blockIdx_) % groupCores;
    const uint64_t H = tiling_->innerSize;
    const uint64_t chunkCols = static_cast<uint64_t>(tiling_->chunkCols);
    const uint64_t rowBase = rowIdx * H;

    const uint64_t totalChunks = (H + chunkCols - 1ULL) / chunkCols;
    const uint64_t cFormer = totalChunks % groupCores;
    const uint64_t cBase = totalChunks / groupCores;
    const uint64_t myChunks = (localRank < cFormer) ? (cBase + 1ULL) : cBase;
    const uint64_t myStartChunk = (localRank < cFormer)
                                      ? (localRank * (cBase + 1ULL))
                                      : (cFormer * (cBase + 1ULL) + (localRank - cFormer) * cBase);

    LocalTensor<float> sqOrGammaFp32 = sqFp32Buf_.Get<float>();
    LocalTensor<float> betaFp32 = betaFp32Buf_.Get<float>();

    // Phase 1: 本核负责的 chunk 区间执行局部 Chan-Welford（块内两步补偿均值 + TwoSum 补偿归一化方差合并）
    uint64_t countAcc = 0ULL;
    float meanHi = 0.0f;
    float meanLo = 0.0f;
    float varAcc = 0.0f;

    for (uint64_t ci = 0ULL; ci < myChunks; ++ci) {
        const uint64_t off = (myStartChunk + ci) * chunkCols;
        const uint64_t curLen = (H - off > chunkCols) ? chunkCols : (H - off);
        const uint32_t curLen32 = static_cast<uint32_t>(curLen);
        const float curLenF = static_cast<float>(static_cast<int32_t>(curLen32));

        LocalTensor<T> xIn = xInQue_.AllocTensor<T>();
        CopyGmToUb1D<T>(xIn, xPtr_ + rowBase + off, curLen);
        xInQue_.EnQue(xIn);
        xIn = xInQue_.DeQue<T>();

        if constexpr (std::is_same_v<T, float>) {
            const float muC0 = ReduceMeanSafe(xIn, sqOrGammaFp32, curLen32, curLenF);
            Adds(xIn, xIn, -muC0, static_cast<int32_t>(curLen32));
            PipeBarrier<PIPE_V>();
            float deltaC = 0.0f;
            if (IsFiniteF32(muC0)) {
                const float d = ReduceMeanSafe(xIn, sqOrGammaFp32, curLen32, curLenF);
                if (IsFiniteF32(d)) {
                    deltaC = d;
                    Adds(xIn, xIn, -deltaC, static_cast<int32_t>(curLen32));
                    PipeBarrier<PIPE_V>();
                }
            }
            const float varC = ComputeCenteredVarSafe(xIn, sqOrGammaFp32, curLen32, curLenF, muC0);
            xInQue_.FreeTensor(xIn);
            ChanWelfordMerge(countAcc, meanHi, meanLo, varAcc, curLen, muC0, deltaC, varC);
        } else {
            LocalTensor<float> xFp32 = xFp32Buf_.Get<float>();
            Cast(xFp32, xIn, RoundMode::CAST_NONE, curLen32);
            PipeBarrier<PIPE_V>();
            xInQue_.FreeTensor(xIn);

            const float muC0 = ReduceMeanSafe(xFp32, sqOrGammaFp32, curLen32, curLenF);
            Adds(xFp32, xFp32, -muC0, static_cast<int32_t>(curLen32));
            PipeBarrier<PIPE_V>();
            float deltaC = 0.0f;
            if (IsFiniteF32(muC0)) {
                const float d = ReduceMeanSafe(xFp32, sqOrGammaFp32, curLen32, curLenF);
                if (IsFiniteF32(d)) {
                    deltaC = d;
                    Adds(xFp32, xFp32, -deltaC, static_cast<int32_t>(curLen32));
                    PipeBarrier<PIPE_V>();
                }
            }
            const float varC = ComputeCenteredVarSafe(xFp32, sqOrGammaFp32, curLen32, curLenF, muC0);
            ChanWelfordMerge(countAcc, meanHi, meanLo, varAcc, curLen, muC0, deltaC, varC);
        }
    }

    // 写入 32B 隔离槽位 workspace[(rowIdx * groupCores + localRank) * 8]:
    // float[0..2] = (meanHi, meanLo, varAcc); uint32[4..5] = exact 64-bit countAcc (lo, hi)
    LocalTensor<float> slotFp32 = meanFp32Buf_.Get<float>();
    LocalTensor<uint32_t> slotU32 = slotFp32.ReinterpretCast<uint32_t>();
    Duplicate<float>(slotFp32, 0.0f, 8);
    SyncV2S();
    slotFp32.SetValue(0, meanHi);
    slotFp32.SetValue(1, meanLo);
    slotFp32.SetValue(2, varAcc);
    slotU32.SetValue(4, static_cast<uint32_t>(countAcc & 0xFFFFFFFFULL));
    slotU32.SetValue(5, static_cast<uint32_t>(countAcc >> 32));
    SyncS2V();
    LocalTensor<float> slotOut = meanOutQue_.AllocTensor<float>();
    // 使用 int32_t Adds(0) 保位搬运，防止 uint32 countAcc 触发浮点 FTZ 归零
    Adds(slotOut.ReinterpretCast<int32_t>(), slotFp32.ReinterpretCast<int32_t>(), 0, 8);
    PipeBarrier<PIPE_V>();
    meanOutQue_.EnQue(slotOut);
    slotOut = meanOutQue_.DeQue<float>();
    CopyUbToGm1D<float>(wsPtr_ + (rowIdx * groupCores + localRank) * 8ULL, slotOut, 8ULL);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    meanOutQue_.FreeTensor(slotOut);

    // 全核同步
    AscendC::SyncAll();

    // Phase 2: 读回本行全部 groupCores 个局部统计并确定性合并
    LocalTensor<float> wsIn = wsInQue_.AllocTensor<float>();
    CopyGmToUb1D<float>(wsIn, wsPtr_ + rowIdx * groupCores * 8ULL, groupCores * 8ULL);
    wsInQue_.EnQue(wsIn);
    wsIn = wsInQue_.DeQue<float>();
    LocalTensor<uint32_t> wsInU32 = wsIn.ReinterpretCast<uint32_t>();
    SyncV2S();

    uint64_t gCount = 0ULL;
    float gMeanHi = 0.0f;
    float gMeanLo = 0.0f;
    float gVar = 0.0f;
    for (uint64_t r = 0ULL; r < groupCores; ++r) {
        const uint32_t base = static_cast<uint32_t>(r * 8ULL);
        const uint64_t nPart =
            static_cast<uint64_t>(wsInU32.GetValue(base + 4U)) |
            (static_cast<uint64_t>(wsInU32.GetValue(base + 5U)) << 32);
        const float muPartHi = wsIn.GetValue(base + 0U);
        const float muPartLo = wsIn.GetValue(base + 1U);
        const float varPart = wsIn.GetValue(base + 2U);
        ChanWelfordMerge(gCount, gMeanHi, gMeanLo, gVar, nPart, muPartHi, muPartLo, varPart);
    }
    SyncS2V();
    wsInQue_.FreeTensor(wsIn);

    const float meanVal = gMeanHi;
    const float gMeanLow = gMeanLo;
    const float varVal = (gVar < 0.0f) ? 0.0f : gVar;
    const float rstdVal = ComputeRstd(varVal + tiling_->epsilon);

    if (blockIdx_ == 0U && (hasMean_ || hasRstd_)) {
        LocalTensor<float> meanFp32 = meanFp32Buf_.Get<float>();
        LocalTensor<float> rstdFp32 = rstdFp32Buf_.Get<float>();
        const uint64_t totalO = tiling_->outerSize;
        if (totalO == 1ULL) {
            if (hasMean_) {
                meanFp32.SetValue(0, meanVal);
            }
            if (hasRstd_) {
                rstdFp32.SetValue(0, rstdVal);
            }
            FlushMeanRstdBatch(0ULL, 1U);
        } else {
            // 仅由 core 0 汇总并一次性连续写回全部 outerSize 个 mean/rstd，杜绝跨核 32B 缓存行竞争
            if (hasMean_) {
                meanFp32.SetValue(0, meanVal);
            }
            if (hasRstd_) {
                rstdFp32.SetValue(0, rstdVal);
            }
            for (uint64_t rIdx = 1ULL; rIdx < totalO; ++rIdx) {
                LocalTensor<float> wsRow = wsInQue_.AllocTensor<float>();
                CopyGmToUb1D<float>(wsRow, wsPtr_ + rIdx * groupCores * 8ULL, groupCores * 8ULL);
                wsInQue_.EnQue(wsRow);
                wsRow = wsInQue_.DeQue<float>();
                LocalTensor<uint32_t> wsRowU32 = wsRow.ReinterpretCast<uint32_t>();
                SyncV2S();

                uint64_t oCount = 0ULL;
                float oMeanHi = 0.0f;
                float oMeanLo = 0.0f;
                float oVarAcc = 0.0f;
                for (uint64_t r = 0ULL; r < groupCores; ++r) {
                    const uint32_t base = static_cast<uint32_t>(r * 8ULL);
                    const uint64_t nPart =
                        static_cast<uint64_t>(wsRowU32.GetValue(base + 4U)) |
                        (static_cast<uint64_t>(wsRowU32.GetValue(base + 5U)) << 32);
                    const float muPartHi = wsRow.GetValue(base + 0U);
                    const float muPartLo = wsRow.GetValue(base + 1U);
                    const float varPart = wsRow.GetValue(base + 2U);
                    ChanWelfordMerge(oCount, oMeanHi, oMeanLo, oVarAcc, nPart, muPartHi, muPartLo, varPart);
                }
                SyncS2V();
                wsInQue_.FreeTensor(wsRow);

                const float oVar = (oVarAcc < 0.0f) ? 0.0f : oVarAcc;
                const float oRstd = ComputeRstd(oVar + tiling_->epsilon);
                if (hasMean_) {
                    meanFp32.SetValue(static_cast<uint32_t>(rIdx), oMeanHi);
                }
                if (hasRstd_) {
                    rstdFp32.SetValue(static_cast<uint32_t>(rIdx), oRstd);
                }
            }
            FlushMeanRstdBatch(0ULL, static_cast<uint32_t>(totalO));
        }
    }

    // 并行归一化并写回本核负责的 chunk 区间
    for (uint64_t ci = 0ULL; ci < myChunks; ++ci) {
        const uint64_t off = (myStartChunk + ci) * chunkCols;
        const uint64_t curLen = (H - off > chunkCols) ? chunkCols : (H - off);
        const uint32_t curLen32 = static_cast<uint32_t>(curLen);

        if (hasGamma_) {
            LoadChunkParamToFp32(sqOrGammaFp32, gammaPtr_, true, 1.0f, rowIdx, off, curLen);
        }
        if (hasBeta_) {
            LoadChunkParamToFp32(betaFp32, betaPtr_, true, 0.0f, rowIdx, off, curLen);
        }

        LocalTensor<T> xIn = xInQue_.AllocTensor<T>();
        CopyGmToUb1D<T>(xIn, xPtr_ + rowBase + off, curLen);
        xInQue_.EnQue(xIn);
        xIn = xInQue_.DeQue<T>();

        LocalTensor<T> yOut = yOutQue_.AllocTensor<T>();

        if constexpr (std::is_same_v<T, float>) {
            Adds(xIn, xIn, -meanVal, static_cast<int32_t>(curLen32));
            PipeBarrier<PIPE_V>();
            if (IsFiniteF32(gMeanLow) && gMeanLow != 0.0f) {
                Adds(xIn, xIn, -gMeanLow, static_cast<int32_t>(curLen32));
                PipeBarrier<PIPE_V>();
            }
            Muls(xIn, xIn, rstdVal, static_cast<int32_t>(curLen32));
            PipeBarrier<PIPE_V>();
            if (hasGamma_) {
                Mul(xIn, xIn, sqOrGammaFp32, static_cast<int32_t>(curLen32));
                PipeBarrier<PIPE_V>();
            }
            if (hasBeta_) {
                Add(yOut, xIn, betaFp32, static_cast<int32_t>(curLen32));
            } else {
                Adds(yOut, xIn, 0.0f, static_cast<int32_t>(curLen32));
            }
            PipeBarrier<PIPE_V>();
            xInQue_.FreeTensor(xIn);
        } else {
            LocalTensor<float> xFp32 = xFp32Buf_.Get<float>();
            Cast(xFp32, xIn, RoundMode::CAST_NONE, curLen32);
            PipeBarrier<PIPE_V>();
            xInQue_.FreeTensor(xIn);

            Adds(xFp32, xFp32, -meanVal, static_cast<int32_t>(curLen32));
            PipeBarrier<PIPE_V>();
            if (IsFiniteF32(gMeanLow) && gMeanLow != 0.0f) {
                Adds(xFp32, xFp32, -gMeanLow, static_cast<int32_t>(curLen32));
                PipeBarrier<PIPE_V>();
            }
            Muls(xFp32, xFp32, rstdVal, static_cast<int32_t>(curLen32));
            PipeBarrier<PIPE_V>();
            if (hasGamma_) {
                Mul(xFp32, xFp32, sqOrGammaFp32, static_cast<int32_t>(curLen32));
                PipeBarrier<PIPE_V>();
            }
            if (hasBeta_) {
                Add(xFp32, xFp32, betaFp32, static_cast<int32_t>(curLen32));
                PipeBarrier<PIPE_V>();
            }
            Cast(yOut, xFp32, RoundMode::CAST_RINT, curLen32);
            PipeBarrier<PIPE_V>();
        }

        yOutQue_.EnQue(yOut);
        yOut = yOutQue_.DeQue<T>();
        CopyUbToGm1D<T>(yPtr_ + rowBase + off, yOut, curLen);
        yOutQue_.FreeTensor(yOut);
    }
}

template <typename T, typename U, bool EnableAlignedBroadcastPrefix, bool EnableAlignedBroadcastDma, bool BatchRowStats>
__aicore__ inline void LayerNormV3<T, U, EnableAlignedBroadcastPrefix, EnableAlignedBroadcastDma, BatchRowStats>::Process()
{
    if (tiling_ == nullptr || tiling_->outerSize == 0ULL) {
        return;
    }
    if (blockIdx_ >= usedCores_) {
        return;
    }
    if (tiling_->innerSize == 0ULL) {
        ProcessEmptyInner();
        return;
    }

    switch (tiling_->routeMode) {
        case ROUTE_SINGLE_ROW_FULL:
            ProcessSingleRowFull();
            break;
        case ROUTE_MULTI_ROW_BATCH:
            ProcessMultiRowBatch();
            break;
        case ROUTE_LARGE_INNER_CHUNK:
            ProcessLargeInnerChunk();
            break;
        case ROUTE_CROSS_CORE_REDUCE:
            ProcessCrossCoreReduce();
            break;
        default:
            break;
    }
}

} // namespace NsLayerNormV3

#endif // LAYERNORMV3_H
