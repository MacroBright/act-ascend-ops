/*!
 * \file p_relu_grad_update.h
 * \brief PReluGradUpdate 算子 kernel 类定义（Ascend 910B3 四路分层路由 + 全路径 FP32 计算）
 */

#ifndef PRELUGRADUPDATE_H
#define PRELUGRADUPDATE_H

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "p_relu_grad_update_tiling_data.h"
#include "p_relu_grad_update_tiling_key.h"

namespace NsPReluGradUpdate {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint64_t MAX_DATACOPY_BLOCKS = 65535ULL;
constexpr uint64_t VECTOR_ALIGN_ELEMS = 64ULL;

template <typename T>
class PReluGradUpdate {
public:
    __aicore__ inline PReluGradUpdate() {}

    __aicore__ inline void Init(
        GM_ADDR grads, GM_ADDR features, GM_ADDR weights,
        GM_ADDR dx, GM_ADDR update,
        const PReluGradUpdateTilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline uint64_t AlignUp32(uint64_t val) const
    {
        return (val + 31ULL) & ~static_cast<uint64_t>(31ULL);
    }

    __aicore__ inline uint64_t AlignUpElems(uint64_t val, uint64_t align) const
    {
        return ((val + align - 1ULL) / align) * align;
    }

    __aicore__ inline void CopyGmToUb1D(
        const LocalTensor<T>& dstLocal,
        __gm__ T* srcPtr,
        uint64_t count) const
    {
        if (count == 0ULL || srcPtr == nullptr) {
            return;
        }
        const uint64_t bytes = count * sizeof(T);
        const bool aligned =
            ((reinterpret_cast<uint64_t>(srcPtr) & 31ULL) == 0ULL) &&
            ((bytes & 31ULL) == 0ULL) &&
            ((bytes >> 5) <= MAX_DATACOPY_BLOCKS);
        if (aligned) {
            GlobalTensor<T> srcGm;
            srcGm.SetGlobalBuffer(srcPtr, static_cast<uint32_t>(count));
            DataCopy(dstLocal, srcGm, static_cast<uint32_t>(count));
        } else {
            const uint64_t alignedBytes = AlignUp32(bytes);
            const uint8_t rightPadBytes = static_cast<uint8_t>(alignedBytes - bytes);
            GlobalTensor<int8_t> srcBytes;
            srcBytes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(srcPtr), static_cast<uint32_t>(bytes));
            LocalTensor<int8_t> dstBytes = dstLocal.template ReinterpretCast<int8_t>();
            DataCopyExtParams extParams;
            extParams.blockCount = 1U;
            extParams.blockLen = static_cast<uint32_t>(bytes);
            extParams.srcStride = 0U;
            extParams.dstStride = 0U;
            extParams.rsv = 0U;
            DataCopyPadExtParams<int8_t> padParams{
                rightPadBytes > 0U, 0U, rightPadBytes, static_cast<int8_t>(0)};
            DataCopyPad(dstBytes, srcBytes, extParams, padParams);
        }
    }

    __aicore__ inline void CopyUbToGm1D(
        __gm__ T* dstPtr,
        const LocalTensor<T>& srcLocal,
        uint64_t count) const
    {
        if (count == 0ULL || dstPtr == nullptr) {
            return;
        }
        const uint64_t bytes = count * sizeof(T);
        const bool aligned =
            ((reinterpret_cast<uint64_t>(dstPtr) & 31ULL) == 0ULL) &&
            ((bytes & 31ULL) == 0ULL) &&
            ((bytes >> 5) <= MAX_DATACOPY_BLOCKS);
        if (aligned) {
            GlobalTensor<T> dstGm;
            dstGm.SetGlobalBuffer(dstPtr, static_cast<uint32_t>(count));
            DataCopy(dstGm, srcLocal, static_cast<uint32_t>(count));
        } else {
            GlobalTensor<int8_t> dstBytes;
            dstBytes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstPtr), static_cast<uint32_t>(bytes));
            LocalTensor<int8_t> srcBytes = srcLocal.template ReinterpretCast<int8_t>();
            DataCopyExtParams extParams;
            extParams.blockCount = 1U;
            extParams.blockLen = static_cast<uint32_t>(bytes);
            extParams.srcStride = 0U;
            extParams.dstStride = 0U;
            extParams.rsv = 0U;
            DataCopyPad(dstBytes, srcBytes, extParams);
        }
    }

    __aicore__ inline void CopyGmToUb2D(
        const LocalTensor<T>& dstLocal,
        __gm__ T* srcPtr,
        uint32_t rows,
        uint64_t cols,
        uint64_t gmRowStrideElems,
        uint64_t ubRowPitchElems) const
    {
        if (rows == 0U || cols == 0ULL || srcPtr == nullptr) {
            return;
        }
        const uint64_t rowBytes = cols * sizeof(T);
        const uint64_t totalElems = static_cast<uint64_t>(rows) * cols;
        const uint64_t totalBytes = totalElems * sizeof(T);
        const bool canFastCopy =
            (gmRowStrideElems == cols) &&
            (ubRowPitchElems == cols) &&
            ((reinterpret_cast<uint64_t>(srcPtr) & 31ULL) == 0ULL) &&
            ((rowBytes & 31ULL) == 0ULL) &&
            ((totalBytes >> 5) <= MAX_DATACOPY_BLOCKS);
        if (canFastCopy) {
            GlobalTensor<T> srcGm;
            srcGm.SetGlobalBuffer(srcPtr, static_cast<uint32_t>(totalElems));
            DataCopy(dstLocal, srcGm, static_cast<uint32_t>(totalElems));
        } else {
            const uint64_t ubRowBytes = ubRowPitchElems * sizeof(T);
            const uint64_t alignedRowBytes = AlignUp32(rowBytes);
            const uint8_t rightPadBytes = static_cast<uint8_t>(alignedRowBytes - rowBytes);
            const uint64_t spanBytes =
                (static_cast<uint64_t>(rows - 1U) * gmRowStrideElems + cols) * sizeof(T);
            GlobalTensor<int8_t> srcBytes;
            srcBytes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(srcPtr), static_cast<uint32_t>(spanBytes));
            LocalTensor<int8_t> dstBytes = dstLocal.template ReinterpretCast<int8_t>();
            DataCopyExtParams extParams;
            extParams.blockCount = static_cast<uint16_t>(rows);
            extParams.blockLen = static_cast<uint32_t>(rowBytes);
            extParams.srcStride = static_cast<uint32_t>((gmRowStrideElems - cols) * sizeof(T));
            extParams.dstStride = static_cast<uint32_t>((ubRowBytes - alignedRowBytes) >> 5);
            extParams.rsv = 0U;
            DataCopyPadExtParams<int8_t> padParams{
                rightPadBytes > 0U, 0U, rightPadBytes, static_cast<int8_t>(0)};
            DataCopyPad(dstBytes, srcBytes, extParams, padParams);
        }
    }

    __aicore__ inline void CopyUbToGm2D(
        __gm__ T* dstPtr,
        const LocalTensor<T>& srcLocal,
        uint32_t rows,
        uint64_t cols,
        uint64_t gmRowStrideElems,
        uint64_t ubRowPitchElems) const
    {
        if (rows == 0U || cols == 0ULL || dstPtr == nullptr) {
            return;
        }
        const uint64_t rowBytes = cols * sizeof(T);
        const uint64_t totalElems = static_cast<uint64_t>(rows) * cols;
        const uint64_t totalBytes = totalElems * sizeof(T);
        const bool canFastCopy =
            (gmRowStrideElems == cols) &&
            (ubRowPitchElems == cols) &&
            ((reinterpret_cast<uint64_t>(dstPtr) & 31ULL) == 0ULL) &&
            ((rowBytes & 31ULL) == 0ULL) &&
            ((totalBytes >> 5) <= MAX_DATACOPY_BLOCKS);
        if (canFastCopy) {
            GlobalTensor<T> dstGm;
            dstGm.SetGlobalBuffer(dstPtr, static_cast<uint32_t>(totalElems));
            DataCopy(dstGm, srcLocal, static_cast<uint32_t>(totalElems));
        } else {
            const uint64_t ubRowBytes = ubRowPitchElems * sizeof(T);
            const uint64_t alignedRowBytes = AlignUp32(rowBytes);
            const uint64_t spanBytes =
                (static_cast<uint64_t>(rows - 1U) * gmRowStrideElems + cols) * sizeof(T);
            GlobalTensor<int8_t> dstBytes;
            dstBytes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstPtr), static_cast<uint32_t>(spanBytes));
            LocalTensor<int8_t> srcBytes = srcLocal.template ReinterpretCast<int8_t>();
            DataCopyExtParams extParams;
            extParams.blockCount = static_cast<uint16_t>(rows);
            extParams.blockLen = static_cast<uint32_t>(rowBytes);
            extParams.srcStride = static_cast<uint32_t>((ubRowBytes - alignedRowBytes) >> 5);
            extParams.dstStride = static_cast<uint32_t>((gmRowStrideElems - cols) * sizeof(T));
            extParams.rsv = 0U;
            DataCopyPad(dstBytes, srcBytes, extParams);
        }
    }

    __aicore__ inline float ReadGmScalarAsFp32(__gm__ T* ptr, uint64_t idx)
    {
        if constexpr (std::is_same_v<T, float>) {
            GlobalTensor<float> gm;
            gm.SetGlobalBuffer(ptr + idx, 1U);
            return gm.GetValue(0U);
        } else {
            LocalTensor<T> sRaw = scalarTmpRawBuf_.Get<T>();
            LocalTensor<float> sFp32 = scalarTmpFp32Buf_.Get<float>();
            CopyGmToUb1D(sRaw, ptr + idx, 1ULL);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Cast(sFp32, sRaw, RoundMode::CAST_NONE, 1U);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
            const float val = sFp32.GetValue(0U);
            SetFlag<HardEvent::S_V>(EVENT_ID1);
            WaitFlag<HardEvent::S_V>(EVENT_ID1);
            return val;
        }
    }

    __aicore__ inline void LoadWeightCacheToUb()
    {
        if (tiling_.cacheWeightsInUb == 0U) {
            return;
        }
        const uint64_t dimC = tiling_.dimC;
        const uint64_t alignElems = 32ULL / sizeof(T);
        const uint32_t alignedC = static_cast<uint32_t>(AlignUpElems(dimC, alignElems));
        if constexpr (std::is_same_v<T, float>) {
            LocalTensor<float> wFp32 = wCacheFp32Buf_.Get<float>();
            CopyGmToUb1D(wFp32, weightsPtr_, dimC);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            LocalTensor<T> wRaw = wCacheRawBuf_.Get<T>();
            LocalTensor<float> wFp32 = wCacheFp32Buf_.Get<float>();
            CopyGmToUb1D(wRaw, weightsPtr_, dimC);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(wFp32, wRaw, RoundMode::CAST_NONE, alignedC);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        }
    }

    __aicore__ inline float ReadWeightFp32(uint64_t cIdx)
    {
        if (tiling_.cacheWeightsInUb != 0U) {
            LocalTensor<float> wFp32 = wCacheFp32Buf_.Get<float>();
            return wFp32.GetValue(static_cast<uint32_t>(cIdx));
        }
        return ReadGmScalarAsFp32(weightsPtr_, cIdx);
    }

    // Unified FP32 compute for scalar weight (Route 0 & Route 1)
    __aicore__ inline void ComputeScalarWeightTile(uint64_t validElems, float wScalar)
    {
        const uint64_t alignElems = 32ULL / sizeof(T);
        const uint32_t validAligned32 = static_cast<uint32_t>(AlignUpElems(validElems, alignElems));
        const uint32_t calcCount = static_cast<uint32_t>(AlignUpElems(validAligned32, VECTOR_ALIGN_ELEMS));

        LocalTensor<T> gradsLocal = inQueueGrads_.DeQue<T>();
        LocalTensor<T> featuresLocal = inQueueFeatures_.DeQue<T>();
        LocalTensor<T> dxLocal = outQueueDx_.AllocTensor<T>();
        LocalTensor<T> updateLocal = outQueueUpdate_.AllocTensor<T>();

        LocalTensor<float> wMulGrad = wMulGradBuf_.Get<float>();
        LocalTensor<float> fMulGrad = fMulGradBuf_.Get<float>();
        LocalTensor<float> zeroFp32 = zeroBuf_.Get<float>();
        LocalTensor<uint8_t> gtMask = maskBuf_.Get<uint8_t>();

        if constexpr (std::is_same_v<T, float>) {
            if (calcCount > validAligned32) {
                Duplicate(gradsLocal[validAligned32], 0.0f, calcCount - validAligned32);
                Duplicate(featuresLocal[validAligned32], 0.0f, calcCount - validAligned32);
                PipeBarrier<PIPE_V>();
            }
            Muls(wMulGrad, gradsLocal, wScalar, calcCount);
            Mul(fMulGrad, featuresLocal, gradsLocal, calcCount);
            Compares(gtMask, featuresLocal, 0.0f, CMPMODE::GT, calcCount);
            PipeBarrier<PIPE_V>();
            Select(dxLocal, gtMask, gradsLocal, wMulGrad, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcCount);
            Select(updateLocal, gtMask, zeroFp32, fMulGrad, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcCount);
        } else {
            LocalTensor<float> gradsFp32 = gradsFp32Buf_.Get<float>();
            LocalTensor<float> featuresFp32 = featuresFp32Buf_.Get<float>();
            Cast(gradsFp32, gradsLocal, RoundMode::CAST_NONE, validAligned32);
            Cast(featuresFp32, featuresLocal, RoundMode::CAST_NONE, validAligned32);
            if (calcCount > validAligned32) {
                Duplicate(gradsFp32[validAligned32], 0.0f, calcCount - validAligned32);
                Duplicate(featuresFp32[validAligned32], 0.0f, calcCount - validAligned32);
            }
            PipeBarrier<PIPE_V>();
            Muls(wMulGrad, gradsFp32, wScalar, calcCount);
            Mul(fMulGrad, featuresFp32, gradsFp32, calcCount);
            Compares(gtMask, featuresFp32, 0.0f, CMPMODE::GT, calcCount);
            PipeBarrier<PIPE_V>();
            // featuresFp32 is now dead -> reuse as dxFp32 (zero aliasing)
            Select(featuresFp32, gtMask, gradsFp32, wMulGrad, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcCount);
            PipeBarrier<PIPE_V>();
            Cast(dxLocal, featuresFp32, RoundMode::CAST_RINT, validAligned32);
            // gradsFp32 is now dead -> reuse as updateFp32 (zero aliasing)
            Select(gradsFp32, gtMask, zeroFp32, fMulGrad, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcCount);
            PipeBarrier<PIPE_V>();
            Cast(updateLocal, gradsFp32, RoundMode::CAST_RINT, validAligned32);
        }

        inQueueGrads_.FreeTensor(gradsLocal);
        inQueueFeatures_.FreeTensor(featuresLocal);
        outQueueDx_.EnQue(dxLocal);
        outQueueUpdate_.EnQue(updateLocal);
    }

    // Unified FP32 compute for vector weight in wVecBuf_ (Route 2)
    __aicore__ inline void ComputeVectorWeightTile(uint64_t validAligned32)
    {
        const uint32_t valid32 = static_cast<uint32_t>(validAligned32);
        const uint32_t calcCount = static_cast<uint32_t>(AlignUpElems(validAligned32, VECTOR_ALIGN_ELEMS));

        LocalTensor<T> gradsLocal = inQueueGrads_.DeQue<T>();
        LocalTensor<T> featuresLocal = inQueueFeatures_.DeQue<T>();
        LocalTensor<T> dxLocal = outQueueDx_.AllocTensor<T>();
        LocalTensor<T> updateLocal = outQueueUpdate_.AllocTensor<T>();

        LocalTensor<float> wVecFp32 = wVecBuf_.Get<float>();
        LocalTensor<float> wMulGrad = wMulGradBuf_.Get<float>();
        LocalTensor<float> fMulGrad = fMulGradBuf_.Get<float>();
        LocalTensor<float> zeroFp32 = zeroBuf_.Get<float>();
        LocalTensor<uint8_t> gtMask = maskBuf_.Get<uint8_t>();

        if constexpr (std::is_same_v<T, float>) {
            if (calcCount > valid32) {
                Duplicate(gradsLocal[valid32], 0.0f, calcCount - valid32);
                Duplicate(featuresLocal[valid32], 0.0f, calcCount - valid32);
                Duplicate(wVecFp32[valid32], 0.0f, calcCount - valid32);
                PipeBarrier<PIPE_V>();
            }
            Mul(wMulGrad, gradsLocal, wVecFp32, calcCount);
            Mul(fMulGrad, featuresLocal, gradsLocal, calcCount);
            Compares(gtMask, featuresLocal, 0.0f, CMPMODE::GT, calcCount);
            PipeBarrier<PIPE_V>();
            Select(dxLocal, gtMask, gradsLocal, wMulGrad, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcCount);
            Select(updateLocal, gtMask, zeroFp32, fMulGrad, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcCount);
        } else {
            LocalTensor<float> gradsFp32 = gradsFp32Buf_.Get<float>();
            LocalTensor<float> featuresFp32 = featuresFp32Buf_.Get<float>();
            Cast(gradsFp32, gradsLocal, RoundMode::CAST_NONE, valid32);
            Cast(featuresFp32, featuresLocal, RoundMode::CAST_NONE, valid32);
            if (calcCount > valid32) {
                Duplicate(gradsFp32[valid32], 0.0f, calcCount - valid32);
                Duplicate(featuresFp32[valid32], 0.0f, calcCount - valid32);
                Duplicate(wVecFp32[valid32], 0.0f, calcCount - valid32);
            }
            PipeBarrier<PIPE_V>();
            Mul(wMulGrad, gradsFp32, wVecFp32, calcCount);
            Mul(fMulGrad, featuresFp32, gradsFp32, calcCount);
            Compares(gtMask, featuresFp32, 0.0f, CMPMODE::GT, calcCount);
            PipeBarrier<PIPE_V>();
            Select(featuresFp32, gtMask, gradsFp32, wMulGrad, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcCount);
            PipeBarrier<PIPE_V>();
            Cast(dxLocal, featuresFp32, RoundMode::CAST_RINT, valid32);
            Select(gradsFp32, gtMask, zeroFp32, fMulGrad, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcCount);
            PipeBarrier<PIPE_V>();
            Cast(updateLocal, gradsFp32, RoundMode::CAST_RINT, valid32);
        }

        inQueueGrads_.FreeTensor(gradsLocal);
        inQueueFeatures_.FreeTensor(featuresLocal);
        outQueueDx_.EnQue(dxLocal);
        outQueueUpdate_.EnQue(updateLocal);
    }

    __aicore__ inline void RunScalar1DRange(uint64_t offset, uint64_t length, float wScalar)
    {
        const uint64_t ubTile = tiling_.ubTileElems;
        uint64_t done = 0ULL;
        while (done < length) {
            const uint64_t cur = ((length - done) < ubTile) ? (length - done) : ubTile;
            const uint64_t pos = offset + done;

            LocalTensor<T> gIn = inQueueGrads_.AllocTensor<T>();
            LocalTensor<T> fIn = inQueueFeatures_.AllocTensor<T>();
            CopyGmToUb1D(gIn, gradsPtr_ + pos, cur);
            CopyGmToUb1D(fIn, featuresPtr_ + pos, cur);
            inQueueGrads_.EnQue(gIn);
            inQueueFeatures_.EnQue(fIn);

            ComputeScalarWeightTile(cur, wScalar);

            LocalTensor<T> dxOut = outQueueDx_.DeQue<T>();
            LocalTensor<T> updOut = outQueueUpdate_.DeQue<T>();
            CopyUbToGm1D(dxPtr_ + pos, dxOut, cur);
            CopyUbToGm1D(updatePtr_ + pos, updOut, cur);
            outQueueDx_.FreeTensor(dxOut);
            outQueueUpdate_.FreeTensor(updOut);

            done += cur;
        }
    }

    __aicore__ inline void ProcessScalarWeight1D();
    __aicore__ inline void ProcessChannelSliceScalar();
    __aicore__ inline void ProcessChannelPacked2D();
    __aicore__ inline void ProcessRoute2ASplitN();
    __aicore__ inline void ProcessRoute2ASplitC();
    __aicore__ inline void ProcessRoute2BShortS();
    __aicore__ inline void ProcessGenericNDBroadcast();
    __aicore__ inline void ProcessNDRowChunk(
        uint64_t rowIdx, uint64_t colStart, uint64_t curElems,
        uint64_t gBase, uint64_t fBase, uint64_t wBase);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueGrads_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueFeatures_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueDx_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueUpdate_;

    TBuf<TPosition::VECCALC> wMulGradBuf_;
    TBuf<TPosition::VECCALC> fMulGradBuf_;
    TBuf<TPosition::VECCALC> zeroBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> gradsFp32Buf_;
    TBuf<TPosition::VECCALC> featuresFp32Buf_;
    TBuf<TPosition::VECCALC> wVecBuf_;
    TBuf<TPosition::VECCALC> wCacheRawBuf_;
    TBuf<TPosition::VECCALC> wCacheFp32Buf_;
    TBuf<TPosition::VECCALC> scalarTmpRawBuf_;
    TBuf<TPosition::VECCALC> scalarTmpFp32Buf_;

    __gm__ T* gradsPtr_ = nullptr;
    __gm__ T* featuresPtr_ = nullptr;
    __gm__ T* weightsPtr_ = nullptr;
    __gm__ T* dxPtr_ = nullptr;
    __gm__ T* updatePtr_ = nullptr;

    PReluGradUpdateTilingData tiling_{};
    uint64_t blockIdx_ = 0ULL;
};

template <typename T>
__aicore__ inline void PReluGradUpdate<T>::Init(
    GM_ADDR grads, GM_ADDR features, GM_ADDR weights,
    GM_ADDR dx, GM_ADDR update,
    const PReluGradUpdateTilingData* tilingData)
{
    tiling_ = *tilingData;
    blockIdx_ = static_cast<uint64_t>(GetBlockIdx());
    if (tiling_.totalOut == 0ULL || blockIdx_ >= static_cast<uint64_t>(tiling_.usedCores)) {
        return;
    }

    gradsPtr_ = reinterpret_cast<__gm__ T*>(grads);
    featuresPtr_ = reinterpret_cast<__gm__ T*>(features);
    weightsPtr_ = reinterpret_cast<__gm__ T*>(weights);
    dxPtr_ = reinterpret_cast<__gm__ T*>(dx);
    updatePtr_ = reinterpret_cast<__gm__ T*>(update);

    const uint32_t ubTile = static_cast<uint32_t>(tiling_.ubTileElems);
    const uint32_t queueBytes = ubTile * static_cast<uint32_t>(sizeof(T));
    const uint32_t fp32Bytes = ubTile * static_cast<uint32_t>(sizeof(float));
    const uint32_t maskBytes = static_cast<uint32_t>(AlignUp32(tiling_.ubTileElems / 8ULL));

    pipe_.InitBuffer(inQueueGrads_, BUFFER_NUM, queueBytes);
    pipe_.InitBuffer(inQueueFeatures_, BUFFER_NUM, queueBytes);
    pipe_.InitBuffer(outQueueDx_, BUFFER_NUM, queueBytes);
    pipe_.InitBuffer(outQueueUpdate_, BUFFER_NUM, queueBytes);

    pipe_.InitBuffer(wMulGradBuf_, fp32Bytes);
    pipe_.InitBuffer(fMulGradBuf_, fp32Bytes);
    pipe_.InitBuffer(zeroBuf_, fp32Bytes);
    pipe_.InitBuffer(maskBuf_, maskBytes);

    if constexpr (!std::is_same_v<T, float>) {
        pipe_.InitBuffer(gradsFp32Buf_, fp32Bytes);
        pipe_.InitBuffer(featuresFp32Buf_, fp32Bytes);
        pipe_.InitBuffer(scalarTmpRawBuf_, 32U);
        pipe_.InitBuffer(scalarTmpFp32Buf_, 32U);
    } else if (tiling_.routeMode == ROUTE_GENERIC_ND_BROADCAST) {
        pipe_.InitBuffer(gradsFp32Buf_, fp32Bytes);
        pipe_.InitBuffer(featuresFp32Buf_, fp32Bytes);
    }

    if (tiling_.routeMode == ROUTE_CHANNEL_PACKED_2D ||
        tiling_.routeMode == ROUTE_GENERIC_ND_BROADCAST) {
        pipe_.InitBuffer(wVecBuf_, fp32Bytes);
    }

    if (tiling_.cacheWeightsInUb != 0U) {
        const uint64_t alignElems = 32ULL / sizeof(T);
        const uint64_t alignedC = AlignUpElems(tiling_.dimC, alignElems);
        const uint32_t wFp32Bytes = static_cast<uint32_t>(alignedC * sizeof(float));
        pipe_.InitBuffer(wCacheFp32Buf_, wFp32Bytes);
        if constexpr (!std::is_same_v<T, float>) {
            const uint32_t wRawBytes = static_cast<uint32_t>(alignedC * sizeof(T));
            pipe_.InitBuffer(wCacheRawBuf_, wRawBytes);
        }
    }

    // Pre-fill constant zero buffer once outside the compute loop
    LocalTensor<float> zeroFp32 = zeroBuf_.Get<float>();
    Duplicate(zeroFp32, 0.0f, ubTile);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void PReluGradUpdate<T>::Process()
{
    if (tiling_.totalOut == 0ULL || blockIdx_ >= static_cast<uint64_t>(tiling_.usedCores)) {
        return;
    }

    switch (tiling_.routeMode) {
        case ROUTE_SCALAR_WEIGHT_1D:
            ProcessScalarWeight1D();
            break;
        case ROUTE_CHANNEL_SLICE_SCALAR:
            ProcessChannelSliceScalar();
            break;
        case ROUTE_CHANNEL_PACKED_2D:
            ProcessChannelPacked2D();
            break;
        case ROUTE_GENERIC_ND_BROADCAST:
            ProcessGenericNDBroadcast();
            break;
        default:
            break;
    }
}

template <typename T>
__aicore__ inline void PReluGradUpdate<T>::ProcessScalarWeight1D()
{
    const uint64_t start = blockIdx_ * tiling_.blockFormer;
    if (start >= tiling_.totalOut) {
        return;
    }
    const uint64_t remaining = tiling_.totalOut - start;
    const uint64_t length = (remaining < tiling_.blockFormer) ? remaining : tiling_.blockFormer;
    const float wScalar = ReadGmScalarAsFp32(weightsPtr_, 0ULL);
    RunScalar1DRange(start, length, wScalar);
}

template <typename T>
__aicore__ inline void PReluGradUpdate<T>::ProcessChannelSliceScalar()
{
    LoadWeightCacheToUb();

    const uint64_t taskStart = blockIdx_ * tiling_.blockFormer;
    if (taskStart >= tiling_.taskCount) {
        return;
    }
    const uint64_t taskEnd =
        ((taskStart + tiling_.blockFormer) < tiling_.taskCount)
            ? (taskStart + tiling_.blockFormer)
            : tiling_.taskCount;

    const uint64_t dimC = tiling_.dimC;
    const uint64_t dimS = tiling_.dimS;
    const uint64_t ubTile = tiling_.ubTileElems;

    if (tiling_.sChunks > 0ULL) {
        // S * elemBytes is 32B-aligned: each task is one (n, c, sChunk)
        const uint64_t sChunks = tiling_.sChunks;
        for (uint64_t task = taskStart; task < taskEnd; ++task) {
            const uint64_t sc = task % sChunks;
            const uint64_t sliceIdx = task / sChunks;
            const uint64_t c = sliceIdx % dimC;
            const uint64_t sOff = sc * ubTile;
            const uint64_t cur = ((dimS - sOff) < ubTile) ? (dimS - sOff) : ubTile;
            const uint64_t gmOff = sliceIdx * dimS + sOff;
            const float wScalar = ReadWeightFp32(c);
            RunScalar1DRange(gmOff, cur, wScalar);
        }
    } else {
        // Grouped slices to preserve 32B-disjoint multi-core write ownership
        const uint64_t totalSlices = tiling_.dimN * dimC;
        const uint64_t groupSize = static_cast<uint64_t>(tiling_.splitGroupSize);
        for (uint64_t grp = taskStart; grp < taskEnd; ++grp) {
            const uint64_t sliceStart = grp * groupSize;
            const uint64_t sliceEnd =
                ((sliceStart + groupSize) < totalSlices) ? (sliceStart + groupSize) : totalSlices;
            for (uint64_t sliceIdx = sliceStart; sliceIdx < sliceEnd; ++sliceIdx) {
                const uint64_t c = sliceIdx % dimC;
                const float wScalar = ReadWeightFp32(c);
                RunScalar1DRange(sliceIdx * dimS, dimS, wScalar);
            }
        }
    }
}

template <typename T>
__aicore__ inline void PReluGradUpdate<T>::ProcessChannelPacked2D()
{
    LoadWeightCacheToUb();
    switch (tiling_.route2SubMode) {
        case ROUTE2_SUB_2A_SPLIT_N:
            ProcessRoute2ASplitN();
            break;
        case ROUTE2_SUB_2A_SPLIT_C:
            ProcessRoute2ASplitC();
            break;
        case ROUTE2_SUB_2B_SHORT_S:
            ProcessRoute2BShortS();
            break;
        default:
            break;
    }
}

template <typename T>
__aicore__ inline void PReluGradUpdate<T>::ProcessRoute2ASplitC()
{
    // [1, C], split C in 64-element aligned chunks across cores
    const uint64_t cStart = blockIdx_ * tiling_.blockFormer;
    if (cStart >= tiling_.dimC) {
        return;
    }
    const uint64_t cEnd =
        ((cStart + tiling_.blockFormer) < tiling_.dimC) ? (cStart + tiling_.blockFormer) : tiling_.dimC;
    const uint64_t ubTile = tiling_.ubTileElems;
    const uint64_t alignElems = 32ULL / sizeof(T);

    uint64_t cPos = cStart;
    while (cPos < cEnd) {
        const uint64_t cur = ((cEnd - cPos) < ubTile) ? (cEnd - cPos) : ubTile;
        const uint64_t validAligned32 = AlignUpElems(cur, alignElems);

        // Load weights[cPos .. cPos + cur) into wVecBuf_
        LocalTensor<float> wVecFp32 = wVecBuf_.Get<float>();
        if (tiling_.cacheWeightsInUb != 0U) {
            LocalTensor<float> wCache = wCacheFp32Buf_.Get<float>();
            DataCopy(wVecFp32, wCache[static_cast<uint32_t>(cPos)], static_cast<uint32_t>(validAligned32));
            PipeBarrier<PIPE_V>();
        } else if constexpr (std::is_same_v<T, float>) {
            CopyGmToUb1D(wVecFp32, weightsPtr_ + cPos, cur);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            LocalTensor<T> wTmp = inQueueGrads_.AllocTensor<T>();
            CopyGmToUb1D(wTmp, weightsPtr_ + cPos, cur);
            inQueueGrads_.EnQue(wTmp);
            wTmp = inQueueGrads_.DeQue<T>();
            Cast(wVecFp32, wTmp, RoundMode::CAST_NONE, static_cast<uint32_t>(validAligned32));
            PipeBarrier<PIPE_V>();
            inQueueGrads_.FreeTensor(wTmp);
        }

        LocalTensor<T> gIn = inQueueGrads_.AllocTensor<T>();
        LocalTensor<T> fIn = inQueueFeatures_.AllocTensor<T>();
        CopyGmToUb1D(gIn, gradsPtr_ + cPos, cur);
        CopyGmToUb1D(fIn, featuresPtr_ + cPos, cur);
        inQueueGrads_.EnQue(gIn);
        inQueueFeatures_.EnQue(fIn);

        ComputeVectorWeightTile(validAligned32);

        LocalTensor<T> dxOut = outQueueDx_.DeQue<T>();
        LocalTensor<T> updOut = outQueueUpdate_.DeQue<T>();
        CopyUbToGm1D(dxPtr_ + cPos, dxOut, cur);
        CopyUbToGm1D(updatePtr_ + cPos, updOut, cur);
        outQueueDx_.FreeTensor(dxOut);
        outQueueUpdate_.FreeTensor(updOut);

        // Ensure MTE2 does not overwrite wVecFp32 before V finishes reading it on next iteration
        if (tiling_.cacheWeightsInUb == 0U && std::is_same_v<T, float>) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }

        cPos += cur;
    }
}

template <typename T>
__aicore__ inline void PReluGradUpdate<T>::ProcessRoute2ASplitN()
{
    const uint64_t grpStart = blockIdx_ * tiling_.blockFormer;
    if (grpStart >= tiling_.taskCount) {
        return;
    }
    const uint64_t grpEnd =
        ((grpStart + tiling_.blockFormer) < tiling_.taskCount)
            ? (grpStart + tiling_.blockFormer)
            : tiling_.taskCount;

    const uint64_t groupSize = static_cast<uint64_t>(tiling_.splitGroupSize);
    const uint64_t nStart = grpStart * groupSize;
    const uint64_t nEnd = ((grpEnd * groupSize) < tiling_.dimN) ? (grpEnd * groupSize) : tiling_.dimN;
    const uint64_t dimC = tiling_.dimC;
    const uint64_t cTile = static_cast<uint64_t>(tiling_.cTileElems);
    const uint64_t alignElems = 32ULL / sizeof(T);
    const uint64_t maxRowsPerBatch = static_cast<uint64_t>(tiling_.rowsPerBatch);

    for (uint64_t cOff = 0ULL; cOff < dimC; cOff += cTile) {
        const uint64_t curC = ((dimC - cOff) < cTile) ? (dimC - cOff) : cTile;
        const uint64_t ubRowElems = AlignUpElems(curC, alignElems);
        const uint64_t ubRowLimit = tiling_.ubTileElems / ubRowElems;
        uint64_t batchCap = (ubRowLimit < maxRowsPerBatch) ? ubRowLimit : maxRowsPerBatch;
        if (batchCap == 0ULL) {
            batchCap = 1ULL;
        }

        // Load weights[cOff .. cOff + curC) into wVecBuf_[0 .. ubRowElems)
        LocalTensor<float> wVecFp32 = wVecBuf_.Get<float>();
        if (tiling_.cacheWeightsInUb != 0U) {
            LocalTensor<float> wCache = wCacheFp32Buf_.Get<float>();
            // Copy from wCache[cOff] (cOff is a multiple of 64, hence 32B-aligned)
            DataCopy(wVecFp32, wCache[static_cast<uint32_t>(cOff)], static_cast<uint32_t>(ubRowElems));
            PipeBarrier<PIPE_V>();
        } else if constexpr (std::is_same_v<T, float>) {
            CopyGmToUb1D(wVecFp32, weightsPtr_ + cOff, curC);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            LocalTensor<T> wTmp = inQueueGrads_.AllocTensor<T>();
            CopyGmToUb1D(wTmp, weightsPtr_ + cOff, curC);
            inQueueGrads_.EnQue(wTmp);
            wTmp = inQueueGrads_.DeQue<T>();
            Cast(wVecFp32, wTmp, RoundMode::CAST_NONE, static_cast<uint32_t>(ubRowElems));
            PipeBarrier<PIPE_V>();
            inQueueGrads_.FreeTensor(wTmp);
        }

        // Broadcast row 0 of wVecFp32 to rows 1 .. maxNeeded - 1
        const uint64_t totalRowsForCore = nEnd - nStart;
        const uint64_t maxRowsUsed = (totalRowsForCore < batchCap) ? totalRowsForCore : batchCap;
        for (uint64_t r = 1ULL; r < maxRowsUsed; ++r) {
            DataCopy(wVecFp32[static_cast<uint32_t>(r * ubRowElems)], wVecFp32, static_cast<uint32_t>(ubRowElems));
        }
        if (maxRowsUsed > 1ULL) {
            PipeBarrier<PIPE_V>();
        }

        uint64_t nPos = nStart;
        while (nPos < nEnd) {
            const uint32_t rowsThis = static_cast<uint32_t>(
                ((nEnd - nPos) < batchCap) ? (nEnd - nPos) : batchCap);
            const uint64_t gmOff = nPos * dimC + cOff;
            const uint64_t validAligned32 = static_cast<uint64_t>(rowsThis) * ubRowElems;

            LocalTensor<T> gIn = inQueueGrads_.AllocTensor<T>();
            LocalTensor<T> fIn = inQueueFeatures_.AllocTensor<T>();
            CopyGmToUb2D(gIn, gradsPtr_ + gmOff, rowsThis, curC, dimC, ubRowElems);
            CopyGmToUb2D(fIn, featuresPtr_ + gmOff, rowsThis, curC, dimC, ubRowElems);
            inQueueGrads_.EnQue(gIn);
            inQueueFeatures_.EnQue(fIn);

            ComputeVectorWeightTile(validAligned32);

            LocalTensor<T> dxOut = outQueueDx_.DeQue<T>();
            LocalTensor<T> updOut = outQueueUpdate_.DeQue<T>();
            CopyUbToGm2D(dxPtr_ + gmOff, dxOut, rowsThis, curC, dimC, ubRowElems);
            CopyUbToGm2D(updatePtr_ + gmOff, updOut, rowsThis, curC, dimC, ubRowElems);
            outQueueDx_.FreeTensor(dxOut);
            outQueueUpdate_.FreeTensor(updOut);

            nPos += static_cast<uint64_t>(rowsThis);
        }

        if (tiling_.cacheWeightsInUb == 0U && std::is_same_v<T, float>) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
    }
}

template <typename T>
__aicore__ inline void PReluGradUpdate<T>::ProcessRoute2BShortS()
{
    const uint64_t grpStart = blockIdx_ * tiling_.blockFormer;
    if (grpStart >= tiling_.taskCount) {
        return;
    }
    const uint64_t grpEnd =
        ((grpStart + tiling_.blockFormer) < tiling_.taskCount)
            ? (grpStart + tiling_.blockFormer)
            : tiling_.taskCount;

    const uint64_t totalSlices = tiling_.dimN * tiling_.dimC;
    const uint64_t groupSize = static_cast<uint64_t>(tiling_.splitGroupSize);
    const uint64_t sliceStart = grpStart * groupSize;
    const uint64_t sliceEnd =
        ((grpEnd * groupSize) < totalSlices) ? (grpEnd * groupSize) : totalSlices;

    const uint64_t dimC = tiling_.dimC;
    const uint64_t dimS = tiling_.dimS;
    const uint64_t ubRowElems = static_cast<uint64_t>(tiling_.ubPitchElems);
    const uint64_t batchCap = static_cast<uint64_t>(tiling_.rowsPerBatch);

    uint64_t sPos = sliceStart;
    while (sPos < sliceEnd) {
        const uint32_t rowsThis = static_cast<uint32_t>(
            ((sliceEnd - sPos) < batchCap) ? (sliceEnd - sPos) : batchCap);
        const uint64_t gmOff = sPos * dimS;
        const uint64_t validAligned32 = static_cast<uint64_t>(rowsThis) * ubRowElems;

        LocalTensor<T> gIn = inQueueGrads_.AllocTensor<T>();
        LocalTensor<T> fIn = inQueueFeatures_.AllocTensor<T>();
        CopyGmToUb2D(gIn, gradsPtr_ + gmOff, rowsThis, dimS, dimS, ubRowElems);
        CopyGmToUb2D(fIn, featuresPtr_ + gmOff, rowsThis, dimS, dimS, ubRowElems);
        inQueueGrads_.EnQue(gIn);
        inQueueFeatures_.EnQue(fIn);

        // Expand per-slice scalar weight w_c into wVecBuf_
        LocalTensor<float> wVecFp32 = wVecBuf_.Get<float>();
        for (uint32_t r = 0U; r < rowsThis; ++r) {
            const uint64_t c = (sPos + static_cast<uint64_t>(r)) % dimC;
            const float wVal = ReadWeightFp32(c);
            Duplicate(wVecFp32[static_cast<uint32_t>(static_cast<uint64_t>(r) * ubRowElems)],
                      wVal, static_cast<uint32_t>(ubRowElems));
        }
        PipeBarrier<PIPE_V>();

        ComputeVectorWeightTile(validAligned32);

        LocalTensor<T> dxOut = outQueueDx_.DeQue<T>();
        LocalTensor<T> updOut = outQueueUpdate_.DeQue<T>();
        CopyUbToGm2D(dxPtr_ + gmOff, dxOut, rowsThis, dimS, dimS, ubRowElems);
        CopyUbToGm2D(updatePtr_ + gmOff, updOut, rowsThis, dimS, dimS, ubRowElems);
        outQueueDx_.FreeTensor(dxOut);
        outQueueUpdate_.FreeTensor(updOut);

        sPos += static_cast<uint64_t>(rowsThis);
    }
}

template <typename T>
__aicore__ inline void PReluGradUpdate<T>::ProcessNDRowChunk(
    uint64_t rowIdx, uint64_t colStart, uint64_t curElems,
    uint64_t gBase, uint64_t fBase, uint64_t wBase)
{
    const uint32_t lastAxis = tiling_.ndRank - 1U;
    const uint64_t innerDim = tiling_.ndOutDims[lastAxis];
    const uint64_t gInnerStride = tiling_.ndGradsStrides[lastAxis];
    const uint64_t fInnerStride = tiling_.ndFeaturesStrides[lastAxis];
    const uint64_t wInnerStride = tiling_.ndWeightsStrides[lastAxis];

    const uint64_t alignElems = 32ULL / sizeof(T);
    const uint32_t validAligned32 = static_cast<uint32_t>(AlignUpElems(curElems, alignElems));
    const uint32_t calcCount = static_cast<uint32_t>(AlignUpElems(validAligned32, VECTOR_ALIGN_ELEMS));

    // 1. Prepare weights in wVecBuf_ (FP32)
    LocalTensor<float> wVecFp32 = wVecBuf_.Get<float>();
    if (wInnerStride == 0ULL) {
        const float wVal = ReadGmScalarAsFp32(weightsPtr_, wBase);
        Duplicate(wVecFp32, wVal, calcCount);
        PipeBarrier<PIPE_V>();
    } else if constexpr (std::is_same_v<T, float>) {
        CopyGmToUb1D(wVecFp32, weightsPtr_ + wBase + colStart, curElems);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (calcCount > validAligned32) {
            Duplicate(wVecFp32[validAligned32], 0.0f, calcCount - validAligned32);
            PipeBarrier<PIPE_V>();
        }
    } else {
        LocalTensor<T> wTmp = inQueueGrads_.AllocTensor<T>();
        CopyGmToUb1D(wTmp, weightsPtr_ + wBase + colStart, curElems);
        inQueueGrads_.EnQue(wTmp);
        wTmp = inQueueGrads_.DeQue<T>();
        Cast(wVecFp32, wTmp, RoundMode::CAST_NONE, validAligned32);
        if (calcCount > validAligned32) {
            Duplicate(wVecFp32[validAligned32], 0.0f, calcCount - validAligned32);
        }
        PipeBarrier<PIPE_V>();
        inQueueGrads_.FreeTensor(wTmp);
    }

    // 2. Prepare grads and features into gradsFp32Buf_ / featuresFp32Buf_ (canonical TQue lifecycle)
    LocalTensor<float> gradsFp32 = gradsFp32Buf_.Get<float>();
    LocalTensor<float> featuresFp32 = featuresFp32Buf_.Get<float>();

    if (gInnerStride != 0ULL) {
        LocalTensor<T> gIn = inQueueGrads_.AllocTensor<T>();
        CopyGmToUb1D(gIn, gradsPtr_ + gBase + colStart, curElems);
        inQueueGrads_.EnQue(gIn);
        gIn = inQueueGrads_.DeQue<T>();
        if constexpr (std::is_same_v<T, float>) {
            DataCopy(gradsFp32, gIn, validAligned32);
        } else {
            Cast(gradsFp32, gIn, RoundMode::CAST_NONE, validAligned32);
        }
        if (calcCount > validAligned32) {
            Duplicate(gradsFp32[validAligned32], 0.0f, calcCount - validAligned32);
        }
        inQueueGrads_.FreeTensor(gIn);
    } else {
        const float gVal = ReadGmScalarAsFp32(gradsPtr_, gBase);
        Duplicate(gradsFp32, gVal, calcCount);
    }

    if (fInnerStride != 0ULL) {
        LocalTensor<T> fIn = inQueueFeatures_.AllocTensor<T>();
        CopyGmToUb1D(fIn, featuresPtr_ + fBase + colStart, curElems);
        inQueueFeatures_.EnQue(fIn);
        fIn = inQueueFeatures_.DeQue<T>();
        if constexpr (std::is_same_v<T, float>) {
            DataCopy(featuresFp32, fIn, validAligned32);
        } else {
            Cast(featuresFp32, fIn, RoundMode::CAST_NONE, validAligned32);
        }
        if (calcCount > validAligned32) {
            Duplicate(featuresFp32[validAligned32], 0.0f, calcCount - validAligned32);
        }
        inQueueFeatures_.FreeTensor(fIn);
    } else {
        const float fVal = ReadGmScalarAsFp32(featuresPtr_, fBase);
        Duplicate(featuresFp32, fVal, calcCount);
    }
    PipeBarrier<PIPE_V>();

    LocalTensor<T> dxLocal = outQueueDx_.AllocTensor<T>();
    LocalTensor<T> updateLocal = outQueueUpdate_.AllocTensor<T>();
    LocalTensor<float> wMulGrad = wMulGradBuf_.Get<float>();
    LocalTensor<float> fMulGrad = fMulGradBuf_.Get<float>();
    LocalTensor<float> zeroFp32 = zeroBuf_.Get<float>();
    LocalTensor<uint8_t> gtMask = maskBuf_.Get<uint8_t>();

    Mul(wMulGrad, gradsFp32, wVecFp32, calcCount);
    Mul(fMulGrad, featuresFp32, gradsFp32, calcCount);
    Compares(gtMask, featuresFp32, 0.0f, CMPMODE::GT, calcCount);
    PipeBarrier<PIPE_V>();

    if constexpr (std::is_same_v<T, float>) {
        Select(dxLocal, gtMask, gradsFp32, wMulGrad, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcCount);
        Select(updateLocal, gtMask, zeroFp32, fMulGrad, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcCount);
    } else {
        Select(featuresFp32, gtMask, gradsFp32, wMulGrad, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcCount);
        PipeBarrier<PIPE_V>();
        Cast(dxLocal, featuresFp32, RoundMode::CAST_RINT, validAligned32);
        Select(gradsFp32, gtMask, zeroFp32, fMulGrad, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcCount);
        PipeBarrier<PIPE_V>();
        Cast(updateLocal, gradsFp32, RoundMode::CAST_RINT, validAligned32);
    }

    outQueueDx_.EnQue(dxLocal);
    outQueueUpdate_.EnQue(updateLocal);

    const uint64_t outOff = rowIdx * innerDim + colStart;
    LocalTensor<T> dxOut = outQueueDx_.DeQue<T>();
    LocalTensor<T> updOut = outQueueUpdate_.DeQue<T>();
    CopyUbToGm1D(dxPtr_ + outOff, dxOut, curElems);
    CopyUbToGm1D(updatePtr_ + outOff, updOut, curElems);
    outQueueDx_.FreeTensor(dxOut);
    outQueueUpdate_.FreeTensor(updOut);

    if (wInnerStride != 0ULL && std::is_same_v<T, float>) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
}

template <typename T>
__aicore__ inline void PReluGradUpdate<T>::ProcessGenericNDBroadcast()
{
    const uint64_t taskStart = blockIdx_ * tiling_.blockFormer;
    if (taskStart >= tiling_.taskCount) {
        return;
    }
    const uint64_t taskEnd =
        ((taskStart + tiling_.blockFormer) < tiling_.taskCount)
            ? (taskStart + tiling_.blockFormer)
            : tiling_.taskCount;

    const uint32_t ndRank = tiling_.ndRank;
    const uint64_t innerDim = tiling_.ndOutDims[ndRank - 1U];
    const uint64_t outerRows = tiling_.totalOut / innerDim;
    const uint64_t ubTile = tiling_.ubTileElems;

    if (tiling_.sChunks > 0ULL) {
        const uint64_t sChunks = tiling_.sChunks;
        for (uint64_t task = taskStart; task < taskEnd; ++task) {
            const uint64_t chunkIdx = task % sChunks;
            const uint64_t rowIdx = task / sChunks;
            const uint64_t colStart = chunkIdx * ubTile;
            const uint64_t curElems = ((innerDim - colStart) < ubTile) ? (innerDim - colStart) : ubTile;
            uint64_t gBase = 0ULL;
            uint64_t fBase = 0ULL;
            uint64_t wBase = 0ULL;
            uint64_t rem = rowIdx;
            for (uint32_t d = ndRank - 1U; d > 0U; --d) {
                const uint32_t ax = d - 1U;
                const uint64_t dimVal = tiling_.ndOutDims[ax];
                const uint64_t coord = rem % dimVal;
                rem /= dimVal;
                gBase += coord * tiling_.ndGradsStrides[ax];
                fBase += coord * tiling_.ndFeaturesStrides[ax];
                wBase += coord * tiling_.ndWeightsStrides[ax];
            }
            ProcessNDRowChunk(rowIdx, colStart, curElems, gBase, fBase, wBase);
        }
    } else {
        const uint64_t groupSize = static_cast<uint64_t>(tiling_.splitGroupSize);
        for (uint64_t grp = taskStart; grp < taskEnd; ++grp) {
            const uint64_t rStart = grp * groupSize;
            const uint64_t rEnd = ((rStart + groupSize) < outerRows) ? (rStart + groupSize) : outerRows;
            for (uint64_t rowIdx = rStart; rowIdx < rEnd; ++rowIdx) {
                uint64_t gBase = 0ULL;
                uint64_t fBase = 0ULL;
                uint64_t wBase = 0ULL;
                uint64_t rem = rowIdx;
                for (uint32_t d = ndRank - 1U; d > 0U; --d) {
                    const uint32_t ax = d - 1U;
                    const uint64_t dimVal = tiling_.ndOutDims[ax];
                    const uint64_t coord = rem % dimVal;
                    rem /= dimVal;
                    gBase += coord * tiling_.ndGradsStrides[ax];
                    fBase += coord * tiling_.ndFeaturesStrides[ax];
                    wBase += coord * tiling_.ndWeightsStrides[ax];
                }
                uint64_t colStart = 0ULL;
                while (colStart < innerDim) {
                    const uint64_t curElems = ((innerDim - colStart) < ubTile) ? (innerDim - colStart) : ubTile;
                    ProcessNDRowChunk(rowIdx, colStart, curElems, gBase, fBase, wBase);
                    colStart += curElems;
                }
            }
        }
    }
}

} // namespace NsPReluGradUpdate
#endif // PRELUGRADUPDATE_H
