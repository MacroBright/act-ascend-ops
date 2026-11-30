/*!
 * \file multilabel_margin_loss.h
 * \brief MultilabelMarginLoss 算子 kernel 类定义 (Ascend 910B3, CANN 9.0.0)
 */

#ifndef MULTILABELMARGINLOSS_H
#define MULTILABELMARGINLOSS_H

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "multilabel_margin_loss_tiling_data.h"
#include "multilabel_margin_loss_tiling_key.h"

namespace NsMultilabelMarginLoss {

using namespace AscendC;

constexpr uint32_t MAX_PAD_BLOCK_COUNT = 4095U;
constexpr uint64_t MAX_DATACOPY_BLOCKS = 65535ULL;
constexpr uint64_t FP32_EXACT_INT_MAX = 16777216ULL; // 2^24
constexpr uint32_t SCALAR_BUF_BYTES = 64U;
constexpr uint32_t REDUCE_OUT_BYTES = 64U;

template <typename T, typename TargetT>
class MultilabelMarginLoss {
public:
    __aicore__ inline MultilabelMarginLoss() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR target, GM_ADDR y, GM_ADDR is_target,
        GM_ADDR userWorkspace, const MultilabelMarginLossTilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline uint64_t AlignUp(uint64_t val, uint64_t align) const
    {
        return ((val + align - 1ULL) / align) * align;
    }

    __aicore__ inline uint32_t AlignUpU32(uint32_t val, uint32_t align) const
    {
        return ((val + align - 1U) / align) * align;
    }

    __aicore__ inline float MakeQuietNaN() const
    {
        union {
            uint32_t u;
            float f;
        } bits;
        bits.u = 0x7FC00000U;
        return bits.f;
    }

    __aicore__ inline void KahanAdd(float& sum, float& comp, float val) const
    {
        const float y = val - comp;
        const float t = sum + y;
        const float nextComp = (t - sum) - y;
        comp = (nextComp == nextComp) ? nextComp : 0.0f;
        sum = t;
    }

    __aicore__ inline uint32_t ComputeRowAlignStep(uint32_t cLen) const
    {
        if ((cLen & 7U) == 0U) {
            return 1U;
        }
        if ((cLen & 3U) == 0U) {
            return 2U;
        }
        if ((cLen & 1U) == 0U) {
            return 4U;
        }
        return 8U;
    }

    __aicore__ inline void GetCoreRowRange(uint32_t coreId, uint32_t& startRow, uint32_t& rowCount) const
    {
        const uint32_t N = tiling_->N;
        const uint32_t usedCores = tiling_->usedCoreNum;
        if (usedCores <= 1U) {
            startRow = 0U;
            rowCount = N;
            return;
        }
        const uint32_t rowStep = ComputeRowAlignStep(tiling_->C);
        const uint32_t totalGroups = N / rowStep;
        const uint32_t gBase = totalGroups / usedCores;
        const uint32_t gPivot = totalGroups % usedCores;
        const uint32_t myGroups = gBase + ((coreId < gPivot) ? 1U : 0U);
        const uint32_t startGroup = coreId * gBase + ((coreId < gPivot) ? coreId : gPivot);
        startRow = startGroup * rowStep;
        if (coreId + 1U == usedCores) {
            rowCount = N - startRow;
        } else {
            rowCount = myGroups * rowStep;
        }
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
        const uint64_t bytes = count * static_cast<uint64_t>(sizeof(ElemT));
        const bool canFastCopy =
            ((reinterpret_cast<uint64_t>(srcPtr) & 31ULL) == 0ULL) &&
            ((bytes & 31ULL) == 0ULL) &&
            ((bytes >> 5) <= MAX_DATACOPY_BLOCKS);
        if (canFastCopy) {
            GlobalTensor<ElemT> srcGm;
            srcGm.SetGlobalBuffer(srcPtr, static_cast<uint32_t>(count));
            DataCopy(dstLocal, srcGm, static_cast<uint32_t>(count));
        } else {
            const uint64_t ubBytes = AlignUp(bytes, 32ULL);
            const uint8_t rightPadBytes = static_cast<uint8_t>(ubBytes - bytes);
            GlobalTensor<int8_t> srcBytes;
            srcBytes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(srcPtr), static_cast<uint32_t>(bytes));
            LocalTensor<int8_t> dstBytes = dstLocal.template ReinterpretCast<int8_t>();
            DataCopyExtParams extParams;
            extParams.blockCount = 1U;
            extParams.blockLen = static_cast<uint32_t>(bytes);
            extParams.srcStride = 0U;
            extParams.dstStride = 0U;
            extParams.rsv = 0U;
            DataCopyPadExtParams<int8_t> padParams{rightPadBytes > 0U, 0U, rightPadBytes, static_cast<int8_t>(0)};
            DataCopyPad(dstBytes, srcBytes, extParams, padParams);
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
        const uint64_t bytes = count * static_cast<uint64_t>(sizeof(ElemT));
        const bool canFastCopy =
            ((reinterpret_cast<uint64_t>(dstPtr) & 31ULL) == 0ULL) &&
            ((bytes & 31ULL) == 0ULL) &&
            ((bytes >> 5) <= MAX_DATACOPY_BLOCKS);
        if (canFastCopy) {
            GlobalTensor<ElemT> dstGm;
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

    __aicore__ inline void WriteScalarOutputY(float val)
    {
        LocalTensor<float> lossFp32 = lossFp32Buf_.Get<float>();
        Duplicate(lossFp32, 0.0f, 8U);
        SetFlag<HardEvent::V_S>(EVENT_ID5);
        WaitFlag<HardEvent::V_S>(EVENT_ID5);
        lossFp32.SetValue(0, val);
        SetFlag<HardEvent::S_V>(EVENT_ID5);
        WaitFlag<HardEvent::S_V>(EVENT_ID5);

        LocalTensor<T> outY = outYQue_.AllocTensor<T>();
        if constexpr (std::is_same_v<T, float>) {
            Adds(outY, lossFp32, 0.0f, 8);
        } else {
            Cast(outY, lossFp32, RoundMode::CAST_RINT, 8U);
        }
        PipeBarrier<PIPE_V>();
        outYQue_.EnQue(outY);
        outY = outYQue_.DeQue<T>();
        CopyUbToGm1D<T>(yPtr_, outY, 1ULL);
        outYQue_.FreeTensor(outY);
    }

    __aicore__ inline void FlushRowLossesToY(__gm__ T* dstPtr, uint32_t count)
    {
        if (count == 0U) {
            return;
        }
        const uint32_t vecCount = AlignUpU32(count, 8U);
        LocalTensor<float> lossFp32 = lossFp32Buf_.Get<float>();
        for (uint32_t i = count; i < vecCount; ++i) {
            lossFp32.SetValue(i, 0.0f);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID5);
        WaitFlag<HardEvent::S_V>(EVENT_ID5);

        LocalTensor<T> outY = outYQue_.AllocTensor<T>();
        if constexpr (std::is_same_v<T, float>) {
            Adds(outY, lossFp32, 0.0f, static_cast<int32_t>(vecCount));
        } else {
            Cast(outY, lossFp32, RoundMode::CAST_RINT, vecCount);
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID5);
        WaitFlag<HardEvent::V_S>(EVENT_ID5);
        outYQue_.EnQue(outY);
        outY = outYQue_.DeQue<T>();
        CopyUbToGm1D<T>(dstPtr, outY, static_cast<uint64_t>(count));
        outYQue_.FreeTensor(outY);
    }

    __aicore__ inline void FlushRowLossesToWs(__gm__ float* dstWsPtr, uint32_t count)
    {
        if (count == 0U) {
            return;
        }
        const uint32_t padCount = AlignUpU32(count, 8U);
        LocalTensor<float> lossFp32 = lossFp32Buf_.Get<float>();
        for (uint32_t i = count; i < padCount; ++i) {
            lossFp32.SetValue(i, 0.0f);
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID5);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
        CopyUbToGm1D<float>(dstWsPtr, lossFp32, static_cast<uint64_t>(padCount));
        SetFlag<HardEvent::MTE3_S>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
    }

    __aicore__ inline float FetchGmXAsFloat(uint64_t linearIdx)
    {
        LocalTensor<T> fetchT = scalarFetchBuf_.Get<T>();
        CopyGmToUb1D<T>(fetchT, xPtr_ + linearIdx, 1ULL);
        if constexpr (std::is_same_v<T, float>) {
            SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
            const float v = fetchT.GetValue(0);
            SetFlag<HardEvent::S_MTE2>(EVENT_ID6);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID6);
            return v;
        } else {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
            LocalTensor<float> fetchF = scalarFetchBuf_.Get<float>()[8];
            Cast(fetchF, fetchT, RoundMode::CAST_NONE, 8U);
            SetFlag<HardEvent::V_S>(EVENT_ID6);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            const float v = fetchF.GetValue(0);
            SetFlag<HardEvent::S_MTE2>(EVENT_ID6);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID6);
            return v;
        }
    }

    __aicore__ inline float ScaleCoreSum(float coreSum) const
    {
        const int64_t C = static_cast<int64_t>(tiling_->C);
        const int64_t N = static_cast<int64_t>(tiling_->N);
        if (tiling_->reduction == RED_MEAN) {
            const int64_t cn = C * N;
            if (cn <= static_cast<int64_t>(FP32_EXACT_INT_MAX)) {
                return coreSum / static_cast<float>(cn);
            }
            return (coreSum / static_cast<float>(C)) / static_cast<float>(N);
        }
        return coreSum / static_cast<float>(C);
    }

    __aicore__ inline void FinalizeMultiCoreMeanSum(float coreOut)
    {
        // 每核将标量结果写入独占 32B 槽位 wsPtr_[blockIdx_ * 8]
        LocalTensor<float> lossFp32 = lossFp32Buf_.Get<float>();
        Duplicate(lossFp32, 0.0f, 8U);
        SetFlag<HardEvent::V_S>(EVENT_ID5);
        WaitFlag<HardEvent::V_S>(EVENT_ID5);
        lossFp32.SetValue(0, coreOut);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID5);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
        CopyUbToGm1D<float>(wsPtr_ + static_cast<uint64_t>(blockIdx_) * tiling_->wsCoreStride, lossFp32, 8ULL);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);

        AscendC::SyncAll();

        if (blockIdx_ != 0U) {
            return;
        }

        const uint32_t usedCores = tiling_->usedCoreNum;
        const uint64_t totalSlots = static_cast<uint64_t>(usedCores) * tiling_->wsCoreStride;
        LocalTensor<float> partials = partialsBuf_.Get<float>();
        CopyGmToUb1D<float>(partials, wsPtr_, totalSlots);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID5);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID5);

        float totalSum = 0.0f;
        float totalComp = 0.0f;
        for (uint32_t b = 0U; b < usedCores; ++b) {
            KahanAdd(totalSum, totalComp, partials.GetValue(b * tiling_->wsCoreStride));
        }
        WriteScalarOutputY(totalSum);
    }

    __aicore__ inline void FinalizeMultiCoreNone()
    {
        AscendC::SyncAll();

        if (blockIdx_ != 0U) {
            return;
        }

        const uint32_t usedCores = tiling_->usedCoreNum;
        const uint32_t ubFactor = tiling_->ubFactor;
        const uint64_t wsStride = static_cast<uint64_t>(tiling_->wsCoreStride);
        LocalTensor<float> lossFp32 = lossFp32Buf_.Get<float>();

        for (uint32_t b = 0U; b < usedCores; ++b) {
            uint32_t startRow = 0U;
            uint32_t rows = 0U;
            GetCoreRowRange(b, startRow, rows);
            uint32_t off = 0U;
            while (off < rows) {
                const uint32_t cur = ((rows - off) > ubFactor) ? ubFactor : (rows - off);
                const uint32_t readAligned = AlignUpU32(cur, 8U);
                CopyGmToUb1D<float>(lossFp32, wsPtr_ + static_cast<uint64_t>(b) * wsStride + off, readAligned);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);

                LocalTensor<T> outY = outYQue_.AllocTensor<T>();
                if constexpr (std::is_same_v<T, float>) {
                    Adds(outY, lossFp32, 0.0f, static_cast<int32_t>(readAligned));
                } else {
                    Cast(outY, lossFp32, RoundMode::CAST_RINT, readAligned);
                }
                PipeBarrier<PIPE_V>();
                outYQue_.EnQue(outY);
                outY = outYQue_.DeQue<T>();
                CopyUbToGm1D<T>(yPtr_ + static_cast<uint64_t>(startRow + off), outY, static_cast<uint64_t>(cur));
                outYQue_.FreeTensor(outY);

                SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
                off += cur;
            }
        }
    }

    __aicore__ inline float ComputeRowFullUb(uint32_t rowIdx, bool& hasPendingIsTargetWrite);
    __aicore__ inline float ComputeRowLargeCTiled(uint32_t rowIdx, bool& hasPendingIsTargetWrite);

    __aicore__ inline void ProcessEmptyBatch();
    __aicore__ inline void ProcessRows(bool isFullUb);

private:
    TPipe pipe_;

    TQue<QuePosition::VECIN, 1> xInQue_;
    TQue<QuePosition::VECIN, 1> tgtInQue_;
    TQue<QuePosition::VECOUT, 1> outYQue_;

    TBuf<TPosition::VECCALC> isTargetOutBuf_;
    TBuf<TPosition::VECCALC> xRowBuf_;
    TBuf<TPosition::VECCALC> isTgtFBuf_;
    TBuf<TPosition::VECCALC> accBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    TBuf<TPosition::VECCALC> cmpMaskBuf_;
    TBuf<TPosition::VECCALC> posIdxBuf_;
    TBuf<TPosition::VECCALC> reduceTmpBuf_;
    TBuf<TPosition::VECCALC> reduceOutBuf_;
    TBuf<TPosition::VECCALC> lossFp32Buf_;
    TBuf<TPosition::VECCALC> partialsBuf_;
    TBuf<TPosition::VECCALC> scalarFetchBuf_;

    __gm__ T* xPtr_ = nullptr;
    __gm__ TargetT* targetPtr_ = nullptr;
    __gm__ T* yPtr_ = nullptr;
    __gm__ int32_t* isTargetPtr_ = nullptr;
    __gm__ float* wsPtr_ = nullptr;

    const MultilabelMarginLossTilingData* tiling_ = nullptr;
    uint32_t blockIdx_ = 0U;
};

template <typename T, typename TargetT>
__aicore__ inline void MultilabelMarginLoss<T, TargetT>::Init(
    GM_ADDR x, GM_ADDR target, GM_ADDR y, GM_ADDR is_target,
    GM_ADDR userWorkspace, const MultilabelMarginLossTilingData* tilingData)
{
    tiling_ = tilingData;
    blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
    xPtr_ = reinterpret_cast<__gm__ T*>(x);
    targetPtr_ = reinterpret_cast<__gm__ TargetT*>(target);
    yPtr_ = reinterpret_cast<__gm__ T*>(y);
    isTargetPtr_ = reinterpret_cast<__gm__ int32_t*>(is_target);
    wsPtr_ = reinterpret_cast<__gm__ float*>(userWorkspace);

    if (tiling_ == nullptr || blockIdx_ >= tiling_->usedCoreNum) {
        return;
    }

    const uint32_t ubFactor = (tiling_->ubFactor > 0U) ? tiling_->ubFactor : 64U;
    const uint32_t lossFp32Bytes = AlignUpU32(ubFactor * 4U, 32U);
    const uint32_t outYBytes = AlignUpU32(ubFactor * static_cast<uint32_t>(sizeof(T)), 32U);

    if (tiling_->routeMode == ROUTE_EMPTY_BATCH) {
        pipe_.InitBuffer(lossFp32Buf_, 32U);
        pipe_.InitBuffer(outYQue_, 1, 32U);
        return;
    }

    pipe_.InitBuffer(lossFp32Buf_, lossFp32Bytes);
    pipe_.InitBuffer(outYQue_, 1, outYBytes);
    pipe_.InitBuffer(reduceTmpBuf_, tiling_->reduceTmpBytes);
    pipe_.InitBuffer(reduceOutBuf_, REDUCE_OUT_BYTES);
    pipe_.InitBuffer(scalarFetchBuf_, SCALAR_BUF_BYTES);

    const uint32_t partialsBytes = (tiling_->usedCoreNum > 1U && tiling_->reduction != RED_NONE)
                                       ? AlignUpU32(tiling_->usedCoreNum * 32U, 32U)
                                       : 64U;
    pipe_.InitBuffer(partialsBuf_, partialsBytes);

    if (tiling_->routeMode == ROUTE_ROW_FULL_UB) {
        const uint32_t C = tiling_->C;
        const uint32_t K = tiling_->K;
        const uint32_t cAlign64 = AlignUpU32(C, 64U);
        const uint32_t cAlign8 = AlignUpU32(C, 8U);

        pipe_.InitBuffer(xInQue_, 1, AlignUpU32(C * static_cast<uint32_t>(sizeof(T)), 32U));
        pipe_.InitBuffer(tgtInQue_, 1, AlignUpU32(K * static_cast<uint32_t>(sizeof(TargetT)), 32U));
        pipe_.InitBuffer(isTargetOutBuf_, cAlign8 * 4U);
        pipe_.InitBuffer(posIdxBuf_, cAlign8 * 4U);
        pipe_.InitBuffer(xRowBuf_, cAlign64 * 4U);
        pipe_.InitBuffer(isTgtFBuf_, cAlign64 * 4U);
        pipe_.InitBuffer(accBuf_, cAlign64 * 4U);
        pipe_.InitBuffer(tmpBuf_, cAlign64 * 4U);
        pipe_.InitBuffer(cmpMaskBuf_, AlignUpU32(cAlign64 / 8U, 32U));
    } else if (tiling_->routeMode == ROUTE_LARGE_C_TILED) {
        const uint32_t cF = tiling_->cFactor;
        pipe_.InitBuffer(xInQue_, 1, AlignUpU32(cF * static_cast<uint32_t>(sizeof(T)), 32U));
        pipe_.InitBuffer(tgtInQue_, 1, AlignUpU32(cF * static_cast<uint32_t>(sizeof(TargetT)), 32U));
        pipe_.InitBuffer(isTargetOutBuf_, cF * 4U);
        pipe_.InitBuffer(xRowBuf_, cF * 4U);
        pipe_.InitBuffer(isTgtFBuf_, cF * 4U);
        pipe_.InitBuffer(accBuf_, cF * 4U);
        pipe_.InitBuffer(tmpBuf_, cF * 4U);
        pipe_.InitBuffer(cmpMaskBuf_, AlignUpU32(cF / 8U, 32U));
    }
}

template <typename T, typename TargetT>
__aicore__ inline void MultilabelMarginLoss<T, TargetT>::ProcessEmptyBatch()
{
    if (blockIdx_ != 0U) {
        return;
    }
    if (tiling_->reduction == RED_NONE) {
        return;
    }
    if (tiling_->reduction == RED_SUM) {
        WriteScalarOutputY(0.0f);
    } else {
        WriteScalarOutputY(MakeQuietNaN());
    }
}

template <typename T, typename TargetT>
__aicore__ inline float MultilabelMarginLoss<T, TargetT>::ComputeRowFullUb(
    uint32_t rowIdx, bool& hasPendingIsTargetWrite)
{
    const uint32_t C = tiling_->C;
    const uint32_t K = tiling_->K;
    const uint32_t cAlign64 = AlignUpU32(C, 64U);
    const uint32_t cAlign8 = AlignUpU32(C, 8U);
    const uint32_t labelBlock = (tiling_->labelBlock > 0U) ? tiling_->labelBlock : 16U;

    LocalTensor<int32_t> isTargetOut = isTargetOutBuf_.Get<int32_t>();
    LocalTensor<int32_t> posIdx = posIdxBuf_.Get<int32_t>();
    LocalTensor<float> xRow = xRowBuf_.Get<float>();
    LocalTensor<float> isTgtF = isTgtFBuf_.Get<float>();
    LocalTensor<float> accVec = accBuf_.Get<float>();
    LocalTensor<float> tmpVec = tmpBuf_.Get<float>();
    LocalTensor<uint8_t> cmpMask = cmpMaskBuf_.Get<uint8_t>();
    LocalTensor<float> reduceTmp = reduceTmpBuf_.Get<float>();
    LocalTensor<float> reduceOut = reduceOutBuf_.Get<float>();

    // 若上一行的 isTargetOut 仍在 MTE3 写回，等待写完后再复用
    if (hasPendingIsTargetWrite) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        hasPendingIsTargetWrite = false;
    }

    // 1. 搬入 x[rowIdx] 并升精至 FP32（同时清零 [C, cAlign64) 尾槽防 initcheck）
    Duplicate(xRow, 0.0f, cAlign64);
    Duplicate(isTargetOut, static_cast<int32_t>(0), cAlign8);
    Duplicate(isTgtF, 0.0f, cAlign64);
    PipeBarrier<PIPE_V>();

    LocalTensor<T> xIn = xInQue_.AllocTensor<T>();
    CopyGmToUb1D<T>(xIn, xPtr_ + static_cast<uint64_t>(rowIdx) * C, static_cast<uint64_t>(C));
    xInQue_.EnQue(xIn);
    xIn = xInQue_.DeQue<T>();
    if constexpr (std::is_same_v<T, float>) {
        Adds(xRow, xIn, 0.0f, static_cast<int32_t>(C));
    } else {
        Cast(xRow, xIn, RoundMode::CAST_NONE, C);
    }
    PipeBarrier<PIPE_V>();
    xInQue_.FreeTensor(xIn);

    // 2. 搬入 target[rowIdx]，显式插入 MTE2_S 与 V_S 屏障
    LocalTensor<TargetT> tgtIn = tgtInQue_.AllocTensor<TargetT>();
    CopyGmToUb1D<TargetT>(tgtIn, targetPtr_ + static_cast<uint64_t>(rowIdx) * K, static_cast<uint64_t>(K));
    tgtInQue_.EnQue(tgtIn);
    tgtIn = tgtInQue_.DeQue<TargetT>();
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    SetFlag<HardEvent::V_S>(EVENT_ID1);
    WaitFlag<HardEvent::V_S>(EVENT_ID1);

    // 3. 首次扫描 target：首个 < 0 截断，统计 0 <= t < C 出现次数并收集唯一正类
    uint32_t uCnt = 0U;
    for (uint32_t k = 0U; k < K; ++k) {
        const int64_t tt = static_cast<int64_t>(tgtIn.GetValue(k));
        if (tt < 0) {
            break;
        }
        if (tt >= static_cast<int64_t>(C)) {
            continue;
        }
        const uint32_t idx = static_cast<uint32_t>(tt);
        const int32_t prev = isTargetOut.GetValue(idx);
        isTargetOut.SetValue(idx, prev + 1);
        if (prev == 0) {
            posIdx.SetValue(uCnt, static_cast<int32_t>(idx));
            ++uCnt;
            isTgtF.SetValue(idx, 1.0f);
        }
    }
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    tgtInQue_.FreeTensor(tgtIn);

    // 4. 将本行 is_target 写出至 GM（仅此 1 次写出）
    SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
    CopyUbToGm1D<int32_t>(isTargetPtr_ + static_cast<uint64_t>(rowIdx) * C, isTargetOut, static_cast<uint64_t>(C));
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    hasPendingIsTargetWrite = true;

    // 空 target 或全正类（无负样本）直接返回 0.0f
    if (uCnt == 0U || uCnt == C) {
        return 0.0f;
    }

    // 5. 生成非目标位掩码 (isTgtF <= 0.5f -> bit=1 保留; 目标位 -> bit=0 置 0.0f)
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    Compares(cmpMask, isTgtF, 0.5f, CMPMODE::LE, cAlign64);
    Duplicate(accVec, 0.0f, cAlign64);
    PipeBarrier<PIPE_V>();

    // 6. 频次合并向量累加 + labelBlock 分块 ReduceSum + 标量 Kahan 补偿
    float rowSum = 0.0f;
    float rowComp = 0.0f;
    uint32_t blkCnt = 0U;

    for (uint32_t u = 0U; u < uCnt; ++u) {
        const uint32_t l = static_cast<uint32_t>(posIdx.GetValue(u));
        const int32_t cntL = isTargetOut.GetValue(l);
        const float bias = 1.0f - xRow.GetValue(l);

        Adds(tmpVec, xRow, bias, cAlign64);
        PipeBarrier<PIPE_V>();
        Maxs(tmpVec, tmpVec, 0.0f, cAlign64);
        PipeBarrier<PIPE_V>();
        if (cntL > 1) {
            Muls(tmpVec, tmpVec, static_cast<float>(cntL), cAlign64);
            PipeBarrier<PIPE_V>();
        }
        Add(accVec, accVec, tmpVec, cAlign64);
        PipeBarrier<PIPE_V>();

        ++blkCnt;
        if (blkCnt == labelBlock || (u + 1U) == uCnt) {
            // NaN/Inf-Safe 无算术目标位清零
            Select(accVec, cmpMask, accVec, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, cAlign64);
            PipeBarrier<PIPE_V>();
            ReduceSum<float>(reduceOut, accVec, reduceTmp, static_cast<int32_t>(C));
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            KahanAdd(rowSum, rowComp, reduceOut.GetValue(0));
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);
            if ((u + 1U) < uCnt) {
                Duplicate(accVec, 0.0f, cAlign64);
                PipeBarrier<PIPE_V>();
                blkCnt = 0U;
            }
        }
    }

    return rowSum;
}

template <typename T, typename TargetT>
__aicore__ inline float MultilabelMarginLoss<T, TargetT>::ComputeRowLargeCTiled(
    uint32_t rowIdx, bool& hasPendingIsTargetWrite)
{
    const uint32_t C = tiling_->C;
    const uint32_t K = tiling_->K;
    const uint32_t cF = tiling_->cFactor;
    const uint32_t labelBlock = (tiling_->labelBlock > 0U) ? tiling_->labelBlock : 16U;

    LocalTensor<int32_t> isTargetOut = isTargetOutBuf_.Get<int32_t>();
    LocalTensor<float> xRow = xRowBuf_.Get<float>();
    LocalTensor<float> isTgtF = isTgtFBuf_.Get<float>();
    LocalTensor<float> accVec = accBuf_.Get<float>();
    LocalTensor<float> tmpVec = tmpBuf_.Get<float>();
    LocalTensor<uint8_t> cmpMask = cmpMaskBuf_.Get<uint8_t>();
    LocalTensor<float> reduceTmp = reduceTmpBuf_.Get<float>();
    LocalTensor<float> reduceOut = reduceOutBuf_.Get<float>();

    float rowSum = 0.0f;
    float rowComp = 0.0f;

    for (uint32_t xoff = 0U; xoff < C; xoff += cF) {
        const uint32_t xcnt = ((C - xoff) > cF) ? cF : (C - xoff);
        const uint32_t xcntAlign64 = AlignUpU32(xcnt, 64U);

        if (hasPendingIsTargetWrite) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            hasPendingIsTargetWrite = false;
        }

        // Step A: 构建本段 [xoff, xoff + xcnt) 的 is_target 与 isTgtF
        Duplicate(isTargetOut, static_cast<int32_t>(0), xcntAlign64);
        Duplicate(isTgtF, 0.0f, xcntAlign64);
        Duplicate(xRow, 0.0f, xcntAlign64);
        PipeBarrier<PIPE_V>();

        // 加载本段 x[rowIdx, xoff..xoff+xcnt-1] 并升精 FP32
        LocalTensor<T> xIn = xInQue_.AllocTensor<T>();
        CopyGmToUb1D<T>(xIn, xPtr_ + static_cast<uint64_t>(rowIdx) * C + xoff, static_cast<uint64_t>(xcnt));
        xInQue_.EnQue(xIn);
        xIn = xInQue_.DeQue<T>();
        if constexpr (std::is_same_v<T, float>) {
            Adds(xRow, xIn, 0.0f, static_cast<int32_t>(xcnt));
        } else {
            Cast(xRow, xIn, RoundMode::CAST_NONE, xcnt);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID1);
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
        xInQue_.FreeTensor(xIn);

        uint32_t segTargetCount = 0U;
        uint32_t totalValidTargets = 0U;
        for (uint32_t koff = 0U; koff < K; koff += cF) {
            const uint32_t tcnt = ((K - koff) > cF) ? cF : (K - koff);
            LocalTensor<TargetT> tgtIn = tgtInQue_.AllocTensor<TargetT>();
            CopyGmToUb1D<TargetT>(
                tgtIn, targetPtr_ + static_cast<uint64_t>(rowIdx) * K + koff, static_cast<uint64_t>(tcnt));
            tgtInQue_.EnQue(tgtIn);
            tgtIn = tgtInQue_.DeQue<TargetT>();
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

            bool hitNeg = false;
            for (uint32_t j = 0U; j < tcnt; ++j) {
                const int64_t tt = static_cast<int64_t>(tgtIn.GetValue(j));
                if (tt < 0) {
                    hitNeg = true;
                    break;
                }
                if (tt >= static_cast<int64_t>(C)) {
                    continue;
                }
                ++totalValidTargets;
                if (tt >= static_cast<int64_t>(xoff) && tt < static_cast<int64_t>(xoff + xcnt)) {
                    const uint32_t localIdx = static_cast<uint32_t>(tt - static_cast<int64_t>(xoff));
                    const int32_t prev = isTargetOut.GetValue(localIdx);
                    isTargetOut.SetValue(localIdx, prev + 1);
                    if (prev == 0) {
                        isTgtF.SetValue(localIdx, 1.0f);
                        ++segTargetCount;
                    }
                }
            }
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            tgtInQue_.FreeTensor(tgtIn);
            if (hitNeg) {
                break;
            }
        }

        // 每段 is_target 仅写出 1 次至 GM
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
        CopyUbToGm1D<int32_t>(
            isTargetPtr_ + static_cast<uint64_t>(rowIdx) * C + xoff, isTargetOut, static_cast<uint64_t>(xcnt));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
        hasPendingIsTargetWrite = true;

        // 若本行无有效目标，或本段全部类别均为目标（无非目标类），跳过本段 loss 计算
        if (totalValidTargets == 0U || segTargetCount == xcnt) {
            continue;
        }

        // Step B: 生成本段掩码并流式累加所有前缀有效标签对本段非目标类的贡献
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        Compares(cmpMask, isTgtF, 0.5f, CMPMODE::LE, xcntAlign64);
        Duplicate(accVec, 0.0f, xcntAlign64);
        PipeBarrier<PIPE_V>();

        uint32_t blkCnt = 0U;
        for (uint32_t koff = 0U; koff < K; koff += cF) {
            const uint32_t tcnt = ((K - koff) > cF) ? cF : (K - koff);
            LocalTensor<TargetT> tgtIn = tgtInQue_.AllocTensor<TargetT>();
            CopyGmToUb1D<TargetT>(
                tgtIn, targetPtr_ + static_cast<uint64_t>(rowIdx) * K + koff, static_cast<uint64_t>(tcnt));
            tgtInQue_.EnQue(tgtIn);
            tgtIn = tgtInQue_.DeQue<TargetT>();
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

            bool hitNeg = false;
            for (uint32_t j = 0U; j < tcnt; ++j) {
                const int64_t tt = static_cast<int64_t>(tgtIn.GetValue(j));
                if (tt < 0) {
                    hitNeg = true;
                    break;
                }
                if (tt >= static_cast<int64_t>(C)) {
                    continue;
                }
                float xVal = 0.0f;
                if (tt >= static_cast<int64_t>(xoff) && tt < static_cast<int64_t>(xoff + xcnt)) {
                    xVal = xRow.GetValue(static_cast<uint32_t>(tt - static_cast<int64_t>(xoff)));
                } else {
                    xVal = FetchGmXAsFloat(static_cast<uint64_t>(rowIdx) * C + static_cast<uint64_t>(tt));
                }
                const float bias = 1.0f - xVal;

                Adds(tmpVec, xRow, bias, xcntAlign64);
                PipeBarrier<PIPE_V>();
                Maxs(tmpVec, tmpVec, 0.0f, xcntAlign64);
                PipeBarrier<PIPE_V>();
                Add(accVec, accVec, tmpVec, xcntAlign64);
                PipeBarrier<PIPE_V>();

                ++blkCnt;
                if (blkCnt == labelBlock) {
                    Select(accVec, cmpMask, accVec, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, xcntAlign64);
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(reduceOut, accVec, reduceTmp, static_cast<int32_t>(xcnt));
                    SetFlag<HardEvent::V_S>(EVENT_ID4);
                    WaitFlag<HardEvent::V_S>(EVENT_ID4);
                    KahanAdd(rowSum, rowComp, reduceOut.GetValue(0));
                    SetFlag<HardEvent::S_V>(EVENT_ID4);
                    WaitFlag<HardEvent::S_V>(EVENT_ID4);
                    Duplicate(accVec, 0.0f, xcntAlign64);
                    PipeBarrier<PIPE_V>();
                    blkCnt = 0U;
                }
            }
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            tgtInQue_.FreeTensor(tgtIn);
            if (hitNeg) {
                break;
            }
        }

        if (blkCnt > 0U) {
            Select(accVec, cmpMask, accVec, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, xcntAlign64);
            PipeBarrier<PIPE_V>();
            ReduceSum<float>(reduceOut, accVec, reduceTmp, static_cast<int32_t>(xcnt));
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            KahanAdd(rowSum, rowComp, reduceOut.GetValue(0));
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);
        }
    }

    return rowSum;
}

template <typename T, typename TargetT>
__aicore__ inline void MultilabelMarginLoss<T, TargetT>::ProcessRows(bool isFullUb)
{
    uint32_t startRow = 0U;
    uint32_t myRows = 0U;
    GetCoreRowRange(blockIdx_, startRow, myRows);

    const float cFloat = static_cast<float>(static_cast<int64_t>(tiling_->C));
    const uint32_t ubFactor = tiling_->ubFactor;
    const bool isNone = (tiling_->reduction == RED_NONE);
    const bool isMultiCore = (tiling_->usedCoreNum > 1U);

    LocalTensor<float> lossFp32 = lossFp32Buf_.Get<float>();
    uint32_t batchCount = 0U;
    uint32_t batchStartOff = 0U;
    float coreSum = 0.0f;
    float coreComp = 0.0f;
    bool hasPendingIsTargetWrite = false;

    for (uint32_t r = 0U; r < myRows; ++r) {
        const uint32_t rowIdx = startRow + r;
        const float rowSum = isFullUb
                                 ? ComputeRowFullUb(rowIdx, hasPendingIsTargetWrite)
                                 : ComputeRowLargeCTiled(rowIdx, hasPendingIsTargetWrite);

        if (isNone) {
            lossFp32.SetValue(batchCount, rowSum / cFloat);
            ++batchCount;
            if (batchCount == ubFactor) {
                if (isMultiCore) {
                    FlushRowLossesToWs(
                        wsPtr_ + static_cast<uint64_t>(blockIdx_) * tiling_->wsCoreStride + batchStartOff,
                        batchCount);
                } else {
                    FlushRowLossesToY(yPtr_ + static_cast<uint64_t>(startRow + batchStartOff), batchCount);
                }
                batchStartOff += batchCount;
                batchCount = 0U;
            }
        } else {
            KahanAdd(coreSum, coreComp, rowSum);
        }
    }

    // 排空最后一行 is_target 的 MTE3 写回
    if (hasPendingIsTargetWrite) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        hasPendingIsTargetWrite = false;
    }

    if (isNone) {
        if (batchCount > 0U) {
            if (isMultiCore) {
                FlushRowLossesToWs(
                    wsPtr_ + static_cast<uint64_t>(blockIdx_) * tiling_->wsCoreStride + batchStartOff,
                    batchCount);
            } else {
                FlushRowLossesToY(yPtr_ + static_cast<uint64_t>(startRow + batchStartOff), batchCount);
            }
        }
        if (isMultiCore) {
            FinalizeMultiCoreNone();
        }
    } else {
        const float coreOut = ScaleCoreSum(coreSum);
        if (isMultiCore) {
            FinalizeMultiCoreMeanSum(coreOut);
        } else {
            WriteScalarOutputY(coreOut);
        }
    }
}

template <typename T, typename TargetT>
__aicore__ inline void MultilabelMarginLoss<T, TargetT>::Process()
{
    if (tiling_ == nullptr || blockIdx_ >= tiling_->usedCoreNum) {
        return;
    }

    switch (tiling_->routeMode) {
        case ROUTE_EMPTY_BATCH:
            ProcessEmptyBatch();
            break;
        case ROUTE_ROW_FULL_UB:
            ProcessRows(true);
            break;
        case ROUTE_LARGE_C_TILED:
            ProcessRows(false);
            break;
        default:
            break;
    }
}

} // namespace NsMultilabelMarginLoss

#endif // MULTILABELMARGINLOSS_H
