/*!
 * \file quant_update_scatter.h
 * \brief QuantUpdateScatter 算子 kernel 类定义（Ascend 910B3 四路分层路由实现）
 */

#ifndef QUANTUPDATESCATTER_H
#define QUANTUPDATESCATTER_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "quant_update_scatter_tiling_data.h"
#include "quant_update_scatter_tiling_key.h"

namespace NsQuantUpdateScatter {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint64_t MAX_INDICES_CACHE_BYTES = 8192ULL;
constexpr uint64_t MAX_PHASE_A_TILE_BYTES = 65536ULL;
constexpr uint64_t MAX_DATACOPY_BLOCKS = 65535ULL;
constexpr uint64_t MAX_U32_LEN = 0xFFFFFFFFULL;

template <typename UpdatesT, typename ScalesT, typename ZpT, typename IndicesT, bool HasZp, bool IsMul>
class QuantUpdateScatter {
public:
    __aicore__ inline QuantUpdateScatter() {}

    __aicore__ inline void Init(
        GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
        GM_ADDR quant_scales, GM_ADDR quant_zero_points,
        GM_ADDR var_out, const QuantUpdateScatterTilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline uint64_t AlignDown32(uint64_t val) const
    {
        return val & ~static_cast<uint64_t>(31ULL);
    }

    __aicore__ inline uint64_t AlignUp32(uint64_t val) const
    {
        return (val + 31ULL) & ~static_cast<uint64_t>(31ULL);
    }

    __aicore__ inline int64_t AlignUp16I64(int64_t val) const
    {
        return (val + 15) & ~static_cast<int64_t>(15);
    }

    __aicore__ inline int64_t AlignUp32I64(int64_t val) const
    {
        return (val + 31) & ~static_cast<int64_t>(31);
    }

    // 通用字节搬运（自动判定 32B 对齐 DataCopy / DataCopyPad，右填充清零）
    __aicore__ inline void CopyGmToUbBytes(
        __gm__ uint8_t* srcPtr, uint32_t rows, uint64_t rowBytes,
        const LocalTensor<int8_t>& dstBuf) const;

    __aicore__ inline void CopyUbToGmBytes(
        __gm__ uint8_t* dstPtr, uint32_t rows, uint64_t rowBytes,
        const LocalTensor<int8_t>& srcBuf) const;

    // 2B 更新张量搬入（UB 行宽按 16 元素 = 32B 对齐，尾部右填充 0）
    __aicore__ inline void CopyUpdatesToUb(
        int64_t srcElemOff, uint32_t rows, int64_t rowElems,
        const LocalTensor<UpdatesT>& dstBuf) const;

    // int8 量化输出写回（UB 行宽按 32 字节对齐）
    __aicore__ inline void CopyVarOutToGm(
        int64_t dstElemOff, uint32_t rows, int64_t rowElems,
        const LocalTensor<int8_t>& srcBuf) const;

    // Phase A: 异地输出 var -> var_out 多核安全初始化
    __aicore__ inline void CopyVarToOut();

    // 加载量化参数切片 [colStart, colStart + curL) 至 scalesF32Buf_ / zpF32Buf_ (尾部填安全值)
    __aicore__ inline void LoadQuantParamsSlice(int64_t colStart, int64_t curL, int64_t curLAlign16);

    // 核心向量量化计算（FP32 Clamp[-128, 127] + CAST_RINT(int32) -> fp32 -> half -> int8，零 SetDeqScale / 零 g_deqValue）
    __aicore__ inline void QuantizeBatch(
        const LocalTensor<UpdatesT>& updLocal,
        const LocalTensor<int8_t>& outLocal,
        int64_t curRows,
        int64_t curLAlign16,
        int64_t curLAlign32);

    // 索引加载与读取
    __aicore__ inline void LoadAllIndicesToUb();
    __aicore__ inline void ReadIndexPair(int64_t u0, int64_t& targetU0, int64_t& idxA);

    // 三条 Phase B 执行路径
    __aicore__ inline void ProcessBsLittleQuant();
    __aicore__ inline void ProcessRowLittleQuant();
    __aicore__ inline void ProcessLargeQuant2D();

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueUpdates_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueVar_;

    TBuf<TPosition::VECCALC> fp32WorkBuf_;
    TBuf<TPosition::VECCALC> fp32TmpBuf_;
    TBuf<TPosition::VECCALC> scalesF32Buf_;
    TBuf<TPosition::VECCALC> zpF32Buf_;
    TBuf<TPosition::VECCALC> indicesBuf_;

    __gm__ uint8_t* varBytesPtr_ = nullptr;
    __gm__ uint8_t* varOutBytesPtr_ = nullptr;
    __gm__ uint8_t* indicesBytesPtr_ = nullptr;
    __gm__ uint8_t* updatesBytesPtr_ = nullptr;
    __gm__ uint8_t* scalesBytesPtr_ = nullptr;
    __gm__ uint8_t* zpBytesPtr_ = nullptr;

    const QuantUpdateScatterTilingData* tiling_ = nullptr;
    uint32_t blockIdx_ = 0U;
    uint32_t usedCores_ = 1U;
    uint32_t scatterCores_ = 0U;

    uint64_t phaseATileBytes_ = 32ULL;
    uint64_t indicesBufBytes_ = 32ULL;
    bool indicesCached_ = false;
    int64_t cachedU0_ = -1;
    int64_t cachedTargetU0_ = 0;
    int64_t cachedIdxA_ = 0;
};

template <typename UpdatesT, typename ScalesT, typename ZpT, typename IndicesT, bool HasZp, bool IsMul>
__aicore__ inline void QuantUpdateScatter<UpdatesT, ScalesT, ZpT, IndicesT, HasZp, IsMul>::Init(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
    GM_ADDR quant_scales, GM_ADDR quant_zero_points,
    GM_ADDR var_out, const QuantUpdateScatterTilingData* tilingData)
{
    tiling_ = tilingData;
    blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
    varBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(var);
    varOutBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(var_out);
    indicesBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(indices);
    updatesBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(updates);
    scalesBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(quant_scales);
    zpBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(quant_zero_points);

    if (tiling_ == nullptr || tiling_->totalVarBytes <= 0) {
        return;
    }

    usedCores_ = (tiling_->usedCores > 0U) ? tiling_->usedCores : 1U;
    scatterCores_ = tiling_->scatterCores;
    if (blockIdx_ >= usedCores_) {
        return;
    }

    const uint64_t ubBudget = static_cast<uint64_t>(tiling_->ubBudgetBytes);
    if (tiling_->routeMode == ROUTE_COPY_ONLY) {
        uint64_t halfUb = AlignDown32(ubBudget / 2ULL);
        if (halfUb > MAX_PHASE_A_TILE_BYTES) {
            halfUb = MAX_PHASE_A_TILE_BYTES;
        }
        if (halfUb < 32ULL) {
            halfUb = 32ULL;
        }
        phaseATileBytes_ = halfUb;
        pipe_.InitBuffer(fp32WorkBuf_, static_cast<uint32_t>(phaseATileBytes_));
        pipe_.InitBuffer(fp32TmpBuf_, static_cast<uint32_t>(phaseATileBytes_));
        return;
    }

    const uint64_t rawIdxBytes = AlignUp32(
        static_cast<uint64_t>(tiling_->indexElements) * static_cast<uint64_t>(sizeof(IndicesT)));
    if (rawIdxBytes > 0ULL && rawIdxBytes <= MAX_INDICES_CACHE_BYTES) {
        indicesCached_ = true;
        indicesBufBytes_ = rawIdxBytes;
    } else {
        indicesCached_ = false;
        indicesBufBytes_ = 32ULL;
    }

    if (tiling_->routeMode == ROUTE_BS_LITTLE_QUANT || tiling_->routeMode == ROUTE_ROW_LITTLE_QUANT) {
        const uint64_t lAlign32 = static_cast<uint64_t>(tiling_->quantLastDimAlign);
        const uint64_t batchElems = static_cast<uint64_t>(tiling_->batchRows) * lAlign32;
        const uint64_t workBytes = batchElems * 4ULL;

        pipe_.InitBuffer(inQueueUpdates_, BUFFER_NUM, static_cast<uint32_t>(batchElems * 2ULL));
        pipe_.InitBuffer(outQueueVar_, BUFFER_NUM, static_cast<uint32_t>(batchElems));
        pipe_.InitBuffer(fp32WorkBuf_, static_cast<uint32_t>(workBytes));
        pipe_.InitBuffer(fp32TmpBuf_, static_cast<uint32_t>(workBytes));
        pipe_.InitBuffer(scalesF32Buf_, static_cast<uint32_t>(lAlign32 * 4ULL));
        if constexpr (HasZp) {
            pipe_.InitBuffer(zpF32Buf_, static_cast<uint32_t>(lAlign32 * 4ULL));
        }
        pipe_.InitBuffer(indicesBuf_, static_cast<uint32_t>(indicesBufBytes_));

        phaseATileBytes_ = (workBytes > MAX_PHASE_A_TILE_BYTES) ? MAX_PHASE_A_TILE_BYTES : workBytes;
        phaseATileBytes_ = AlignDown32(phaseATileBytes_);
        if (phaseATileBytes_ < 32ULL) {
            phaseATileBytes_ = 32ULL;
        }
    } else if (tiling_->routeMode == ROUTE_LARGE_QUANT_2D) {
        const uint64_t tileL = static_cast<uint64_t>(tiling_->tileL);
        const uint64_t workBytes = tileL * 4ULL;

        pipe_.InitBuffer(inQueueUpdates_, BUFFER_NUM, static_cast<uint32_t>(tileL * 2ULL));
        pipe_.InitBuffer(outQueueVar_, BUFFER_NUM, static_cast<uint32_t>(tileL));
        pipe_.InitBuffer(fp32WorkBuf_, static_cast<uint32_t>(workBytes));
        pipe_.InitBuffer(fp32TmpBuf_, static_cast<uint32_t>(workBytes));
        pipe_.InitBuffer(scalesF32Buf_, static_cast<uint32_t>(tileL * 4ULL));
        if constexpr (HasZp) {
            pipe_.InitBuffer(zpF32Buf_, static_cast<uint32_t>(tileL * 4ULL));
        }
        pipe_.InitBuffer(indicesBuf_, static_cast<uint32_t>(indicesBufBytes_));

        phaseATileBytes_ = (workBytes > MAX_PHASE_A_TILE_BYTES) ? MAX_PHASE_A_TILE_BYTES : workBytes;
        phaseATileBytes_ = AlignDown32(phaseATileBytes_);
        if (phaseATileBytes_ < 32ULL) {
            phaseATileBytes_ = 32ULL;
        }
    }
}

template <typename UpdatesT, typename ScalesT, typename ZpT, typename IndicesT, bool HasZp, bool IsMul>
__aicore__ inline void QuantUpdateScatter<UpdatesT, ScalesT, ZpT, IndicesT, HasZp, IsMul>::CopyGmToUbBytes(
    __gm__ uint8_t* srcPtr, uint32_t rows, uint64_t rowBytes,
    const LocalTensor<int8_t>& dstBuf) const
{
    if (rows == 0U || rowBytes == 0ULL) {
        return;
    }

    const uint64_t span = rowBytes * static_cast<uint64_t>(rows);
    GlobalTensor<int8_t> srcGm;
    srcGm.SetGlobalBuffer(
        reinterpret_cast<__gm__ int8_t*>(srcPtr),
        static_cast<uint32_t>((span > MAX_U32_LEN) ? MAX_U32_LEN : span));

    const bool canFastCopy =
        ((reinterpret_cast<uint64_t>(srcPtr) & 31ULL) == 0ULL) &&
        ((rowBytes & 31ULL) == 0ULL) &&
        ((rowBytes >> 5) <= MAX_DATACOPY_BLOCKS);

    if (canFastCopy) {
        DataCopyParams params;
        params.blockCount = static_cast<uint16_t>(rows);
        params.blockLen = static_cast<uint16_t>(rowBytes >> 5);
        params.srcStride = 0U;
        params.dstStride = 0U;
        DataCopy(dstBuf, srcGm, params);
    } else {
        const uint8_t rightPad = static_cast<uint8_t>((32ULL - (rowBytes & 31ULL)) & 31ULL);
        DataCopyExtParams params;
        params.blockCount = static_cast<uint16_t>(rows);
        params.blockLen = static_cast<uint32_t>(rowBytes);
        params.srcStride = 0U;
        params.dstStride = 0U;
        params.rsv = 0U;
        DataCopyPadExtParams<int8_t> padParams{rightPad > 0U, 0U, rightPad, 0};
        DataCopyPad(dstBuf, srcGm, params, padParams);
    }
}

template <typename UpdatesT, typename ScalesT, typename ZpT, typename IndicesT, bool HasZp, bool IsMul>
__aicore__ inline void QuantUpdateScatter<UpdatesT, ScalesT, ZpT, IndicesT, HasZp, IsMul>::CopyUbToGmBytes(
    __gm__ uint8_t* dstPtr, uint32_t rows, uint64_t rowBytes,
    const LocalTensor<int8_t>& srcBuf) const
{
    if (rows == 0U || rowBytes == 0ULL) {
        return;
    }

    const uint64_t span = rowBytes * static_cast<uint64_t>(rows);
    GlobalTensor<int8_t> dstGm;
    dstGm.SetGlobalBuffer(
        reinterpret_cast<__gm__ int8_t*>(dstPtr),
        static_cast<uint32_t>((span > MAX_U32_LEN) ? MAX_U32_LEN : span));

    const bool canFastCopy =
        ((reinterpret_cast<uint64_t>(dstPtr) & 31ULL) == 0ULL) &&
        ((rowBytes & 31ULL) == 0ULL) &&
        ((rowBytes >> 5) <= MAX_DATACOPY_BLOCKS);

    if (canFastCopy) {
        DataCopyParams params;
        params.blockCount = static_cast<uint16_t>(rows);
        params.blockLen = static_cast<uint16_t>(rowBytes >> 5);
        params.srcStride = 0U;
        params.dstStride = 0U;
        DataCopy(dstGm, srcBuf, params);
    } else {
        DataCopyExtParams params;
        params.blockCount = static_cast<uint16_t>(rows);
        params.blockLen = static_cast<uint32_t>(rowBytes);
        params.srcStride = 0U;
        params.dstStride = 0U;
        params.rsv = 0U;
        DataCopyPad(dstGm, srcBuf, params);
    }
}

template <typename UpdatesT, typename ScalesT, typename ZpT, typename IndicesT, bool HasZp, bool IsMul>
__aicore__ inline void QuantUpdateScatter<UpdatesT, ScalesT, ZpT, IndicesT, HasZp, IsMul>::CopyUpdatesToUb(
    int64_t srcElemOff, uint32_t rows, int64_t rowElems,
    const LocalTensor<UpdatesT>& dstBuf) const
{
    __gm__ uint8_t* srcPtr = updatesBytesPtr_ + static_cast<uint64_t>(srcElemOff) * 2ULL;
    const uint64_t rowBytes = static_cast<uint64_t>(rowElems) * 2ULL;
    LocalTensor<int8_t> dstBytes = dstBuf.template ReinterpretCast<int8_t>();
    CopyGmToUbBytes(srcPtr, rows, rowBytes, dstBytes);
}

template <typename UpdatesT, typename ScalesT, typename ZpT, typename IndicesT, bool HasZp, bool IsMul>
__aicore__ inline void QuantUpdateScatter<UpdatesT, ScalesT, ZpT, IndicesT, HasZp, IsMul>::CopyVarOutToGm(
    int64_t dstElemOff, uint32_t rows, int64_t rowElems,
    const LocalTensor<int8_t>& srcBuf) const
{
    __gm__ uint8_t* dstPtr = varOutBytesPtr_ + static_cast<uint64_t>(dstElemOff);
    const uint64_t rowBytes = static_cast<uint64_t>(rowElems);
    CopyUbToGmBytes(dstPtr, rows, rowBytes, srcBuf);
}

template <typename UpdatesT, typename ScalesT, typename ZpT, typename IndicesT, bool HasZp, bool IsMul>
__aicore__ inline void QuantUpdateScatter<UpdatesT, ScalesT, ZpT, IndicesT, HasZp, IsMul>::CopyVarToOut()
{
    const uint64_t totalBytes = static_cast<uint64_t>(tiling_->totalVarBytes);
    const uint64_t baseBytesPerCore = AlignDown32(totalBytes / static_cast<uint64_t>(usedCores_));
    const uint64_t startByte = static_cast<uint64_t>(blockIdx_) * baseBytesPerCore;
    const uint64_t myBytes =
        (blockIdx_ + 1U == usedCores_) ? (totalBytes - startByte) : baseBytesPerCore;
    if (myBytes == 0ULL) {
        return;
    }

    LocalTensor<int8_t> buf0 = fp32WorkBuf_.Get<int8_t>();
    LocalTensor<int8_t> buf1 = fp32TmpBuf_.Get<int8_t>();

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    bool hasPrev = false;
    uint64_t prevOff = 0ULL;
    uint64_t prevLen = 0ULL;
    uint32_t prevSlot = 0U;
    uint32_t curSlot = 0U;

    for (uint64_t off = 0ULL; off < myBytes; off += phaseATileBytes_) {
        const uint64_t rem = myBytes - off;
        const uint64_t curLen = (rem > phaseATileBytes_) ? phaseATileBytes_ : rem;
        const event_t curEid = (curSlot == 0U) ? EVENT_ID0 : EVENT_ID1;

        WaitFlag<HardEvent::MTE3_MTE2>(curEid);
        CopyGmToUbBytes(varBytesPtr_ + startByte + off, 1U, curLen, (curSlot == 0U) ? buf0 : buf1);
        SetFlag<HardEvent::MTE2_MTE3>(curEid);

        if (hasPrev) {
            const event_t prevEid = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
            WaitFlag<HardEvent::MTE2_MTE3>(prevEid);
            CopyUbToGmBytes(varOutBytesPtr_ + startByte + prevOff, 1U, prevLen, (prevSlot == 0U) ? buf0 : buf1);
            SetFlag<HardEvent::MTE3_MTE2>(prevEid);
        }

        hasPrev = true;
        prevOff = off;
        prevLen = curLen;
        prevSlot = curSlot;
        curSlot ^= 1U;
    }

    if (hasPrev) {
        const event_t prevEid = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::MTE2_MTE3>(prevEid);
        CopyUbToGmBytes(varOutBytesPtr_ + startByte + prevOff, 1U, prevLen, (prevSlot == 0U) ? buf0 : buf1);
        SetFlag<HardEvent::MTE3_MTE2>(prevEid);
    }

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

template <typename UpdatesT, typename ScalesT, typename ZpT, typename IndicesT, bool HasZp, bool IsMul>
__aicore__ inline void QuantUpdateScatter<UpdatesT, ScalesT, ZpT, IndicesT, HasZp, IsMul>::LoadQuantParamsSlice(
    int64_t colStart, int64_t curL, int64_t curLAlign16)
{
    LocalTensor<float> scalesF32 = scalesF32Buf_.Get<float>();
    const int32_t alignCount = static_cast<int32_t>(curLAlign16);

    // 1. 加载 quant_scales -> scalesF32Buf_
    if constexpr (sizeof(ScalesT) == 4U) {
        // ScalesT == float: 先用 1.0f 预填充 [0, curLAlign16)，避免尾槽 0 除与未初始化读取
        Duplicate(scalesF32, 1.0f, alignCount);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);

        __gm__ uint8_t* srcPtr = scalesBytesPtr_ + static_cast<uint64_t>(colStart) * 4ULL;
        CopyGmToUbBytes(srcPtr, 1U, static_cast<uint64_t>(curL) * 4ULL, scalesF32Buf_.Get<int8_t>());
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);

        if (curL < curLAlign16) {
            // 若 DataCopyPad 填充了 0 字节到 [curL, CeilAlign(curL, 8))，将其修正为 1.0f
            SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
            for (int64_t i = curL; i < curLAlign16; ++i) {
                scalesF32.SetValue(static_cast<uint32_t>(i), 1.0f);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID2);
            WaitFlag<HardEvent::S_V>(EVENT_ID2);
        }
    } else {
        // ScalesT == bfloat16_t: 借用 fp32TmpBuf_ 搬入再 Cast 到 float
        __gm__ uint8_t* srcPtr = scalesBytesPtr_ + static_cast<uint64_t>(colStart) * 2ULL;
        CopyGmToUbBytes(srcPtr, 1U, static_cast<uint64_t>(curL) * 2ULL, fp32TmpBuf_.Get<int8_t>());
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);

        LocalTensor<ScalesT> tmpScales = fp32TmpBuf_.Get<ScalesT>();
        Cast(scalesF32, tmpScales, RoundMode::CAST_NONE, alignCount);
        PipeBarrier<PIPE_V>();

        if (curL < curLAlign16) {
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
            for (int64_t i = curL; i < curLAlign16; ++i) {
                scalesF32.SetValue(static_cast<uint32_t>(i), 1.0f);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID2);
            WaitFlag<HardEvent::S_V>(EVENT_ID2);
        }
    }

    // 2. 加载 quant_zero_points -> zpF32Buf_ (若存在)
    if constexpr (HasZp) {
        LocalTensor<float> zpF32 = zpF32Buf_.Get<float>();
        LocalTensor<ZpT> tmpZp = fp32TmpBuf_.Get<ZpT>();
        const uint64_t zpRowBytes = static_cast<uint64_t>(curL) * static_cast<uint64_t>(sizeof(ZpT));

        if constexpr (sizeof(ZpT) == 4U) {
            // int32_t 零点：清零 [0, curLAlign16) 防止 [CeilAlign(curL, 8), curLAlign16) 未初始化
            Duplicate(fp32TmpBuf_.Get<int32_t>(), static_cast<int32_t>(0), alignCount);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        } else {
            // 需等待前面 scales 的 V 阶段读取完 fp32TmpBuf_
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        }

        __gm__ uint8_t* zpSrcPtr = zpBytesPtr_ + static_cast<uint64_t>(colStart) * static_cast<uint64_t>(sizeof(ZpT));
        CopyGmToUbBytes(zpSrcPtr, 1U, zpRowBytes, fp32TmpBuf_.Get<int8_t>());
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);

        Cast(zpF32, tmpZp, RoundMode::CAST_NONE, alignCount);
        PipeBarrier<PIPE_V>();
    }
}

template <typename UpdatesT, typename ScalesT, typename ZpT, typename IndicesT, bool HasZp, bool IsMul>
__aicore__ inline void QuantUpdateScatter<UpdatesT, ScalesT, ZpT, IndicesT, HasZp, IsMul>::QuantizeBatch(
    const LocalTensor<UpdatesT>& updLocal,
    const LocalTensor<int8_t>& outLocal,
    int64_t curRows,
    int64_t curLAlign16,
    int64_t curLAlign32)
{
    const int32_t rowElems16 = static_cast<int32_t>(curLAlign16);
    const int32_t totalElems16 = static_cast<int32_t>(curRows * curLAlign16);

    LocalTensor<float> workF32 = fp32WorkBuf_.Get<float>();
    LocalTensor<int32_t> tmpI32 = fp32TmpBuf_.Get<int32_t>();
    LocalTensor<half> tmpHalf = fp32TmpBuf_.Get<half>();
    LocalTensor<float> scalesF32 = scalesF32Buf_.Get<float>();

    // 1. Upcast updates (half/bf16) -> fp32
    Cast(workF32, updLocal, RoundMode::CAST_NONE, totalElems16);
    PipeBarrier<PIPE_V>();

    // 2. Div or Mul by scales (逐行广播，支持任意 curLAlign16)
    for (int64_t r = 0; r < curRows; ++r) {
        const uint32_t rowOff = static_cast<uint32_t>(r * curLAlign16);
        if constexpr (IsMul) {
            Mul(workF32[rowOff], workF32[rowOff], scalesF32, rowElems16);
        } else {
            Div(workF32[rowOff], workF32[rowOff], scalesF32, rowElems16);
        }
    }
    PipeBarrier<PIPE_V>();

    // 3. Optional Add zero_points
    if constexpr (HasZp) {
        LocalTensor<float> zpF32 = zpF32Buf_.Get<float>();
        for (int64_t r = 0; r < curRows; ++r) {
            const uint32_t rowOff = static_cast<uint32_t>(r * curLAlign16);
            Add(workF32[rowOff], workF32[rowOff], zpF32, rowElems16);
        }
        PipeBarrier<PIPE_V>();
    }

    // 4. FP32 Clamp [-128.0f, 127.0f] -> CAST_RINT(int32) -> fp32 -> half -> int8
    // 数学等价: clip(rint(x), -128, 127) == rint(clip(x, -128.0f, 127.0f))，彻底规避 FP16 65504 溢出与双舍入；
    // 走 int32 -> fp32 -> half -> int8 链路，避免调用 SetDeqScale() 引入 AscendC 内置可变全局符号 g_deqValue。
    Maxs(workF32, workF32, -128.0f, totalElems16);
    PipeBarrier<PIPE_V>();
    Mins(workF32, workF32, 127.0f, totalElems16);
    PipeBarrier<PIPE_V>();

    Cast(tmpI32, workF32, RoundMode::CAST_RINT, totalElems16);
    PipeBarrier<PIPE_V>();

    Cast(workF32, tmpI32, RoundMode::CAST_NONE, totalElems16);
    PipeBarrier<PIPE_V>();

    Cast(tmpHalf, workF32, RoundMode::CAST_NONE, totalElems16);
    PipeBarrier<PIPE_V>();

    if (curRows == 1 || curLAlign16 == curLAlign32) {
        Cast(outLocal, tmpHalf, RoundMode::CAST_TRUNC, totalElems16);
    } else {
        for (int64_t r = 0; r < curRows; ++r) {
            const uint32_t srcOff = static_cast<uint32_t>(r * curLAlign16);
            const uint32_t dstOff = static_cast<uint32_t>(r * curLAlign32);
            Cast(outLocal[dstOff], tmpHalf[srcOff], RoundMode::CAST_TRUNC, rowElems16);
        }
    }
}

template <typename UpdatesT, typename ScalesT, typename ZpT, typename IndicesT, bool HasZp, bool IsMul>
__aicore__ inline void QuantUpdateScatter<UpdatesT, ScalesT, ZpT, IndicesT, HasZp, IsMul>::LoadAllIndicesToUb()
{
    if (!indicesCached_) {
        return;
    }
    const uint64_t totalIdxBytes =
        static_cast<uint64_t>(tiling_->indexElements) * static_cast<uint64_t>(sizeof(IndicesT));
    CopyGmToUbBytes(indicesBytesPtr_, 1U, totalIdxBytes, indicesBuf_.Get<int8_t>());
    SetFlag<HardEvent::MTE2_S>(EVENT_ID4);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID4);
}

template <typename UpdatesT, typename ScalesT, typename ZpT, typename IndicesT, bool HasZp, bool IsMul>
__aicore__ inline void QuantUpdateScatter<UpdatesT, ScalesT, ZpT, IndicesT, HasZp, IsMul>::ReadIndexPair(
    int64_t u0, int64_t& targetU0, int64_t& idxA)
{
    if (u0 == cachedU0_) {
        targetU0 = cachedTargetU0_;
        idxA = cachedIdxA_;
        return;
    }

    if (indicesCached_) {
        LocalTensor<IndicesT> idxLocal = indicesBuf_.Get<IndicesT>();
        if (tiling_->indicesRank == 1U) {
            targetU0 = u0;
            idxA = static_cast<int64_t>(idxLocal.GetValue(static_cast<uint32_t>(u0)));
        } else {
            const uint32_t base = static_cast<uint32_t>(u0 * 2);
            targetU0 = static_cast<int64_t>(idxLocal.GetValue(base));
            idxA = static_cast<int64_t>(idxLocal.GetValue(base + 1U));
        }
    } else {
        const uint64_t entryElems = static_cast<uint64_t>(tiling_->indicesRank);
        const uint64_t entryBytes = entryElems * static_cast<uint64_t>(sizeof(IndicesT));
        const uint64_t byteOff = static_cast<uint64_t>(u0) * entryBytes;

        CopyGmToUbBytes(indicesBytesPtr_ + byteOff, 1U, entryBytes, indicesBuf_.Get<int8_t>());
        SetFlag<HardEvent::MTE2_S>(EVENT_ID4);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID4);

        LocalTensor<IndicesT> idxLocal = indicesBuf_.Get<IndicesT>();
        if (tiling_->indicesRank == 1U) {
            targetU0 = u0;
            idxA = static_cast<int64_t>(idxLocal.GetValue(0U));
        } else {
            targetU0 = static_cast<int64_t>(idxLocal.GetValue(0U));
            idxA = static_cast<int64_t>(idxLocal.GetValue(1U));
        }

        SetFlag<HardEvent::S_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID4);
    }

    cachedU0_ = u0;
    cachedTargetU0_ = targetU0;
    cachedIdxA_ = idxA;
}

template <typename UpdatesT, typename ScalesT, typename ZpT, typename IndicesT, bool HasZp, bool IsMul>
__aicore__ inline void QuantUpdateScatter<UpdatesT, ScalesT, ZpT, IndicesT, HasZp, IsMul>::ProcessBsLittleQuant()
{
    const int64_t L = tiling_->quantLastDim;
    const int64_t lAlign16 = AlignUp16I64(L);
    const int64_t lAlign32 = tiling_->quantLastDimAlign;
    const int64_t batchRows = tiling_->batchRows;
    const int64_t totalBs = tiling_->totalTasks;
    const int64_t V0 = tiling_->varDim0;
    const int64_t V1 = tiling_->varDim1;
    const int64_t V2 = tiling_->varDim2;
    const int64_t U1 = tiling_->updateDim1;
    const int64_t U2 = tiling_->updateDim2;
    const int64_t K = tiling_->repeatK;
    const int64_t rowsPerBs = U2 * K;

    const int64_t bsPerCore = totalBs / static_cast<int64_t>(scatterCores_);
    const int64_t remBs = totalBs % static_cast<int64_t>(scatterCores_);
    const int64_t myIdx = static_cast<int64_t>(blockIdx_);
    const int64_t bsStart = myIdx * bsPerCore + ((myIdx < remBs) ? myIdx : remBs);
    const int64_t bsCount = bsPerCore + ((myIdx < remBs) ? 1 : 0);
    if (bsCount <= 0) {
        return;
    }

    LoadQuantParamsSlice(0, L, lAlign16);
    LoadAllIndicesToUb();

    for (int64_t bs = bsStart; bs < bsStart + bsCount; ++bs) {
        const int64_t u0 = bs / U1;
        const int64_t u1 = bs % U1;
        int64_t targetU0 = 0;
        int64_t idxA = 0;
        ReadIndexPair(u0, targetU0, idxA);

        if (targetU0 < 0 || targetU0 >= V0 || idxA < 0 || idxA + U2 > V2) {
            continue;
        }

        const int64_t srcBsBase = bs * rowsPerBs * L;
        const int64_t dstBsBase = ((targetU0 * V1 + u1) * V2 + idxA) * K * L;

        for (int64_t r = 0; r < rowsPerBs; r += batchRows) {
            const int64_t rem = rowsPerBs - r;
            const int64_t curRows = (rem > batchRows) ? batchRows : rem;

            LocalTensor<UpdatesT> updLocal = inQueueUpdates_.AllocTensor<UpdatesT>();
            CopyUpdatesToUb(srcBsBase + r * L, static_cast<uint32_t>(curRows), L, updLocal);
            inQueueUpdates_.EnQue(updLocal);

            updLocal = inQueueUpdates_.DeQue<UpdatesT>();
            LocalTensor<int8_t> outLocal = outQueueVar_.AllocTensor<int8_t>();
            QuantizeBatch(updLocal, outLocal, curRows, lAlign16, lAlign32);
            outQueueVar_.EnQue(outLocal);
            inQueueUpdates_.FreeTensor(updLocal);

            outLocal = outQueueVar_.DeQue<int8_t>();
            CopyVarOutToGm(dstBsBase + r * L, static_cast<uint32_t>(curRows), L, outLocal);
            outQueueVar_.FreeTensor(outLocal);
        }
    }
}

template <typename UpdatesT, typename ScalesT, typename ZpT, typename IndicesT, bool HasZp, bool IsMul>
__aicore__ inline void QuantUpdateScatter<UpdatesT, ScalesT, ZpT, IndicesT, HasZp, IsMul>::ProcessRowLittleQuant()
{
    const int64_t L = tiling_->quantLastDim;
    const int64_t lAlign16 = AlignUp16I64(L);
    const int64_t lAlign32 = tiling_->quantLastDimAlign;
    const int64_t batchRows = tiling_->batchRows;
    const int64_t totalWorkRows = tiling_->totalTasks;
    const int64_t V0 = tiling_->varDim0;
    const int64_t V1 = tiling_->varDim1;
    const int64_t V2 = tiling_->varDim2;
    const int64_t U1 = tiling_->updateDim1;
    const int64_t U2 = tiling_->updateDim2;
    const int64_t K = tiling_->repeatK;
    const int64_t rowsPerBs = U2 * K;

    const int64_t rowsPerCore = totalWorkRows / static_cast<int64_t>(scatterCores_);
    const int64_t remRows = totalWorkRows % static_cast<int64_t>(scatterCores_);
    const int64_t myIdx = static_cast<int64_t>(blockIdx_);
    const int64_t rowStart = myIdx * rowsPerCore + ((myIdx < remRows) ? myIdx : remRows);
    const int64_t rowEnd = rowStart + rowsPerCore + ((myIdx < remRows) ? 1 : 0);
    if (rowStart >= rowEnd) {
        return;
    }

    LoadQuantParamsSlice(0, L, lAlign16);
    LoadAllIndicesToUb();

    for (int64_t r = rowStart; r < rowEnd;) {
        const int64_t bs = r / rowsPerBs;
        const int64_t inBsRow = r % rowsPerBs;
        const int64_t availInBs = rowsPerBs - inBsRow;
        const int64_t remCore = rowEnd - r;
        int64_t segRows = (remCore < availInBs) ? remCore : availInBs;

        const int64_t u0 = bs / U1;
        const int64_t u1 = bs % U1;
        int64_t targetU0 = 0;
        int64_t idxA = 0;
        ReadIndexPair(u0, targetU0, idxA);

        if (targetU0 < 0 || targetU0 >= V0 || idxA < 0 || idxA + U2 > V2) {
            r += segRows;
            continue;
        }

        const int64_t curRows = (segRows > batchRows) ? batchRows : segRows;
        const int64_t srcOff = r * L;
        const int64_t dstOff = (((targetU0 * V1 + u1) * V2 + idxA) * K + inBsRow) * L;

        LocalTensor<UpdatesT> updLocal = inQueueUpdates_.AllocTensor<UpdatesT>();
        CopyUpdatesToUb(srcOff, static_cast<uint32_t>(curRows), L, updLocal);
        inQueueUpdates_.EnQue(updLocal);

        updLocal = inQueueUpdates_.DeQue<UpdatesT>();
        LocalTensor<int8_t> outLocal = outQueueVar_.AllocTensor<int8_t>();
        QuantizeBatch(updLocal, outLocal, curRows, lAlign16, lAlign32);
        outQueueVar_.EnQue(outLocal);
        inQueueUpdates_.FreeTensor(updLocal);

        outLocal = outQueueVar_.DeQue<int8_t>();
        CopyVarOutToGm(dstOff, static_cast<uint32_t>(curRows), L, outLocal);
        outQueueVar_.FreeTensor(outLocal);

        r += curRows;
    }
}

template <typename UpdatesT, typename ScalesT, typename ZpT, typename IndicesT, bool HasZp, bool IsMul>
__aicore__ inline void QuantUpdateScatter<UpdatesT, ScalesT, ZpT, IndicesT, HasZp, IsMul>::ProcessLargeQuant2D()
{
    const int64_t L = tiling_->quantLastDim;
    const int64_t tileL = tiling_->tileL;
    const int64_t colTiles = (L + tileL - 1) / tileL;
    const int64_t totalTasks = tiling_->totalTasks;
    const int64_t V0 = tiling_->varDim0;
    const int64_t V1 = tiling_->varDim1;
    const int64_t V2 = tiling_->varDim2;
    const int64_t U1 = tiling_->updateDim1;
    const int64_t U2 = tiling_->updateDim2;
    const int64_t K = tiling_->repeatK;
    const int64_t rowsPerBs = U2 * K;

    const int64_t tasksPerCore = totalTasks / static_cast<int64_t>(scatterCores_);
    const int64_t remTasks = totalTasks % static_cast<int64_t>(scatterCores_);
    const int64_t myIdx = static_cast<int64_t>(blockIdx_);
    const int64_t taskStart = myIdx * tasksPerCore + ((myIdx < remTasks) ? myIdx : remTasks);
    const int64_t taskEnd = taskStart + tasksPerCore + ((myIdx < remTasks) ? 1 : 0);
    if (taskStart >= taskEnd) {
        return;
    }

    LoadAllIndicesToUb();

    SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
    for (int64_t task = taskStart; task < taskEnd; ++task) {
        const int64_t rowIdx = task / colTiles;
        const int64_t colTileIdx = task % colTiles;

        const int64_t bs = rowIdx / rowsPerBs;
        const int64_t inBsRow = rowIdx % rowsPerBs;
        const int64_t u0 = bs / U1;
        const int64_t u1 = bs % U1;

        int64_t targetU0 = 0;
        int64_t idxA = 0;
        ReadIndexPair(u0, targetU0, idxA);
        if (targetU0 < 0 || targetU0 >= V0 || idxA < 0 || idxA + U2 > V2) {
            continue;
        }

        const int64_t colStart = colTileIdx * tileL;
        const int64_t remL = L - colStart;
        const int64_t curL = (remL > tileL) ? tileL : remL;
        const int64_t curLAlign16 = AlignUp16I64(curL);
        const int64_t curLAlign32 = AlignUp32I64(curL);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
        LoadQuantParamsSlice(colStart, curL, curLAlign16);

        const int64_t srcOff = rowIdx * L + colStart;
        const int64_t dstOff = (((targetU0 * V1 + u1) * V2 + idxA) * K + inBsRow) * L + colStart;

        LocalTensor<UpdatesT> updLocal = inQueueUpdates_.AllocTensor<UpdatesT>();
        CopyUpdatesToUb(srcOff, 1U, curL, updLocal);
        inQueueUpdates_.EnQue(updLocal);

        updLocal = inQueueUpdates_.DeQue<UpdatesT>();
        LocalTensor<int8_t> outLocal = outQueueVar_.AllocTensor<int8_t>();
        QuantizeBatch(updLocal, outLocal, 1, curLAlign16, curLAlign32);
        outQueueVar_.EnQue(outLocal);
        inQueueUpdates_.FreeTensor(updLocal);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID5);

        outLocal = outQueueVar_.DeQue<int8_t>();
        CopyVarOutToGm(dstOff, 1U, curL, outLocal);
        outQueueVar_.FreeTensor(outLocal);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
}

template <typename UpdatesT, typename ScalesT, typename ZpT, typename IndicesT, bool HasZp, bool IsMul>
__aicore__ inline void QuantUpdateScatter<UpdatesT, ScalesT, ZpT, IndicesT, HasZp, IsMul>::Process()
{
    if (tiling_ == nullptr || tiling_->totalVarBytes <= 0) {
        return;
    }
    if (blockIdx_ >= usedCores_) {
        return;
    }

    // Phase A: 异地输出 (var != var_out) 全量拷贝 + 全核同步
    if (varBytesPtr_ != varOutBytesPtr_) {
        CopyVarToOut();
        if (tiling_->routeMode != ROUTE_COPY_ONLY && usedCores_ > 1U) {
            AscendC::SyncAll();
        }
    }

    // Phase B: 按 routeMode 分发散射量化
    if (tiling_->routeMode == ROUTE_COPY_ONLY || blockIdx_ >= scatterCores_) {
        return;
    }

    switch (tiling_->routeMode) {
        case ROUTE_BS_LITTLE_QUANT:
            ProcessBsLittleQuant();
            break;
        case ROUTE_ROW_LITTLE_QUANT:
            ProcessRowLittleQuant();
            break;
        case ROUTE_LARGE_QUANT_2D:
            ProcessLargeQuant2D();
            break;
        default:
            break;
    }
}

} // namespace NsQuantUpdateScatter
#endif // QUANTUPDATESCATTER_H
