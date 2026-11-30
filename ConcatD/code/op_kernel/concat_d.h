/*!
 * \file concat_d.h
 * \brief ConcatD 算子 kernel 类（双模式对齐路由 + 真 1-ahead Ping-Pong 软件流水）
 */

#ifndef CONCATD_H
#define CONCATD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "concat_d_tiling_data.h"
#include "concat_d_tiling_key.h"

namespace NsConcatD {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

struct PendingWrite {
    bool valid = false;
    __gm__ uint8_t* dst = nullptr;
    int64_t rows = 0;
    int64_t chunk = 0;
    int64_t dstGapBytes = 0;
    uint32_t slot = 0U;
};

template <bool Aligned32>
class ConcatD {
public:
    __aicore__ inline ConcatD() {}

    __aicore__ inline void Init(GM_ADDR inputList, GM_ADDR outputData, const ConcatDTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline int64_t AlignUp32(int64_t value)
    {
        return (value + 31) & ~static_cast<int64_t>(31);
    }

    // 动态输入指针表：u64[0]=ptrOffset，第 k 个数据指针 = *(base + ptrOffset + 8k)
    __aicore__ inline __gm__ uint8_t* InputPtr(int64_t k)
    {
        return reinterpret_cast<__gm__ uint8_t*>(dataPtrTable_[k]);
    }

    __aicore__ inline void IssueCopyIn(__gm__ uint8_t* src, int64_t rows, int64_t chunk, int64_t srcGapBytes,
                                       const LocalTensor<int8_t>& local);
    __aicore__ inline void IssueCopyOut(__gm__ uint8_t* dst, int64_t rows, int64_t chunk, int64_t dstGapBytes,
                                        const LocalTensor<int8_t>& local);

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> ubBuf_;

    __gm__ uint8_t* outputPtr_ = nullptr;
    __gm__ uint64_t* dataPtrTable_ = nullptr;
    const ConcatDTilingData* tiling_ = nullptr;
    int64_t prefixBytes_[CONCATD_MAX_INPUTS];
    int64_t colBlocks_[CONCATD_MAX_INPUTS];

    uint32_t blockIdx_ = 0;
    uint32_t blockNum_ = 1;
};

template <bool Aligned32>
__aicore__ inline void ConcatD<Aligned32>::Init(GM_ADDR inputList, GM_ADDR outputData,
                                                const ConcatDTilingData* tilingData)
{
    tiling_ = tilingData;
    blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
    blockNum_ = static_cast<uint32_t>(GetBlockNum());

    // ---- 手工解析动态输入描述符（310B 无 ListTensorDesc）----
    __gm__ uint64_t* desc = reinterpret_cast<__gm__ uint64_t*>(inputList);
    const uint64_t ptrOffset = desc[0];
    dataPtrTable_ = reinterpret_cast<__gm__ uint64_t*>(reinterpret_cast<__gm__ uint8_t*>(inputList) + ptrOffset);

    outputPtr_ = reinterpret_cast<__gm__ uint8_t*>(outputData);

    if (tiling_ == nullptr || tiling_->tileBytes <= 0) {
        return;
    }
    pipe_.InitBuffer(ubBuf_, static_cast<uint32_t>(tiling_->tileBytes) * static_cast<uint32_t>(BUFFER_NUM));

    const int64_t tensorNum = tiling_->tensorNum;
    const int64_t colChunk = tiling_->colChunk;
    if (tensorNum > 0 && tensorNum <= CONCATD_MAX_INPUTS && colChunk > 0) {
        int64_t runningPrefix = 0;
        for (int64_t k = 0; k < tensorNum; ++k) {
            const int64_t wk = tiling_->inputRowBytes[k];
            prefixBytes_[k] = runningPrefix;
            runningPrefix += wk;
            if (wk <= 0) {
                colBlocks_[k] = 0;
            } else if (wk <= colChunk) {
                colBlocks_[k] = 1;
            } else {
                colBlocks_[k] = (wk + colChunk - 1) / colChunk;
            }
        }
    }
}

template <bool Aligned32>
__aicore__ inline void ConcatD<Aligned32>::IssueCopyIn(__gm__ uint8_t* src, int64_t rows, int64_t chunk,
                                                       int64_t srcGapBytes, const LocalTensor<int8_t>& local)
{
    GlobalTensor<int8_t> srcGm;
    const uint64_t srcSpan = static_cast<uint64_t>(chunk * rows) + static_cast<uint64_t>(srcGapBytes) * (rows - 1);
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(src), static_cast<uint32_t>(srcSpan));

    if constexpr (Aligned32) {
        DataCopyParams inParams;
        inParams.blockCount = static_cast<uint16_t>(rows);
        inParams.blockLen = static_cast<uint16_t>(chunk >> 5);
        inParams.srcStride = static_cast<uint16_t>(srcGapBytes >> 5);
        inParams.dstStride = 0U;
        DataCopy(local, srcGm, inParams);
    } else {
        DataCopyExtParams inParams;
        inParams.blockCount = static_cast<uint16_t>(rows);
        inParams.blockLen = static_cast<uint32_t>(chunk);
        inParams.srcStride = static_cast<uint32_t>(srcGapBytes);
        inParams.dstStride = 0U;
        inParams.rsv = 0U;
        DataCopyPadExtParams<int8_t> padParams{false, 0U, 0U, 0};
        DataCopyPad(local, srcGm, inParams, padParams);
    }
}

template <bool Aligned32>
__aicore__ inline void ConcatD<Aligned32>::IssueCopyOut(__gm__ uint8_t* dst, int64_t rows, int64_t chunk,
                                                        int64_t dstGapBytes, const LocalTensor<int8_t>& local)
{
    GlobalTensor<int8_t> dstGm;
    const uint64_t dstSpan = static_cast<uint64_t>(chunk * rows) + static_cast<uint64_t>(dstGapBytes) * (rows - 1);
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dst), static_cast<uint32_t>(dstSpan));

    if constexpr (Aligned32) {
        DataCopyParams outParams;
        outParams.blockCount = static_cast<uint16_t>(rows);
        outParams.blockLen = static_cast<uint16_t>(chunk >> 5);
        outParams.srcStride = 0U;
        outParams.dstStride = static_cast<uint16_t>(dstGapBytes >> 5);
        DataCopy(dstGm, local, outParams);
    } else {
        DataCopyExtParams outParams;
        outParams.blockCount = static_cast<uint16_t>(rows);
        outParams.blockLen = static_cast<uint32_t>(chunk);
        outParams.srcStride = 0U;
        outParams.dstStride = static_cast<uint32_t>(dstGapBytes);
        outParams.rsv = 0U;
        DataCopyPad(dstGm, local, outParams);
    }
}

template <bool Aligned32>
__aicore__ inline void ConcatD<Aligned32>::Process()
{
    if (tiling_ == nullptr || tiling_->tensorNum <= 0 || tiling_->tensorNum > CONCATD_MAX_INPUTS ||
        tiling_->outerCount <= 0 || tiling_->outputRowBytes <= 0 || tiling_->taskCount <= 0 ||
        tiling_->colChunk <= 0 || tiling_->tileBytes <= 0) {
        return;
    }

    // ---- 缓存热字段至标量寄存器，减少对 TilingData 的重复 GM 读 ----
    const int64_t tensorNum = tiling_->tensorNum;
    const int64_t taskCount = tiling_->taskCount;
    const int64_t rowBlocks = tiling_->rowBlockCount;
    const int64_t rowsPerBatch = tiling_->rowsPerBatch;
    const int64_t colChunk = tiling_->colChunk;
    const int64_t tileBytes = tiling_->tileBytes;
    const int64_t outputRowBytes = tiling_->outputRowBytes;
    const int64_t outerCount = tiling_->outerCount;

    LocalTensor<int8_t> allBuf = ubBuf_.Get<int8_t>();
    LocalTensor<int8_t> buf0 = allBuf[0];
    LocalTensor<int8_t> buf1 = allBuf[static_cast<uint32_t>(tileBytes)];

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    PendingWrite prev;
    uint32_t curSlot = 0U;

    // ---- 任务解码：k-major + 真 1-ahead Ping-Pong 软件流水 ----
    for (int64_t task = static_cast<int64_t>(blockIdx_); task < taskCount;
         task += static_cast<int64_t>(blockNum_)) {
        int64_t rem = task;
        int64_t k = 0;
        int64_t colBlocks = 0;
        for (; k < tensorNum; ++k) {
            colBlocks = colBlocks_[k];
            const int64_t blocksPerK = rowBlocks * colBlocks;
            if (rem < blocksPerK) {
                break;
            }
            rem -= blocksPerK;
        }
        if (k >= tensorNum) {
            break;
        }
        int64_t rb = rem;
        int64_t cb = 0;
        if (colBlocks > 1) {
            rb = rem / colBlocks;
            cb = rem - rb * colBlocks;
        }

        const int64_t wk = tiling_->inputRowBytes[k];
        const int64_t rowStart = rb * rowsPerBatch;
        int64_t rows = outerCount - rowStart;
        if (rows > rowsPerBatch) {
            rows = rowsPerBatch;
        }
        const int64_t colOff = cb * colChunk;
        int64_t chunk = wk - colOff;
        if (chunk > colChunk) {
            chunk = colChunk;
        }
        if (rows <= 0 || chunk <= 0 || rows > CONCATD_MAX_BLOCK_COUNT || AlignUp32(chunk) > tileBytes) {
            continue;
        }

        const int64_t prefix = prefixBytes_[k];
        __gm__ uint8_t* src = InputPtr(k) + colOff + rowStart * wk;
        __gm__ uint8_t* dst = outputPtr_ + prefix + colOff + rowStart * outputRowBytes;
        const int64_t effSrcGap = (rows > 1) ? (wk - chunk) : 0;
        const int64_t effDstGap = (rows > 1) ? (outputRowBytes - chunk) : 0;

        const event_t curEid = (curSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::MTE3_MTE2>(curEid);
        IssueCopyIn(src, rows, chunk, effSrcGap, (curSlot == 0U) ? buf0 : buf1);
        SetFlag<HardEvent::MTE2_MTE3>(curEid);

        if (prev.valid) {
            const event_t prevEid = (prev.slot == 0U) ? EVENT_ID0 : EVENT_ID1;
            WaitFlag<HardEvent::MTE2_MTE3>(prevEid);
            IssueCopyOut(prev.dst, prev.rows, prev.chunk, prev.dstGapBytes, (prev.slot == 0U) ? buf0 : buf1);
            SetFlag<HardEvent::MTE3_MTE2>(prevEid);
        }

        prev.valid = true;
        prev.dst = dst;
        prev.rows = rows;
        prev.chunk = chunk;
        prev.dstGapBytes = effDstGap;
        prev.slot = curSlot;
        curSlot ^= 1U;
    }

    if (prev.valid) {
        const event_t prevEid = (prev.slot == 0U) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::MTE2_MTE3>(prevEid);
        IssueCopyOut(prev.dst, prev.rows, prev.chunk, prev.dstGapBytes, (prev.slot == 0U) ? buf0 : buf1);
        SetFlag<HardEvent::MTE3_MTE2>(prevEid);
    }

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

} // namespace NsConcatD
#endif // CONCATD_H
