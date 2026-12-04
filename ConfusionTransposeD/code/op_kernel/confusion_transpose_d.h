/*!
 * \file confusion_transpose_d.h
 * \brief ConfusionTransposeD 算子 kernel 类定义（Ascend 910B3 四路分层路由实现）
 */

#ifndef CONFUSIONTRANSPOSED_H
#define CONFUSIONTRANSPOSED_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "confusion_transpose_d_tiling_data.h"
#include "confusion_transpose_d_tiling_key.h"

namespace NsConfusionTransposeD {

using namespace AscendC;

constexpr int32_t PING_PONG_NUM = 2;
constexpr uint32_t MAX_PAD_BLOCK_COUNT = 4095U;
constexpr uint64_t MAX_DATACOPY_BLOCKS = 65535ULL;
constexpr uint64_t MAX_U32_STRIDE = 0xFFFFFFFFULL;

template <typename T, bool AlignedTransposeB32 = false>
class ConfusionTransposeD {
    static_assert(!AlignedTransposeB32 || sizeof(T) == 4U);
public:
    __aicore__ inline ConfusionTransposeD() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ConfusionTransposeDTilingData* tilingData);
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

    __aicore__ inline uint32_t AlignUp16U32(uint32_t val) const
    {
        return (val + 15U) & ~static_cast<uint32_t>(15U);
    }

    __aicore__ inline uint64_t CalcRowAlign32(uint64_t rowBytes) const
    {
        uint64_t a = rowBytes & 31ULL;
        if (a == 0ULL) {
            return 1ULL;
        }
        uint64_t b = 32ULL;
        while (a != 0ULL) {
            uint64_t t = b % a;
            b = a;
            a = t;
        }
        return 32ULL / b;
    }

    __aicore__ inline void CopyGmToUbBytes(
        __gm__ uint8_t* srcPtr, uint32_t rows, uint64_t rowBytes, uint64_t srcGapBytes,
        const LocalTensor<int8_t>& localBuf) const;

    __aicore__ inline void CopyUbToGmBytes(
        __gm__ uint8_t* dstPtr, uint32_t rows, uint64_t rowBytes, uint64_t dstGapBytes,
        const LocalTensor<int8_t>& localBuf) const;

    __aicore__ inline void ProcessLinearCopy();
    __aicore__ inline void ProcessLastDimContiguous();
    __aicore__ inline void ProcessTranspose2DVec();
    __aicore__ inline void ProcessGenericND();

    __aicore__ inline void ProcessTranspose2DTile(
        uint64_t o, uint64_t mStart, uint64_t kStart, uint32_t curM, uint32_t curK);

    __aicore__ inline void ProcessTransposeB32Tile(__gm__ uint8_t* src, __gm__ uint8_t* dst,
        uint32_t curM, uint32_t curK, uint64_t inGapBytes, uint64_t outGapBytes);

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> ubBuf_;
    TBuf<TPosition::VECCALC> ubOutBuf_;
    TQue<QuePosition::VECIN, 1> transInQue_;
    TQue<QuePosition::VECOUT, 1> transOutQue_;

    __gm__ uint8_t* xBytesPtr_ = nullptr;
    __gm__ uint8_t* yBytesPtr_ = nullptr;
    GlobalTensor<T> inputGMX_;
    GlobalTensor<T> outputGMY_;

    const ConfusionTransposeDTilingData* tiling_ = nullptr;
    uint32_t blockIdx_ = 0U;
    uint32_t usedCores_ = 1U;
    uint64_t singleTileBytes_ = 32ULL;
    uint64_t transTileBufBytes_ = 512ULL;
};

template <typename T, bool AlignedTransposeB32>
__aicore__ inline void ConfusionTransposeD<T, AlignedTransposeB32>::Init(
    GM_ADDR x, GM_ADDR y, const ConfusionTransposeDTilingData* tilingData)
{
    tiling_ = tilingData;
    blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
    xBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(x);
    yBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(y);

    if (tiling_ == nullptr || tiling_->totalNum == 0ULL) {
        return;
    }

    usedCores_ = (tiling_->usedCores > 0U) ? tiling_->usedCores : 1U;
    if (blockIdx_ >= usedCores_) {
        return;
    }

    inputGMX_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), tiling_->totalNum);
    outputGMY_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), tiling_->totalNum);

    const uint64_t halfBudget = AlignDown32(tiling_->ubBudgetBytes / 2ULL);
    uint64_t tileBytes = AlignDown32(tiling_->tileBytes);
    if (tileBytes > halfBudget) {
        tileBytes = halfBudget;
    }
    if (tileBytes < 32ULL) {
        tileBytes = 32ULL;
    }
    singleTileBytes_ = tileBytes;

    switch (tiling_->routeMode) {
        case ROUTE_LINEAR_COPY:
        case ROUTE_LAST_DIM_CONTIGUOUS:
        case ROUTE_GENERIC_ND: {
            pipe_.InitBuffer(ubBuf_, static_cast<uint32_t>(singleTileBytes_ * static_cast<uint64_t>(PING_PONG_NUM)));
            break;
        }
        case ROUTE_TRANSPOSE_2D_VEC: {
            const uint64_t rawTileBytes =
                static_cast<uint64_t>(tiling_->tileM) * static_cast<uint64_t>(tiling_->tileK) * sizeof(T);
            transTileBufBytes_ = AlignUp32(rawTileBytes);
            if (transTileBufBytes_ < 32ULL) {
                transTileBufBytes_ = 32ULL;
            }
            if constexpr (sizeof(T) == 2U || AlignedTransposeB32) {
                pipe_.InitBuffer(transInQue_, 1, static_cast<uint32_t>(transTileBufBytes_));
                pipe_.InitBuffer(transOutQue_, 1, static_cast<uint32_t>(transTileBufBytes_));
            } else {
                pipe_.InitBuffer(ubBuf_, static_cast<uint32_t>(transTileBufBytes_));
                pipe_.InitBuffer(ubOutBuf_, static_cast<uint32_t>(transTileBufBytes_));
            }
            break;
        }
        default:
            break;
    }
}

template <typename T, bool AlignedTransposeB32>
__aicore__ inline void ConfusionTransposeD<T, AlignedTransposeB32>::CopyGmToUbBytes(
    __gm__ uint8_t* srcPtr, uint32_t rows, uint64_t rowBytes, uint64_t srcGapBytes,
    const LocalTensor<int8_t>& localBuf) const
{
    if (rows == 0U || rowBytes == 0ULL) {
        return;
    }

    const uint64_t effGap = (rows > 1U) ? srcGapBytes : 0ULL;
    const uint64_t ubPitchBytes = AlignUp32(rowBytes);
    const uint32_t maxStepRows = (rows > 1U && effGap > MAX_U32_STRIDE) ? 1U : MAX_PAD_BLOCK_COUNT;

    for (uint32_t rowOff = 0U; rowOff < rows; rowOff += maxStepRows) {
        const uint32_t remRows = rows - rowOff;
        const uint32_t curRows = (remRows > maxStepRows) ? maxStepRows : remRows;
        const uint64_t curGap = (curRows > 1U) ? effGap : 0ULL;
        __gm__ uint8_t* curSrc = srcPtr + static_cast<uint64_t>(rowOff) * (rowBytes + effGap);
        LocalTensor<int8_t> curDst = localBuf[static_cast<uint32_t>(static_cast<uint64_t>(rowOff) * ubPitchBytes)];

        const uint64_t span =
            rowBytes * static_cast<uint64_t>(curRows) + curGap * static_cast<uint64_t>(curRows - 1U);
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
            DataCopy(curDst, srcGm, inParams);
        } else {
            DataCopyExtParams inParams;
            inParams.blockCount = static_cast<uint16_t>(curRows);
            inParams.blockLen = static_cast<uint32_t>(rowBytes);
            inParams.srcStride = static_cast<uint32_t>(curGap);
            inParams.dstStride = 0U;
            inParams.rsv = 0U;
            DataCopyPadExtParams<int8_t> padParams{false, 0U, 0U, 0};
            DataCopyPad(curDst, srcGm, inParams, padParams);
        }
    }
}

template <typename T, bool AlignedTransposeB32>
__aicore__ inline void ConfusionTransposeD<T, AlignedTransposeB32>::CopyUbToGmBytes(
    __gm__ uint8_t* dstPtr, uint32_t rows, uint64_t rowBytes, uint64_t dstGapBytes,
    const LocalTensor<int8_t>& localBuf) const
{
    if (rows == 0U || rowBytes == 0ULL) {
        return;
    }

    const uint64_t effGap = (rows > 1U) ? dstGapBytes : 0ULL;
    const uint64_t ubPitchBytes = AlignUp32(rowBytes);
    const uint32_t maxStepRows = (rows > 1U && effGap > MAX_U32_STRIDE) ? 1U : MAX_PAD_BLOCK_COUNT;

    for (uint32_t rowOff = 0U; rowOff < rows; rowOff += maxStepRows) {
        const uint32_t remRows = rows - rowOff;
        const uint32_t curRows = (remRows > maxStepRows) ? maxStepRows : remRows;
        const uint64_t curGap = (curRows > 1U) ? effGap : 0ULL;
        __gm__ uint8_t* curDst = dstPtr + static_cast<uint64_t>(rowOff) * (rowBytes + effGap);
        LocalTensor<int8_t> curSrc = localBuf[static_cast<uint32_t>(static_cast<uint64_t>(rowOff) * ubPitchBytes)];

        const uint64_t span =
            rowBytes * static_cast<uint64_t>(curRows) + curGap * static_cast<uint64_t>(curRows - 1U);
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
            DataCopy(dstGm, curSrc, outParams);
        } else {
            DataCopyExtParams outParams;
            outParams.blockCount = static_cast<uint16_t>(curRows);
            outParams.blockLen = static_cast<uint32_t>(rowBytes);
            outParams.srcStride = 0U;
            outParams.dstStride = static_cast<uint32_t>(curGap);
            outParams.rsv = 0U;
            DataCopyPad(dstGm, curSrc, outParams);
        }
    }
}

template <typename T, bool AlignedTransposeB32>
__aicore__ inline void ConfusionTransposeD<T, AlignedTransposeB32>::ProcessLinearCopy()
{
    const uint64_t totalBytes = tiling_->totalNum * sizeof(T);
    const uint64_t baseBytesPerCore = AlignDown32(totalBytes / static_cast<uint64_t>(usedCores_));
    const uint64_t startByte = static_cast<uint64_t>(blockIdx_) * baseBytesPerCore;
    const uint64_t myBytes =
        (blockIdx_ + 1U == usedCores_) ? (totalBytes - startByte) : baseBytesPerCore;
    if (myBytes == 0ULL) {
        return;
    }

    LocalTensor<int8_t> allBuf = ubBuf_.Get<int8_t>();
    LocalTensor<int8_t> buf0 = allBuf[0];
    LocalTensor<int8_t> buf1 = allBuf[static_cast<uint32_t>(singleTileBytes_)];

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    bool hasPrev = false;
    uint64_t prevOff = 0ULL;
    uint64_t prevLen = 0ULL;
    uint32_t prevSlot = 0U;
    uint32_t curSlot = 0U;

    for (uint64_t off = 0ULL; off < myBytes; off += singleTileBytes_) {
        const uint64_t rem = myBytes - off;
        const uint64_t curLen = (rem > singleTileBytes_) ? singleTileBytes_ : rem;
        const event_t curEid = (curSlot == 0U) ? EVENT_ID0 : EVENT_ID1;

        WaitFlag<HardEvent::MTE3_MTE2>(curEid);
        CopyGmToUbBytes(xBytesPtr_ + startByte + off, 1U, curLen, 0ULL, (curSlot == 0U) ? buf0 : buf1);
        SetFlag<HardEvent::MTE2_MTE3>(curEid);

        if (hasPrev) {
            const event_t prevEid = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
            WaitFlag<HardEvent::MTE2_MTE3>(prevEid);
            CopyUbToGmBytes(yBytesPtr_ + startByte + prevOff, 1U, prevLen, 0ULL, (prevSlot == 0U) ? buf0 : buf1);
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
        CopyUbToGmBytes(yBytesPtr_ + startByte + prevOff, 1U, prevLen, 0ULL, (prevSlot == 0U) ? buf0 : buf1);
        SetFlag<HardEvent::MTE3_MTE2>(prevEid);
    }

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

template <typename T, bool AlignedTransposeB32>
__aicore__ inline void ConfusionTransposeD<T, AlignedTransposeB32>::ProcessLastDimContiguous()
{
    const uint32_t rank = tiling_->rank;
    const uint64_t innerElems = tiling_->innerElems;
    const uint64_t outerCount = tiling_->outerCount;
    if (rank < 2U || innerElems == 0ULL || outerCount == 0ULL) {
        return;
    }

    const uint64_t innerBytes = innerElems * sizeof(T);
    const uint64_t ubPitchBytes = AlignUp32(innerBytes);

    // 按 32B 写边界对齐切分 outerCount，杜绝多核共享同一 32B GM 缓存行
    const uint64_t rowAlign = CalcRowAlign32(innerBytes);
    const uint64_t totalGroups = outerCount / rowAlign;
    uint64_t startRow = 0ULL;
    uint64_t endRow = 0ULL;
    if (totalGroups == 0ULL) {
        if (blockIdx_ == 0U) {
            startRow = 0ULL;
            endRow = outerCount;
        }
    } else {
        const uint64_t groupsPerCore = totalGroups / static_cast<uint64_t>(usedCores_);
        const uint64_t remGroups = totalGroups % static_cast<uint64_t>(usedCores_);
        const uint64_t startGroup =
            static_cast<uint64_t>(blockIdx_) * groupsPerCore +
            ((static_cast<uint64_t>(blockIdx_) < remGroups) ? static_cast<uint64_t>(blockIdx_) : remGroups);
        const uint64_t myGroups = groupsPerCore + ((static_cast<uint64_t>(blockIdx_) < remGroups) ? 1ULL : 0ULL);
        startRow = startGroup * rowAlign;
        endRow = (blockIdx_ + 1U == usedCores_) ? outerCount : (startRow + myGroups * rowAlign);
    }

    if (startRow >= endRow) {
        return;
    }

    LocalTensor<int8_t> allBuf = ubBuf_.Get<int8_t>();
    LocalTensor<int8_t> buf0 = allBuf[0];
    LocalTensor<int8_t> buf1 = allBuf[static_cast<uint32_t>(singleTileBytes_)];

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    bool hasPrev = false;
    __gm__ uint8_t* prevDst = nullptr;
    uint32_t prevRows = 0U;
    uint64_t prevRowBytes = 0ULL;
    uint32_t prevSlot = 0U;
    uint32_t curSlot = 0U;

    if (ubPitchBytes <= singleTileBytes_) {
        uint64_t maxBatch = singleTileBytes_ / ubPitchBytes;
        if (maxBatch > static_cast<uint64_t>(tiling_->rowsPerBatch)) {
            maxBatch = static_cast<uint64_t>(tiling_->rowsPerBatch);
        }
        if (maxBatch > static_cast<uint64_t>(MAX_PAD_BLOCK_COUNT)) {
            maxBatch = static_cast<uint64_t>(MAX_PAD_BLOCK_COUNT);
        }
        if (maxBatch == 0ULL) {
            maxBatch = 1ULL;
        }

        const uint64_t runDim = tiling_->outShape[rank - 2U];
        const uint64_t inRowStrideBytes = tiling_->permInStride[rank - 2U] * sizeof(T);

        for (uint64_t r = startRow; r < endRow;) {
            uint64_t tmp = r;
            uint64_t inElemOff = 0ULL;
            uint64_t cRun = 0ULL;
            for (int32_t d = static_cast<int32_t>(rank) - 2; d >= 0; --d) {
                const uint64_t dim = tiling_->outShape[d];
                const uint64_t coord = tmp % dim;
                tmp /= dim;
                if (d == static_cast<int32_t>(rank) - 2) {
                    cRun = coord;
                }
                inElemOff += coord * tiling_->permInStride[d];
            }

            uint64_t batchRows = endRow - r;
            const uint64_t availInRun = runDim - cRun;
            if (batchRows > availInRun) {
                batchRows = availInRun;
            }
            if (batchRows > maxBatch) {
                batchRows = maxBatch;
            }
            if (batchRows > 1ULL && (inRowStrideBytes < innerBytes || (inRowStrideBytes - innerBytes) > MAX_U32_STRIDE)) {
                batchRows = 1ULL;
            }

            const uint64_t srcGapBytes = (batchRows > 1ULL) ? (inRowStrideBytes - innerBytes) : 0ULL;
            __gm__ uint8_t* srcPtr = xBytesPtr_ + inElemOff * sizeof(T);
            __gm__ uint8_t* dstPtr = yBytesPtr_ + r * innerBytes;

            const event_t curEid = (curSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
            WaitFlag<HardEvent::MTE3_MTE2>(curEid);
            CopyGmToUbBytes(srcPtr, static_cast<uint32_t>(batchRows), innerBytes, srcGapBytes,
                            (curSlot == 0U) ? buf0 : buf1);
            SetFlag<HardEvent::MTE2_MTE3>(curEid);

            if (hasPrev) {
                const event_t prevEid = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
                WaitFlag<HardEvent::MTE2_MTE3>(prevEid);
                CopyUbToGmBytes(prevDst, prevRows, prevRowBytes, 0ULL, (prevSlot == 0U) ? buf0 : buf1);
                SetFlag<HardEvent::MTE3_MTE2>(prevEid);
            }

            hasPrev = true;
            prevDst = dstPtr;
            prevRows = static_cast<uint32_t>(batchRows);
            prevRowBytes = innerBytes;
            prevSlot = curSlot;
            curSlot ^= 1U;
            r += batchRows;
        }
    } else {
        // 单行超过单槽 UB 预算：按行分段流式搬运
        for (uint64_t r = startRow; r < endRow; ++r) {
            uint64_t tmp = r;
            uint64_t inElemOff = 0ULL;
            for (int32_t d = static_cast<int32_t>(rank) - 2; d >= 0; --d) {
                const uint64_t dim = tiling_->outShape[d];
                const uint64_t coord = tmp % dim;
                tmp /= dim;
                inElemOff += coord * tiling_->permInStride[d];
            }

            __gm__ uint8_t* rowSrc = xBytesPtr_ + inElemOff * sizeof(T);
            __gm__ uint8_t* rowDst = yBytesPtr_ + r * innerBytes;

            for (uint64_t colOff = 0ULL; colOff < innerBytes; colOff += singleTileBytes_) {
                const uint64_t rem = innerBytes - colOff;
                const uint64_t curLen = (rem > singleTileBytes_) ? singleTileBytes_ : rem;
                const event_t curEid = (curSlot == 0U) ? EVENT_ID0 : EVENT_ID1;

                WaitFlag<HardEvent::MTE3_MTE2>(curEid);
                CopyGmToUbBytes(rowSrc + colOff, 1U, curLen, 0ULL, (curSlot == 0U) ? buf0 : buf1);
                SetFlag<HardEvent::MTE2_MTE3>(curEid);

                if (hasPrev) {
                    const event_t prevEid = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
                    WaitFlag<HardEvent::MTE2_MTE3>(prevEid);
                    CopyUbToGmBytes(prevDst, prevRows, prevRowBytes, 0ULL, (prevSlot == 0U) ? buf0 : buf1);
                    SetFlag<HardEvent::MTE3_MTE2>(prevEid);
                }

                hasPrev = true;
                prevDst = rowDst + colOff;
                prevRows = 1U;
                prevRowBytes = curLen;
                prevSlot = curSlot;
                curSlot ^= 1U;
            }
        }
    }

    if (hasPrev) {
        const event_t prevEid = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::MTE2_MTE3>(prevEid);
        CopyUbToGmBytes(prevDst, prevRows, prevRowBytes, 0ULL, (prevSlot == 0U) ? buf0 : buf1);
        SetFlag<HardEvent::MTE3_MTE2>(prevEid);
    }

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

template <typename T, bool AlignedTransposeB32>
__aicore__ inline void ConfusionTransposeD<T, AlignedTransposeB32>::ProcessTranspose2DTile(
    uint64_t o, uint64_t mStart, uint64_t kStart, uint32_t curM, uint32_t curK)
{
    const uint64_t transM = tiling_->transM;
    const uint64_t transK = tiling_->transK;
    const uint64_t planeElems = transM * transK;
    const uint64_t srcElemOff = o * planeElems + mStart * transK + kStart;
    const uint64_t dstElemOff = o * planeElems + kStart * transM + mStart;

    const uint64_t inRowBytes = static_cast<uint64_t>(curK) * sizeof(T);
    const uint64_t inGapBytes = (transK - static_cast<uint64_t>(curK)) * sizeof(T);
    const uint64_t outRowBytes = static_cast<uint64_t>(curM) * sizeof(T);
    const uint64_t outGapBytes = (transM - static_cast<uint64_t>(curM)) * sizeof(T);

    __gm__ uint8_t* srcPtr = xBytesPtr_ + srcElemOff * sizeof(T);
    __gm__ uint8_t* dstPtr = yBytesPtr_ + dstElemOff * sizeof(T);

    if constexpr (AlignedTransposeB32) {
        ProcessTransposeB32Tile(srcPtr, dstPtr, curM, curK, inGapBytes, outGapBytes);
        return;
    }

    if constexpr (sizeof(T) == 2U || AlignedTransposeB32) {
        const uint32_t ubM = AlignUp16U32(curM);
        constexpr uint32_t columnsPerRepeat = 32U / sizeof(T);
        constexpr uint32_t blocksPerColumn = 16U / columnsPerRepeat;
        const uint32_t ubK = AlignedTransposeB32 ? curK : AlignUp16U32(curK);
        const uint32_t mBlocks16 = ubM >> 4;
        const uint32_t columnBlocks = ubK / columnsPerRepeat;

        LocalTensor<T> inLocal = transInQue_.AllocTensor<T>();
        LocalTensor<int8_t> inBytes = inLocal.template ReinterpretCast<int8_t>();
        CopyGmToUbBytes(srcPtr, curM, inRowBytes, inGapBytes, inBytes);
        transInQue_.EnQue(inLocal);

        inLocal = transInQue_.DeQue<T>();
        LocalTensor<T> outLocal = transOutQue_.AllocTensor<T>();

        TransDataTo5HDParams transParams;
        transParams.dstHighHalf = false;
        transParams.srcHighHalf = false;
        transParams.repeatTimes = static_cast<uint8_t>(columnBlocks);
        transParams.srcRepStride = (columnBlocks == 1U) ? 0U : 1U;
        transParams.dstRepStride = (columnBlocks == 1U) ? 0U : static_cast<uint16_t>(ubM);

        uint64_t srcLocalList[16];
        uint64_t dstLocalList[16];
        for (uint32_t mb = 0U; mb < mBlocks16; ++mb) {
            const uint32_t mBase = mb << 4;
            for (uint32_t i = 0U; i < 16U; ++i) {
                srcLocalList[i] = static_cast<uint64_t>(inLocal[(mBase + i) * ubK].GetPhyAddr());
                const uint32_t outCol = i / blocksPerColumn;
                const uint32_t outBlock = i % blocksPerColumn;
                dstLocalList[i] = static_cast<uint64_t>(
                    outLocal[outCol * ubM + mBase + outBlock * columnsPerRepeat].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstLocalList, srcLocalList, transParams);
        }

        transOutQue_.EnQue(outLocal);
        transInQue_.FreeTensor(inLocal);

        outLocal = transOutQue_.DeQue<T>();
        LocalTensor<int8_t> outBytes = outLocal.template ReinterpretCast<int8_t>();
        CopyUbToGmBytes(dstPtr, curK, outRowBytes, outGapBytes, outBytes);
        transOutQue_.FreeTensor(outLocal);
    } else {
        const uint32_t ubK = static_cast<uint32_t>(AlignUp32(inRowBytes) / sizeof(T));
        const uint32_t ubM = static_cast<uint32_t>(AlignUp32(outRowBytes) / sizeof(T));

        LocalTensor<T> inLocal = ubBuf_.Get<T>();
        LocalTensor<T> outLocal = ubOutBuf_.Get<T>();
        LocalTensor<int8_t> inBytes = ubBuf_.Get<int8_t>();
        LocalTensor<int8_t> outBytes = ubOutBuf_.Get<int8_t>();

        CopyGmToUbBytes(srcPtr, curM, inRowBytes, inGapBytes, inBytes);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        for (uint32_t m = 0U; m < curM; ++m) {
            const uint32_t srcRowBase = m * ubK;
            for (uint32_t k = 0U; k < curK; ++k) {
                outLocal.SetValue(k * ubM + m, inLocal.GetValue(srcRowBase + k));
            }
        }

        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);

        CopyUbToGmBytes(dstPtr, curK, outRowBytes, outGapBytes, outBytes);

        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    }
}

template <typename T, bool AlignedTransposeB32>
__aicore__ inline void ConfusionTransposeD<T, AlignedTransposeB32>::ProcessTransposeB32Tile(
    __gm__ uint8_t* src, __gm__ uint8_t* dst, uint32_t curM, uint32_t curK,
    uint64_t inGapBytes, uint64_t outGapBytes)
{
    const uint64_t inRowBytes = static_cast<uint64_t>(curK) * sizeof(uint32_t);
    const uint64_t outRowBytes = static_cast<uint64_t>(curM) * sizeof(uint32_t);
    const uint32_t ubM = static_cast<uint32_t>(AlignUp32(outRowBytes) / sizeof(uint32_t));
    const uint32_t ubK = static_cast<uint32_t>(AlignUp32(inRowBytes) / sizeof(uint32_t));
    const uint32_t mWhole = curM & ~15U;
    const uint32_t kWhole = curK & ~7U;

    auto in = transInQue_.AllocTensor<uint32_t>();
    CopyGmToUbBytes(src, curM, inRowBytes, inGapBytes, in.template ReinterpretCast<int8_t>());
    transInQue_.EnQue(in);
    in = transInQue_.DeQue<uint32_t>();
    auto out = transOutQue_.AllocTensor<uint32_t>();

    if (mWhole != 0U && kWhole != 0U) {
        TransDataTo5HDParams params;
        params.dstHighHalf = false;
        params.srcHighHalf = false;
        params.repeatTimes = static_cast<uint8_t>(kWhole / 8U);
        params.srcRepStride = (kWhole == 8U) ? 0U : 1U;
        params.dstRepStride = (kWhole == 8U) ? 0U : static_cast<uint16_t>(ubM);
        for (uint32_t m = 0U; m < mWhole; m += 16U) {
            uint64_t inBlocks[16];
            uint64_t outBlocks[16];
            for (uint32_t block = 0U; block < 16U; ++block) {
                inBlocks[block] = static_cast<uint64_t>(in[(m + block) * ubK].GetPhyAddr());
                outBlocks[block] = static_cast<uint64_t>(
                    out[(block / 2U) * ubM + m + (block % 2U) * 8U].GetPhyAddr());
            }
            TransDataTo5HD<uint32_t>(outBlocks, inBlocks, params);
        }
    }
    if (mWhole != curM || kWhole != curK) {
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if (mWhole != 0U && kWhole != 0U) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        }
        for (uint32_t m = 0U; m < curM; ++m) {
            const uint32_t firstTailCol = (m < mWhole) ? kWhole : 0U;
            for (uint32_t k = firstTailCol; k < curK; ++k) {
                out.SetValue(k * ubM + m, in.GetValue(m * ubK + k));
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    }
    transOutQue_.EnQue(out);
    transInQue_.FreeTensor(in);
    out = transOutQue_.DeQue<uint32_t>();
    CopyUbToGmBytes(dst, curK, outRowBytes, outGapBytes, out.template ReinterpretCast<int8_t>());
    transOutQue_.FreeTensor(out);
}

template <typename T, bool AlignedTransposeB32>
__aicore__ inline void ConfusionTransposeD<T, AlignedTransposeB32>::ProcessTranspose2DVec()
{
    const uint64_t transOuter = tiling_->transOuter;
    const uint64_t transM = tiling_->transM;
    const uint64_t transK = tiling_->transK;
    const uint32_t tileM = (tiling_->tileM > MAX_PAD_BLOCK_COUNT) ? MAX_PAD_BLOCK_COUNT : tiling_->tileM;
    const uint32_t tileK = (tiling_->tileK > MAX_PAD_BLOCK_COUNT) ? MAX_PAD_BLOCK_COUNT : tiling_->tileK;

    if (transOuter == 0ULL || transM == 0ULL || transK == 0ULL || tileM == 0U || tileK == 0U) {
        return;
    }

    const uint64_t outRowBytes = transM * sizeof(T);
    const uint64_t tileMBytes = static_cast<uint64_t>(tileM) * sizeof(T);

    if ((outRowBytes & 31ULL) == 0ULL && (tileMBytes & 31ULL) == 0ULL) {
        // 输出行与 M 分块均严格 32B 对齐：全 3D 块网格多核并行
        const uint64_t mTiles = (transM + static_cast<uint64_t>(tileM) - 1ULL) / static_cast<uint64_t>(tileM);
        const uint64_t kTiles = (transK + static_cast<uint64_t>(tileK) - 1ULL) / static_cast<uint64_t>(tileK);
        const uint64_t tilesPerOuter = mTiles * kTiles;
        const uint64_t totalTasks = transOuter * tilesPerOuter;

        for (uint64_t task = static_cast<uint64_t>(blockIdx_); task < totalTasks;
             task += static_cast<uint64_t>(usedCores_)) {
            const uint64_t o = task / tilesPerOuter;
            const uint64_t rem = task % tilesPerOuter;
            const uint64_t kb = rem / mTiles;
            const uint64_t mb = rem % mTiles;

            const uint64_t mStart = mb * static_cast<uint64_t>(tileM);
            const uint64_t kStart = kb * static_cast<uint64_t>(tileK);
            const uint64_t remM = transM - mStart;
            const uint64_t remK = transK - kStart;
            const uint32_t curM = static_cast<uint32_t>((remM > tileM) ? tileM : remM);
            const uint32_t curK = static_cast<uint32_t>((remK > tileK) ? tileK : remK);

            ProcessTranspose2DTile(o, mStart, kStart, curM, curK);
        }
    } else {
        // 输出行非 32B 对齐：按 (o, k) 扁平输出行以 32B 边界对齐切分多核，杜绝跨核缓存行竞争
        const uint64_t totalKRows = transOuter * transK;
        const uint64_t kRowAlign = CalcRowAlign32(outRowBytes);
        const uint64_t totalGroups = totalKRows / kRowAlign;

        uint64_t startKRow = 0ULL;
        uint64_t endKRow = 0ULL;
        if (totalGroups == 0ULL) {
            if (blockIdx_ == 0U) {
                startKRow = 0ULL;
                endKRow = totalKRows;
            }
        } else {
            const uint64_t groupsPerCore = totalGroups / static_cast<uint64_t>(usedCores_);
            const uint64_t remGroups = totalGroups % static_cast<uint64_t>(usedCores_);
            const uint64_t startGroup =
                static_cast<uint64_t>(blockIdx_) * groupsPerCore +
                ((static_cast<uint64_t>(blockIdx_) < remGroups) ? static_cast<uint64_t>(blockIdx_) : remGroups);
            const uint64_t myGroups = groupsPerCore + ((static_cast<uint64_t>(blockIdx_) < remGroups) ? 1ULL : 0ULL);
            startKRow = startGroup * kRowAlign;
            endKRow = (blockIdx_ + 1U == usedCores_) ? totalKRows : (startKRow + myGroups * kRowAlign);
        }

        for (uint64_t row = startKRow; row < endKRow;) {
            const uint64_t o = row / transK;
            const uint64_t kStart = row % transK;
            const uint64_t endKInO = (o + 1ULL) * transK;
            const uint64_t limitRow = (endKRow < endKInO) ? endKRow : endKInO;
            uint64_t curK64 = limitRow - row;
            if (curK64 > static_cast<uint64_t>(tileK)) {
                curK64 = static_cast<uint64_t>(tileK);
            }
            const uint32_t curK = static_cast<uint32_t>(curK64);

            for (uint64_t mStart = 0ULL; mStart < transM; mStart += static_cast<uint64_t>(tileM)) {
                const uint64_t remM = transM - mStart;
                const uint32_t curM = static_cast<uint32_t>((remM > tileM) ? tileM : remM);
                ProcessTranspose2DTile(o, mStart, kStart, curM, curK);
            }

            row += curK64;
        }
    }
}

template <typename T, bool AlignedTransposeB32>
__aicore__ inline void ConfusionTransposeD<T, AlignedTransposeB32>::ProcessGenericND()
{
    const uint32_t rank = tiling_->rank;
    const uint64_t totalNum = tiling_->totalNum;
    if (rank == 0U || rank > MAX_TRANSPOSE_DIMS || totalNum == 0ULL) {
        return;
    }

    // 按 32B 对齐元素数切分输出区间，杜绝多核写竞争
    const uint64_t elemsPer32B = 32ULL / sizeof(T);
    const uint64_t baseElemsPerCore =
        ((totalNum / static_cast<uint64_t>(usedCores_)) / elemsPer32B) * elemsPer32B;
    const uint64_t startElem = static_cast<uint64_t>(blockIdx_) * baseElemsPerCore;
    const uint64_t endElem =
        (blockIdx_ + 1U == usedCores_) ? totalNum : (startElem + baseElemsPerCore);
    if (startElem >= endElem) {
        return;
    }

    const uint64_t tileOutElems = singleTileBytes_ / sizeof(T);
    if (tileOutElems == 0ULL) {
        return;
    }

    // 初始化多维里程表坐标与输入线性偏移
    uint64_t coords[MAX_TRANSPOSE_DIMS];
    uint64_t tmp = startElem;
    uint64_t inElemOff = 0ULL;
    for (int32_t d = static_cast<int32_t>(rank) - 1; d >= 0; --d) {
        const uint64_t dim = tiling_->outShape[d];
        const uint64_t c = tmp % dim;
        tmp /= dim;
        coords[d] = c;
        inElemOff += c * tiling_->permInStride[d];
    }

    LocalTensor<int8_t> allBytes = ubBuf_.Get<int8_t>();
    LocalTensor<int8_t> bytes0 = allBytes[0];
    LocalTensor<int8_t> bytes1 = allBytes[static_cast<uint32_t>(singleTileBytes_)];
    LocalTensor<T> buf0 = bytes0.template ReinterpretCast<T>();
    LocalTensor<T> buf1 = bytes1.template ReinterpretCast<T>();

    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID1);

    const uint32_t lastDim = rank - 1U;
    const uint64_t lastShape = tiling_->outShape[lastDim];
    const uint64_t lastInStride = tiling_->permInStride[lastDim];
    const uint64_t lastResetDelta = (lastShape - 1ULL) * lastInStride;

    uint32_t curSlot = 0U;
    for (uint64_t pos = startElem; pos < endElem; pos += tileOutElems) {
        const uint64_t rem = endElem - pos;
        const uint64_t curElems = (rem > tileOutElems) ? tileOutElems : rem;
        const event_t curEid = (curSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
        LocalTensor<T> curBuf = (curSlot == 0U) ? buf0 : buf1;
        LocalTensor<int8_t> curBytesBuf = (curSlot == 0U) ? bytes0 : bytes1;

        WaitFlag<HardEvent::MTE3_S>(curEid);

        for (uint64_t i = 0ULL; i < curElems; ++i) {
            curBuf.SetValue(static_cast<uint32_t>(i), inputGMX_.GetValue(inElemOff));

            const uint64_t nextLast = coords[lastDim] + 1ULL;
            if (nextLast < lastShape) {
                coords[lastDim] = nextLast;
                inElemOff += lastInStride;
            } else {
                coords[lastDim] = 0ULL;
                inElemOff -= lastResetDelta;
                for (int32_t d = static_cast<int32_t>(rank) - 2; d >= 0; --d) {
                    const uint64_t nextD = coords[d] + 1ULL;
                    if (nextD < tiling_->outShape[d]) {
                        coords[d] = nextD;
                        inElemOff += tiling_->permInStride[d];
                        break;
                    }
                    coords[d] = 0ULL;
                    inElemOff -= (tiling_->outShape[d] - 1ULL) * tiling_->permInStride[d];
                }
            }
        }

        SetFlag<HardEvent::S_MTE3>(curEid);
        WaitFlag<HardEvent::S_MTE3>(curEid);

        CopyUbToGmBytes(yBytesPtr_ + pos * sizeof(T), 1U, curElems * sizeof(T), 0ULL, curBytesBuf);

        SetFlag<HardEvent::MTE3_S>(curEid);
        curSlot ^= 1U;
    }

    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

template <typename T, bool AlignedTransposeB32>
__aicore__ inline void ConfusionTransposeD<T, AlignedTransposeB32>::Process()
{
    if (tiling_ == nullptr || tiling_->totalNum == 0ULL) {
        return;
    }
    if (blockIdx_ >= usedCores_) {
        return;
    }

    if constexpr (AlignedTransposeB32) {
        ProcessTranspose2DVec();
    } else {
        switch (tiling_->routeMode) {
            case ROUTE_LINEAR_COPY:
                ProcessLinearCopy();
                break;
            case ROUTE_LAST_DIM_CONTIGUOUS:
                ProcessLastDimContiguous();
                break;
            case ROUTE_TRANSPOSE_2D_VEC:
                ProcessTranspose2DVec();
                break;
            case ROUTE_GENERIC_ND:
                ProcessGenericND();
                break;
            default:
                break;
        }
    }
}

} // namespace NsConfusionTransposeD
#endif // CONFUSIONTRANSPOSED_H
