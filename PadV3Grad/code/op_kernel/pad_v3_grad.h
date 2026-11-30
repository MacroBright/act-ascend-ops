/*!
 * \file pad_v3_grad.h
 * \brief PadV3Grad kernel implementation for Ascend 910B3 (DAV_2201 / CANN 9.0.0)
 *
 * Route-specialized lightweight kernels (15 tilingKeys = 3 dtypes x 5 routeGroups):
 *   kRoute == 0: ROUTE_EMPTY / ROUTE_ZERO_PAD_COPY (zero-overhead copy, no Iter/Cast/Add)
 *   kRoute == 1: ROUTE_CONST_SLICE (double-buffered TBuf slice, no Iter/Cast/Add)
 *   kRoute == 2: ROUTE_LAST_DIM_CONTIG_ACCUM (outer folding + contiguous last-dim)
 *   kRoute == 3: ROUTE_LAST_DIM_PAD_ACCUM (whole-row UB folding + batched 2D CopyOut)
 *   kRoute == 4: ROUTE_GENERIC_ND_HUGE (tiled huge last dim & GM-paddings fallback)
 *
 * Strictly obeys Ascend 910B3 redlines:
 *   - No TQueBind, no PipeBarrier<PIPE_ALL>, no Ascend 950 APIs, no hardcoded UB size
 *   - DataCopy strictly guarded by 32B alignment on ptr/len/stride; unaligned uses DataCopyPad (blockCount <= 4095)
 */

#ifndef PADV3GRAD_H
#define PADV3GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "pad_v3_grad_tiling_data.h"
#include "pad_v3_grad_tiling_key.h"

namespace NsPadV3Grad {

using namespace AscendC;

constexpr uint32_t MAX_PAD_BLOCK_COUNT = 4095U;
constexpr uint64_t MAX_DATACOPY_BLOCKS = 65535ULL;
constexpr uint64_t MAX_U32_VAL = 0xFFFFFFFFULL;

struct AxisSrcIter {
    int64_t cur = 0;
    int64_t end = 0;
    int64_t step = 1;
    int64_t cur2 = 0;
    int64_t dimLen = 0;
    bool hasSecond = false;
    bool inSecond = false;

    __aicore__ inline void Init(int64_t y, int64_t n, int64_t f, int64_t b, uint32_t mode)
    {
        dimLen = n + f + b;
        hasSecond = false;
        inSecond = false;
        if (f == 0 && b == 0) {
            cur = y;
            end = y + 1;
            step = 1;
            return;
        }
        if (mode == PAD_MODE_CONSTANT) {
            cur = y + f;
            end = y + f + 1;
            step = 1;
            return;
        }
        if (n == 1) {
            cur = 0;
            end = dimLen;
            step = 1;
            return;
        }
        if (mode == PAD_MODE_EDGE) {
            if (y == 0) {
                cur = 0;
                end = f + 1;
            } else if (y == n - 1) {
                cur = f + n - 1;
                end = dimLen;
            } else {
                cur = f + y;
                end = f + y + 1;
            }
            step = 1;
            return;
        }
        if (mode == PAD_MODE_CIRCULAR) {
            int64_t r = (f + y) % n;
            if (r < 0) {
                r += n;
            }
            cur = r;
            end = dimLen;
            step = n;
            return;
        }
        if (mode == PAD_MODE_REFLECT) {
            const int64_t period = 2 * (n - 1);
            int64_t r1 = (f + y) % period;
            if (r1 < 0) {
                r1 += period;
            }
            cur = r1;
            end = dimLen;
            step = period;
            if (y > 0 && y < n - 1) {
                int64_t r2 = (f + period - y) % period;
                if (r2 < 0) {
                    r2 += period;
                }
                cur2 = r2;
                hasSecond = (r2 < dimLen);
            }
            return;
        }
        // PAD_MODE_SYMMETRIC
        {
            const int64_t period = 2 * n;
            int64_t r1 = (f + y) % period;
            if (r1 < 0) {
                r1 += period;
            }
            cur = r1;
            end = dimLen;
            step = period;
            int64_t r2 = (f + period - 1 - y) % period;
            if (r2 < 0) {
                r2 += period;
            }
            cur2 = r2;
            hasSecond = (r2 < dimLen);
        }
    }

    __aicore__ inline bool Valid() const
    {
        return cur < end;
    }

    __aicore__ inline int64_t Value() const
    {
        return cur;
    }

    __aicore__ inline void Next()
    {
        cur += step;
        if (cur >= end && !inSecond && hasSecond) {
            inSecond = true;
            cur = cur2;
        }
    }

    __aicore__ inline bool IsSingleSource() const
    {
        return (!hasSecond) && (cur < end) && (cur + step >= end);
    }
};

struct PendingSliceWrite {
    bool valid = false;
    __gm__ uint8_t* dst = nullptr;
    uint32_t rows = 0U;
    uint64_t rowBytes = 0ULL;
    uint64_t dstGapBytes = 0ULL;
    uint32_t slot = 0U;
};

template <typename T>
class PadV3GradBase {
protected:
    __aicore__ inline uint64_t AlignUp(uint64_t val, uint64_t align) const
    {
        return ((val + align - 1ULL) / align) * align;
    }

    __aicore__ inline uint64_t AlignDown32(uint64_t val) const
    {
        return val & ~static_cast<uint64_t>(31ULL);
    }

    __aicore__ inline uint64_t AlignUp32(uint64_t val) const
    {
        return (val + 31ULL) & ~static_cast<uint64_t>(31ULL);
    }

    __aicore__ inline uint64_t CalcRowAlign32(uint64_t rowBytes) const
    {
        uint64_t a = rowBytes & 31ULL;
        if (a == 0ULL) {
            return 1ULL;
        }
        uint64_t b = 32ULL;
        while (a != 0ULL) {
            const uint64_t t = b % a;
            b = a;
            a = t;
        }
        return 32ULL / b;
    }

    __aicore__ inline bool IsAligned32Ptr(__gm__ uint8_t* ptr) const
    {
        return (reinterpret_cast<uint64_t>(ptr) & 31ULL) == 0ULL;
    }

    __aicore__ inline void CopyGmToUbBytes(
        __gm__ uint8_t* srcPtr, uint32_t rows, uint64_t rowBytes, uint64_t srcGapBytes,
        const LocalTensor<int8_t>& localBuf) const
    {
        if (rows == 0U || rowBytes == 0ULL) {
            return;
        }

        const uint64_t ubRowPitch = AlignUp32(rowBytes);
        const uint64_t rowStepGm = rowBytes + srcGapBytes;
        const bool canDataCopy =
            IsAligned32Ptr(srcPtr) &&
            ((rowBytes & 31ULL) == 0ULL) &&
            ((srcGapBytes & 31ULL) == 0ULL) &&
            ((rowBytes >> 5) <= MAX_DATACOPY_BLOCKS) &&
            ((srcGapBytes >> 5) <= MAX_DATACOPY_BLOCKS) &&
            (rows <= MAX_PAD_BLOCK_COUNT) &&
            (rowStepGm <= MAX_U32_VAL) &&
            ((rowBytes * rows + srcGapBytes * (rows - 1U)) <= MAX_U32_VAL);

        if (canDataCopy) {
            GlobalTensor<int8_t> srcGm;
            const uint64_t span = rowBytes * rows + srcGapBytes * (rows - 1U);
            srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(srcPtr), static_cast<uint32_t>(span));
            DataCopyParams params;
            params.blockCount = static_cast<uint16_t>(rows);
            params.blockLen = static_cast<uint16_t>(rowBytes >> 5);
            params.srcStride = static_cast<uint16_t>(srcGapBytes >> 5);
            params.dstStride = 0U;
            DataCopy(localBuf, srcGm, params);
            return;
        }

        const bool needPad = (ubRowPitch > rowBytes);
        const uint8_t rightPad = needPad ? static_cast<uint8_t>(ubRowPitch - rowBytes) : 0U;
        DataCopyPadExtParams<int8_t> padParams{needPad, 0U, rightPad, 0};

        if (rows == 1U || srcGapBytes > MAX_U32_VAL || rowBytes > MAX_U32_VAL || rowStepGm > MAX_U32_VAL) {
            for (uint32_t r = 0U; r < rows; ++r) {
                GlobalTensor<int8_t> srcGm;
                srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(srcPtr + r * rowStepGm),
                                      static_cast<uint32_t>(rowBytes));
                DataCopyExtParams extParams;
                extParams.blockCount = 1U;
                extParams.blockLen = static_cast<uint32_t>(rowBytes);
                extParams.srcStride = 0U;
                extParams.dstStride = 0U;
                extParams.rsv = 0U;
                DataCopyPad(localBuf[r * ubRowPitch], srcGm, extParams, padParams);
            }
            return;
        }

        const uint64_t maxRowsBySpan = (MAX_U32_VAL + srcGapBytes) / rowStepGm;
        const uint32_t maxChunk = (maxRowsBySpan < MAX_PAD_BLOCK_COUNT)
                                      ? static_cast<uint32_t>(maxRowsBySpan)
                                      : MAX_PAD_BLOCK_COUNT;
        uint32_t doneRows = 0U;
        while (doneRows < rows) {
            const uint32_t rem = rows - doneRows;
            const uint32_t chunkRows = (rem > maxChunk) ? maxChunk : rem;
            GlobalTensor<int8_t> srcGm;
            const uint64_t span = rowBytes * chunkRows + srcGapBytes * (chunkRows - 1U);
            srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(srcPtr + doneRows * rowStepGm),
                                  static_cast<uint32_t>(span));
            DataCopyExtParams extParams;
            extParams.blockCount = static_cast<uint16_t>(chunkRows);
            extParams.blockLen = static_cast<uint32_t>(rowBytes);
            extParams.srcStride = static_cast<uint32_t>(srcGapBytes);
            extParams.dstStride = 0U;
            extParams.rsv = 0U;
            DataCopyPad(localBuf[doneRows * ubRowPitch], srcGm, extParams, padParams);
            doneRows += chunkRows;
        }
    }

    __aicore__ inline void CopyUbToGmBytes(
        __gm__ uint8_t* dstPtr, uint32_t rows, uint64_t rowBytes, uint64_t dstGapBytes,
        const LocalTensor<int8_t>& localBuf) const
    {
        if (rows == 0U || rowBytes == 0ULL) {
            return;
        }

        const uint64_t ubRowPitch = AlignUp32(rowBytes);
        const uint64_t rowStepGm = rowBytes + dstGapBytes;
        const bool canDataCopy =
            IsAligned32Ptr(dstPtr) &&
            ((rowBytes & 31ULL) == 0ULL) &&
            ((dstGapBytes & 31ULL) == 0ULL) &&
            ((rowBytes >> 5) <= MAX_DATACOPY_BLOCKS) &&
            ((dstGapBytes >> 5) <= MAX_DATACOPY_BLOCKS) &&
            (rows <= MAX_PAD_BLOCK_COUNT) &&
            (rowStepGm <= MAX_U32_VAL) &&
            ((rowBytes * rows + dstGapBytes * (rows - 1U)) <= MAX_U32_VAL);

        if (canDataCopy) {
            GlobalTensor<int8_t> dstGm;
            const uint64_t span = rowBytes * rows + dstGapBytes * (rows - 1U);
            dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstPtr), static_cast<uint32_t>(span));
            DataCopyParams params;
            params.blockCount = static_cast<uint16_t>(rows);
            params.blockLen = static_cast<uint16_t>(rowBytes >> 5);
            params.srcStride = 0U;
            params.dstStride = static_cast<uint16_t>(dstGapBytes >> 5);
            DataCopy(dstGm, localBuf, params);
            return;
        }

        if (rows == 1U || dstGapBytes > MAX_U32_VAL || rowBytes > MAX_U32_VAL || rowStepGm > MAX_U32_VAL) {
            for (uint32_t r = 0U; r < rows; ++r) {
                GlobalTensor<int8_t> dstGm;
                dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstPtr + r * rowStepGm),
                                      static_cast<uint32_t>(rowBytes));
                DataCopyExtParams extParams;
                extParams.blockCount = 1U;
                extParams.blockLen = static_cast<uint32_t>(rowBytes);
                extParams.srcStride = 0U;
                extParams.dstStride = 0U;
                extParams.rsv = 0U;
                DataCopyPad(dstGm, localBuf[r * ubRowPitch], extParams);
            }
            return;
        }

        const uint64_t maxRowsBySpan = (MAX_U32_VAL + dstGapBytes) / rowStepGm;
        const uint32_t maxChunk = (maxRowsBySpan < MAX_PAD_BLOCK_COUNT)
                                      ? static_cast<uint32_t>(maxRowsBySpan)
                                      : MAX_PAD_BLOCK_COUNT;
        uint32_t doneRows = 0U;
        while (doneRows < rows) {
            const uint32_t rem = rows - doneRows;
            const uint32_t chunkRows = (rem > maxChunk) ? maxChunk : rem;
            GlobalTensor<int8_t> dstGm;
            const uint64_t span = rowBytes * chunkRows + dstGapBytes * (chunkRows - 1U);
            dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstPtr + doneRows * rowStepGm),
                                  static_cast<uint32_t>(span));
            DataCopyExtParams extParams;
            extParams.blockCount = static_cast<uint16_t>(chunkRows);
            extParams.blockLen = static_cast<uint32_t>(rowBytes);
            extParams.srcStride = 0U;
            extParams.dstStride = static_cast<uint32_t>(dstGapBytes);
            extParams.rsv = 0U;
            DataCopyPad(dstGm, localBuf[doneRows * ubRowPitch], extParams);
            doneRows += chunkRows;
        }
    }

    __aicore__ inline void CopyGmToUbElems(
        uint64_t gmElemOffset, uint32_t count, const LocalTensor<T>& localBuf) const
    {
        LocalTensor<int8_t> dstI8 = localBuf.template ReinterpretCast<int8_t>();
        CopyGmToUbBytes(xBytesPtr_ + gmElemOffset * sizeof(T), 1U, static_cast<uint64_t>(count) * sizeof(T), 0ULL, dstI8);
    }

    __aicore__ inline void CopyUbToGmElems(
        uint64_t gmElemOffset, uint32_t count, const LocalTensor<T>& localBuf) const
    {
        LocalTensor<int8_t> srcI8 = localBuf.template ReinterpretCast<int8_t>();
        CopyUbToGmBytes(yBytesPtr_ + gmElemOffset * sizeof(T), 1U, static_cast<uint64_t>(count) * sizeof(T), 0ULL, srcI8);
    }

    __aicore__ inline void ComputeCoreTaskRange(
        uint64_t rowBytes, uint64_t numColBlocks, uint64_t outerOutCount,
        uint32_t blockIdx, uint32_t usedCores, uint64_t& tStart, uint64_t& tEnd) const
    {
        const uint64_t ogRows = CalcRowAlign32(rowBytes);
        if (ogRows > 1ULL && outerOutCount > 1ULL) {
            const uint64_t numGroups = (outerOutCount + ogRows - 1ULL) / ogRows;
            const uint64_t baseG = numGroups / usedCores;
            const uint64_t remG = numGroups % usedCores;
            const uint64_t gStart = static_cast<uint64_t>(blockIdx) * baseG +
                                    ((blockIdx < remG) ? blockIdx : remG);
            const uint64_t gCount = baseG + ((blockIdx < remG) ? 1ULL : 0ULL);
            const uint64_t rStart = gStart * ogRows;
            uint64_t rEnd = (gStart + gCount) * ogRows;
            if (rEnd > outerOutCount) {
                rEnd = outerOutCount;
            }
            if (rStart >= rEnd) {
                tStart = 0ULL;
                tEnd = 0ULL;
            } else {
                tStart = rStart * numColBlocks;
                tEnd = rEnd * numColBlocks;
            }
            return;
        }
        const uint64_t totalTasks = outerOutCount * numColBlocks;
        const uint64_t baseTasks = totalTasks / usedCores;
        const uint64_t remTasks = totalTasks % usedCores;
        tStart = static_cast<uint64_t>(blockIdx) * baseTasks +
                 ((blockIdx < remTasks) ? blockIdx : remTasks);
        const uint64_t tCount = baseTasks + ((blockIdx < remTasks) ? 1ULL : 0ULL);
        tEnd = tStart + tCount;
    }

    __aicore__ inline void LoadCompressedPaddingsFromGm(
        GM_ADDR paddings, const PadV3GradTilingData* tiling, uint32_t rank,
        const uint64_t* inShape, const uint64_t* outShape,
        int64_t* padFront, int64_t* padBack, const LocalTensor<int8_t>& padUb) const
    {
        const uint32_t r = tiling->rawRank;
        const uint32_t pBytes = tiling->paddingsElemBytes;
        const uint64_t copyBytes = static_cast<uint64_t>(r) * 2ULL * pBytes;

        CopyGmToUbBytes(reinterpret_cast<__gm__ uint8_t*>(paddings), 1U, copyBytes, 0ULL, padUb);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);

        const uint32_t idxScale = (tiling->paddingsContiguous != 0U) ? 2U : 1U;
        const uint32_t idxOffset = (tiling->paddingsContiguous != 0U) ? 1U : r;
        LocalTensor<int32_t> p32 = padUb.ReinterpretCast<int32_t>();
        LocalTensor<int64_t> p64 = padUb.ReinterpretCast<int64_t>();

        for (uint32_t c = 0U; c < rank; ++c) {
            const uint32_t rawD = tiling->compRawDim[c];
            if (rawD == 0xFFFFFFFFU || rawD >= r) {
                padFront[c] = 0;
                padBack[c] = 0;
                continue;
            }
            int64_t pf = 0;
            int64_t pb = 0;
            if (pBytes == 4U) {
                pf = static_cast<int64_t>(p32.GetValue(rawD * idxScale));
                pb = static_cast<int64_t>(p32.GetValue(rawD * idxScale + idxOffset));
            } else {
                pf = p64.GetValue(rawD * idxScale);
                pb = p64.GetValue(rawD * idxScale + idxOffset);
            }
            const uint64_t scale = (tiling->compPadScale[c] > 0ULL) ? tiling->compPadScale[c] : 1ULL;
            const int64_t expectedPadSum = static_cast<int64_t>(inShape[c] - outShape[c]);
            const int64_t rawSum = expectedPadSum / static_cast<int64_t>(scale);
            if (pf < 0) {
                pf = 0;
            }
            if (pf > rawSum) {
                pf = rawSum;
            }
            if (pb < 0) {
                pb = 0;
            }
            if (pb > rawSum - pf) {
                pb = rawSum - pf;
            }
            padFront[c] = pf * static_cast<int64_t>(scale);
            padBack[c] = (rawSum - pf) * static_cast<int64_t>(scale);
        }

        SetFlag<HardEvent::S_MTE2>(EVENT_ID6);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID6);
        SetFlag<HardEvent::S_V>(EVENT_ID6);
        WaitFlag<HardEvent::S_V>(EVENT_ID6);
    }

    template <typename ElemT>
    __aicore__ inline void DuplicateChunked(const LocalTensor<ElemT>& dst, ElemT val, uint64_t count) const
    {
        uint64_t done = 0ULL;
        while (done < count) {
            const uint32_t cur = ((count - done) > 8192ULL) ? 8192U : static_cast<uint32_t>(count - done);
            Duplicate(dst[done], val, static_cast<int32_t>(cur));
            done += cur;
        }
    }

    __aicore__ inline void GatherChunked(
        const LocalTensor<float>& dst, const LocalTensor<float>& src,
        const LocalTensor<uint32_t>& srcOffset, uint32_t count) const
    {
        uint32_t done = 0U;
        while (done < count) {
            const uint32_t cur = ((count - done) > 8192U) ? 8192U : (count - done);
            Gather(dst[done], src, srcOffset[done], 0U, cur);
            done += cur;
        }
    }

    __aicore__ inline void AddChunked(
        const LocalTensor<float>& dst, const LocalTensor<float>& src0,
        const LocalTensor<float>& src1, uint64_t count) const
    {
        uint64_t done = 0ULL;
        while (done < count) {
            const uint32_t cur = ((count - done) > 8192ULL) ? 8192U : static_cast<uint32_t>(count - done);
            Add(dst[done], src0[done], src1[done], static_cast<int32_t>(cur));
            done += cur;
        }
    }

    __aicore__ inline void CastF32ToTChunked(
        const LocalTensor<T>& dst, const LocalTensor<float>& src, uint64_t count) const
    {
        uint64_t done = 0ULL;
        while (done < count) {
            const uint32_t cur = ((count - done) > 8192ULL) ? 8192U : static_cast<uint32_t>(count - done);
            Cast(dst[done], src[done], RoundMode::CAST_RINT, static_cast<int32_t>(cur));
            done += cur;
        }
    }

    __aicore__ inline void CastTToF32Chunked(
        const LocalTensor<float>& dst, const LocalTensor<T>& src, uint64_t count) const
    {
        uint64_t done = 0ULL;
        while (done < count) {
            const uint32_t cur = ((count - done) > 8192ULL) ? 8192U : static_cast<uint32_t>(count - done);
            Cast(dst[done], src[done], RoundMode::CAST_NONE, static_cast<int32_t>(cur));
            done += cur;
        }
    }

    __gm__ uint8_t* xBytesPtr_ = nullptr;
    __gm__ uint8_t* yBytesPtr_ = nullptr;
};

// ============================================================================
// RouteGroup 0: ROUTE_EMPTY / ROUTE_ZERO_PAD_COPY (ultra-slim fast path)
// ============================================================================
template <typename T>
class PadV3GradZeroCopyKernel : public PadV3GradBase<T> {
public:
    __aicore__ inline void Run(
        GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        (void)paddings;
        if (tiling == nullptr || tiling->routeMode == ROUTE_EMPTY || tiling->totalOut == 0ULL) {
            return;
        }
        const uint32_t usedCores = (tiling->usedCores > 0U) ? tiling->usedCores : 1U;
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        if (blockIdx >= usedCores) {
            return;
        }

        this->xBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(x);
        this->yBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(y);

        const uint64_t totalBytes = tiling->totalOut * sizeof(T);
        uint64_t startByte = 0ULL;
        uint64_t endByte = totalBytes;
        if (usedCores > 1U) {
            const uint64_t baseBytes = this->AlignDown32(totalBytes / usedCores);
            startByte = static_cast<uint64_t>(blockIdx) * baseBytes;
            endByte = (blockIdx + 1U == usedCores) ? totalBytes : (startByte + baseBytes);
        }
        if (startByte >= endByte) {
            return;
        }

        const uint64_t tileBytes = this->AlignUp32(tiling->tileBytes);
        TBuf<TPosition::VECCALC> midBuf;
        pipe->InitBuffer(midBuf, static_cast<uint32_t>(tileBytes * 2ULL));

        LocalTensor<int8_t> allBuf = midBuf.Get<int8_t>();
        LocalTensor<int8_t> bufs[2] = {allBuf[0], allBuf[static_cast<uint32_t>(tileBytes)]};

        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);

        PendingSliceWrite pending{};
        uint32_t slot = 0U;

        for (uint64_t off = startByte; off < endByte; off += tileBytes) {
            const uint64_t curBytes = ((endByte - off) > tileBytes) ? tileBytes : (endByte - off);
            const event_t ev32 = (slot == 0U) ? EVENT_ID2 : EVENT_ID3;
            const event_t ev23 = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;

            WaitFlag<HardEvent::MTE3_MTE2>(ev32);
            this->CopyGmToUbBytes(this->xBytesPtr_ + off, 1U, curBytes, 0ULL, bufs[slot]);
            SetFlag<HardEvent::MTE2_MTE3>(ev23);

            if (pending.valid) {
                const event_t prevEv23 = (pending.slot == 0U) ? EVENT_ID0 : EVENT_ID1;
                const event_t prevEv32 = (pending.slot == 0U) ? EVENT_ID2 : EVENT_ID3;
                WaitFlag<HardEvent::MTE2_MTE3>(prevEv23);
                this->CopyUbToGmBytes(pending.dst, 1U, pending.rowBytes, 0ULL, bufs[pending.slot]);
                SetFlag<HardEvent::MTE3_MTE2>(prevEv32);
            }

            pending.valid = true;
            pending.dst = this->yBytesPtr_ + off;
            pending.rows = 1U;
            pending.rowBytes = curBytes;
            pending.dstGapBytes = 0ULL;
            pending.slot = slot;
            slot ^= 1U;
        }

        if (pending.valid) {
            const event_t prevEv23 = (pending.slot == 0U) ? EVENT_ID0 : EVENT_ID1;
            const event_t prevEv32 = (pending.slot == 0U) ? EVENT_ID2 : EVENT_ID3;
            WaitFlag<HardEvent::MTE2_MTE3>(prevEv23);
            this->CopyUbToGmBytes(pending.dst, 1U, pending.rowBytes, 0ULL, bufs[pending.slot]);
            SetFlag<HardEvent::MTE3_MTE2>(prevEv32);
        }

        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    }
};

// ============================================================================
// RouteGroup 1: ROUTE_CONST_SLICE (double-buffered TBuf pure slice, zero add/cast)
// ============================================================================
template <typename T>
class PadV3GradConstSliceKernel : public PadV3GradBase<T> {
public:
    __aicore__ inline void Run(
        GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        if (tiling == nullptr) {
            return;
        }
        const uint32_t usedCores = (tiling->usedCores > 0U) ? tiling->usedCores : 1U;
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t rank = tiling->rank;
        if (blockIdx >= usedCores || rank == 0U || rank > PADV3GRAD_MAX_DIMS) {
            return;
        }

        this->xBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(x);
        this->yBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(y);

        uint64_t inShape[PADV3GRAD_MAX_DIMS];
        uint64_t outShape[PADV3GRAD_MAX_DIMS];
        uint64_t inStride[PADV3GRAD_MAX_DIMS];
        int64_t padFront[PADV3GRAD_MAX_DIMS];
        int64_t padBack[PADV3GRAD_MAX_DIMS];
        for (uint32_t d = 0U; d < rank; ++d) {
            inShape[d] = tiling->inShape[d];
            outShape[d] = tiling->outShape[d];
            inStride[d] = tiling->inStride[d];
            padFront[d] = tiling->padFront[d];
            padBack[d] = tiling->padBack[d];
        }

        uint64_t singleBytes = this->AlignUp32(tiling->tileBytes);
        if (singleBytes < 64ULL) {
            singleBytes = 64ULL;
        }
        TBuf<TPosition::VECCALC> midBuf;
        pipe->InitBuffer(midBuf, static_cast<uint32_t>(singleBytes * 2ULL));

        if (tiling->hasHostPaddings == 0U) {
            this->LoadCompressedPaddingsFromGm(
                paddings, tiling, rank, inShape, outShape, padFront, padBack, midBuf.Get<int8_t>());
        }

        const uint64_t contigElems = outShape[rank - 1U];
        const uint64_t colTile = static_cast<uint64_t>((tiling->colTileElems > 0U) ? tiling->colTileElems : 16U);
        const uint64_t numColBlocks = (contigElems + colTile - 1ULL) / colTile;
        const uint64_t rowBytes = contigElems * sizeof(T);
        const uint64_t outerOutCount = tiling->outerOutCount;
        const uint32_t rowsPerBatch = (tiling->rowsPerBatch > 0U) ? tiling->rowsPerBatch : 1U;

        uint64_t tStart = 0ULL;
        uint64_t tEnd = 0ULL;
        this->ComputeCoreTaskRange(rowBytes, numColBlocks, outerOutCount, blockIdx, usedCores, tStart, tEnd);
        if (tStart >= tEnd) {
            return;
        }

        LocalTensor<int8_t> allBuf = midBuf.Get<int8_t>();
        LocalTensor<int8_t> bufs[2] = {allBuf[0], allBuf[static_cast<uint32_t>(singleBytes)]};

        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);

        PendingSliceWrite pending{};
        uint32_t slot = 0U;

        const bool canBatchRows = (numColBlocks == 1ULL) && (rowsPerBatch > 1U) && (rank >= 2U);
        const uint64_t dimOuterInner = (rank >= 2U) ? outShape[rank - 2U] : 1ULL;
        const uint64_t srcRowGapBytes =
            (rank >= 2U) ? ((inStride[rank - 2U] - contigElems) * sizeof(T)) : 0ULL;

        uint64_t t = tStart;
        while (t < tEnd) {
            const uint64_t outOuter = t / numColBlocks;
            const uint64_t cb = t % numColBlocks;
            const uint64_t colStart = cb * colTile;
            const uint64_t curCols = ((contigElems - colStart) > colTile) ? colTile : (contigElems - colStart);
            const uint64_t curBytes = curCols * sizeof(T);

            uint64_t tmp = outOuter;
            uint64_t inElemOff = static_cast<uint64_t>(padFront[rank - 1U]) + colStart;
            uint64_t innerOuterCoord = 0ULL;
            for (int32_t d = static_cast<int32_t>(rank) - 2; d >= 0; --d) {
                const uint64_t c = tmp % outShape[d];
                tmp /= outShape[d];
                if (d == static_cast<int32_t>(rank) - 2) {
                    innerOuterCoord = c;
                }
                inElemOff += (static_cast<uint64_t>(padFront[d]) + c) * inStride[d];
            }
            const uint64_t outElemOff = outOuter * contigElems + colStart;

            uint32_t batchRows = 1U;
            if (canBatchRows) {
                const uint64_t remInDim = dimOuterInner - innerOuterCoord;
                const uint64_t remTasksCur = tEnd - t;
                uint64_t b = (remInDim < remTasksCur) ? remInDim : remTasksCur;
                if (b > rowsPerBatch) {
                    b = rowsPerBatch;
                }
                if (b > MAX_PAD_BLOCK_COUNT) {
                    b = MAX_PAD_BLOCK_COUNT;
                }
                batchRows = static_cast<uint32_t>(b);
            }

            const event_t ev32 = (slot == 0U) ? EVENT_ID2 : EVENT_ID3;
            const event_t ev23 = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;

            WaitFlag<HardEvent::MTE3_MTE2>(ev32);
            this->CopyGmToUbBytes(this->xBytesPtr_ + inElemOff * sizeof(T), batchRows,
                                  (batchRows > 1U) ? rowBytes : curBytes,
                                  (batchRows > 1U) ? srcRowGapBytes : 0ULL,
                                  bufs[slot]);
            SetFlag<HardEvent::MTE2_MTE3>(ev23);

            if (pending.valid) {
                const event_t prevEv23 = (pending.slot == 0U) ? EVENT_ID0 : EVENT_ID1;
                const event_t prevEv32 = (pending.slot == 0U) ? EVENT_ID2 : EVENT_ID3;
                WaitFlag<HardEvent::MTE2_MTE3>(prevEv23);
                this->CopyUbToGmBytes(pending.dst, pending.rows, pending.rowBytes, pending.dstGapBytes, bufs[pending.slot]);
                SetFlag<HardEvent::MTE3_MTE2>(prevEv32);
            }

            pending.valid = true;
            pending.dst = this->yBytesPtr_ + outElemOff * sizeof(T);
            pending.rows = batchRows;
            pending.rowBytes = (batchRows > 1U) ? rowBytes : curBytes;
            pending.dstGapBytes = 0ULL;
            pending.slot = slot;
            slot ^= 1U;
            t += batchRows;
        }

        if (pending.valid) {
            const event_t prevEv23 = (pending.slot == 0U) ? EVENT_ID0 : EVENT_ID1;
            const event_t prevEv32 = (pending.slot == 0U) ? EVENT_ID2 : EVENT_ID3;
            WaitFlag<HardEvent::MTE2_MTE3>(prevEv23);
            this->CopyUbToGmBytes(pending.dst, pending.rows, pending.rowBytes, pending.dstGapBytes, bufs[pending.slot]);
            SetFlag<HardEvent::MTE3_MTE2>(prevEv32);
        }

        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    }
};

// ============================================================================
// RouteGroup 2: ROUTE_LAST_DIM_CONTIG_ACCUM (non-constant, last dim unpadded)
// ============================================================================
template <typename T>
class PadV3GradContigAccumKernel : public PadV3GradBase<T> {
private:
    __aicore__ inline void RunWholeInnerSlice(
        GM_ADDR paddings, const PadV3GradTilingData* tiling, TPipe* pipe,
        uint32_t rank, uint32_t blockIdx, uint32_t usedCores,
        const uint64_t* inShape, const uint64_t* outShape, const uint64_t* inStride,
        int64_t* padFront, int64_t* padBack)
    {
        const uint32_t dInner = rank - 2U;
        const uint64_t contigElems = outShape[rank - 1U];
        const uint64_t inInner = inShape[dInner];
        const uint64_t outInner = outShape[dInner];
        const uint64_t superOuter = tiling->outerOutCount / outInner;
        const uint64_t alignElems = 32ULL / sizeof(T);
        const uint64_t contigStride = this->AlignUp(contigElems, alignElems);
        const uint64_t inPlaneElems = inInner * contigStride;
        const uint64_t outPlaneElems = outInner * contigStride;

        const uint64_t inSliceBytes = (inPlaneElems * sizeof(T) > 256ULL) ? (inPlaneElems * sizeof(T)) : 256ULL;
        const uint64_t inPlaneF32Bytes = (inPlaneElems * 4ULL > 256ULL) ? (inPlaneElems * 4ULL) : 256ULL;
        const uint64_t outPlaneF32Bytes = (outPlaneElems * 4ULL > 256ULL) ? (outPlaneElems * 4ULL) : 256ULL;
        const uint64_t castChunkRows = (inInner < 16ULL) ? inInner : 16ULL;
        const uint64_t workBytes = (sizeof(T) == 2U) ? (castChunkRows * contigStride * 4ULL) : 0ULL;

        TBuf<TPosition::VECCALC> inSliceBuf;
        TBuf<TPosition::VECCALC> inPlaneBuf;
        TBuf<TPosition::VECCALC> outPlaneBuf;
        TBuf<TPosition::VECCALC> workBuf;
        pipe->InitBuffer(inSliceBuf, static_cast<uint32_t>(inSliceBytes));
        pipe->InitBuffer(inPlaneBuf, static_cast<uint32_t>(inPlaneF32Bytes));
        pipe->InitBuffer(outPlaneBuf, static_cast<uint32_t>(outPlaneF32Bytes));
        if constexpr (sizeof(T) == 2U) {
            pipe->InitBuffer(workBuf, static_cast<uint32_t>(workBytes));
        }

        LocalTensor<float> inPlaneF32 = inPlaneBuf.Get<float>();
        LocalTensor<float> outPlaneF32 = outPlaneBuf.Get<float>();
        LocalTensor<int8_t> inSliceI8 = inSliceBuf.Get<int8_t>();
        LocalTensor<T> inSliceT = inSliceBuf.Get<T>();

        if (tiling->hasHostPaddings == 0U) {
            this->LoadCompressedPaddingsFromGm(
                paddings, tiling, rank, inShape, outShape, padFront, padBack, inPlaneF32.ReinterpretCast<int8_t>());
        }

        // Partition superOuter slices across usedCores
        const uint64_t sliceBytes = outInner * contigElems * sizeof(T);
        const uint64_t ogSlices = this->CalcRowAlign32(sliceBytes);
        uint64_t sStart = 0ULL;
        uint64_t sEnd = 0ULL;
        if (ogSlices > 1ULL && superOuter > 1ULL) {
            const uint64_t numGroups = (superOuter + ogSlices - 1ULL) / ogSlices;
            const uint64_t baseG = numGroups / usedCores;
            const uint64_t remG = numGroups % usedCores;
            const uint64_t gStart = static_cast<uint64_t>(blockIdx) * baseG + ((blockIdx < remG) ? blockIdx : remG);
            const uint64_t gCount = baseG + ((blockIdx < remG) ? 1ULL : 0ULL);
            sStart = gStart * ogSlices;
            sEnd = (gStart + gCount) * ogSlices;
            if (sEnd > superOuter) {
                sEnd = superOuter;
            }
        } else {
            const uint64_t baseS = superOuter / usedCores;
            const uint64_t remS = superOuter % usedCores;
            sStart = static_cast<uint64_t>(blockIdx) * baseS + ((blockIdx < remS) ? blockIdx : remS);
            const uint64_t sCount = baseS + ((blockIdx < remS) ? 1ULL : 0ULL);
            sEnd = sStart + sCount;
        }
        if (sStart >= sEnd) {
            return;
        }

        const uint32_t padMode = tiling->padMode;
        const int64_t nI = static_cast<int64_t>(outInner);
        const int64_t fI = padFront[dInner];
        const int64_t bI = padBack[dInner];
        const uint32_t superDims = rank - 2U;
        const bool contigAligned8 = ((contigElems & 7ULL) == 0ULL);

        AxisSrcIter iters[PADV3GRAD_MAX_DIMS];
        int64_t yCoord[PADV3GRAD_MAX_DIMS];
        if (superDims > 0U) {
            uint64_t tmp = sStart;
            for (int32_t d = static_cast<int32_t>(superDims) - 1; d >= 0; --d) {
                yCoord[d] = static_cast<int64_t>(tmp % outShape[d]);
                tmp /= outShape[d];
            }
        }

        AxisSrcIter innerIter;
        for (uint64_t s = sStart; s < sEnd; ++s) {
            // 1. Fold superDims into inPlaneF32[0..inInner-1, 0..contigStride-1]
            if (superDims == 0U) {
                this->CopyGmToUbBytes(
                    this->xBytesPtr_, static_cast<uint32_t>(inInner), contigElems * sizeof(T), 0ULL, inSliceI8);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if constexpr (sizeof(T) == 4U) {
                    DataCopy(inPlaneF32.ReinterpretCast<int8_t>(), inSliceI8, static_cast<uint32_t>(inPlaneElems * 4ULL));
                } else {
                    this->CastTToF32Chunked(inPlaneF32, inSliceT, inPlaneElems);
                }
                PipeBarrier<PIPE_V>();
            } else {
                for (uint32_t d = 0U; d < superDims; ++d) {
                    iters[d].Init(yCoord[d], static_cast<int64_t>(outShape[d]), padFront[d], padBack[d], padMode);
                }
                bool firstSrc = true;
                bool done = false;
                while (!done) {
                    uint64_t inElemOff = 0ULL;
                    for (uint32_t d = 0U; d < superDims; ++d) {
                        inElemOff += static_cast<uint64_t>(iters[d].Value()) * inStride[d];
                    }
                    this->CopyGmToUbBytes(
                        this->xBytesPtr_ + inElemOff * sizeof(T),
                        static_cast<uint32_t>(inInner), contigElems * sizeof(T), 0ULL, inSliceI8);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                    if constexpr (sizeof(T) == 4U) {
                        LocalTensor<float> inSliceF32 = inSliceBuf.Get<float>();
                        if (firstSrc) {
                            DataCopy(inPlaneF32.ReinterpretCast<int8_t>(), inSliceI8,
                                     static_cast<uint32_t>(inPlaneElems * 4ULL));
                        } else {
                            this->AddChunked(inPlaneF32, inPlaneF32, inSliceF32, inPlaneElems);
                        }
                    } else {
                        if (firstSrc) {
                            this->CastTToF32Chunked(inPlaneF32, inSliceT, inPlaneElems);
                        } else {
                            LocalTensor<float> workF32 = workBuf.Get<float>();
                            uint64_t rDone = 0ULL;
                            while (rDone < inInner) {
                                const uint32_t rCur = ((inInner - rDone) > castChunkRows)
                                                          ? static_cast<uint32_t>(castChunkRows)
                                                          : static_cast<uint32_t>(inInner - rDone);
                                const uint64_t chunkElems = static_cast<uint64_t>(rCur) * contigStride;
                                this->CastTToF32Chunked(workF32, inSliceT[rDone * contigStride], chunkElems);
                                PipeBarrier<PIPE_V>();
                                this->AddChunked(inPlaneF32[rDone * contigStride],
                                                 inPlaneF32[rDone * contigStride], workF32, chunkElems);
                                PipeBarrier<PIPE_V>();
                                rDone += rCur;
                            }
                        }
                    }
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    firstSrc = false;

                    int32_t d = static_cast<int32_t>(superDims) - 1;
                    while (d >= 0) {
                        iters[d].Next();
                        if (iters[d].Valid()) {
                            break;
                        }
                        iters[d].Init(yCoord[d], static_cast<int64_t>(outShape[d]), padFront[d], padBack[d], padMode);
                        --d;
                    }
                    if (d < 0) {
                        done = true;
                    }
                }
            }

            // 2. Vector 1D folding along d_inner: inPlaneF32 -> outPlaneF32
            if (nI == 1) {
                DataCopy(outPlaneF32.ReinterpretCast<int8_t>(),
                         inPlaneF32.ReinterpretCast<int8_t>(),
                         static_cast<uint32_t>(contigStride * 4ULL));
                PipeBarrier<PIPE_V>();
                for (uint64_t j = 1ULL; j < inInner; ++j) {
                    this->AddChunked(outPlaneF32, outPlaneF32, inPlaneF32[j * contigStride], contigElems);
                    PipeBarrier<PIPE_V>();
                }
            } else {
                DataCopy(outPlaneF32.ReinterpretCast<int8_t>(),
                         inPlaneF32[static_cast<uint64_t>(fI) * contigStride].ReinterpretCast<int8_t>(),
                         static_cast<uint32_t>(outPlaneElems * 4ULL));
                PipeBarrier<PIPE_V>();

                if (padMode == PAD_MODE_EDGE) {
                    for (int64_t j = 0; j < fI; ++j) {
                        if (contigAligned8) {
                            this->AddChunked(outPlaneF32, outPlaneF32,
                                             inPlaneF32[static_cast<uint64_t>(j) * contigStride], contigElems);
                        } else {
                            this->AddChunked(outPlaneF32, outPlaneF32,
                                             inPlaneF32[static_cast<uint64_t>(j) * contigStride], contigElems);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    for (int64_t j = fI + nI; j < static_cast<int64_t>(inInner); ++j) {
                        this->AddChunked(outPlaneF32[static_cast<uint64_t>(nI - 1) * contigStride],
                                         outPlaneF32[static_cast<uint64_t>(nI - 1) * contigStride],
                                         inPlaneF32[static_cast<uint64_t>(j) * contigStride], contigElems);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    (void)bI;
                    for (int64_t y = 0; y < nI; ++y) {
                        innerIter.Init(y, nI, fI, bI, padMode);
                        while (innerIter.Valid()) {
                            const int64_t j = innerIter.Value();
                            if (j != fI + y) {
                                this->AddChunked(outPlaneF32[static_cast<uint64_t>(y) * contigStride],
                                                 outPlaneF32[static_cast<uint64_t>(y) * contigStride],
                                                 inPlaneF32[static_cast<uint64_t>(j) * contigStride], contigElems);
                                PipeBarrier<PIPE_V>();
                            }
                            innerIter.Next();
                        }
                    }
                }
            }

            // 3. Single continuous CopyOut of outInner x contigElems
            const uint64_t outElemOff = s * outInner * contigElems;
            if constexpr (sizeof(T) == 4U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                this->CopyUbToGmBytes(this->yBytesPtr_ + outElemOff * 4ULL,
                                      static_cast<uint32_t>(outInner), contigElems * 4ULL, 0ULL,
                                      outPlaneF32.ReinterpretCast<int8_t>());
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            } else {
                this->CastF32ToTChunked(inSliceT, outPlaneF32, outPlaneElems);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                this->CopyUbToGmBytes(this->yBytesPtr_ + outElemOff * 2ULL,
                                      static_cast<uint32_t>(outInner), contigElems * 2ULL, 0ULL,
                                      inSliceI8);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            }

            // Advance superDims odometer
            for (int32_t d = static_cast<int32_t>(superDims) - 1; d >= 0; --d) {
                ++yCoord[d];
                if (static_cast<uint64_t>(yCoord[d]) < outShape[d]) {
                    break;
                }
                yCoord[d] = 0;
            }
        }
    }

public:
    __aicore__ inline void Run(
        GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        if (tiling == nullptr) {
            return;
        }
        const uint32_t usedCores = (tiling->usedCores > 0U) ? tiling->usedCores : 1U;
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t rank = tiling->rank;
        if (blockIdx >= usedCores || rank == 0U || rank > PADV3GRAD_MAX_DIMS) {
            return;
        }

        this->xBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(x);
        this->yBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(y);

        uint64_t inShape[PADV3GRAD_MAX_DIMS];
        uint64_t outShape[PADV3GRAD_MAX_DIMS];
        uint64_t inStride[PADV3GRAD_MAX_DIMS];
        int64_t padFront[PADV3GRAD_MAX_DIMS];
        int64_t padBack[PADV3GRAD_MAX_DIMS];
        for (uint32_t d = 0U; d < rank; ++d) {
            inShape[d] = tiling->inShape[d];
            outShape[d] = tiling->outShape[d];
            inStride[d] = tiling->inStride[d];
            padFront[d] = tiling->padFront[d];
            padBack[d] = tiling->padBack[d];
        }

        if (tiling->rowsPerBatch == 2U && rank >= 2U) {
            RunWholeInnerSlice(paddings, tiling, pipe, rank, blockIdx, usedCores,
                               inShape, outShape, inStride, padFront, padBack);
            return;
        }

        const uint32_t colTileElems = (tiling->colTileElems > 0U) ? tiling->colTileElems : 16U;
        const uint64_t qBytes = this->AlignUp32(static_cast<uint64_t>(colTileElems) * sizeof(T));
        uint64_t accBytes = this->AlignUp32(static_cast<uint64_t>(colTileElems) * sizeof(float));
        if (tiling->hasHostPaddings == 0U && accBytes < 128ULL) {
            accBytes = 128ULL;
        }

        TQue<QuePosition::VECIN, 2> inQueue;
        TQue<QuePosition::VECOUT, 2> outQueue2;
        TBuf<TPosition::VECCALC> rowAccBuf;
        TBuf<TPosition::VECCALC> workBuf;
        pipe->InitBuffer(inQueue, 2, static_cast<uint32_t>(qBytes));
        pipe->InitBuffer(outQueue2, 2, static_cast<uint32_t>(qBytes));
        pipe->InitBuffer(rowAccBuf, static_cast<uint32_t>(accBytes));
        if constexpr (sizeof(T) == 2U) {
            pipe->InitBuffer(workBuf, static_cast<uint32_t>(accBytes));
        }

        if (tiling->hasHostPaddings == 0U) {
            this->LoadCompressedPaddingsFromGm(
                paddings, tiling, rank, inShape, outShape, padFront, padBack, rowAccBuf.Get<int8_t>());
        }

        const uint64_t contigElems = outShape[rank - 1U];
        const uint64_t colTile = static_cast<uint64_t>(colTileElems);
        const uint64_t numColBlocks = (contigElems + colTile - 1ULL) / colTile;
        const uint32_t padMode = tiling->padMode;

        uint64_t tStart = 0ULL;
        uint64_t tEnd = 0ULL;
        this->ComputeCoreTaskRange(contigElems * sizeof(T), numColBlocks, tiling->outerOutCount, blockIdx, usedCores, tStart, tEnd);
        if (tStart >= tEnd) {
            return;
        }

        LocalTensor<float> accF32 = rowAccBuf.Get<float>();
        const uint32_t outerDims = rank - 1U;
        AxisSrcIter iters[PADV3GRAD_MAX_DIMS];
        int64_t yCoord[PADV3GRAD_MAX_DIMS];

        uint64_t outOuterPrev = (tStart / numColBlocks);
        if (outerDims > 0U) {
            uint64_t tmp = outOuterPrev;
            for (int32_t d = static_cast<int32_t>(outerDims) - 1; d >= 0; --d) {
                yCoord[d] = static_cast<int64_t>(tmp % outShape[d]);
                tmp /= outShape[d];
            }
        }

        for (uint64_t t = tStart; t < tEnd; ++t) {
            const uint64_t outOuter = t / numColBlocks;
            if (outOuter != outOuterPrev && outerDims > 0U) {
                for (int32_t d = static_cast<int32_t>(outerDims) - 1; d >= 0; --d) {
                    ++yCoord[d];
                    if (static_cast<uint64_t>(yCoord[d]) < outShape[d]) {
                        break;
                    }
                    yCoord[d] = 0;
                }
                outOuterPrev = outOuter;
            }

            const uint64_t cb = t % numColBlocks;
            const uint64_t colStart = cb * colTile;
            const uint32_t curCols = static_cast<uint32_t>(
                ((contigElems - colStart) > colTile) ? colTile : (contigElems - colStart));
            const uint64_t outElemOff = outOuter * contigElems + colStart;

            bool isSingle = true;
            for (uint32_t d = 0U; d < outerDims; ++d) {
                iters[d].Init(yCoord[d], static_cast<int64_t>(outShape[d]),
                              padFront[d], padBack[d], padMode);
                if (!iters[d].IsSingleSource()) {
                    isSingle = false;
                }
            }

            if (isSingle) {
                uint64_t inElemOff = colStart;
                for (uint32_t d = 0U; d < outerDims; ++d) {
                    inElemOff += static_cast<uint64_t>(iters[d].Value()) * inStride[d];
                }
                LocalTensor<T> inLocal = inQueue.AllocTensor<T>();
                this->CopyGmToUbElems(inElemOff, curCols, inLocal);
                inQueue.EnQue(inLocal);

                LocalTensor<T> inReady = inQueue.DeQue<T>();
                LocalTensor<T> outLocal = outQueue2.AllocTensor<T>();
                const uint32_t copyBlocks = static_cast<uint32_t>(this->AlignUp32(static_cast<uint64_t>(curCols) * sizeof(T)) >> 5);
                DataCopy(outLocal.template ReinterpretCast<int8_t>(),
                         inReady.template ReinterpretCast<int8_t>(),
                         copyBlocks * 32U);
                inQueue.FreeTensor(inReady);
                outQueue2.EnQue(outLocal);

                LocalTensor<T> outReady = outQueue2.DeQue<T>();
                this->CopyUbToGmElems(outElemOff, curCols, outReady);
                outQueue2.FreeTensor(outReady);
                continue;
            }

            bool firstSrc = true;
            bool done = false;
            while (!done) {
                uint64_t inElemOff = colStart;
                for (uint32_t d = 0U; d < outerDims; ++d) {
                    inElemOff += static_cast<uint64_t>(iters[d].Value()) * inStride[d];
                }

                LocalTensor<T> inLocal = inQueue.AllocTensor<T>();
                this->CopyGmToUbElems(inElemOff, curCols, inLocal);
                inQueue.EnQue(inLocal);

                LocalTensor<T> inReady = inQueue.DeQue<T>();
                if constexpr (sizeof(T) == 4U) {
                    LocalTensor<float> inF32 = inReady.template ReinterpretCast<float>();
                    if (firstSrc) {
                        const uint32_t copyBytes = static_cast<uint32_t>(this->AlignUp32(static_cast<uint64_t>(curCols) * 4ULL));
                        DataCopy(accF32.ReinterpretCast<int8_t>(), inF32.ReinterpretCast<int8_t>(), copyBytes);
                    } else {
                        Add(accF32, accF32, inF32, static_cast<int32_t>(curCols));
                    }
                } else {
                    if (firstSrc) {
                        Cast(accF32, inReady, RoundMode::CAST_NONE, static_cast<int32_t>(curCols));
                    } else {
                        LocalTensor<float> castF32 = workBuf.Get<float>();
                        Cast(castF32, inReady, RoundMode::CAST_NONE, static_cast<int32_t>(curCols));
                        PipeBarrier<PIPE_V>();
                        Add(accF32, accF32, castF32, static_cast<int32_t>(curCols));
                    }
                }
                PipeBarrier<PIPE_V>();
                inQueue.FreeTensor(inReady);
                firstSrc = false;

                int32_t d = static_cast<int32_t>(outerDims) - 1;
                while (d >= 0) {
                    iters[d].Next();
                    if (iters[d].Valid()) {
                        break;
                    }
                    iters[d].Init(yCoord[d], static_cast<int64_t>(outShape[d]),
                                  padFront[d], padBack[d], padMode);
                    --d;
                }
                if (d < 0) {
                    done = true;
                }
            }

            if constexpr (sizeof(T) == 4U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
                this->CopyUbToGmBytes(this->yBytesPtr_ + outElemOff * 4ULL, 1U,
                                      static_cast<uint64_t>(curCols) * 4ULL, 0ULL,
                                      accF32.ReinterpretCast<int8_t>());
                SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
            } else {
                LocalTensor<T> outLocal = outQueue2.AllocTensor<T>();
                Cast(outLocal, accF32, RoundMode::CAST_RINT, static_cast<int32_t>(curCols));
                outQueue2.EnQue(outLocal);

                LocalTensor<T> outReady = outQueue2.DeQue<T>();
                this->CopyUbToGmElems(outElemOff, curCols, outReady);
                outQueue2.FreeTensor(outReady);
            }
        }
    }
};

// ============================================================================
// RouteGroup 3: ROUTE_LAST_DIM_PAD_ACCUM (whole-row UB folding + batched 2D CopyOut)
// ============================================================================
template <typename T>
class PadV3GradPadAccumKernel : public PadV3GradBase<T> {
private:
    static constexpr uint32_t MAX_FOLD_SEGS = 128U;
    static constexpr uint64_t MAX_FOLD_IDX_ELEMS = 4096ULL;

    struct FoldSeg {
        uint32_t idxOff = 0U;
        uint32_t yAlign = 0U;
        uint32_t vecLen = 0U;
    };

    __aicore__ inline int64_t PosMod(int64_t a, int64_t p) const
    {
        int64_t r = a % p;
        return (r < 0) ? (r + p) : r;
    }

    __aicore__ inline int64_t MapForward1D(int64_t j, int64_t n, int64_t f, uint32_t mode) const
    {
        if (n <= 1) {
            return 0;
        }
        const int64_t t = j - f;
        if (mode == PAD_MODE_EDGE) {
            if (t < 0) {
                return 0;
            }
            if (t >= n) {
                return n - 1;
            }
            return t;
        }
        if (mode == PAD_MODE_REFLECT) {
            const int64_t period = 2 * (n - 1);
            const int64_t k = PosMod(t, period);
            return (k < n) ? k : (period - k);
        }
        if (mode == PAD_MODE_SYMMETRIC) {
            const int64_t period = 2 * n;
            const int64_t k = PosMod(t, period);
            return (k < n) ? k : (period - 1 - k);
        }
        if (mode == PAD_MODE_CIRCULAR) {
            return PosMod(t, n);
        }
        return t;
    }

    __aicore__ inline bool BuildFoldSegments(
        int64_t jBegin, int64_t jEnd, int64_t n, int64_t fW, uint32_t padMode,
        uint32_t sentinelByteOff, uint64_t foldIdxCapElems,
        const LocalTensor<uint32_t>& foldIdx,
        FoldSeg* segs, uint32_t& numSegs, uint64_t& usedIdx) const
    {
        int64_t j = jBegin;
        while (j < jEnd) {
            if (numSegs >= MAX_FOLD_SEGS) {
                return false;
            }
            const int64_t segStartJ = j;
            const int64_t y0 = MapForward1D(j, n, fW, padMode);
            int64_t segYMin = y0;
            int64_t segYMax = y0;
            int32_t segDir = 0;
            ++j;
            while (j < jEnd) {
                const int64_t yn = MapForward1D(j, n, fW, padMode);
                if (segDir == 0) {
                    if (yn == segYMax + 1) {
                        segDir = 1;
                        segYMax = yn;
                        ++j;
                        continue;
                    }
                    if (yn == segYMin - 1) {
                        segDir = -1;
                        segYMin = yn;
                        ++j;
                        continue;
                    }
                } else if (segDir == 1 && yn == segYMax + 1) {
                    segYMax = yn;
                    ++j;
                    continue;
                } else if (segDir == -1 && yn == segYMin - 1) {
                    segYMin = yn;
                    ++j;
                    continue;
                }
                break;
            }

            const uint32_t yAlign = static_cast<uint32_t>(segYMin) & ~7U;
            const uint32_t vecLen = static_cast<uint32_t>(
                this->AlignUp(static_cast<uint64_t>(segYMax - static_cast<int64_t>(yAlign) + 1), 8ULL));
            if (usedIdx + vecLen > foldIdxCapElems) {
                return false;
            }
            for (uint32_t k = 0U; k < vecLen; ++k) {
                foldIdx.SetValue(static_cast<uint32_t>(usedIdx + k), sentinelByteOff);
            }
            for (int64_t jj = segStartJ; jj < j; ++jj) {
                const int64_t y = MapForward1D(jj, n, fW, padMode);
                const uint32_t localPos = static_cast<uint32_t>(y) - yAlign;
                foldIdx.SetValue(static_cast<uint32_t>(usedIdx + localPos), static_cast<uint32_t>(jj * 4LL));
            }
            segs[numSegs].idxOff = static_cast<uint32_t>(usedIdx);
            segs[numSegs].yAlign = yAlign;
            segs[numSegs].vecLen = vecLen;
            ++numSegs;
            usedIdx += vecLen;
        }
        return true;
    }

public:
    __aicore__ inline void Run(
        GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        if (tiling == nullptr) {
            return;
        }
        const uint32_t usedCores = (tiling->usedCores > 0U) ? tiling->usedCores : 1U;
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t rank = tiling->rank;
        if (blockIdx >= usedCores || rank == 0U || rank > PADV3GRAD_MAX_DIMS) {
            return;
        }

        this->xBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(x);
        this->yBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(y);

        uint64_t inShape[PADV3GRAD_MAX_DIMS];
        uint64_t outShape[PADV3GRAD_MAX_DIMS];
        uint64_t inStride[PADV3GRAD_MAX_DIMS];
        int64_t padFront[PADV3GRAD_MAX_DIMS];
        int64_t padBack[PADV3GRAD_MAX_DIMS];
        for (uint32_t d = 0U; d < rank; ++d) {
            inShape[d] = tiling->inShape[d];
            outShape[d] = tiling->outShape[d];
            inStride[d] = tiling->inStride[d];
            padFront[d] = tiling->padFront[d];
            padBack[d] = tiling->padBack[d];
        }

        const uint64_t inW = inShape[rank - 1U];
        const uint64_t outW = outShape[rank - 1U];
        const uint32_t rowsPerBatch = (tiling->rowsPerBatch > 0U) ? tiling->rowsPerBatch : 1U;
        const uint64_t alignElems = 32ULL / sizeof(T);
        const uint64_t strideAlign = (alignElems > 8ULL) ? alignElems : 8ULL;
        const uint64_t inRowStride = this->AlignUp(inW + 1ULL, strideAlign);
        const uint64_t outRowStride = this->AlignUp(outW, strideAlign);
        const uint64_t inQueueBytes = static_cast<uint64_t>(rowsPerBatch) * inRowStride * sizeof(T);
        const uint64_t outQueueBytes = static_cast<uint64_t>(rowsPerBatch) * outRowStride * sizeof(T);
        const uint64_t rowAccBytes = static_cast<uint64_t>(rowsPerBatch) * inRowStride * sizeof(float);
        const uint64_t outAccBytes = static_cast<uint64_t>(rowsPerBatch) * outRowStride * sizeof(float);
        const uint64_t workBytes = (inRowStride * sizeof(float) * 2ULL + 256ULL > 256ULL)
                                       ? (inRowStride * sizeof(float) * 2ULL + 256ULL)
                                       : 256ULL;
        const uint64_t padTotal = (inW >= outW) ? (inW - outW) : 0ULL;
        const uint64_t foldIdxCapElems = (this->AlignUp(padTotal * 2ULL + 256ULL, 8ULL) < MAX_FOLD_IDX_ELEMS)
                                             ? this->AlignUp(padTotal * 2ULL + 256ULL, 8ULL)
                                             : MAX_FOLD_IDX_ELEMS;
        const uint64_t centerIdxBytes = outRowStride * sizeof(uint32_t);
        const uint64_t foldIdxBytes = foldIdxCapElems * sizeof(uint32_t);

        TQue<QuePosition::VECIN, 2> inQueue;
        TQue<QuePosition::VECOUT, 1> outQueue1;
        TBuf<TPosition::VECCALC> rowAccBuf;
        TBuf<TPosition::VECCALC> outAccBuf;
        TBuf<TPosition::VECCALC> workBuf;
        TBuf<TPosition::VECCALC> centerIdxBuf;
        TBuf<TPosition::VECCALC> foldIdxBuf;
        pipe->InitBuffer(inQueue, 2, static_cast<uint32_t>(inQueueBytes));
        if constexpr (sizeof(T) == 2U) {
            pipe->InitBuffer(outQueue1, 1, static_cast<uint32_t>(outQueueBytes));
        }
        pipe->InitBuffer(rowAccBuf, static_cast<uint32_t>(rowAccBytes));
        pipe->InitBuffer(outAccBuf, static_cast<uint32_t>(outAccBytes));
        pipe->InitBuffer(workBuf, static_cast<uint32_t>(workBytes));
        pipe->InitBuffer(centerIdxBuf, static_cast<uint32_t>(centerIdxBytes));
        pipe->InitBuffer(foldIdxBuf, static_cast<uint32_t>(foldIdxBytes));

        if (tiling->hasHostPaddings == 0U) {
            this->LoadCompressedPaddingsFromGm(
                paddings, tiling, rank, inShape, outShape, padFront, padBack, workBuf.Get<int8_t>());
        }

        const int64_t fW = padFront[rank - 1U];
        const int64_t bW = padBack[rank - 1U];
        const uint32_t padMode = tiling->padMode;

        uint64_t rowStart = 0ULL;
        uint64_t rowEnd = 0ULL;
        this->ComputeCoreTaskRange(outW * sizeof(T), 1ULL, tiling->outerOutCount, blockIdx, usedCores, rowStart, rowEnd);
        if (rowStart >= rowEnd) {
            return;
        }

        const uint32_t outerDims = rank - 1U;
        bool outerAllNoPad = true;
        for (uint32_t d = 0U; d < outerDims; ++d) {
            if (padFront[d] != 0 || padBack[d] != 0) {
                outerAllNoPad = false;
                break;
            }
        }

        LocalTensor<float> rowAcc = rowAccBuf.Get<float>();
        LocalTensor<float> outAcc = outAccBuf.Get<float>();
        LocalTensor<float> workF32 = workBuf.Get<float>();
        LocalTensor<float> reduceTmp = workF32[inRowStride];
        LocalTensor<float> reduceOut = workF32[inRowStride * 2ULL];
        LocalTensor<float> reduceVec = workF32[inRowStride * 2ULL + 16ULL];
        LocalTensor<uint32_t> centerIdx = centerIdxBuf.Get<uint32_t>();
        LocalTensor<uint32_t> foldIdx = foldIdxBuf.Get<uint32_t>();

        // Precompute Stage B vector index tables once per core (skip for tiny workloads)
        const uint64_t coreRows = rowEnd - rowStart;
        const bool isTinyWorkload = (coreRows * inW <= 128ULL) && (padTotal <= 16ULL) && (outW > 1ULL);
        const uint32_t sentinelByteOff = static_cast<uint32_t>(inW * 4ULL);
        const bool alignedCenter = ((fW & 7LL) == 0LL);
        if (outW > 1ULL && !isTinyWorkload && !alignedCenter) {
            this->template DuplicateChunked<uint32_t>(centerIdx, sentinelByteOff, outRowStride);
            PipeBarrier<PIPE_V>();
            ArithProgression<int32_t>(
                centerIdx.ReinterpretCast<int32_t>(),
                static_cast<int32_t>(fW * 4LL), 4, static_cast<int32_t>(outW));
            ResetMask();
            PipeBarrier<PIPE_V>();
        }

        bool useVecFold = false;
        FoldSeg segs[MAX_FOLD_SEGS];
        uint32_t numSegs = 0U;
        uint32_t bWAligned = 0U;
        if (outW > 1ULL && !isTinyWorkload) {
            if (padMode == PAD_MODE_EDGE) {
                useVecFold = true;
                // Reserve foldIdx[0..7] = 0 for broadcasting reduceOut[0] across 8 lanes
                for (uint32_t k = 0U; k < 8U; ++k) {
                    foldIdx.SetValue(k, 0U);
                }
                if (bW > 0) {
                    bWAligned = static_cast<uint32_t>(this->AlignUp(static_cast<uint64_t>(bW), 8ULL));
                    if (8ULL + bWAligned <= foldIdxCapElems) {
                        for (uint32_t k = 0U; k < bWAligned; ++k) {
                            foldIdx.SetValue(8U + k, sentinelByteOff);
                        }
                        for (int64_t k = 0; k < bW; ++k) {
                            foldIdx.SetValue(8U + static_cast<uint32_t>(k),
                                             static_cast<uint32_t>((fW + static_cast<int64_t>(outW) + k) * 4LL));
                        }
                    } else {
                        useVecFold = false;
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID5);
                WaitFlag<HardEvent::S_V>(EVENT_ID5);
            } else {
                const int64_t n = static_cast<int64_t>(outW);
                const int64_t dLen = static_cast<int64_t>(inW);
                uint64_t usedIdx = 0ULL;
                bool okL = BuildFoldSegments(
                    0, fW, n, fW, padMode, sentinelByteOff, foldIdxCapElems, foldIdx, segs, numSegs, usedIdx);
                bool okR = okL && BuildFoldSegments(
                    fW + n, dLen, n, fW, padMode, sentinelByteOff, foldIdxCapElems, foldIdx, segs, numSegs, usedIdx);
                useVecFold = okR;
                if (numSegs > 0U && useVecFold) {
                    SetFlag<HardEvent::S_V>(EVENT_ID5);
                    WaitFlag<HardEvent::S_V>(EVENT_ID5);
                }
            }
        }

        const uint64_t inReadyRowBytes = this->AlignUp32(inW * sizeof(T));
        const uint64_t inReadyRowElems = inReadyRowBytes / sizeof(T);
        const bool inWMultipleOf8 = ((inW & 7ULL) == 0ULL);

        AxisSrcIter iters[PADV3GRAD_MAX_DIMS];
        int64_t yCoord[PADV3GRAD_MAX_DIMS];
        if (!outerAllNoPad && outerDims > 0U) {
            uint64_t tmp = rowStart;
            for (int32_t d = static_cast<int32_t>(outerDims) - 1; d >= 0; --d) {
                yCoord[d] = static_cast<int64_t>(tmp % outShape[d]);
                tmp /= outShape[d];
            }
        }

        for (uint64_t r = rowStart; r < rowEnd; r += rowsPerBatch) {
            const uint32_t curRows = static_cast<uint32_t>(
                ((rowEnd - r) > rowsPerBatch) ? rowsPerBatch : (rowEnd - r));

            // Ensure sentinel slot rowAcc[i * inRowStride + inW] == 0.0f
            this->template DuplicateChunked<float>(rowAcc, 0.0f, static_cast<uint64_t>(curRows) * inRowStride);
            PipeBarrier<PIPE_V>();

            // ---- Stage A: Outer folding into rowAcc[0..curRows-1, 0..inW-1] ----
            if (outerAllNoPad) {
                LocalTensor<T> inLocal = inQueue.AllocTensor<T>();
                this->CopyGmToUbBytes(this->xBytesPtr_ + r * inW * sizeof(T), curRows, inW * sizeof(T), 0ULL,
                                      inLocal.template ReinterpretCast<int8_t>());
                inQueue.EnQue(inLocal);

                LocalTensor<T> inReady = inQueue.DeQue<T>();
                if (inReadyRowElems == inRowStride) {
                    const uint32_t totalInElems = static_cast<uint32_t>(curRows * inRowStride);
                    if constexpr (sizeof(T) == 4U) {
                        DataCopy(rowAcc.ReinterpretCast<int8_t>(),
                                 inReady.template ReinterpretCast<int8_t>(),
                                 totalInElems * 4U);
                    } else {
                        Cast(rowAcc, inReady, RoundMode::CAST_NONE, static_cast<int32_t>(totalInElems));
                    }
                } else {
                    for (uint32_t i = 0U; i < curRows; ++i) {
                        LocalTensor<T> srcRow = inReady[i * inReadyRowElems];
                        LocalTensor<float> dstRow = rowAcc[i * inRowStride];
                        if constexpr (sizeof(T) == 4U) {
                            if (inWMultipleOf8) {
                                DataCopy(dstRow.ReinterpretCast<int8_t>(),
                                         srcRow.template ReinterpretCast<int8_t>(),
                                         static_cast<uint32_t>(inW * 4ULL));
                            } else {
                                Adds(dstRow, srcRow.template ReinterpretCast<float>(), 0.0f, static_cast<int32_t>(inW));
                            }
                        } else {
                            Cast(dstRow, srcRow, RoundMode::CAST_NONE, static_cast<int32_t>(inW));
                        }
                    }
                }
                PipeBarrier<PIPE_V>();
                inQueue.FreeTensor(inReady);
            } else if (outerDims == 1U) {
                // Fast 2D whole-plane path: single batch DMA when source span fits inQueue
                uint64_t srcMin = inShape[0];
                uint64_t srcMax = 0ULL;
                for (uint32_t i = 0U; i < curRows; ++i) {
                    iters[0].Init(static_cast<int64_t>(r + i), static_cast<int64_t>(outShape[0]),
                                  padFront[0], padBack[0], padMode);
                    while (iters[0].Valid()) {
                        const uint64_t sv = static_cast<uint64_t>(iters[0].Value());
                        if (sv < srcMin) {
                            srcMin = sv;
                        }
                        if (sv > srcMax) {
                            srcMax = sv;
                        }
                        iters[0].Next();
                    }
                }
                const uint64_t srcSpanRows = (srcMax >= srcMin) ? (srcMax - srcMin + 1ULL) : 0ULL;
                const bool canWholePlane =
                    (srcSpanRows > 0ULL) &&
                    (srcSpanRows <= MAX_PAD_BLOCK_COUNT) &&
                    (srcSpanRows * inReadyRowBytes <= inQueueBytes);

                if (canWholePlane) {
                    LocalTensor<T> inLocal = inQueue.AllocTensor<T>();
                    this->CopyGmToUbBytes(
                        this->xBytesPtr_ + srcMin * inW * sizeof(T),
                        static_cast<uint32_t>(srcSpanRows), inW * sizeof(T), 0ULL,
                        inLocal.template ReinterpretCast<int8_t>());
                    inQueue.EnQue(inLocal);

                    LocalTensor<T> inReady = inQueue.DeQue<T>();
                    for (uint32_t i = 0U; i < curRows; ++i) {
                        iters[0].Init(static_cast<int64_t>(r + i), static_cast<int64_t>(outShape[0]),
                                      padFront[0], padBack[0], padMode);
                        LocalTensor<float> dstRow = rowAcc[i * inRowStride];
                        bool firstSrc = true;
                        while (iters[0].Valid()) {
                            const uint64_t localRow = static_cast<uint64_t>(iters[0].Value()) - srcMin;
                            LocalTensor<T> srcRow = inReady[localRow * inReadyRowElems];
                            if constexpr (sizeof(T) == 4U) {
                                LocalTensor<float> srcF32 = srcRow.template ReinterpretCast<float>();
                                if (firstSrc) {
                                    if (inWMultipleOf8) {
                                        DataCopy(dstRow.ReinterpretCast<int8_t>(),
                                                 srcF32.ReinterpretCast<int8_t>(),
                                                 static_cast<uint32_t>(inW * 4ULL));
                                    } else {
                                        Adds(dstRow, srcF32, 0.0f, static_cast<int32_t>(inW));
                                    }
                                } else {
                                    Add(dstRow, dstRow, srcF32, static_cast<int32_t>(inW));
                                }
                            } else {
                                if (firstSrc) {
                                    Cast(dstRow, srcRow, RoundMode::CAST_NONE, static_cast<int32_t>(inW));
                                } else {
                                    Cast(workF32, srcRow, RoundMode::CAST_NONE, static_cast<int32_t>(inW));
                                    PipeBarrier<PIPE_V>();
                                    Add(dstRow, dstRow, workF32, static_cast<int32_t>(inW));
                                }
                            }
                            PipeBarrier<PIPE_V>();
                            firstSrc = false;
                            iters[0].Next();
                        }
                    }
                    inQueue.FreeTensor(inReady);
                } else {
                    for (uint32_t i = 0U; i < curRows; ++i) {
                        iters[0].Init(static_cast<int64_t>(r + i), static_cast<int64_t>(outShape[0]),
                                      padFront[0], padBack[0], padMode);
                        LocalTensor<float> dstRow = rowAcc[i * inRowStride];
                        bool firstSrc = true;
                        while (iters[0].Valid()) {
                            const uint64_t inRowOff = static_cast<uint64_t>(iters[0].Value()) * inStride[0];
                            LocalTensor<T> inLocal = inQueue.AllocTensor<T>();
                            this->CopyGmToUbElems(inRowOff, static_cast<uint32_t>(inW), inLocal);
                            inQueue.EnQue(inLocal);

                            LocalTensor<T> inReady = inQueue.DeQue<T>();
                            if constexpr (sizeof(T) == 4U) {
                                LocalTensor<float> inF32 = inReady.template ReinterpretCast<float>();
                                if (firstSrc) {
                                    if (inWMultipleOf8) {
                                        DataCopy(dstRow.ReinterpretCast<int8_t>(),
                                                 inF32.ReinterpretCast<int8_t>(),
                                                 static_cast<uint32_t>(inW * 4ULL));
                                    } else {
                                        Adds(dstRow, inF32, 0.0f, static_cast<int32_t>(inW));
                                    }
                                } else {
                                    Add(dstRow, dstRow, inF32, static_cast<int32_t>(inW));
                                }
                            } else {
                                if (firstSrc) {
                                    Cast(dstRow, inReady, RoundMode::CAST_NONE, static_cast<int32_t>(inW));
                                } else {
                                    Cast(workF32, inReady, RoundMode::CAST_NONE, static_cast<int32_t>(inW));
                                    PipeBarrier<PIPE_V>();
                                    Add(dstRow, dstRow, workF32, static_cast<int32_t>(inW));
                                }
                            }
                            PipeBarrier<PIPE_V>();
                            inQueue.FreeTensor(inReady);
                            firstSrc = false;
                            iters[0].Next();
                        }
                    }
                }
            } else {
                // General ND outer folding with odometer coordinate carry (zero 64-bit div/mod per row)
                for (uint32_t i = 0U; i < curRows; ++i) {
                    for (uint32_t d = 0U; d < outerDims; ++d) {
                        iters[d].Init(yCoord[d], static_cast<int64_t>(outShape[d]),
                                      padFront[d], padBack[d], padMode);
                    }

                    LocalTensor<float> dstRow = rowAcc[i * inRowStride];
                    bool firstSrc = true;
                    bool done = false;
                    while (!done) {
                        uint64_t inRowOff = 0ULL;
                        for (uint32_t d = 0U; d < outerDims; ++d) {
                            inRowOff += static_cast<uint64_t>(iters[d].Value()) * inStride[d];
                        }

                        LocalTensor<T> inLocal = inQueue.AllocTensor<T>();
                        this->CopyGmToUbElems(inRowOff, static_cast<uint32_t>(inW), inLocal);
                        inQueue.EnQue(inLocal);

                        LocalTensor<T> inReady = inQueue.DeQue<T>();
                        if constexpr (sizeof(T) == 4U) {
                            LocalTensor<float> inF32 = inReady.template ReinterpretCast<float>();
                            if (firstSrc) {
                                if (inWMultipleOf8) {
                                    DataCopy(dstRow.ReinterpretCast<int8_t>(),
                                             inF32.ReinterpretCast<int8_t>(),
                                             static_cast<uint32_t>(inW * 4ULL));
                                } else {
                                    Adds(dstRow, inF32, 0.0f, static_cast<int32_t>(inW));
                                }
                            } else {
                                Add(dstRow, dstRow, inF32, static_cast<int32_t>(inW));
                            }
                        } else {
                            if (firstSrc) {
                                Cast(dstRow, inReady, RoundMode::CAST_NONE, static_cast<int32_t>(inW));
                            } else {
                                Cast(workF32, inReady, RoundMode::CAST_NONE, static_cast<int32_t>(inW));
                                PipeBarrier<PIPE_V>();
                                Add(dstRow, dstRow, workF32, static_cast<int32_t>(inW));
                            }
                        }
                        PipeBarrier<PIPE_V>();
                        inQueue.FreeTensor(inReady);
                        firstSrc = false;

                        int32_t d = static_cast<int32_t>(outerDims) - 1;
                        while (d >= 0) {
                            iters[d].Next();
                            if (iters[d].Valid()) {
                                break;
                            }
                            iters[d].Init(yCoord[d], static_cast<int64_t>(outShape[d]),
                                          padFront[d], padBack[d], padMode);
                            --d;
                        }
                        if (d < 0) {
                            done = true;
                        }
                    }

                    // Advance yCoord odometer by 1
                    for (int32_t d = static_cast<int32_t>(outerDims) - 1; d >= 0; --d) {
                        ++yCoord[d];
                        if (static_cast<uint64_t>(yCoord[d]) < outShape[d]) {
                            break;
                        }
                        yCoord[d] = 0;
                    }
                }
            }

            // ---- Stage B: Vectorized last-dim 1D folding rowAcc -> outAcc ----
            if (outW < outRowStride) {
                this->template DuplicateChunked<float>(outAcc, 0.0f, static_cast<uint64_t>(curRows) * outRowStride);
                PipeBarrier<PIPE_V>();
            }
            if (outW == 1ULL) {
                for (uint32_t i = 0U; i < curRows; ++i) {
                    LocalTensor<float> inRow = rowAcc[i * inRowStride];
                    LocalTensor<float> outRow = outAcc[i * outRowStride];
                    ReduceSum<float>(outRow, inRow, workF32, static_cast<int32_t>(inW));
                    PipeBarrier<PIPE_V>();
                }
            } else if (isTinyWorkload) {
                // Zero-table fast path for tiny workloads (s0/s1)
                if (alignedCenter) {
                    const uint32_t copyBytes = static_cast<uint32_t>(this->AlignUp32(outW * 4ULL));
                    for (uint32_t i = 0U; i < curRows; ++i) {
                        LocalTensor<float> inRow = rowAcc[i * inRowStride];
                        LocalTensor<float> outRow = outAcc[i * outRowStride];
                        DataCopy(outRow.ReinterpretCast<int8_t>(),
                                 inRow[static_cast<uint32_t>(fW)].ReinterpretCast<int8_t>(),
                                 copyBytes);
                    }
                    PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_S>(EVENT_ID4);
                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                const int64_t n = static_cast<int64_t>(outW);
                const int64_t dLen = static_cast<int64_t>(inW);
                for (uint32_t i = 0U; i < curRows; ++i) {
                    LocalTensor<float> inRow = rowAcc[i * inRowStride];
                    LocalTensor<float> outRow = outAcc[i * outRowStride];
                    if (!alignedCenter) {
                        for (int64_t y = 0; y < n; ++y) {
                            outRow.SetValue(static_cast<uint32_t>(y),
                                            inRow.GetValue(static_cast<uint32_t>(fW + y)));
                        }
                    }
                    for (int64_t j = 0; j < fW; ++j) {
                        const int64_t y = MapForward1D(j, n, fW, padMode);
                        outRow.SetValue(static_cast<uint32_t>(y),
                                        outRow.GetValue(static_cast<uint32_t>(y)) +
                                            inRow.GetValue(static_cast<uint32_t>(j)));
                    }
                    for (int64_t j = fW + n; j < dLen; ++j) {
                        const int64_t y = MapForward1D(j, n, fW, padMode);
                        outRow.SetValue(static_cast<uint32_t>(y),
                                        outRow.GetValue(static_cast<uint32_t>(y)) +
                                            inRow.GetValue(static_cast<uint32_t>(j)));
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID5);
                WaitFlag<HardEvent::S_V>(EVENT_ID5);
            } else {
                // Step B1: center slice outRow[0..outW-1] = inRow[fW..fW+outW-1]
                if (alignedCenter) {
                    const uint32_t copyBytes = static_cast<uint32_t>(this->AlignUp32(outW * 4ULL));
                    for (uint32_t i = 0U; i < curRows; ++i) {
                        LocalTensor<float> inRow = rowAcc[i * inRowStride];
                        LocalTensor<float> outRow = outAcc[i * outRowStride];
                        DataCopy(outRow.ReinterpretCast<int8_t>(),
                                 inRow[static_cast<uint32_t>(fW)].ReinterpretCast<int8_t>(),
                                 copyBytes);
                    }
                } else {
                    for (uint32_t i = 0U; i < curRows; ++i) {
                        LocalTensor<float> inRow = rowAcc[i * inRowStride];
                        LocalTensor<float> outRow = outAcc[i * outRowStride];
                        this->GatherChunked(outRow, inRow, centerIdx, static_cast<uint32_t>(outRowStride));
                    }
                }
                PipeBarrier<PIPE_V>();

                // Step B2: left/right pad folding
                if (useVecFold) {
                    if (padMode == PAD_MODE_EDGE) {
                        const uint32_t tailIdx = static_cast<uint32_t>(outW - 1ULL);
                        const uint32_t tailBase = tailIdx & ~7U;
                        const uint64_t tailMask = 1ULL << (tailIdx & 7U);
                        for (uint32_t i = 0U; i < curRows; ++i) {
                            LocalTensor<float> inRow = rowAcc[i * inRowStride];
                            LocalTensor<float> outRow = outAcc[i * outRowStride];
                            if (fW > 0) {
                                ReduceSum<float>(reduceOut, inRow, reduceTmp, static_cast<int32_t>(fW));
                                PipeBarrier<PIPE_V>();
                                SetVectorMask<float>(0, 1ULL);
                                PipeBarrier<PIPE_V>();
                                Add<float, false>(outRow, outRow, reduceOut, MASK_PLACEHOLDER, 1,
                                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                                ResetMask();
                                PipeBarrier<PIPE_V>();
                            }
                            if (bW > 0) {
                                this->GatherChunked(workF32, inRow, foldIdx[8U], bWAligned);
                                PipeBarrier<PIPE_V>();
                                ReduceSum<float>(reduceOut, workF32, reduceTmp, static_cast<int32_t>(bW));
                                PipeBarrier<PIPE_V>();
                                Gather(reduceVec, reduceOut, foldIdx, 0U, 8U);
                                PipeBarrier<PIPE_V>();
                                SetVectorMask<float>(0, tailMask);
                                PipeBarrier<PIPE_V>();
                                Add<float, false>(outRow[tailBase], outRow[tailBase], reduceVec, MASK_PLACEHOLDER, 1,
                                                  BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                                ResetMask();
                                PipeBarrier<PIPE_V>();
                            }
                        }
                    } else if (numSegs > 0U) {
                        for (uint32_t i = 0U; i < curRows; ++i) {
                            LocalTensor<float> inRow = rowAcc[i * inRowStride];
                            LocalTensor<float> outRow = outAcc[i * outRowStride];
                            for (uint32_t s = 0U; s < numSegs; ++s) {
                                this->GatherChunked(workF32, inRow, foldIdx[segs[s].idxOff], segs[s].vecLen);
                                PipeBarrier<PIPE_V>();
                                Add(outRow[segs[s].yAlign], outRow[segs[s].yAlign], workF32,
                                    static_cast<int32_t>(segs[s].vecLen));
                                PipeBarrier<PIPE_V>();
                            }
                        }
                    }
                } else {
                    // Scalar fallback only for extreme huge-pad cases exceeding foldIdx cap
                    SetFlag<HardEvent::V_S>(EVENT_ID4);
                    WaitFlag<HardEvent::V_S>(EVENT_ID4);
                    const int64_t n = static_cast<int64_t>(outW);
                    const int64_t dLen = static_cast<int64_t>(inW);
                    for (uint32_t i = 0U; i < curRows; ++i) {
                        LocalTensor<float> inRow = rowAcc[i * inRowStride];
                        LocalTensor<float> outRow = outAcc[i * outRowStride];
                        for (int64_t j = 0; j < fW; ++j) {
                            const int64_t y = MapForward1D(j, n, fW, padMode);
                            outRow.SetValue(static_cast<uint32_t>(y),
                                            outRow.GetValue(static_cast<uint32_t>(y)) +
                                                inRow.GetValue(static_cast<uint32_t>(j)));
                        }
                        for (int64_t j = fW + n; j < dLen; ++j) {
                            const int64_t y = MapForward1D(j, n, fW, padMode);
                            outRow.SetValue(static_cast<uint32_t>(y),
                                            outRow.GetValue(static_cast<uint32_t>(y)) +
                                                inRow.GetValue(static_cast<uint32_t>(j)));
                        }
                    }
                    SetFlag<HardEvent::S_V>(EVENT_ID5);
                    WaitFlag<HardEvent::S_V>(EVENT_ID5);
                }
            }

            // ---- Stage C: Batched Cast (if 2B) + Direct 2D CopyOut ----
            if constexpr (sizeof(T) == 4U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
                this->CopyUbToGmBytes(this->yBytesPtr_ + r * outW * sizeof(T), curRows, outW * sizeof(T), 0ULL,
                                      outAcc.ReinterpretCast<int8_t>());
                SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
            } else {
                LocalTensor<T> outLocal = outQueue1.AllocTensor<T>();
                const uint32_t totalOutElems = static_cast<uint32_t>(curRows * outRowStride);
                Cast(outLocal, outAcc, RoundMode::CAST_RINT, static_cast<int32_t>(totalOutElems));
                outQueue1.EnQue(outLocal);

                LocalTensor<T> outReady = outQueue1.DeQue<T>();
                this->CopyUbToGmBytes(this->yBytesPtr_ + r * outW * sizeof(T), curRows, outW * sizeof(T), 0ULL,
                                      outReady.template ReinterpretCast<int8_t>());
                outQueue1.FreeTensor(outReady);
            }
        }
    }
};

// ============================================================================
// RouteGroup 4: ROUTE_GENERIC_ND_HUGE (huge last dim & GM-paddings fallback)
// ============================================================================
template <typename T>
class PadV3GradGenericHugeKernel : public PadV3GradBase<T> {
private:
    __aicore__ inline int64_t FloorDivSigned(int64_t a, int64_t b) const
    {
        int64_t q = a / b;
        int64_t r = a % b;
        if (r != 0 && ((r < 0) != (b < 0))) {
            --q;
        }
        return q;
    }

    __aicore__ inline float ReduceGmRangeToScalar(
        uint64_t gmElemStart, int64_t count,
        const LocalTensor<float>& tmpF32, const LocalTensor<float>& reduceTmp, const LocalTensor<float>& reduceOut)
    {
        float total = 0.0f;
        int64_t done = 0;
        const int64_t tile = static_cast<int64_t>(colTileElems_);
        while (done < count) {
            const uint32_t cur = static_cast<uint32_t>(((count - done) > tile) ? tile : (count - done));
            LocalTensor<T> inLocal = inQueue_.AllocTensor<T>();
            this->CopyGmToUbElems(gmElemStart + static_cast<uint64_t>(done), cur, inLocal);
            inQueue_.EnQue(inLocal);

            LocalTensor<T> inReady = inQueue_.DeQue<T>();
            if constexpr (sizeof(T) == 4U) {
                ReduceSum<float>(reduceOut, inReady.template ReinterpretCast<float>(), reduceTmp, static_cast<int32_t>(cur));
            } else {
                this->CastTToF32Chunked(tmpF32, inReady, cur);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(reduceOut, tmpF32, reduceTmp, static_cast<int32_t>(cur));
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            total += reduceOut.GetValue(0U);
            SetFlag<HardEvent::S_V>(EVENT_ID5);
            WaitFlag<HardEvent::S_V>(EVENT_ID5);
            inQueue_.FreeTensor(inReady);
            done += static_cast<int64_t>(cur);
        }
        return total;
    }

    __aicore__ inline void AddForwardSegment(
        uint64_t inRowElemBase, int64_t jStart, int64_t yLocalStart, int64_t segLen,
        const LocalTensor<float>& accF32, const LocalTensor<float>& srcF32,
        const LocalTensor<float>& gatherDst, const LocalTensor<uint32_t>& gatherIdx, uint32_t sentinelByteOff)
    {
        if (segLen <= 0) {
            return;
        }
        LocalTensor<T> inLocal = inQueue_.AllocTensor<T>();
        this->CopyGmToUbElems(inRowElemBase + static_cast<uint64_t>(jStart), static_cast<uint32_t>(segLen), inLocal);
        inQueue_.EnQue(inLocal);

        LocalTensor<T> inReady = inQueue_.DeQue<T>();
        if (yLocalStart == 0) {
            if constexpr (sizeof(T) == 4U) {
                this->AddChunked(accF32, accF32, inReady.template ReinterpretCast<float>(), static_cast<uint64_t>(segLen));
            } else {
                this->CastTToF32Chunked(srcF32, inReady, static_cast<uint64_t>(segLen));
                PipeBarrier<PIPE_V>();
                this->AddChunked(accF32, accF32, srcF32, static_cast<uint64_t>(segLen));
            }
            PipeBarrier<PIPE_V>();
        } else {
            if constexpr (sizeof(T) == 4U) {
                uint64_t done = 0ULL;
                while (done < static_cast<uint64_t>(segLen)) {
                    const uint32_t cur = ((static_cast<uint64_t>(segLen) - done) > 8192ULL)
                                             ? 8192U
                                             : static_cast<uint32_t>(static_cast<uint64_t>(segLen) - done);
                    Adds(srcF32[done], inReady.template ReinterpretCast<float>()[done], 0.0f, static_cast<int32_t>(cur));
                    done += cur;
                }
            } else {
                this->CastTToF32Chunked(srcF32, inReady, static_cast<uint64_t>(segLen));
            }
            PipeBarrier<PIPE_V>();

            const uint32_t yMin = static_cast<uint32_t>(yLocalStart);
            const uint32_t yMax = static_cast<uint32_t>(yLocalStart + segLen - 1);
            const uint32_t yAlign = yMin & ~7U;
            const uint32_t vecLen = static_cast<uint32_t>(this->AlignUp(static_cast<uint64_t>(yMax - yAlign + 1U), 8ULL));
            const uint32_t pre = yMin - yAlign;
            ArithProgression<int32_t>(
                gatherIdx.ReinterpretCast<int32_t>(),
                static_cast<int32_t>(-static_cast<int64_t>(pre) * 4LL), 4, static_cast<int32_t>(yMax - yAlign + 1U));
            ResetMask();
            PipeBarrier<PIPE_V>();
            if (pre > 0U || (yMax - yAlign + 1U) < vecLen) {
                SetFlag<HardEvent::V_S>(EVENT_ID4);
                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                for (uint32_t p = 0U; p < pre; ++p) {
                    gatherIdx.SetValue(p, sentinelByteOff);
                }
                for (uint32_t p = yMax - yAlign + 1U; p < vecLen; ++p) {
                    gatherIdx.SetValue(p, sentinelByteOff);
                }
                SetFlag<HardEvent::S_V>(EVENT_ID5);
                WaitFlag<HardEvent::S_V>(EVENT_ID5);
            }
            this->GatherChunked(gatherDst, srcF32, gatherIdx, vecLen);
            PipeBarrier<PIPE_V>();
            this->AddChunked(accF32[yAlign], accF32[yAlign], gatherDst, vecLen);
            PipeBarrier<PIPE_V>();
        }
        inQueue_.FreeTensor(inReady);
    }

    __aicore__ inline void AddReverseSegment(
        uint64_t inRowElemBase, int64_t jStart, int64_t yLocalHi, int64_t segLen,
        const LocalTensor<float>& accF32, const LocalTensor<float>& srcF32,
        const LocalTensor<float>& gatherDst, const LocalTensor<uint32_t>& gatherIdx, uint32_t sentinelByteOff)
    {
        if (segLen <= 0) {
            return;
        }
        LocalTensor<T> inLocal = inQueue_.AllocTensor<T>();
        this->CopyGmToUbElems(inRowElemBase + static_cast<uint64_t>(jStart), static_cast<uint32_t>(segLen), inLocal);
        inQueue_.EnQue(inLocal);

        LocalTensor<T> inReady = inQueue_.DeQue<T>();
        if constexpr (sizeof(T) == 4U) {
            uint64_t done = 0ULL;
            while (done < static_cast<uint64_t>(segLen)) {
                const uint32_t cur = ((static_cast<uint64_t>(segLen) - done) > 8192ULL)
                                         ? 8192U
                                         : static_cast<uint32_t>(static_cast<uint64_t>(segLen) - done);
                Adds(srcF32[done], inReady.template ReinterpretCast<float>()[done], 0.0f, static_cast<int32_t>(cur));
                done += cur;
            }
        } else {
            this->CastTToF32Chunked(srcF32, inReady, static_cast<uint64_t>(segLen));
        }
        PipeBarrier<PIPE_V>();

        const uint32_t yMin = static_cast<uint32_t>(yLocalHi - (segLen - 1));
        const uint32_t yMax = static_cast<uint32_t>(yLocalHi);
        const uint32_t yAlign = yMin & ~7U;
        const uint32_t vecLen = static_cast<uint32_t>(this->AlignUp(static_cast<uint64_t>(yMax - yAlign + 1U), 8ULL));
        const uint32_t pre = yMin - yAlign;
        ArithProgression<int32_t>(
            gatherIdx.ReinterpretCast<int32_t>(),
            static_cast<int32_t>(static_cast<int64_t>(yLocalHi - static_cast<int64_t>(yAlign)) * 4LL),
            -4, static_cast<int32_t>(yMax - yAlign + 1U));
        ResetMask();
        PipeBarrier<PIPE_V>();
        if (pre > 0U || (yMax - yAlign + 1U) < vecLen) {
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            for (uint32_t p = 0U; p < pre; ++p) {
                gatherIdx.SetValue(p, sentinelByteOff);
            }
            for (uint32_t p = yMax - yAlign + 1U; p < vecLen; ++p) {
                gatherIdx.SetValue(p, sentinelByteOff);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID5);
            WaitFlag<HardEvent::S_V>(EVENT_ID5);
        }
        this->GatherChunked(gatherDst, srcF32, gatherIdx, vecLen);
        PipeBarrier<PIPE_V>();
        this->AddChunked(accF32[yAlign], accF32[yAlign], gatherDst, vecLen);
        PipeBarrier<PIPE_V>();
        inQueue_.FreeTensor(inReady);
    }

    __aicore__ inline void AccumulateHugeRowSlice(
        uint64_t inRowElemBase, int64_t wStart, int64_t curW,
        const LocalTensor<float>& accF32, const LocalTensor<float>& srcF32,
        const LocalTensor<float>& gatherDst, const LocalTensor<float>& reduceTmp,
        const LocalTensor<float>& reduceOut, const LocalTensor<uint32_t>& gatherIdx, uint32_t sentinelByteOff)
    {
        const int64_t n = static_cast<int64_t>(outShape_[rank_ - 1U]);
        const int64_t dLen = static_cast<int64_t>(inShape_[rank_ - 1U]);
        const int64_t f = padFront_[rank_ - 1U];
        const int64_t b = padBack_[rank_ - 1U];

        if (padMode_ == PAD_MODE_CONSTANT) {
            AddForwardSegment(inRowElemBase, f + wStart, 0, curW, accF32, srcF32, gatherDst, gatherIdx, sentinelByteOff);
            return;
        }
        if (n == 1) {
            const float sumVal = ReduceGmRangeToScalar(inRowElemBase, dLen, srcF32, reduceTmp, reduceOut);
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            accF32.SetValue(0U, accF32.GetValue(0U) + sumVal);
            SetFlag<HardEvent::S_V>(EVENT_ID5);
            WaitFlag<HardEvent::S_V>(EVENT_ID5);
            return;
        }
        if (padMode_ == PAD_MODE_EDGE) {
            AddForwardSegment(inRowElemBase, f + wStart, 0, curW, accF32, srcF32, gatherDst, gatherIdx, sentinelByteOff);
            if (wStart == 0 && f > 0) {
                const float sumL = ReduceGmRangeToScalar(inRowElemBase, f, srcF32, reduceTmp, reduceOut);
                SetFlag<HardEvent::V_S>(EVENT_ID4);
                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                accF32.SetValue(0U, accF32.GetValue(0U) + sumL);
                SetFlag<HardEvent::S_V>(EVENT_ID5);
                WaitFlag<HardEvent::S_V>(EVENT_ID5);
            }
            if (wStart + curW == n && b > 0) {
                const float sumR = ReduceGmRangeToScalar(
                    inRowElemBase + static_cast<uint64_t>(f + n), b, srcF32, reduceTmp, reduceOut);
                SetFlag<HardEvent::V_S>(EVENT_ID4);
                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                accF32.SetValue(static_cast<uint32_t>(curW - 1),
                                accF32.GetValue(static_cast<uint32_t>(curW - 1)) + sumR);
                SetFlag<HardEvent::S_V>(EVENT_ID5);
                WaitFlag<HardEvent::S_V>(EVENT_ID5);
            }
            return;
        }
        if (padMode_ == PAD_MODE_CIRCULAR) {
            const int64_t offLo = f + wStart;
            const int64_t offHi = f + wStart + curW - 1;
            const int64_t kMin = -FloorDivSigned(offHi, n);
            const int64_t kMax = FloorDivSigned(dLen - 1 - offLo, n);
            for (int64_t k = kMin; k <= kMax; ++k) {
                const int64_t segLo = k * n + offLo;
                const int64_t segHi = k * n + offHi;
                const int64_t jL = (segLo < 0) ? 0 : segLo;
                const int64_t jR = (segHi >= dLen) ? (dLen - 1) : segHi;
                if (jL <= jR) {
                    AddForwardSegment(inRowElemBase, jL, jL - segLo, jR - jL + 1,
                                      accF32, srcF32, gatherDst, gatherIdx, sentinelByteOff);
                }
            }
            return;
        }
        if (padMode_ == PAD_MODE_REFLECT) {
            const int64_t period = 2 * (n - 1);
            {
                const int64_t offLo = f + wStart;
                const int64_t offHi = f + wStart + curW - 1;
                const int64_t kMin = -FloorDivSigned(offHi, period);
                const int64_t kMax = FloorDivSigned(dLen - 1 - offLo, period);
                for (int64_t k = kMin; k <= kMax; ++k) {
                    const int64_t segLo = k * period + offLo;
                    const int64_t segHi = k * period + offHi;
                    const int64_t jL = (segLo < 0) ? 0 : segLo;
                    const int64_t jR = (segHi >= dLen) ? (dLen - 1) : segHi;
                    if (jL <= jR) {
                        AddForwardSegment(inRowElemBase, jL, jL - segLo, jR - jL + 1,
                                          accF32, srcF32, gatherDst, gatherIdx, sentinelByteOff);
                    }
                }
            }
            const int64_t yLo = (wStart < 1) ? 1 : wStart;
            const int64_t yHi = ((wStart + curW - 1) > (n - 2)) ? (n - 2) : (wStart + curW - 1);
            if (yLo <= yHi) {
                const int64_t offLo = f + period - yHi;
                const int64_t offHi = f + period - yLo;
                const int64_t kMin = -FloorDivSigned(offHi, period);
                const int64_t kMax = FloorDivSigned(dLen - 1 - offLo, period);
                for (int64_t k = kMin; k <= kMax; ++k) {
                    const int64_t segLo = k * period + offLo;
                    const int64_t segHi = k * period + offHi;
                    const int64_t jL = (segLo < 0) ? 0 : segLo;
                    const int64_t jR = (segHi >= dLen) ? (dLen - 1) : segHi;
                    if (jL <= jR) {
                        const int64_t yAtJL = k * period + f + period - jL;
                        AddReverseSegment(inRowElemBase, jL, yAtJL - wStart, jR - jL + 1,
                                          accF32, srcF32, gatherDst, gatherIdx, sentinelByteOff);
                    }
                }
            }
            return;
        }
        // PAD_MODE_SYMMETRIC
        {
            const int64_t period = 2 * n;
            {
                const int64_t offLo = f + wStart;
                const int64_t offHi = f + wStart + curW - 1;
                const int64_t kMin = -FloorDivSigned(offHi, period);
                const int64_t kMax = FloorDivSigned(dLen - 1 - offLo, period);
                for (int64_t k = kMin; k <= kMax; ++k) {
                    const int64_t segLo = k * period + offLo;
                    const int64_t segHi = k * period + offHi;
                    const int64_t jL = (segLo < 0) ? 0 : segLo;
                    const int64_t jR = (segHi >= dLen) ? (dLen - 1) : segHi;
                    if (jL <= jR) {
                        AddForwardSegment(inRowElemBase, jL, jL - segLo, jR - jL + 1,
                                          accF32, srcF32, gatherDst, gatherIdx, sentinelByteOff);
                    }
                }
            }
            {
                const int64_t yLo = wStart;
                const int64_t yHi = wStart + curW - 1;
                const int64_t offLo = f + period - 1 - yHi;
                const int64_t offHi = f + period - 1 - yLo;
                const int64_t kMin = -FloorDivSigned(offHi, period);
                const int64_t kMax = FloorDivSigned(dLen - 1 - offLo, period);
                for (int64_t k = kMin; k <= kMax; ++k) {
                    const int64_t segLo = k * period + offLo;
                    const int64_t segHi = k * period + offHi;
                    const int64_t jL = (segLo < 0) ? 0 : segLo;
                    const int64_t jR = (segHi >= dLen) ? (dLen - 1) : segHi;
                    if (jL <= jR) {
                        const int64_t yAtJL = k * period + f + period - 1 - jL;
                        AddReverseSegment(inRowElemBase, jL, yAtJL - wStart, jR - jL + 1,
                                          accF32, srcF32, gatherDst, gatherIdx, sentinelByteOff);
                    }
                }
            }
        }
    }

    __aicore__ inline void LoadFallbackPaddings(GM_ADDR paddings, const PadV3GradTilingData* tiling)
    {
        const uint32_t r = tiling->rawRank;
        const uint32_t pBytes = tiling->paddingsElemBytes;
        const uint64_t copyBytes = static_cast<uint64_t>(r) * 2ULL * pBytes;

        LocalTensor<int8_t> padUb = workBuf_.Get<int8_t>();
        this->CopyGmToUbBytes(reinterpret_cast<__gm__ uint8_t*>(paddings), 1U, copyBytes, 0ULL, padUb);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);

        const uint32_t idxScale = (tiling->paddingsContiguous != 0U) ? 2U : 1U;
        const uint32_t idxOffset = (tiling->paddingsContiguous != 0U) ? 1U : r;
        LocalTensor<int32_t> p32 = padUb.ReinterpretCast<int32_t>();
        LocalTensor<int64_t> p64 = padUb.ReinterpretCast<int64_t>();

        uint64_t totalOut = 1ULL;
        for (uint32_t d = 0U; d < r; ++d) {
            int64_t pf = 0;
            int64_t pb = 0;
            if (pBytes == 4U) {
                pf = static_cast<int64_t>(p32.GetValue(d * idxScale));
                pb = static_cast<int64_t>(p32.GetValue(d * idxScale + idxOffset));
            } else {
                pf = p64.GetValue(d * idxScale);
                pb = p64.GetValue(d * idxScale + idxOffset);
            }
            padFront_[d] = (pf > 0) ? pf : 0;
            padBack_[d] = (pb > 0) ? pb : 0;
            const int64_t od = static_cast<int64_t>(inShape_[d]) - padFront_[d] - padBack_[d];
            outShape_[d] = (od > 0) ? static_cast<uint64_t>(od) : 0ULL;
            totalOut *= outShape_[d];
        }

        totalOut_ = totalOut;
        if (totalOut_ == 0ULL || outShape_[r - 1U] == 0ULL) {
            outerOutCount_ = 0ULL;
        } else {
            outerOutCount_ = totalOut_ / outShape_[r - 1U];
        }

        SetFlag<HardEvent::S_MTE2>(EVENT_ID6);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID6);
        SetFlag<HardEvent::S_V>(EVENT_ID6);
        WaitFlag<HardEvent::S_V>(EVENT_ID6);
    }

public:
    __aicore__ inline void Run(
        GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        if (tiling == nullptr) {
            return;
        }
        const uint32_t usedCores = (tiling->usedCores > 0U) ? tiling->usedCores : 1U;
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        rank_ = tiling->rank;
        if (blockIdx >= usedCores || rank_ == 0U || rank_ > PADV3GRAD_MAX_DIMS) {
            return;
        }

        this->xBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(x);
        this->yBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(y);
        padMode_ = tiling->padMode;
        totalOut_ = tiling->totalOut;
        outerOutCount_ = tiling->outerOutCount;
        colTileElems_ = (tiling->colTileElems > 0U) ? tiling->colTileElems : 16U;

        for (uint32_t d = 0U; d < rank_; ++d) {
            inShape_[d] = tiling->inShape[d];
            outShape_[d] = tiling->outShape[d];
            inStride_[d] = tiling->inStride[d];
            padFront_[d] = tiling->padFront[d];
            padBack_[d] = tiling->padBack[d];
        }

        const uint64_t tileAligned = this->AlignUp(static_cast<uint64_t>(colTileElems_), 16ULL);
        const uint64_t qBytes = this->AlignUp32(tileAligned * sizeof(T));
        const uint64_t accBytes = this->AlignUp32(tileAligned * sizeof(float));
        const uint64_t workBytes = (accBytes * 2ULL + 768ULL > 1024ULL) ? (accBytes * 2ULL + 768ULL) : 1024ULL;
        const uint64_t idxBytes = accBytes;
        pipe->InitBuffer(inQueue_, 2, static_cast<uint32_t>(qBytes));
        if constexpr (sizeof(T) == 2U) {
            pipe->InitBuffer(outQueue1_, 1, static_cast<uint32_t>(qBytes));
        }
        pipe->InitBuffer(rowAccBuf_, static_cast<uint32_t>(accBytes));
        pipe->InitBuffer(workBuf_, static_cast<uint32_t>(workBytes));
        pipe->InitBuffer(gatherIdxBuf_, static_cast<uint32_t>(idxBytes));

        if (tiling->hasHostPaddings == 0U) {
            if (tiling->hasHostOutShape != 0U) {
                this->LoadCompressedPaddingsFromGm(
                    paddings, tiling, rank_, inShape_, outShape_, padFront_, padBack_, workBuf_.Get<int8_t>());
            } else {
                LoadFallbackPaddings(paddings, tiling);
            }
        }

        if (totalOut_ == 0ULL || outerOutCount_ == 0ULL) {
            return;
        }

        const uint64_t outW = outShape_[rank_ - 1U];
        const uint64_t colTile = static_cast<uint64_t>(colTileElems_);
        const uint64_t numColBlocks = (outW + colTile - 1ULL) / colTile;

        uint64_t tStart = 0ULL;
        uint64_t tEnd = 0ULL;
        this->ComputeCoreTaskRange(outW * sizeof(T), numColBlocks, outerOutCount_, blockIdx, usedCores, tStart, tEnd);
        if (tStart >= tEnd) {
            return;
        }

        LocalTensor<float> accF32 = rowAccBuf_.Get<float>();
        LocalTensor<float> workF32 = workBuf_.Get<float>();
        // Layout inside workBuf_:
        //   [0 .. tileAligned-1]           : srcF32
        //   [tileAligned .. tileAligned+7] : sentinel zero slot (never overwritten)
        //   [tileAligned+8 .. 2*tileAligned+7] : gatherDst
        //   [2*tileAligned+8 ..]           : reduceTmp & reduceOut
        LocalTensor<float> srcF32 = workF32;
        LocalTensor<float> gatherDst = workF32[tileAligned + 8ULL];
        LocalTensor<float> reduceTmp = workF32[tileAligned + 8ULL];
        LocalTensor<float> reduceOut = workF32[tileAligned * 2ULL + 16ULL];
        LocalTensor<uint32_t> gatherIdx = gatherIdxBuf_.Get<uint32_t>();
        const uint32_t sentinelByteOff = static_cast<uint32_t>(tileAligned * 4ULL);

        Duplicate(workF32[tileAligned], 0.0f, 8);
        PipeBarrier<PIPE_V>();

        const uint32_t outerDims = rank_ - 1U;
        AxisSrcIter iters[PADV3GRAD_MAX_DIMS];
        int64_t yCoord[PADV3GRAD_MAX_DIMS];
        uint64_t outOuterPrev = tStart / numColBlocks;
        if (outerDims > 0U) {
            uint64_t tmp = outOuterPrev;
            for (int32_t d = static_cast<int32_t>(outerDims) - 1; d >= 0; --d) {
                yCoord[d] = static_cast<int64_t>(tmp % outShape_[d]);
                tmp /= outShape_[d];
            }
        }

        for (uint64_t t = tStart; t < tEnd; ++t) {
            const uint64_t outOuter = t / numColBlocks;
            if (outOuter != outOuterPrev && outerDims > 0U) {
                for (int32_t d = static_cast<int32_t>(outerDims) - 1; d >= 0; --d) {
                    ++yCoord[d];
                    if (static_cast<uint64_t>(yCoord[d]) < outShape_[d]) {
                        break;
                    }
                    yCoord[d] = 0;
                }
                outOuterPrev = outOuter;
            }

            const uint64_t cb = t % numColBlocks;
            const int64_t wStart = static_cast<int64_t>(cb * colTile);
            const int64_t curW = static_cast<int64_t>(
                ((outW - static_cast<uint64_t>(wStart)) > colTile) ? colTile : (outW - static_cast<uint64_t>(wStart)));
            const uint32_t curWAligned = static_cast<uint32_t>(this->AlignUp(static_cast<uint64_t>(curW), 8ULL));

            this->template DuplicateChunked<float>(accF32, 0.0f, curWAligned);
            PipeBarrier<PIPE_V>();

            if (outerDims == 0U) {
                AccumulateHugeRowSlice(0ULL, wStart, curW, accF32, srcF32, gatherDst, reduceTmp, reduceOut, gatherIdx, sentinelByteOff);
            } else {
                for (uint32_t d = 0U; d < outerDims; ++d) {
                    iters[d].Init(yCoord[d], static_cast<int64_t>(outShape_[d]),
                                  padFront_[d], padBack_[d], padMode_);
                }

                bool done = false;
                while (!done) {
                    uint64_t inRowBase = 0ULL;
                    for (uint32_t d = 0U; d < outerDims; ++d) {
                        inRowBase += static_cast<uint64_t>(iters[d].Value()) * inStride_[d];
                    }
                    AccumulateHugeRowSlice(inRowBase, wStart, curW, accF32, srcF32, gatherDst, reduceTmp, reduceOut, gatherIdx, sentinelByteOff);

                    int32_t d = static_cast<int32_t>(outerDims) - 1;
                    while (d >= 0) {
                        iters[d].Next();
                        if (iters[d].Valid()) {
                            break;
                        }
                        iters[d].Init(yCoord[d], static_cast<int64_t>(outShape_[d]),
                                      padFront_[d], padBack_[d], padMode_);
                        --d;
                    }
                    if (d < 0) {
                        done = true;
                    }
                }
            }

            if constexpr (sizeof(T) == 4U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
                this->CopyUbToGmBytes(
                    this->yBytesPtr_ + (outOuter * outW + static_cast<uint64_t>(wStart)) * 4ULL,
                    1U, static_cast<uint64_t>(curW) * 4ULL, 0ULL,
                    accF32.ReinterpretCast<int8_t>());
                SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
            } else {
                LocalTensor<T> outLocal = outQueue1_.AllocTensor<T>();
                this->CastF32ToTChunked(outLocal, accF32, static_cast<uint64_t>(curW));
                outQueue1_.EnQue(outLocal);

                LocalTensor<T> outReady = outQueue1_.DeQue<T>();
                this->CopyUbToGmElems(outOuter * outW + static_cast<uint64_t>(wStart), static_cast<uint32_t>(curW), outReady);
                outQueue1_.FreeTensor(outReady);
            }
        }
    }

private:
    TQue<QuePosition::VECIN, 2> inQueue_;
    TQue<QuePosition::VECOUT, 1> outQueue1_;
    TBuf<TPosition::VECCALC> rowAccBuf_;
    TBuf<TPosition::VECCALC> workBuf_;
    TBuf<TPosition::VECCALC> gatherIdxBuf_;

    uint32_t padMode_ = PAD_MODE_REFLECT;
    uint32_t rank_ = 0U;
    uint64_t totalOut_ = 0ULL;
    uint64_t outerOutCount_ = 1ULL;
    uint32_t colTileElems_ = 16U;

    uint64_t inShape_[PADV3GRAD_MAX_DIMS] = {0ULL};
    uint64_t outShape_[PADV3GRAD_MAX_DIMS] = {0ULL};
    uint64_t inStride_[PADV3GRAD_MAX_DIMS] = {0ULL};
    int64_t padFront_[PADV3GRAD_MAX_DIMS] = {0LL};
    int64_t padBack_[PADV3GRAD_MAX_DIMS] = {0LL};
};

// ============================================================================
// Route dispatcher (instantiates only RouteGroup kRoute per tilingKey)
// ============================================================================
template <typename T, uint32_t RouteGroup>
class PadV3GradKernel {
public:
    __aicore__ inline void Run(
        GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        if constexpr (RouteGroup == 0U) {
            PadV3GradZeroCopyKernel<T> kernel;
            kernel.Run(x, paddings, y, tiling, pipe);
        } else if constexpr (RouteGroup == 1U) {
            PadV3GradConstSliceKernel<T> kernel;
            kernel.Run(x, paddings, y, tiling, pipe);
        } else if constexpr (RouteGroup == 2U) {
            PadV3GradContigAccumKernel<T> kernel;
            kernel.Run(x, paddings, y, tiling, pipe);
        } else if constexpr (RouteGroup == 3U) {
            PadV3GradPadAccumKernel<T> kernel;
            kernel.Run(x, paddings, y, tiling, pipe);
        } else {
            PadV3GradGenericHugeKernel<T> kernel;
            kernel.Run(x, paddings, y, tiling, pipe);
        }
    }
};

} // namespace NsPadV3Grad
#endif // PADV3GRAD_H
