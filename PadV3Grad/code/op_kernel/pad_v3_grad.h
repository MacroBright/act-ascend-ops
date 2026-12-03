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

template <typename A, typename B>
struct IsSameType {
    static constexpr bool value = false;
};
template <typename A>
struct IsSameType<A, A> {
    static constexpr bool value = true;
};

template <typename U>
struct IsNativeVecAccumType {
    static constexpr bool value = false;
};
template <>
struct IsNativeVecAccumType<float> {
    static constexpr bool value = true;
};
template <>
struct IsNativeVecAccumType<half> {
    static constexpr bool value = true;
};

struct AxisSrcIter {
    int64_t cur = 0;
    int64_t end = 0;
    int64_t step = 1;
    int64_t cur2 = 0;
    int64_t dimLen = 0;
    bool hasSecond = false;
    bool inSecond = false;

    __aicore__ static inline int64_t ModPos(int64_t a, int64_t p)
    {
        int64_t r = a % p;
        return (r < 0) ? (r + p) : r;
    }

    __aicore__ inline void Init(int64_t y, int64_t n, int64_t f, int64_t b, uint32_t mode)
    {
        dimLen = n + f + b;
        hasSecond = false;
        inSecond = false;
        if ((f == 0 && b == 0) || mode == PAD_MODE_CONSTANT) {
            cur = (mode == PAD_MODE_CONSTANT) ? (y + f) : y;
            end = cur + 1;
            step = 1;
            return;
        }
        if (n == 1) { cur = 0; end = dimLen; step = 1; return; }
        if (mode == PAD_MODE_EDGE) {
            cur = (y == 0) ? 0 : (f + y);
            end = (y == n - 1) ? dimLen : (f + y + 1);
            step = 1;
            return;
        }
        if (mode == PAD_MODE_CIRCULAR) {
            cur = ModPos(f + y, n);
            end = dimLen;
            step = n;
            return;
        }
        const int64_t period = (mode == PAD_MODE_REFLECT) ? (2 * (n - 1)) : (2 * n);
        cur = ModPos(f + y, period);
        end = dimLen;
        step = period;
        if (mode != PAD_MODE_REFLECT || (y > 0 && y < n - 1)) {
            const int64_t off = (mode == PAD_MODE_REFLECT) ? (period - y) : (period - 1 - y);
            cur2 = ModPos(f + off, period);
            hasSecond = (cur2 < dimLen);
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

template <uint32_t ElemBytes>
struct CopyUnitTrait;
template <>
struct CopyUnitTrait<4U> { using Type = float; };
template <>
struct CopyUnitTrait<2U> { using Type = uint16_t; };

namespace PadCommon {

struct FoldSeg {
    uint32_t idxOff = 0U;
    uint32_t yAlign = 0U;
    uint32_t vecLen = 0U;
    int64_t jBegin = 0;
    int64_t jEnd = 0;
};

__aicore__ inline uint64_t AlignUp(uint64_t val, uint64_t align)
{
    return ((val + align - 1ULL) / align) * align;
}

__aicore__ inline uint32_t AlignUp16(uint32_t v)
{
    return (v + 15U) & ~15U;
}

__aicore__ inline uint64_t AlignDown32(uint64_t val)
{
    return val & ~static_cast<uint64_t>(31ULL);
}

__aicore__ inline uint64_t AlignUp32(uint64_t val)
{
    return (val + 31ULL) & ~static_cast<uint64_t>(31ULL);
}

__aicore__ inline uint32_t AlignUp32U32(uint32_t v)
{
    return (v + 31U) & ~31U;
}

__aicore__ inline uint64_t CalcRowAlign32(uint64_t rowBytes)
{
    uint64_t a = rowBytes & 31ULL;
    if (a == 0ULL) { return 1ULL; }
    uint64_t b = 32ULL;
    while (a != 0ULL) {
        const uint64_t t = b % a;
        b = a;
        a = t;
    }
    return 32ULL / b;
}

__aicore__ inline bool IsAligned32Ptr(__gm__ uint8_t* ptr)
{
    return (reinterpret_cast<uint64_t>(ptr) & 31ULL) == 0ULL;
}

__aicore__ inline int64_t PosMod(int64_t a, int64_t p)
{
    int64_t r = a % p;
    return (r < 0) ? (r + p) : r;
}

template <typename IntT>
__aicore__ inline IntT Map1DT(IntT j, IntT n, IntT f, uint32_t mode)
{
    if (n <= 1) { return 0; }
    const IntT t = j - f;
    if (t >= 0 && t < n) { return t; }
    if (mode == PAD_MODE_EDGE) { return (t < 0) ? 0 : (n - 1); }
    if (mode == PAD_MODE_REFLECT) {
        const IntT p = 2 * (n - 1);
        if (t < 0 && -t < n) { return -t; }
        if (t >= n && p - t >= 0) { return p - t; }
        IntT k = t % p;
        if (k < 0) { k += p; }
        return (k < n) ? k : (p - k);
    }
    if (mode == PAD_MODE_SYMMETRIC) {
        const IntT p = 2 * n;
        if (t < 0 && -1 - t < n) { return -1 - t; }
        if (t >= n && p - 1 - t >= 0) { return p - 1 - t; }
        IntT k = t % p;
        if (k < 0) { k += p; }
        return (k < n) ? k : (p - 1 - k);
    }
    if (t < 0 && t + n >= 0) { return t + n; }
    if (t >= n && t - n < n) { return t - n; }
    IntT k = t % n;
    return (k < 0) ? (k + n) : k;
}

__aicore__ inline int64_t Map1D(int64_t j, int64_t n, int64_t f, uint32_t mode)
{
    return (mode <= PAD_MODE_CIRCULAR) ? Map1DT<int64_t>(j, n, f, mode) : (j - f);
}

__aicore__ inline int32_t Map1D(int32_t j, int32_t n, int32_t f, uint32_t mode)
{
    return (mode <= PAD_MODE_CIRCULAR) ? Map1DT<int32_t>(j, n, f, mode) : (j - f);
}

__aicore__ inline void UnpackCoord(uint32_t dims, uint64_t linearIdx, const uint64_t* shape, int64_t* coord)
{
    uint64_t tmp = linearIdx;
    for (int32_t d = static_cast<int32_t>(dims) - 1; d >= 0; --d) {
        coord[d] = static_cast<int64_t>(tmp % shape[d]);
        tmp /= shape[d];
    }
}

__aicore__ inline void AdvanceCoord(uint32_t dims, const uint64_t* shape, int64_t* coord, uint64_t step = 1ULL)
{
    if (dims == 0U) { return; }
    const int32_t dLast = static_cast<int32_t>(dims) - 1;
    coord[dLast] += static_cast<int64_t>(step);
    if (static_cast<uint64_t>(coord[dLast]) >= shape[dLast]) {
        coord[dLast] = 0;
        for (int32_t d = dLast - 1; d >= 0; --d) {
            ++coord[d];
            if (static_cast<uint64_t>(coord[d]) < shape[d]) { break; }
            coord[d] = 0;
        }
    }
}

__aicore__ inline bool AdvanceAxisIters( uint32_t dims, AxisSrcIter* iters, const int64_t* yCoord,
    const uint64_t* outShape, const int64_t* padFront, const int64_t* padBack, uint32_t padMode)
{
    int32_t d = static_cast<int32_t>(dims) - 1;
    while (d >= 0) {
        iters[d].Next();
        if (iters[d].Valid()) { return false; }
        iters[d].Init(yCoord[d], static_cast<int64_t>(outShape[d]), padFront[d], padBack[d], padMode);
        --d;
    }
    return true;
}

__aicore__ inline void ComputeCoreTaskRange( uint64_t rowBytes, uint64_t numColBlocks, uint64_t outerOutCount,
    uint32_t blockIdx, uint32_t usedCores, uint64_t& tStart, uint64_t& tEnd)
{
    const uint64_t ogRows = (rowBytes < 64ULL) ? CalcRowAlign32(rowBytes) : 1ULL;
    if (ogRows > 1ULL && outerOutCount > 1ULL) {
        const uint64_t numGroups = (outerOutCount + ogRows - 1ULL) / ogRows;
        const uint64_t baseG = numGroups / usedCores;
        const uint64_t remG = numGroups % usedCores;
        const uint64_t gStart = static_cast<uint64_t>(blockIdx) * baseG +
                                ((blockIdx < remG) ? blockIdx : remG);
        const uint64_t gCount = baseG + ((blockIdx < remG) ? 1ULL : 0ULL);
        const uint64_t rStart = gStart * ogRows;
        uint64_t rEnd = (gStart + gCount) * ogRows;
        if (rEnd > outerOutCount) { rEnd = outerOutCount; }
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
    tStart = static_cast<uint64_t>(blockIdx) * baseTasks + ((blockIdx < remTasks) ? blockIdx : remTasks);
    tEnd = tStart + baseTasks + ((blockIdx < remTasks) ? 1ULL : 0ULL);
}

__aicore__ inline bool ComputeBatchSchedule( uint64_t rowBytes, uint64_t outerOutCount, uint32_t rowsPerBatch,
    uint32_t blockIdx, uint32_t usedCores, bool allowCyclic,
    bool& useCyclicBatches, uint64_t& rowStart, uint64_t& rowEnd, uint64_t& coreRows, uint64_t& totalCoreBatches)
{
    const uint64_t ogRows = (rowBytes < 64ULL) ? CalcRowAlign32(rowBytes) : 1ULL;
    const uint64_t totalBatchesAll = (outerOutCount + rowsPerBatch - 1ULL) / rowsPerBatch;
    useCyclicBatches = allowCyclic && (ogRows == 1ULL);
    rowStart = 0ULL;
    rowEnd = 0ULL;
    if (useCyclicBatches) {
        if (static_cast<uint64_t>(blockIdx) >= totalBatchesAll) { return false; }
        totalCoreBatches = (totalBatchesAll - blockIdx + usedCores - 1ULL) / usedCores;
        const uint64_t remRows = outerOutCount - static_cast<uint64_t>(blockIdx) * rowsPerBatch;
        const uint64_t firstRows = (remRows > rowsPerBatch) ? rowsPerBatch : remRows;
        coreRows = (totalCoreBatches > 1ULL) ? (static_cast<uint64_t>(rowsPerBatch) * 2ULL) : firstRows;
        return totalCoreBatches > 0ULL;
    }
    ComputeCoreTaskRange(rowBytes, 1ULL, outerOutCount, blockIdx, usedCores, rowStart, rowEnd);
    if (rowStart >= rowEnd) { return false; }
    coreRows = rowEnd - rowStart;
    totalCoreBatches = (coreRows + rowsPerBatch - 1ULL) / rowsPerBatch;
    return totalCoreBatches > 0ULL;
}

__aicore__ inline void CopyGmToUbBytes( __gm__ uint8_t* srcPtr, uint32_t rows, uint64_t rowBytes, uint64_t srcGapBytes,
    const LocalTensor<int8_t>& localBuf)
{
    if (rows == 0U || rowBytes == 0ULL) { return; }
    const uint64_t ubRowPitch = AlignUp32(rowBytes);
    const uint64_t rowStepGm = rowBytes + srcGapBytes;
    if (IsAligned32Ptr(srcPtr) && ((rowBytes & 31ULL) == 0ULL) && ((srcGapBytes & 31ULL) == 0ULL) &&
        ((rowBytes >> 5) <= MAX_DATACOPY_BLOCKS) && ((srcGapBytes >> 5) <= MAX_DATACOPY_BLOCKS) &&
        (rows <= MAX_PAD_BLOCK_COUNT) && (rowStepGm <= MAX_U32_VAL) &&
        ((rowBytes * rows + srcGapBytes * (rows - 1U)) <= MAX_U32_VAL)) {
        GlobalTensor<int8_t> srcGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(srcPtr),
                              static_cast<uint32_t>(rowBytes * rows + srcGapBytes * (rows - 1U)));
        DataCopyParams p{static_cast<uint16_t>(rows), static_cast<uint16_t>(rowBytes >> 5),
                         static_cast<uint16_t>(srcGapBytes >> 5), 0U};
        DataCopy(localBuf, srcGm, p);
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
            DataCopyExtParams ext{1U, static_cast<uint32_t>(rowBytes), 0U, 0U, 0U};
            DataCopyPad(localBuf[r * ubRowPitch], srcGm, ext, padParams);
        }
        return;
    }
    const uint64_t maxRowsBySpan = (MAX_U32_VAL + srcGapBytes) / rowStepGm;
    const uint32_t maxChunk = (maxRowsBySpan < MAX_PAD_BLOCK_COUNT)
                                  ? static_cast<uint32_t>(maxRowsBySpan) : MAX_PAD_BLOCK_COUNT;
    uint32_t doneRows = 0U;
    while (doneRows < rows) {
        const uint32_t rem = rows - doneRows;
        const uint32_t chunkRows = (rem > maxChunk) ? maxChunk : rem;
        GlobalTensor<int8_t> srcGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(srcPtr + doneRows * rowStepGm),
                              static_cast<uint32_t>(rowBytes * chunkRows + srcGapBytes * (chunkRows - 1U)));
        DataCopyExtParams ext{static_cast<uint16_t>(chunkRows), static_cast<uint32_t>(rowBytes),
                              static_cast<uint32_t>(srcGapBytes), 0U, 0U};
        DataCopyPad(localBuf[doneRows * ubRowPitch], srcGm, ext, padParams);
        doneRows += chunkRows;
    }
}

__aicore__ inline void CopyUbToGmBytes( __gm__ uint8_t* dstPtr, uint32_t rows, uint64_t rowBytes, uint64_t dstGapBytes,
    const LocalTensor<int8_t>& localBuf)
{
    if (rows == 0U || rowBytes == 0ULL) { return; }
    const uint64_t ubRowPitch = AlignUp32(rowBytes);
    const uint64_t rowStepGm = rowBytes + dstGapBytes;
    if (IsAligned32Ptr(dstPtr) && ((rowBytes & 31ULL) == 0ULL) && ((dstGapBytes & 31ULL) == 0ULL) &&
        ((rowBytes >> 5) <= MAX_DATACOPY_BLOCKS) && ((dstGapBytes >> 5) <= MAX_DATACOPY_BLOCKS) &&
        (rows <= MAX_PAD_BLOCK_COUNT) && (rowStepGm <= MAX_U32_VAL) &&
        ((rowBytes * rows + dstGapBytes * (rows - 1U)) <= MAX_U32_VAL)) {
        GlobalTensor<int8_t> dstGm;
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstPtr),
                              static_cast<uint32_t>(rowBytes * rows + dstGapBytes * (rows - 1U)));
        DataCopyParams p{static_cast<uint16_t>(rows), static_cast<uint16_t>(rowBytes >> 5),
                         0U, static_cast<uint16_t>(dstGapBytes >> 5)};
        DataCopy(dstGm, localBuf, p);
        return;
    }
    if (rows == 1U || dstGapBytes > MAX_U32_VAL || rowBytes > MAX_U32_VAL || rowStepGm > MAX_U32_VAL) {
        for (uint32_t r = 0U; r < rows; ++r) {
            GlobalTensor<int8_t> dstGm;
            dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstPtr + r * rowStepGm),
                                  static_cast<uint32_t>(rowBytes));
            DataCopyExtParams ext{1U, static_cast<uint32_t>(rowBytes), 0U, 0U, 0U};
            DataCopyPad(dstGm, localBuf[r * ubRowPitch], ext);
        }
        return;
    }
    const uint64_t maxRowsBySpan = (MAX_U32_VAL + dstGapBytes) / rowStepGm;
    const uint32_t maxChunk = (maxRowsBySpan < MAX_PAD_BLOCK_COUNT)
                                  ? static_cast<uint32_t>(maxRowsBySpan) : MAX_PAD_BLOCK_COUNT;
    uint32_t doneRows = 0U;
    while (doneRows < rows) {
        const uint32_t rem = rows - doneRows;
        const uint32_t chunkRows = (rem > maxChunk) ? maxChunk : rem;
        GlobalTensor<int8_t> dstGm;
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstPtr + doneRows * rowStepGm),
                              static_cast<uint32_t>(rowBytes * chunkRows + dstGapBytes * (chunkRows - 1U)));
        DataCopyExtParams ext{static_cast<uint16_t>(chunkRows), static_cast<uint32_t>(rowBytes),
                              0U, static_cast<uint32_t>(dstGapBytes), 0U};
        DataCopyPad(dstGm, localBuf[doneRows * ubRowPitch], ext);
        doneRows += chunkRows;
    }
}

template <typename ElemT>
__aicore__ inline void CopyGmToUbInPlace( __gm__ uint8_t* srcPtr, uint32_t rows, uint64_t inW,
    uint32_t leftPad, uint32_t rightPad, uint64_t ubRowElems, const LocalTensor<ElemT>& localBuf)
{
    if (rows == 0U || inW == 0ULL) { return; }
    const uint64_t inRowBytes = inW * sizeof(ElemT);
    const uint64_t writtenElems = static_cast<uint64_t>(leftPad) + inW + static_cast<uint64_t>(rightPad);
    const uint64_t ubRowBytes = ubRowElems * sizeof(ElemT);
    const uint64_t ubGapBytes = (ubRowBytes > writtenElems * sizeof(ElemT))
                                    ? (ubRowBytes - writtenElems * sizeof(ElemT)) : 0ULL;
    const uint64_t ubGapBlocks = ubGapBytes >> 5;
    if ((leftPad == 0U) && (rightPad == 0U) && IsAligned32Ptr(srcPtr) &&
        ((inRowBytes & 31ULL) == 0ULL) && ((ubGapBytes & 31ULL) == 0ULL) &&
        ((inRowBytes >> 5) <= MAX_DATACOPY_BLOCKS) && (ubGapBlocks <= MAX_DATACOPY_BLOCKS) &&
        (rows <= MAX_PAD_BLOCK_COUNT) && ((inRowBytes * rows) <= MAX_U32_VAL)) {
        GlobalTensor<int8_t> srcGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(srcPtr), static_cast<uint32_t>(inRowBytes * rows));
        DataCopyParams p{static_cast<uint16_t>(rows), static_cast<uint16_t>(inRowBytes >> 5), 0U,
                         static_cast<uint16_t>(ubGapBlocks)};
        DataCopy(localBuf.template ReinterpretCast<int8_t>(), srcGm, p);
        return;
    }
    using CopyT = typename CopyUnitTrait<sizeof(ElemT)>::Type;
    const bool needPad = (leftPad != 0U) || (rightPad != 0U);
    DataCopyPadExtParams<CopyT> padParams{needPad, static_cast<uint8_t>(leftPad),
                                          static_cast<uint8_t>(rightPad), static_cast<CopyT>(0)};
    LocalTensor<CopyT> dstVec = localBuf.template ReinterpretCast<CopyT>();
    if (rows == 1U || inRowBytes > MAX_U32_VAL) {
        for (uint32_t r = 0U; r < rows; ++r) {
            GlobalTensor<CopyT> srcGm;
            srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ CopyT*>(srcPtr + static_cast<uint64_t>(r) * inRowBytes),
                                  static_cast<uint32_t>(inW));
            DataCopyExtParams ext{1U, static_cast<uint32_t>(inRowBytes), 0U, 0U, 0U};
            DataCopyPad(dstVec[static_cast<uint64_t>(r) * ubRowElems], srcGm, ext, padParams);
        }
        return;
    }
    const uint64_t maxRowsBySpan = MAX_U32_VAL / inRowBytes;
    const uint32_t maxChunk = (maxRowsBySpan < MAX_PAD_BLOCK_COUNT)
                                  ? static_cast<uint32_t>(maxRowsBySpan) : MAX_PAD_BLOCK_COUNT;
    uint32_t doneRows = 0U;
    while (doneRows < rows) {
        const uint32_t rem = rows - doneRows;
        const uint32_t chunkRows = (rem > maxChunk) ? maxChunk : rem;
        GlobalTensor<CopyT> srcGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ CopyT*>(srcPtr + static_cast<uint64_t>(doneRows) * inRowBytes),
                              static_cast<uint32_t>(static_cast<uint64_t>(chunkRows) * inW));
        DataCopyExtParams ext{static_cast<uint16_t>(chunkRows), static_cast<uint32_t>(inRowBytes),
                              0U, static_cast<uint32_t>(ubGapBlocks), 0U};
        DataCopyPad(dstVec[static_cast<uint64_t>(doneRows) * ubRowElems], srcGm, ext, padParams);
        doneRows += chunkRows;
    }
}

__aicore__ inline void CopyUbToGmStrided(
    __gm__ uint8_t* dstPtr, uint32_t rows, uint64_t outRowBytes, uint64_t ubRowBytes,
    const LocalTensor<int8_t>& localBufAtLf)
{
    if (rows == 0U || outRowBytes == 0ULL) { return; }
    const uint64_t align32Out = AlignUp32(outRowBytes);
    const uint64_t ubGapCopy = (ubRowBytes > outRowBytes) ? (ubRowBytes - outRowBytes) : 0ULL;
    const uint64_t ubGapPad = (ubRowBytes > align32Out) ? (ubRowBytes - align32Out) : 0ULL;
    if (IsAligned32Ptr(dstPtr) && ((outRowBytes & 31ULL) == 0ULL) && ((ubGapCopy & 31ULL) == 0ULL) &&
        ((outRowBytes >> 5) <= MAX_DATACOPY_BLOCKS) && ((ubGapCopy >> 5) <= MAX_DATACOPY_BLOCKS) &&
        (rows <= MAX_PAD_BLOCK_COUNT) && ((outRowBytes * rows) <= MAX_U32_VAL)) {
        GlobalTensor<int8_t> dstGm;
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstPtr), static_cast<uint32_t>(outRowBytes * rows));
        DataCopyParams p{static_cast<uint16_t>(rows), static_cast<uint16_t>(outRowBytes >> 5),
                         static_cast<uint16_t>(ubGapCopy >> 5), 0U};
        DataCopy(dstGm, localBufAtLf, p);
        return;
    }
    const uint32_t ubGapPadBlocks = static_cast<uint32_t>(ubGapPad >> 5);
    if (rows == 1U || outRowBytes > MAX_U32_VAL) {
        for (uint32_t r = 0U; r < rows; ++r) {
            GlobalTensor<int8_t> dstGm;
            dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstPtr + static_cast<uint64_t>(r) * outRowBytes),
                                  static_cast<uint32_t>(outRowBytes));
            DataCopyExtParams ext{1U, static_cast<uint32_t>(outRowBytes), 0U, 0U, 0U};
            DataCopyPad(dstGm, localBufAtLf[static_cast<uint64_t>(r) * ubRowBytes], ext);
        }
        return;
    }
    const uint64_t maxRowsBySpan = MAX_U32_VAL / outRowBytes;
    const uint32_t maxChunk = (maxRowsBySpan < MAX_PAD_BLOCK_COUNT)
                                  ? static_cast<uint32_t>(maxRowsBySpan) : MAX_PAD_BLOCK_COUNT;
    uint32_t doneRows = 0U;
    while (doneRows < rows) {
        const uint32_t rem = rows - doneRows;
        const uint32_t chunkRows = (rem > maxChunk) ? maxChunk : rem;
        GlobalTensor<int8_t> dstGm;
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstPtr + static_cast<uint64_t>(doneRows) * outRowBytes),
                              static_cast<uint32_t>(chunkRows * outRowBytes));
        DataCopyExtParams ext{static_cast<uint16_t>(chunkRows), static_cast<uint32_t>(outRowBytes),
                              ubGapPadBlocks, 0U, 0U};
        DataCopyPad(dstGm, localBufAtLf[static_cast<uint64_t>(doneRows) * ubRowBytes], ext);
        doneRows += chunkRows;
    }
}

__aicore__ inline void ReadOneAxisPad( const LocalTensor<int32_t>& p32, const LocalTensor<int64_t>& p64,
    uint32_t rawD, uint32_t rawRank, uint32_t pBytes, uint32_t contig, int32_t& fOut, int32_t& bOut)
{
    if (rawD == 0xFFU || rawD >= rawRank) {
        fOut = 0;
        bOut = 0;
        return;
    }
    const uint32_t fIdx = (contig != 0U) ? (rawD * 2U) : rawD;
    const uint32_t bIdx = (contig != 0U) ? (rawD * 2U + 1U) : (rawD + rawRank);
    fOut = static_cast<int32_t>((pBytes == 4U) ? static_cast<int64_t>(p32.GetValue(fIdx)) : p64.GetValue(fIdx));
    bOut = static_cast<int32_t>((pBytes == 4U) ? static_cast<int64_t>(p32.GetValue(bIdx)) : p64.GetValue(bIdx));
}

__aicore__ inline void IssueReadPaddings(
    GM_ADDR paddings, const PadV3GradTilingData* tiling, LocalTensor<int8_t>& padUb)
{
    if (tiling->hasHostPaddings != 0U) { return; }
    const uint32_t totalPadBytes = tiling->rawRank * 2U * tiling->paddingsElemBytes;
    GlobalTensor<int8_t> pGm;
    pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(paddings), totalPadBytes);
    DataCopyExtParams pExt{1U, totalPadBytes, 0U, 0U, 0U};
    DataCopyPadExtParams<int8_t> padNone{false, 0U, 0U, 0};
    DataCopyPad(padUb, pGm, pExt, padNone);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
}

__aicore__ inline bool CheckSinglePeriodAxis( int32_t f, int32_t b, uint32_t inN, uint32_t outN, uint32_t padMode)
{
    if (f < 0 || b < 0 || static_cast<uint32_t>(f + b) != (inN - outN)) { return false; }
    const int32_t o = static_cast<int32_t>(outN);
    return (padMode == PAD_MODE_REFLECT) ? (f < o && b < o) : (f <= o && b <= o);
}

__aicore__ inline bool FinishRead2DPaddings( const PadV3GradTilingData* tiling, LocalTensor<int8_t>& padUb,
    uint32_t inH, uint32_t outH, uint32_t inW, uint32_t outW, int32_t& fH, int32_t& bH, int32_t& fW, int32_t& bW)
{
    const uint32_t rank = tiling->rank;
    const uint32_t padMode = tiling->padMode;
    if (tiling->hasHostPaddings != 0U) {
        fH = tiling->padFront[rank - 2U];
        bH = tiling->padBack[rank - 2U];
        fW = tiling->padFront[rank - 1U];
        bW = tiling->padBack[rank - 1U];
        return true;
    }
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
    const uint32_t r = tiling->rawRank;
    const uint32_t pBytes = tiling->paddingsElemBytes;
    LocalTensor<int32_t> p32 = padUb.ReinterpretCast<int32_t>();
    LocalTensor<int64_t> p64 = padUb.ReinterpretCast<int64_t>();
    ReadOneAxisPad(p32, p64, static_cast<uint32_t>(tiling->compRawDim[rank - 2U]), r, pBytes, tiling->paddingsContiguous, fH, bH);
    ReadOneAxisPad(p32, p64, static_cast<uint32_t>(tiling->compRawDim[rank - 1U]), r, pBytes, tiling->paddingsContiguous, fW, bW);
    return CheckSinglePeriodAxis(fH, bH, inH, outH, padMode) &&
           CheckSinglePeriodAxis(fW, bW, inW, outW, padMode);
}

__aicore__ inline bool FinishRead3DPaddings( const PadV3GradTilingData* tiling, LocalTensor<int8_t>& padUb,
    uint32_t inD, uint32_t outD, uint32_t inH, uint32_t outH, uint32_t inW, uint32_t outW,
    int32_t& fD, int32_t& bD, int32_t& fH, int32_t& bH, int32_t& fW, int32_t& bW)
{
    const uint32_t rank = tiling->rank;
    const uint32_t padMode = tiling->padMode;
    if (tiling->hasHostPaddings != 0U) {
        fD = tiling->padFront[rank - 3U];
        bD = tiling->padBack[rank - 3U];
        fH = tiling->padFront[rank - 2U];
        bH = tiling->padBack[rank - 2U];
        fW = tiling->padFront[rank - 1U];
        bW = tiling->padBack[rank - 1U];
        return true;
    }
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
    const uint32_t r = tiling->rawRank;
    const uint32_t pBytes = tiling->paddingsElemBytes;
    LocalTensor<int32_t> p32 = padUb.ReinterpretCast<int32_t>();
    LocalTensor<int64_t> p64 = padUb.ReinterpretCast<int64_t>();
    ReadOneAxisPad(p32, p64, static_cast<uint32_t>(tiling->compRawDim[rank - 3U]), r, pBytes, tiling->paddingsContiguous, fD, bD);
    ReadOneAxisPad(p32, p64, static_cast<uint32_t>(tiling->compRawDim[rank - 2U]), r, pBytes, tiling->paddingsContiguous, fH, bH);
    ReadOneAxisPad(p32, p64, static_cast<uint32_t>(tiling->compRawDim[rank - 1U]), r, pBytes, tiling->paddingsContiguous, fW, bW);
    return CheckSinglePeriodAxis(fD, bD, inD, outD, padMode) &&
           CheckSinglePeriodAxis(fH, bH, inH, outH, padMode) &&
           CheckSinglePeriodAxis(fW, bW, inW, outW, padMode);
}

template <typename ElemT>
__aicore__ inline void DuplicateChunked(const LocalTensor<ElemT>& dst, ElemT val, uint64_t count)
{
    uint64_t done = 0ULL;
    while (done < count) {
        const uint32_t cur = ((count - done) > 8192ULL) ? 8192U : static_cast<uint32_t>(count - done);
        Duplicate(dst[done], val, static_cast<int32_t>(cur));
        done += cur;
    }
}

template <typename ElemT>
__aicore__ inline void DuplicateZero(const LocalTensor<ElemT>& dst, uint64_t count)
{
    if constexpr (sizeof(ElemT) == 4U) {
        DuplicateChunked<float>(dst.template ReinterpretCast<float>(), 0.0f, count);
    } else { DuplicateChunked<uint16_t>(dst.template ReinterpretCast<uint16_t>(), 0U, count); }
}

template <typename ElemT>
__aicore__ inline void GatherChunked( const LocalTensor<ElemT>& dst, const LocalTensor<ElemT>& src,
    const LocalTensor<uint32_t>& srcOffset, uint32_t count)
{
    uint32_t done = 0U;
    while (done < count) {
        const uint32_t cur = ((count - done) > 8192U) ? 8192U : (count - done);
        Gather(dst[done], src, srcOffset[done], 0U, cur);
        done += cur;
    }
}

template <typename ElemT>
__aicore__ inline void GatherRawBytesAsVec( const LocalTensor<ElemT>& dst, const LocalTensor<ElemT>& src,
    const LocalTensor<uint32_t>& srcOffset, uint32_t count)
{
    if constexpr (sizeof(ElemT) == 4U) {
        GatherChunked<float>(dst.template ReinterpretCast<float>(), src.template ReinterpretCast<float>(), srcOffset, count);
    } else {
        GatherChunked<uint16_t>(dst.template ReinterpretCast<uint16_t>(), src.template ReinterpretCast<uint16_t>(), srcOffset, count);
    }
}

template <typename ElemT>
__aicore__ inline void AddChunked( const LocalTensor<ElemT>& dst, const LocalTensor<ElemT>& src0,
    const LocalTensor<ElemT>& src1, uint64_t count)
{
    uint64_t done = 0ULL;
    while (done < count) {
        const uint32_t cur = ((count - done) > 8192ULL) ? 8192U : static_cast<uint32_t>(count - done);
        Add(dst[done], src0[done], src1[done], static_cast<int32_t>(cur));
        done += cur;
    }
}

template <typename T>
__aicore__ inline void CastF32ToTChunked( const LocalTensor<T>& dst, const LocalTensor<float>& src, uint64_t count)
{
    uint64_t done = 0ULL;
    while (done < count) {
        const uint32_t cur = ((count - done) > 8192ULL) ? 8192U : static_cast<uint32_t>(count - done);
        Cast(dst[done], src[done], RoundMode::CAST_RINT, static_cast<int32_t>(cur));
        done += cur;
    }
}

template <typename T>
__aicore__ inline void CastTToF32Chunked( const LocalTensor<float>& dst, const LocalTensor<T>& src, uint64_t count)
{
    uint64_t done = 0ULL;
    while (done < count) {
        const uint32_t cur = ((count - done) > 8192ULL) ? 8192U : static_cast<uint32_t>(count - done);
        Cast(dst[done], src[done], RoundMode::CAST_NONE, static_cast<int32_t>(cur));
        done += cur;
    }
}

template <typename T>
__aicore__ inline float ReadScalarAsF32(const LocalTensor<T>& buf, uint32_t idx)
{
    if constexpr (IsNativeVecAccumType<T>::value) {
        return static_cast<float>(buf.GetValue(idx));
    } else {
        const uint16_t b = buf.template ReinterpretCast<uint16_t>().GetValue(idx);
        union { uint32_t u; float f; } cvt;
        cvt.u = static_cast<uint32_t>(b) << 16;
        return cvt.f;
    }
}

template <typename T>
__aicore__ inline void WriteScalarFromF32(const LocalTensor<T>& buf, uint32_t idx, float val)
{
    if constexpr (IsNativeVecAccumType<T>::value) {
        buf.SetValue(idx, static_cast<T>(val));
    } else {
        union { float f; uint32_t u; } cvt;
        cvt.f = val;
        const uint32_t roundBit = (cvt.u >> 16) & 1U;
        const uint16_t outBits = static_cast<uint16_t>((cvt.u + 0x7FFFU + roundBit) >> 16);
        buf.template ReinterpretCast<uint16_t>().SetValue(idx, outBits);
    }
}

__aicore__ inline int64_t ScanMonotonicSeg( int64_t j, int64_t jEnd, int64_t n, int64_t fW, uint32_t padMode,
    int64_t& segYMin, int64_t& segYMax)
{
    const int64_t y0 = Map1D(j, n, fW, padMode);
    segYMin = y0;
    segYMax = y0;
    int32_t segDir = 0;
    ++j;
    while (j < jEnd) {
        const int64_t yn = Map1D(j, n, fW, padMode);
        if ((segDir == 0 && (yn == segYMax + 1 || yn == segYMin - 1)) ||
            (segDir == 1 && yn == segYMax + 1) ||
            (segDir == -1 && yn == segYMin - 1)) {
            if (yn == segYMax + 1) { segDir = 1; segYMax = yn; }
            else { segDir = -1; segYMin = yn; }
            ++j;
            continue;
        }
        break;
    }
    return j;
}

__aicore__ inline bool BuildFoldSegments( int64_t jBegin, int64_t jEnd, int64_t n, int64_t fW, uint32_t leftPad,
    uint64_t alignElems, uint32_t padMode, uint32_t elemBytes, uint32_t maxSegs,
    uint32_t sentinelByteOff, uint64_t foldIdxCapElems,
    const LocalTensor<uint32_t>& foldIdx, FoldSeg* segs, uint32_t& numSegs, uint64_t& usedIdx, bool writeIdx = true)
{
    const uint32_t alignMask = static_cast<uint32_t>(alignElems) - 1U;
    int64_t j = jBegin;
    while (j < jEnd) {
        if (numSegs >= maxSegs) { return false; }
        const int64_t segStartJ = j;
        int64_t segYMin = 0;
        int64_t segYMax = 0;
        j = ScanMonotonicSeg(j, jEnd, n, fW, padMode, segYMin, segYMax);
        const uint32_t yAlign = static_cast<uint32_t>(segYMin) & ~alignMask;
        const uint32_t vecLen = static_cast<uint32_t>(
            AlignUp(static_cast<uint64_t>(segYMax - static_cast<int64_t>(yAlign) + 1), alignElems));
        if (writeIdx) {
            if (usedIdx + vecLen > foldIdxCapElems) { return false; }
            for (uint32_t k = 0U; k < vecLen; ++k) {
                foldIdx.SetValue(static_cast<uint32_t>(usedIdx + k), sentinelByteOff);
            }
            for (int64_t jj = segStartJ; jj < j; ++jj) {
                const uint32_t y = static_cast<uint32_t>(Map1D(jj, n, fW, padMode));
                foldIdx.SetValue( static_cast<uint32_t>(usedIdx + (y - yAlign)),
                    static_cast<uint32_t>((static_cast<int64_t>(leftPad) + jj) * static_cast<int64_t>(elemBytes)));
            }
        }
        segs[numSegs++] = FoldSeg{static_cast<uint32_t>(usedIdx), yAlign, vecLen, segStartJ, j};
        usedIdx += vecLen;
    }
    return true;
}

template <typename T>
__aicore__ inline void EdgeScalarSideFold( const LocalTensor<T>& curSlot, uint32_t curRows, uint64_t slotRowElems,
    uint32_t dstIdx, uint32_t srcStart, int64_t count)
{
    SetFlag<HardEvent::V_S>(EVENT_ID4);
    WaitFlag<HardEvent::V_S>(EVENT_ID4);
    for (uint32_t i = 0U; i < curRows; ++i) {
        LocalTensor<T> inRow = curSlot[static_cast<uint64_t>(i) * slotRowElems];
        float sumVal = ReadScalarAsF32(inRow, dstIdx);
        for (int64_t k = 0; k < count; ++k) { sumVal += ReadScalarAsF32(inRow, srcStart + static_cast<uint32_t>(k)); }
        WriteScalarFromF32(inRow, dstIdx, sumVal);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID5);
    WaitFlag<HardEvent::S_V>(EVENT_ID5);
}

__aicore__ inline void ScalarFoldF32Borders( const LocalTensor<float>& inRow, const LocalTensor<float>& outRow,
    int64_t fW, int64_t n, int64_t dLen, uint32_t padMode)
{
    for (int64_t j = 0; j < fW; ++j) {
        const uint32_t y = static_cast<uint32_t>(Map1D(j, n, fW, padMode));
        outRow.SetValue(y, outRow.GetValue(y) + inRow.GetValue(static_cast<uint32_t>(j)));
    }
    for (int64_t j = fW + n; j < dLen; ++j) {
        const uint32_t y = static_cast<uint32_t>(Map1D(j, n, fW, padMode));
        outRow.SetValue(y, outRow.GetValue(y) + inRow.GetValue(static_cast<uint32_t>(j)));
    }
}

template <typename T>
__aicore__ inline void InitPackedStageBIdx(
    const LocalTensor<uint32_t>& foldIdx0, const LocalTensor<uint32_t>& foldIdx1,
    const FoldSeg* segs, uint32_t numSegs, uint32_t packRows, uint64_t slotRowElems,
    int64_t n, int64_t fW, uint32_t padMode, uint32_t leftPad, uint32_t sentinelByteOff)
{
    const uint32_t totalPackElems = packRows * static_cast<uint32_t>(slotRowElems);
    for (uint32_t s = 0U; s < numSegs; ++s) {
        LocalTensor<uint32_t> fIdx = (s == 0U) ? foldIdx0 : foldIdx1;
        for (uint32_t k = 0U; k < totalPackElems; ++k) { fIdx.SetValue(k, sentinelByteOff); }
        for (int64_t jj = segs[s].jBegin; jj < segs[s].jEnd; ++jj) {
            const uint32_t y = static_cast<uint32_t>(Map1D(jj, n, fW, padMode));
            const uint64_t relElem = static_cast<uint64_t>(static_cast<int64_t>(leftPad) + jj);
            for (uint32_t k = 0U; k < packRows; ++k) {
                fIdx.SetValue( k * static_cast<uint32_t>(slotRowElems) + y,
                    static_cast<uint32_t>((static_cast<uint64_t>(k) * slotRowElems + relElem) * sizeof(T)));
            }
        }
    }
}

template <typename T>
__aicore__ inline void InitPackOutIdx( const LocalTensor<uint32_t>& packOutIdx, uint32_t packOutCapRows,
    uint32_t outW32, uint64_t slotRowBytes, uint32_t lf, uint64_t alignElems)
{
    const uint32_t slotBytes32 = static_cast<uint32_t>(slotRowBytes);
    const uint32_t lfBytes32 = lf * static_cast<uint32_t>(sizeof(T));
    const uint32_t totalPack = packOutCapRows * outW32;
    const uint32_t totalPackAligned = static_cast<uint32_t>(AlignUp(totalPack, alignElems));
    for (uint32_t k = 0U; k < packOutCapRows; ++k) {
        const uint32_t rowByteOff = k * slotBytes32 + lfBytes32;
        const uint32_t dstOff = k * outW32;
        for (uint32_t j = 0U; j < outW32; ++j) {
            packOutIdx.SetValue(dstOff + j, rowByteOff + j * static_cast<uint32_t>(sizeof(T)));
        }
    }
    for (uint32_t p = totalPack; p < totalPackAligned; ++p) { packOutIdx.SetValue(p, 0U); }
}

template <typename T>
__aicore__ inline void EdgeWholeFoldInPlace( const LocalTensor<T>& curSlot, const LocalTensor<float>& workF32,
    uint32_t curRows, uint64_t slotRowElems, uint64_t slotRowBytes, uint64_t outW,
    uint32_t lf, int64_t fW, int64_t bW, uint32_t wholeMaxRows,
    uint32_t lF32Stride, uint32_t rF32Stride, uint32_t bAlignElem, uint32_t bOffInBlk, bool useWholeL, bool useWholeR)
{
    if constexpr (IsNativeVecAccumType<T>::value) {
        const uint64_t slotRowBlocks = slotRowBytes >> 5;
        const uint32_t tailIdx = lf + static_cast<uint32_t>(outW) - 1U;
        LocalTensor<float> lSumBuf = workF32;
        LocalTensor<float> rSumBuf = workF32[(sizeof(T) == 4U) ? 128U : 64U];
        LocalTensor<float> lF32Base = workF32[128U];
        LocalTensor<float> rF32Base = workF32[128U + wholeMaxRows * lF32Stride];
        uint64_t rMask[2] = {0ULL, 0ULL};
        for (uint32_t bi = 0U; useWholeR && bOffInBlk != 0U && bi < static_cast<uint32_t>(bW); ++bi) {
            rMask[0] |= (1ULL << (bOffInBlk + bi));
        }
        UnaryRepeatParams castLParams{1, 1, static_cast<uint8_t>(lF32Stride >> 3), static_cast<uint8_t>(slotRowBlocks)};
        UnaryRepeatParams castRParams{1, 1, static_cast<uint8_t>(rF32Stride >> 3), static_cast<uint8_t>(slotRowBlocks)};
        PipeBarrier<PIPE_V>();
        uint32_t iChunk = 0U;
        while (iChunk < curRows) {
            const uint32_t kRows = ((curRows - iChunk) > wholeMaxRows) ? wholeMaxRows : (curRows - iChunk);
            LocalTensor<T> chunkSlotT = curSlot[static_cast<uint64_t>(iChunk) * slotRowElems];
            if constexpr (IsSameType<T, float>::value) {
                if (useWholeL) {
                    WholeReduceSum<float>(lSumBuf, chunkSlotT, static_cast<int32_t>(lf),
                                          static_cast<int32_t>(kRows), 1, 1, static_cast<int32_t>(slotRowBlocks));
                }
                if (useWholeR) {
                    if (bOffInBlk == 0U) {
                        WholeReduceSum<float>(rSumBuf, chunkSlotT[bAlignElem], static_cast<int32_t>(bW),
                                              static_cast<int32_t>(kRows), 1, 1, static_cast<int32_t>(slotRowBlocks));
                    } else {
                        WholeReduceSum<float>(rSumBuf, chunkSlotT[bAlignElem], rMask,
                                              static_cast<int32_t>(kRows), 1, 1, static_cast<int32_t>(slotRowBlocks));
                    }
                }
            } else {
                if (useWholeL) {
                    Cast(lF32Base, chunkSlotT, RoundMode::CAST_NONE, static_cast<uint64_t>(lf),
                         static_cast<uint8_t>(kRows), castLParams);
                }
                if (useWholeR) {
                    if (bOffInBlk == 0U) {
                        Cast(rF32Base, chunkSlotT[bAlignElem], RoundMode::CAST_NONE, static_cast<uint64_t>(bW),
                             static_cast<uint8_t>(kRows), castRParams);
                    } else {
                        Cast(rF32Base, chunkSlotT[bAlignElem], RoundMode::CAST_NONE, rMask,
                             static_cast<uint8_t>(kRows), castRParams);
                    }
                }
                PipeBarrier<PIPE_V>();
                if (useWholeL) {
                    WholeReduceSum<float>(lSumBuf, lF32Base, static_cast<int32_t>(lf),
                                          static_cast<int32_t>(kRows), 1, 1, static_cast<int32_t>(lF32Stride >> 3));
                }
                if (useWholeR) {
                    if (bOffInBlk == 0U) {
                        WholeReduceSum<float>(rSumBuf, rF32Base, static_cast<int32_t>(bW),
                                              static_cast<int32_t>(kRows), 1, 1, static_cast<int32_t>(rF32Stride >> 3));
                    } else {
                        WholeReduceSum<float>(rSumBuf, rF32Base, rMask,
                                              static_cast<int32_t>(kRows), 1, 1, static_cast<int32_t>(rF32Stride >> 3));
                    }
                }
            }
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            for (uint32_t k = 0U; k < kRows; ++k) {
                const uint32_t rowBase = static_cast<uint32_t>(static_cast<uint64_t>(iChunk + k) * slotRowElems);
                if (useWholeL) {
                    WriteScalarFromF32(curSlot, rowBase + lf, ReadScalarAsF32(curSlot, rowBase + lf) + lSumBuf.GetValue(k));
                }
                if (useWholeR) {
                    WriteScalarFromF32(curSlot, rowBase + tailIdx, ReadScalarAsF32(curSlot, rowBase + tailIdx) + rSumBuf.GetValue(k));
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID5);
            WaitFlag<HardEvent::S_V>(EVENT_ID5);
            iChunk += kRows;
        }
        ResetMask();
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline void FoldVecSegmentsInPlace(
    const LocalTensor<T>& curSlot, const LocalTensor<T>& workT, const LocalTensor<float>& workF32,
    const LocalTensor<uint32_t>& foldIdx0, const LocalTensor<uint32_t>& foldIdx1,
    const FoldSeg* segs, uint32_t numSegs, uint32_t curRows, uint64_t slotRowElems,
    uint32_t lf, uint32_t leftPad, uint32_t packRows, uint32_t outWAlign,
    uint64_t workCapElems, uint64_t workCapF32, uint64_t outW, int64_t fW, uint32_t padMode, bool usePackedStageB)
{
    if constexpr (IsNativeVecAccumType<T>::value) {
        if (usePackedStageB) {
            for (uint32_t i = 0U; i < curRows; i += packRows) {
                const uint32_t kRows = ((curRows - i) > packRows) ? packRows : (curRows - i);
                const uint32_t packElems = (kRows - 1U) * static_cast<uint32_t>(slotRowElems) + outWAlign;
                LocalTensor<T> inBase = curSlot[static_cast<uint64_t>(i) * slotRowElems];
                for (uint32_t sIdx = 0U; sIdx < numSegs; ++sIdx) {
                    GatherChunked<T>(workT, inBase, (sIdx == 0U) ? foldIdx0 : foldIdx1, packElems);
                    PipeBarrier<PIPE_V>();
                    AddChunked<T>(inBase[lf], inBase[lf], workT, packElems);
                    PipeBarrier<PIPE_V>();
                }
            }
            return;
        }
        uint32_t maxVecLen = 1U;
        for (uint32_t sIdx = 0U; sIdx < numSegs; ++sIdx) {
            if (segs[sIdx].vecLen > maxVecLen) { maxVecLen = segs[sIdx].vecLen; }
        }
        const uint32_t stageRows = (workCapElems >= maxVecLen) ? static_cast<uint32_t>(workCapElems / maxVecLen) : 1U;
        for (uint32_t i = 0U; i < curRows; i += stageRows) {
            const uint32_t kRows = ((curRows - i) > stageRows) ? stageRows : (curRows - i);
            for (uint32_t sIdx = 0U; sIdx < numSegs; ++sIdx) {
                const uint32_t vLen = segs[sIdx].vecLen, idxOff = segs[sIdx].idxOff, dstCol = lf + segs[sIdx].yAlign;
                for (uint32_t k = 0U; k < kRows; ++k) {
                    GatherChunked<T>(workT[k * vLen], curSlot[static_cast<uint64_t>(i + k) * slotRowElems], foldIdx0[idxOff], vLen);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t k = 0U; k < kRows; ++k) {
                    LocalTensor<T> inRow = curSlot[static_cast<uint64_t>(i + k) * slotRowElems];
                    AddChunked<T>(inRow[dstCol], inRow[dstCol], workT[k * vLen], vLen);
                }
                PipeBarrier<PIPE_V>();
            }
        }
    } else {
        for (uint32_t sIdx = 0U; sIdx < numSegs; ++sIdx) {
            const uint32_t vLen = segs[sIdx].vecLen, idxOff = segs[sIdx].idxOff, dstCol = lf + segs[sIdx].yAlign;
            const uint32_t gHalfF32 = static_cast<uint32_t>(AlignUp(vLen, 16ULL) / 2ULL);
            const uint32_t perRowF32 = vLen * 2U + gHalfF32;
            const uint32_t stageRows = (workCapF32 >= perRowF32) ? static_cast<uint32_t>(workCapF32 / perRowF32) : 0U;
            if (stageRows > 0U) {
                for (uint32_t i = 0U; i < curRows; i += stageRows) {
                    const uint32_t kRows = ((curRows - i) > stageRows) ? stageRows : (curRows - i);
                    LocalTensor<float> srcF32Base = workF32, padF32Base = workF32[kRows * vLen];
                    LocalTensor<uint16_t> gU16Base = workF32[kRows * vLen * 2U].template ReinterpretCast<uint16_t>();
                    for (uint32_t k = 0U; k < kRows; ++k) {
                        LocalTensor<T> inRow = curSlot[static_cast<uint64_t>(i + k) * slotRowElems];
                        GatherChunked<uint16_t>(gU16Base[k * vLen], inRow.template ReinterpretCast<uint16_t>(), foldIdx0[idxOff], vLen);
                        Cast(srcF32Base[k * vLen], inRow[dstCol], RoundMode::CAST_NONE, static_cast<int32_t>(vLen));
                    }
                    PipeBarrier<PIPE_V>();
                    for (uint32_t k = 0U; k < kRows; ++k) {
                        Cast(padF32Base[k * vLen], gU16Base[k * vLen].template ReinterpretCast<T>(), RoundMode::CAST_NONE, static_cast<int32_t>(vLen));
                    }
                    PipeBarrier<PIPE_V>();
                    AddChunked<float>(srcF32Base, srcF32Base, padF32Base, static_cast<uint64_t>(kRows) * vLen);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t k = 0U; k < kRows; ++k) {
                        Cast(curSlot[static_cast<uint64_t>(i + k) * slotRowElems + dstCol], srcF32Base[k * vLen], RoundMode::CAST_RINT, static_cast<int32_t>(vLen));
                    }
                    PipeBarrier<PIPE_V>();
                }
            } else {
                SetFlag<HardEvent::V_S>(EVENT_ID4); WaitFlag<HardEvent::V_S>(EVENT_ID4);
                const int64_t n = static_cast<int64_t>(outW);
                for (uint32_t i = 0U; i < curRows; ++i) {
                    LocalTensor<T> inRow = curSlot[static_cast<uint64_t>(i) * slotRowElems];
                    for (int64_t jj = segs[sIdx].jBegin; jj < segs[sIdx].jEnd; ++jj) {
                        const uint32_t dstOff = lf + static_cast<uint32_t>(Map1D(jj, n, fW, padMode));
                        WriteScalarFromF32(inRow, dstOff, ReadScalarAsF32(inRow, dstOff) + ReadScalarAsF32(inRow, leftPad + static_cast<uint32_t>(jj)));
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
            }
        }
    }
}

template <typename T>
__aicore__ inline void ScalarFoldInPlace( const LocalTensor<T>& curSlot, const LocalTensor<float>& workF32,
    uint32_t curRows, uint64_t slotRowElems, uint64_t inW, uint64_t outW,
    int64_t fW, uint32_t padMode, uint32_t leftPad, uint32_t lf, bool canInPlace)
{
    SetFlag<HardEvent::V_S>(EVENT_ID4);
    WaitFlag<HardEvent::V_S>(EVENT_ID4);
    const int64_t n = static_cast<int64_t>(outW);
    const int64_t dLen = static_cast<int64_t>(inW);
    for (uint32_t i = 0U; i < curRows; ++i) {
        LocalTensor<T> inRow = curSlot[static_cast<uint64_t>(i) * slotRowElems];
        if (canInPlace) {
            for (int64_t j = 0; j < fW; ++j) {
                const uint32_t dstOff = lf + static_cast<uint32_t>(Map1D(j, n, fW, padMode));
                WriteScalarFromF32(inRow, dstOff, ReadScalarAsF32(inRow, dstOff) + ReadScalarAsF32(inRow, leftPad + static_cast<uint32_t>(j)));
            }
            for (int64_t j = fW + n; j < dLen; ++j) {
                const uint32_t dstOff = lf + static_cast<uint32_t>(Map1D(j, n, fW, padMode));
                WriteScalarFromF32(inRow, dstOff, ReadScalarAsF32(inRow, dstOff) + ReadScalarAsF32(inRow, leftPad + static_cast<uint32_t>(j)));
            }
        } else {
            for (uint32_t o = 0U; o < outW; ++o) { workF32.SetValue(o, 0.0f); }
            for (int64_t j = 0; j < dLen; ++j) {
                const uint32_t dstOff = static_cast<uint32_t>(Map1D(j, n, fW, padMode));
                workF32.SetValue(dstOff, workF32.GetValue(dstOff) + ReadScalarAsF32(inRow, static_cast<uint32_t>(j)));
            }
            for (uint32_t o = 0U; o < outW; ++o) { WriteScalarFromF32(inRow, o, workF32.GetValue(o)); }
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID5);
    WaitFlag<HardEvent::S_V>(EVENT_ID5);
}

template <typename T>
__aicore__ inline void PackOutSlotRows(
    __gm__ uint8_t* yBytesPtr, const LocalTensor<T>& curSlot, const LocalTensor<T>& workT,
    const LocalTensor<uint32_t>& packOutIdx, uint64_t r, uint32_t curRows,
    uint32_t packOutCapRows, uint32_t rowsPerBatch, uint64_t slotRowElems, uint64_t slotRowBytes,
    uint64_t outW, uint64_t alignElems, uint32_t lf, event_t ev, bool& slotMte3Active)
{
    if (packOutCapRows > 0U && curRows >= 16U) {
        for (uint32_t doneOut = 0U; doneOut < curRows; doneOut += packOutCapRows) {
            const uint32_t cRows = ((curRows - doneOut) > packOutCapRows) ? packOutCapRows : (curRows - doneOut);
            const uint64_t endElems = static_cast<uint64_t>(cRows) * outW;
            const uint64_t alignGather = AlignUp(endElems, alignElems);
            const uint64_t extraRows = (alignGather - endElems + outW - 1ULL) / outW;
            if (cRows >= 16U && ((cRows == packOutCapRows) || (alignGather == endElems) || (doneOut + cRows + extraRows <= rowsPerBatch))) {
                GatherRawBytesAsVec<T>(workT, curSlot[static_cast<uint64_t>(doneOut) * slotRowElems], packOutIdx, static_cast<uint32_t>(alignGather));
                ResetMask();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
                CopyUbToGmBytes(yBytesPtr + (r + doneOut) * outW * sizeof(T), 1U, static_cast<uint64_t>(cRows) * outW * sizeof(T), 0ULL, workT.template ReinterpretCast<int8_t>());
                SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
            } else {
                SetFlag<HardEvent::V_MTE3>(ev);
                WaitFlag<HardEvent::V_MTE3>(ev);
                CopyUbToGmStrided(yBytesPtr + (r + doneOut) * outW * sizeof(T), cRows, outW * sizeof(T), slotRowBytes, curSlot[static_cast<uint64_t>(doneOut) * slotRowElems + lf].template ReinterpretCast<int8_t>());
                SetFlag<HardEvent::MTE3_MTE2>(ev);
                WaitFlag<HardEvent::MTE3_MTE2>(ev);
            }
        }
    } else {
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        CopyUbToGmStrided(yBytesPtr + r * outW * sizeof(T), curRows, outW * sizeof(T), slotRowBytes, curSlot[lf].template ReinterpretCast<int8_t>());
        SetFlag<HardEvent::MTE3_MTE2>(ev);
        slotMte3Active = true;
    }
}

__aicore__ inline void FlushPendingSliceWrite(PendingSliceWrite& pending, const LocalTensor<int8_t>* bufs)
{
    if (!pending.valid) { return; }
    const event_t prevEv23 = (pending.slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    const event_t prevEv32 = (pending.slot == 0U) ? EVENT_ID2 : EVENT_ID3;
    WaitFlag<HardEvent::MTE2_MTE3>(prevEv23);
    CopyUbToGmBytes(pending.dst, pending.rows, pending.rowBytes, pending.dstGapBytes, bufs[pending.slot]);
    SetFlag<HardEvent::MTE3_MTE2>(prevEv32);
}

__aicore__ inline void InitGeneralPackedStageBIdx(
    LocalTensor<uint32_t>& foldIdx, const FoldSeg* segs, uint32_t numSegs,
    uint32_t packRows, uint64_t inRowStride, uint64_t outRowStride, uint32_t outW,
    int64_t fW, uint32_t sentinelByteOff, uint32_t padMode)
{
    const uint32_t rowStrideBytes = static_cast<uint32_t>(inRowStride * 4ULL);
    const uint32_t outStrideU32 = static_cast<uint32_t>(outRowStride);
    const uint32_t packElems = packRows * outStrideU32;
    for (uint32_t k = 0U; k < packRows; ++k) {
        const uint32_t rowBaseByte = k * rowStrideBytes;
        const uint32_t dstOff = k * outStrideU32;
        for (uint32_t y = 0U; y < outW; ++y) { foldIdx.SetValue(dstOff + y, rowBaseByte + static_cast<uint32_t>((fW + y) * 4LL)); }
        for (uint32_t y = outW; y < outStrideU32; ++y) { foldIdx.SetValue(dstOff + y, sentinelByteOff); }
    }
    for (uint32_t s = 0U; s < numSegs; ++s) {
        const uint32_t segBase = (1U + s) * packElems;
        for (uint32_t k = 0U; k < packElems; ++k) { foldIdx.SetValue(segBase + k, sentinelByteOff); }
        for (int64_t jj = segs[s].jBegin; jj < segs[s].jEnd; ++jj) {
            const uint32_t y = static_cast<uint32_t>(Map1D(jj, static_cast<int64_t>(outW), fW, padMode));
            const uint32_t elemByte = static_cast<uint32_t>(jj * 4LL);
            for (uint32_t k = 0U; k < packRows; ++k) { foldIdx.SetValue(segBase + k * outStrideU32 + y, k * rowStrideBytes + elemByte); }
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID5);
    WaitFlag<HardEvent::S_V>(EVENT_ID5);
}

} // namespace PadCommon

template <typename T>
class PadV3GradBase {
protected:
    __aicore__ inline void CopyGmToUbElems( uint64_t gmElemOffset, uint32_t count, const LocalTensor<T>& localBuf) const
    {
        PadCommon::CopyGmToUbBytes(xBytesPtr_ + gmElemOffset * sizeof(T), 1U,
                                   static_cast<uint64_t>(count) * sizeof(T), 0ULL,
                                   localBuf.template ReinterpretCast<int8_t>());
    }

    __aicore__ inline void CopyUbToGmElems( uint64_t gmElemOffset, uint32_t count, const LocalTensor<T>& localBuf) const
    {
        PadCommon::CopyUbToGmBytes(yBytesPtr_ + gmElemOffset * sizeof(T), 1U,
                                   static_cast<uint64_t>(count) * sizeof(T), 0ULL,
                                   localBuf.template ReinterpretCast<int8_t>());
    }

    __aicore__ inline void LoadCompressedPaddingsFromGm(
        GM_ADDR paddings, const PadV3GradTilingData* tiling, TPipe* pipe, uint32_t rank,
        const uint64_t* inShape, const uint64_t* outShape, int64_t* padFront, int64_t* padBack) const
    {
        const uint32_t r = tiling->rawRank;
        const uint32_t pBytes = tiling->paddingsElemBytes;
        const uint64_t constTailScale = static_cast<uint64_t>(tiling->constTailScale);
        const uint32_t idxScale = (tiling->paddingsContiguous != 0U) ? 2U : 1U;

        TBuf<TPosition::VECCALC> padBuf;
        pipe->InitBuffer(padBuf, 256U);
        LocalTensor<int8_t> padUb = padBuf.Get<int8_t>();
        PadCommon::CopyGmToUbBytes(reinterpret_cast<__gm__ uint8_t*>(paddings), 1U,
                                   static_cast<uint64_t>(r) * 2ULL * static_cast<uint64_t>(pBytes), 0ULL, padUb);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);

        LocalTensor<int32_t> p32Ub = padUb.ReinterpretCast<int32_t>();
        LocalTensor<int64_t> p64Ub = padUb.ReinterpretCast<int64_t>();
        for (uint32_t c = 0U; c < rank; ++c) {
            const uint32_t rawD = static_cast<uint32_t>(tiling->compRawDim[c]);
            if (rawD == 0xFFU || rawD >= r) {
                padFront[c] = 0;
                padBack[c] = 0;
                continue;
            }
            int64_t pf = (pBytes == 4U)
                             ? static_cast<int64_t>(p32Ub.GetValue(rawD * idxScale))
                             : p64Ub.GetValue(rawD * idxScale);
            const uint64_t scale = (c + 1U == rank && constTailScale > 1ULL) ? constTailScale : 1ULL;
            const int64_t rawSum = static_cast<int64_t>(inShape[c] - outShape[c]) / static_cast<int64_t>(scale);
            if (pf < 0) { pf = 0; }
            if (pf > rawSum) { pf = rawSum; }
            padFront[c] = pf * static_cast<int64_t>(scale);
            padBack[c] = (rawSum - pf) * static_cast<int64_t>(scale);
        }
    }

    __aicore__ inline void ComputeStridesFromShape(uint32_t rank, const uint64_t* shape, uint64_t* stride) const
    {
        uint64_t s = 1ULL;
        for (int32_t d = static_cast<int32_t>(rank) - 1; d >= 0; --d) {
            stride[d] = s;
            s *= shape[d];
        }
    }

    __aicore__ inline void InitShapeAndPaddings(
        GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe,
        uint32_t rank, uint64_t* inShape, uint64_t* outShape, uint64_t* inStride,
        int64_t* padFront, int64_t* padBack, bool loadCompPad = true)
    {
        xBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(x);
        yBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(y);
        const uint32_t hasHostPaddings = tiling->hasHostPaddings;
        for (uint32_t d = 0U; d < rank; ++d) {
            inShape[d] = tiling->inShape[d];
            outShape[d] = tiling->outShape[d];
            if (hasHostPaddings != 0U) {
                padFront[d] = tiling->padFront[d];
                padBack[d] = tiling->padBack[d];
            }
        }
        ComputeStridesFromShape(rank, inShape, inStride);
        if (hasHostPaddings == 0U && loadCompPad) {
            LoadCompressedPaddingsFromGm(paddings, tiling, pipe, rank, inShape, outShape, padFront, padBack);
        }
    }

    __aicore__ inline bool LeftPadOverlapsRun(
        uint64_t yLast0, uint64_t runEnd, uint64_t outLen, int64_t f, uint32_t padMode) const
    {
        if (f <= 0 || padMode == PAD_MODE_CONSTANT) { return false; }
        if (outLen <= 1ULL || static_cast<uint64_t>(f) >= outLen) { return true; }
        const uint64_t fu = static_cast<uint64_t>(f);
        if (padMode == PAD_MODE_EDGE) { return (yLast0 == 0ULL); }
        if (padMode == PAD_MODE_REFLECT) { return (yLast0 <= fu) && (runEnd > 1ULL); }
        if (padMode == PAD_MODE_SYMMETRIC) { return (yLast0 < fu); }
        return (runEnd > outLen - fu);
    }

    __aicore__ inline bool RightPadOverlapsRun(
        uint64_t yLast0, uint64_t runEnd, uint64_t outLen, int64_t b, uint32_t padMode) const
    {
        if (b <= 0 || padMode == PAD_MODE_CONSTANT) { return false; }
        if (outLen <= 1ULL || static_cast<uint64_t>(b) >= outLen) { return true; }
        const uint64_t bu = static_cast<uint64_t>(b);
        if (padMode == PAD_MODE_EDGE) { return (runEnd == outLen); }
        if (padMode == PAD_MODE_REFLECT) { return (yLast0 <= outLen - 2ULL) && (runEnd > outLen - 1ULL - bu); }
        if (padMode == PAD_MODE_SYMMETRIC) { return (runEnd > outLen - bu); }
        return (yLast0 < bu);
    }

    __aicore__ inline void WriteUbRowsToRowAcc( uint32_t rowOffset, uint32_t count, const LocalTensor<T>& inReady,
        const LocalTensor<float>& rowAcc, uint64_t inW, uint64_t inReadyRowElems,
        uint64_t inRowStride, bool inWMultipleOf8) const
    {
        if (inReadyRowElems == inRowStride) {
            const uint64_t totalElems = static_cast<uint64_t>(count) * inRowStride;
            if constexpr (sizeof(T) == 4U) {
                DataCopy(rowAcc[rowOffset * inRowStride].template ReinterpretCast<int8_t>(),
                         inReady.template ReinterpretCast<int8_t>(), static_cast<uint32_t>(totalElems * 4ULL));
            } else { PadCommon::CastTToF32Chunked(rowAcc[rowOffset * inRowStride], inReady, totalElems); }
        } else {
            for (uint32_t i = 0U; i < count; ++i) {
                LocalTensor<T> srcRow = inReady[i * inReadyRowElems];
                LocalTensor<float> dstRow = rowAcc[(rowOffset + i) * inRowStride];
                if constexpr (sizeof(T) == 4U) {
                    if (inWMultipleOf8) {
                        DataCopy(dstRow.ReinterpretCast<int8_t>(), srcRow.template ReinterpretCast<int8_t>(),
                                 static_cast<uint32_t>(inW * 4ULL));
                    } else { Adds(dstRow, srcRow.template ReinterpretCast<float>(), 0.0f, static_cast<int32_t>(inW)); }
                } else { PadCommon::CastTToF32Chunked(dstRow, srcRow, inW); }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void AddUbRowToRowAcc( uint32_t dstRowIdx, const LocalTensor<T>& srcRow,
        const LocalTensor<float>& rowAcc, const LocalTensor<float>& workF32, uint64_t inW, uint64_t inRowStride) const
    {
        LocalTensor<float> dstRow = rowAcc[dstRowIdx * inRowStride];
        if constexpr (sizeof(T) == 4U) {
            PadCommon::AddChunked(dstRow, dstRow, srcRow.template ReinterpretCast<float>(), inW);
        } else {
            PadCommon::CastTToF32Chunked(workF32, srcRow, inW);
            PipeBarrier<PIPE_V>();
            PadCommon::AddChunked(dstRow, dstRow, workF32, inW);
        }
        PipeBarrier<PIPE_V>();
    }

    template <typename AccT>
    __aicore__ inline void RunStageABulkFoldBatchImpl(
        uint64_t r, uint32_t curRows, uint32_t rowsPerBatch, uint32_t outerDims, bool outerAllNoPad,
        uint64_t inW, uint64_t inReadyRowElems, uint64_t inRowStride, bool inWMultipleOf8,
        uint32_t padMode, const uint64_t* inShape, const uint64_t* outShape, const uint64_t* inStride,
        const int64_t* padFront, const int64_t* padBack, AxisSrcIter* iters, int64_t* yCoord,
        TQue<QuePosition::VECIN, 2>& inQueue, const LocalTensor<AccT>& rowAcc, const LocalTensor<float>& workF32) const
    {
        constexpr bool kAccIsHalf = IsSameType<AccT, half>::value;
        if (outerAllNoPad) {
            LocalTensor<T> inLocal = inQueue.AllocTensor<T>();
            PadCommon::CopyGmToUbBytes(xBytesPtr_ + r * inW * sizeof(T), curRows, inW * sizeof(T), 0ULL,
                                       inLocal.template ReinterpretCast<int8_t>());
            inQueue.EnQue(inLocal);
            LocalTensor<T> inReady = inQueue.DeQue<T>();
            if constexpr (kAccIsHalf) {
                DataCopy(rowAcc.template ReinterpretCast<int8_t>(), inReady.template ReinterpretCast<int8_t>(),
                         static_cast<uint32_t>(static_cast<uint64_t>(curRows) * inRowStride * 2ULL));
                PipeBarrier<PIPE_V>();
            } else {
                WriteUbRowsToRowAcc(0U, curRows, inReady, rowAcc, inW, inReadyRowElems, inRowStride, inWMultipleOf8);
            }
            inQueue.FreeTensor(inReady);
            return;
        }

        const uint32_t dLast = outerDims - 1U;
        const uint64_t outLenLast = outShape[dLast];
        const int64_t fLast = padFront[dLast];
        const int64_t bLast = padBack[dLast];
        const int64_t jRightBegin = fLast + static_cast<int64_t>(outLenLast);
        const int64_t jRightEnd = static_cast<int64_t>(inShape[dLast]);

        uint32_t offset = 0U;
        while (offset < curRows) {
            const uint64_t yLast0 = static_cast<uint64_t>(yCoord[dLast]);
            const uint64_t remInAxis = outLenLast - yLast0;
            const uint32_t runLen = ((curRows - offset) < remInAxis)
                                        ? (curRows - offset) : static_cast<uint32_t>(remInAxis);
            const uint64_t runEnd = yLast0 + runLen;
            const bool needLeft = LeftPadOverlapsRun(yLast0, runEnd, outLenLast, fLast, padMode);
            const bool needRight = RightPadOverlapsRun(yLast0, runEnd, outLenLast, bLast, padMode);

            for (uint32_t d = 0U; d < dLast; ++d) {
                iters[d].Init(yCoord[d], static_cast<int64_t>(outShape[d]), padFront[d], padBack[d], padMode);
            }

            bool firstHi = true;
            bool hiDone = false;
            while (!hiDone) {
                uint64_t hiBase = 0ULL;
                for (uint32_t d = 0U; d < dLast; ++d) { hiBase += static_cast<uint64_t>(iters[d].Value()) * inStride[d]; }
                const uint64_t centerInOff = hiBase + (yLast0 + static_cast<uint64_t>(fLast)) * inW;
                LocalTensor<T> inLocal = inQueue.AllocTensor<T>();
                PadCommon::CopyGmToUbBytes(xBytesPtr_ + centerInOff * sizeof(T), runLen, inW * sizeof(T), 0ULL,
                                           inLocal.template ReinterpretCast<int8_t>());
                inQueue.EnQue(inLocal);
                LocalTensor<T> inReady = inQueue.DeQue<T>();
                if constexpr (kAccIsHalf) {
                    if (firstHi) {
                        DataCopy(rowAcc[offset * inRowStride].template ReinterpretCast<int8_t>(),
                                 inReady.template ReinterpretCast<int8_t>(),
                                 static_cast<uint32_t>(static_cast<uint64_t>(runLen) * inRowStride * 2ULL));
                    } else {
                        PadCommon::AddChunked<AccT>(rowAcc[offset * inRowStride], rowAcc[offset * inRowStride],
                                                    inReady.template ReinterpretCast<AccT>(), static_cast<uint64_t>(runLen) * inRowStride);
                    }
                    PipeBarrier<PIPE_V>();
                } else {
                    if (firstHi) {
                        WriteUbRowsToRowAcc(offset, runLen, inReady, rowAcc, inW, inReadyRowElems, inRowStride, inWMultipleOf8);
                    } else if (sizeof(T) == 4U && inReadyRowElems == inRowStride) {
                        PadCommon::AddChunked(rowAcc[offset * inRowStride], rowAcc[offset * inRowStride],
                                              inReady.template ReinterpretCast<float>(), static_cast<uint64_t>(runLen) * inRowStride);
                        PipeBarrier<PIPE_V>();
                    } else {
                        for (uint32_t i = 0U; i < runLen; ++i) {
                            AddUbRowToRowAcc(offset + i, inReady[i * inReadyRowElems], rowAcc, workF32, inW, inRowStride);
                        }
                    }
                }
                inQueue.FreeTensor(inReady);
                firstHi = false;

                for (uint32_t side = 0U; side < 2U; ++side) {
                    if (!((side == 0U) ? needLeft : needRight)) { continue; }
                    int64_t jCur = (side == 0U) ? 0 : jRightBegin;
                    const int64_t jEnd = (side == 0U) ? fLast : jRightEnd;
                    while (jCur < jEnd) {
                        const int64_t rem = jEnd - jCur;
                        const uint32_t chunkRows = (rem > static_cast<int64_t>(rowsPerBatch))
                                                       ? rowsPerBatch : static_cast<uint32_t>(rem);
                        LocalTensor<T> padLocal = inQueue.AllocTensor<T>();
                        PadCommon::CopyGmToUbBytes(xBytesPtr_ + (hiBase + static_cast<uint64_t>(jCur) * inW) * sizeof(T),
                                                   chunkRows, inW * sizeof(T), 0ULL, padLocal.template ReinterpretCast<int8_t>());
                        inQueue.EnQue(padLocal);
                        LocalTensor<T> padReady = inQueue.DeQue<T>();
                        bool anyAdded = false;
                        for (uint32_t k = 0U; k < chunkRows; ++k) {
                            const int64_t y = PadCommon::Map1D(jCur + static_cast<int64_t>(k),
                                                               static_cast<int64_t>(outLenLast), fLast, padMode);
                            if (y >= static_cast<int64_t>(yLast0) && y < static_cast<int64_t>(runEnd)) {
                                const uint32_t dstRowIdx = offset + static_cast<uint32_t>(static_cast<uint64_t>(y) - yLast0);
                                if constexpr (kAccIsHalf) {
                                    PadCommon::AddChunked<AccT>(rowAcc[dstRowIdx * inRowStride], rowAcc[dstRowIdx * inRowStride],
                                                                padReady[k * inRowStride].template ReinterpretCast<AccT>(), inW);
                                    anyAdded = true;
                                } else {
                                    AddUbRowToRowAcc(dstRowIdx, padReady[k * inReadyRowElems],
                                                     rowAcc, workF32, inW, inRowStride);
                                }
                            }
                        }
                        if constexpr (kAccIsHalf) {
                            if (anyAdded) { PipeBarrier<PIPE_V>(); }
                        }
                        inQueue.FreeTensor(padReady);
                        jCur += static_cast<int64_t>(chunkRows);
                    }
                }
                hiDone = PadCommon::AdvanceAxisIters(dLast, iters, yCoord, outShape, padFront, padBack, padMode);
            }

            offset += runLen;
            PadCommon::AdvanceCoord(outerDims, outShape, yCoord, runLen);
        }
    }

    __aicore__ inline void RunStageABulkFoldBatchHalf(
        uint64_t r, uint32_t curRows, uint32_t rowsPerBatch, uint32_t outerDims, bool outerAllNoPad,
        uint64_t inW, uint64_t inRowStride,
        uint32_t padMode, const uint64_t* inShape, const uint64_t* outShape, const uint64_t* inStride,
        const int64_t* padFront, const int64_t* padBack, AxisSrcIter* iters, int64_t* yCoord,
        TQue<QuePosition::VECIN, 2>& inQueue, const LocalTensor<half>& rowAcc) const
    {
        if constexpr (IsSameType<T, half>::value) {
            RunStageABulkFoldBatchImpl<half>(
                r, curRows, rowsPerBatch, outerDims, outerAllNoPad, inW, inRowStride, inRowStride, true,
                padMode, inShape, outShape, inStride, padFront, padBack, iters, yCoord, inQueue, rowAcc,
                rowAcc.template ReinterpretCast<float>());
        }
    }

    __aicore__ inline void RunStageABulkFoldBatch(
        uint64_t r, uint32_t curRows, uint32_t rowsPerBatch, uint32_t outerDims, bool outerAllNoPad,
        uint64_t inW, uint64_t inReadyRowElems, uint64_t inRowStride, bool inWMultipleOf8,
        uint32_t padMode, const uint64_t* inShape, const uint64_t* outShape, const uint64_t* inStride,
        const int64_t* padFront, const int64_t* padBack, AxisSrcIter* iters, int64_t* yCoord,
        TQue<QuePosition::VECIN, 2>& inQueue, const LocalTensor<float>& rowAcc, const LocalTensor<float>& workF32) const
    {
        RunStageABulkFoldBatchImpl<float>(
            r, curRows, rowsPerBatch, outerDims, outerAllNoPad, inW, inReadyRowElems, inRowStride, inWMultipleOf8,
            padMode, inShape, outShape, inStride, padFront, padBack, iters, yCoord, inQueue, rowAcc, workF32);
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
    __aicore__ inline void Run( GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        (void)paddings;
        if (tiling == nullptr) { return; }
        const uint64_t totalOut = tiling->totalOut;
        if (totalOut == 0ULL || tiling->routeMode == ROUTE_EMPTY) { return; }
        const uint32_t usedCores = (tiling->usedCores > 0U) ? tiling->usedCores : 1U;
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        if (blockIdx >= usedCores) { return; }

        this->xBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(x);
        this->yBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(y);

        const uint64_t totalBytes = totalOut * sizeof(T);
        const uint64_t tileBytes = PadCommon::AlignUp32(tiling->tileBytes);
        if (usedCores == 1U && totalBytes <= tileBytes) {
            const uint64_t singleUb = PadCommon::AlignUp32(totalBytes);
            TBuf<TPosition::VECCALC> midBuf;
            pipe->InitBuffer(midBuf, static_cast<uint32_t>(singleUb));
            LocalTensor<int8_t> buf = midBuf.Get<int8_t>();
            if (((totalBytes & 31ULL) == 0ULL) &&
                PadCommon::IsAligned32Ptr(this->xBytesPtr_) &&
                PadCommon::IsAligned32Ptr(this->yBytesPtr_) &&
                ((totalBytes >> 5) <= MAX_DATACOPY_BLOCKS)) {
                const uint16_t blocks = static_cast<uint16_t>(totalBytes >> 5);
                GlobalTensor<int8_t> srcGm;
                GlobalTensor<int8_t> dstGm;
                srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(this->xBytesPtr_), totalBytes);
                dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(this->yBytesPtr_), totalBytes);
                DataCopyParams params;
                params.blockCount = 1U;
                params.blockLen = blocks;
                params.srcStride = 0U;
                params.dstStride = 0U;
                DataCopy(buf, srcGm, params);
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                DataCopy(dstGm, buf, params);
            } else {
                PadCommon::CopyGmToUbBytes(this->xBytesPtr_, 1U, totalBytes, 0ULL, buf);
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                PadCommon::CopyUbToGmBytes(this->yBytesPtr_, 1U, totalBytes, 0ULL, buf);
            }
            return;
        }

        uint64_t startByte = 0ULL;
        uint64_t endByte = totalBytes;
        if (usedCores > 1U) {
            const uint64_t baseBytes = PadCommon::AlignDown32(totalBytes / usedCores);
            startByte = static_cast<uint64_t>(blockIdx) * baseBytes;
            endByte = (blockIdx + 1U == usedCores) ? totalBytes : (startByte + baseBytes);
        }
        if (startByte >= endByte) { return; }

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
            PadCommon::CopyGmToUbBytes(this->xBytesPtr_ + off, 1U, curBytes, 0ULL, bufs[slot]);
            SetFlag<HardEvent::MTE2_MTE3>(ev23);

            PadCommon::FlushPendingSliceWrite(pending, bufs);

            pending.valid = true;
            pending.dst = this->yBytesPtr_ + off;
            pending.rows = 1U;
            pending.rowBytes = curBytes;
            pending.dstGapBytes = 0ULL;
            pending.slot = slot;
            slot ^= 1U;
        }

        PadCommon::FlushPendingSliceWrite(pending, bufs);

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
    __aicore__ inline void Run( GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        if (tiling == nullptr) { return; }
        const uint32_t usedCores = (tiling->usedCores > 0U) ? tiling->usedCores : 1U;
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t rank = tiling->rank;
        if (blockIdx >= usedCores || rank == 0U || rank > PADV3GRAD_MAX_DIMS) { return; }
        uint64_t inShape[PADV3GRAD_MAX_DIMS];
        uint64_t outShape[PADV3GRAD_MAX_DIMS];
        uint64_t inStride[PADV3GRAD_MAX_DIMS];
        int64_t padFront[PADV3GRAD_MAX_DIMS];
        int64_t padBack[PADV3GRAD_MAX_DIMS];
        this->InitShapeAndPaddings(x, paddings, y, tiling, pipe, rank, inShape, outShape, inStride, padFront, padBack);

        uint64_t singleBytes = PadCommon::AlignUp32(tiling->tileBytes);
        if (singleBytes < 64ULL) { singleBytes = 64ULL; }
        TBuf<TPosition::VECCALC> midBuf;
        pipe->InitBuffer(midBuf, static_cast<uint32_t>(singleBytes * 2ULL));

        const uint64_t contigElems = outShape[rank - 1U];
        const uint64_t colTile = static_cast<uint64_t>((tiling->colTileElems > 0U) ? tiling->colTileElems : 16U);
        const uint64_t numColBlocks = (contigElems + colTile - 1ULL) / colTile;
        const uint64_t rowBytes = contigElems * sizeof(T);
        const uint64_t outerOutCount = tiling->outerOutCount;
        const uint32_t rowsPerBatch = (tiling->rowsPerBatch > 0U) ? tiling->rowsPerBatch : 1U;

        uint64_t tStart = 0ULL;
        uint64_t tEnd = 0ULL;
        PadCommon::ComputeCoreTaskRange(rowBytes, numColBlocks, outerOutCount, blockIdx, usedCores, tStart, tEnd);
        if (tStart >= tEnd) { return; }

        LocalTensor<int8_t> allBuf = midBuf.Get<int8_t>();
        LocalTensor<int8_t> bufs[2] = {allBuf[0], allBuf[static_cast<uint32_t>(singleBytes)]};

        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);

        PendingSliceWrite pending{};
        uint32_t slot = 0U;

        const bool canBatchRows = (numColBlocks == 1ULL) && (rowsPerBatch > 1U) && (rank >= 2U);
        const uint64_t dimOuterInner = (rank >= 2U) ? outShape[rank - 2U] : 1ULL;
        const uint64_t srcRowGapBytes = (rank >= 2U) ? ((inStride[rank - 2U] - contigElems) * sizeof(T)) : 0ULL;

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
                if (d == static_cast<int32_t>(rank) - 2) { innerOuterCoord = c; }
                inElemOff += (static_cast<uint64_t>(padFront[d]) + c) * inStride[d];
            }
            const uint64_t outElemOff = outOuter * contigElems + colStart;

            uint32_t batchRows = 1U;
            if (canBatchRows) {
                const uint64_t remInDim = dimOuterInner - innerOuterCoord;
                const uint64_t remTasksCur = tEnd - t;
                uint64_t b = (remInDim < remTasksCur) ? remInDim : remTasksCur;
                if (b > rowsPerBatch) { b = rowsPerBatch; }
                if (b > MAX_PAD_BLOCK_COUNT) { b = MAX_PAD_BLOCK_COUNT; }
                batchRows = static_cast<uint32_t>(b);
            }

            const event_t ev32 = (slot == 0U) ? EVENT_ID2 : EVENT_ID3;
            const event_t ev23 = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;

            WaitFlag<HardEvent::MTE3_MTE2>(ev32);
            PadCommon::CopyGmToUbBytes(this->xBytesPtr_ + inElemOff * sizeof(T), batchRows,
                                  (batchRows > 1U) ? rowBytes : curBytes, (batchRows > 1U) ? srcRowGapBytes : 0ULL,
                                  bufs[slot]);
            SetFlag<HardEvent::MTE2_MTE3>(ev23);

            PadCommon::FlushPendingSliceWrite(pending, bufs);

            pending.valid = true;
            pending.dst = this->yBytesPtr_ + outElemOff * sizeof(T);
            pending.rows = batchRows;
            pending.rowBytes = (batchRows > 1U) ? rowBytes : curBytes;
            pending.dstGapBytes = 0ULL;
            pending.slot = slot;
            slot ^= 1U;
            t += batchRows;
        }

        PadCommon::FlushPendingSliceWrite(pending, bufs);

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
    template <typename AccT>
    __aicore__ inline void RunWholeInnerSliceImpl( const PadV3GradTilingData* tiling, TPipe* pipe,
        uint32_t rank, uint32_t blockIdx, uint32_t usedCores,
        const uint64_t* inShape, const uint64_t* outShape, const uint64_t* inStride,
        const int64_t* padFront, const int64_t* padBack)
    {
        constexpr bool kSameAcc = IsSameType<AccT, T>::value;
        const uint32_t dInner = rank - 2U;
        const uint64_t contigElems = outShape[rank - 1U];
        const uint64_t inInner = inShape[dInner];
        const uint64_t outInner = outShape[dInner];
        const uint64_t superOuter = tiling->outerOutCount / outInner;
        const uint64_t alignElems = 32ULL / sizeof(T);
        const uint64_t contigStride = PadCommon::AlignUp(contigElems, alignElems);
        const uint64_t inPlaneElems = inInner * contigStride;
        const uint64_t outPlaneElems = outInner * contigStride;

        const uint64_t inSliceBytes = (inPlaneElems * sizeof(T) > 256ULL) ? (inPlaneElems * sizeof(T)) : 256ULL;
        const uint64_t inPlaneBytes = (inPlaneElems * sizeof(AccT) > 256ULL) ? (inPlaneElems * sizeof(AccT)) : 256ULL;
        const uint64_t castChunkRows = (inInner < 16ULL) ? inInner : 16ULL;
        const uint64_t workBytes = (!kSameAcc) ? (castChunkRows * contigStride * sizeof(AccT)) : 0ULL;

        TBuf<TPosition::VECCALC> inSliceBuf;
        TBuf<TPosition::VECCALC> inPlaneBuf;
        TBuf<TPosition::VECCALC> workBuf;
        pipe->InitBuffer(inSliceBuf, static_cast<uint32_t>(inSliceBytes));
        pipe->InitBuffer(inPlaneBuf, static_cast<uint32_t>(inPlaneBytes));
        if constexpr (!kSameAcc) {
            pipe->InitBuffer(workBuf, static_cast<uint32_t>(workBytes));
        }

        LocalTensor<AccT> inPlaneAcc = inPlaneBuf.Get<AccT>();
        LocalTensor<int8_t> inSliceI8 = inSliceBuf.Get<int8_t>();
        LocalTensor<T> inSliceT = inSliceBuf.Get<T>();

        const uint64_t sliceBytes = outInner * contigElems * sizeof(T);
        const uint64_t ogSlices = (sliceBytes < 64ULL) ? PadCommon::CalcRowAlign32(sliceBytes) : 1ULL;
        const bool useCyclic = (ogSlices == 1ULL || superOuter == 1ULL);
        uint64_t sStart = 0ULL;
        uint64_t sEnd = superOuter;
        uint64_t sStep = 1ULL;
        if (useCyclic) {
            if (static_cast<uint64_t>(blockIdx) >= superOuter) { return; }
            sStart = static_cast<uint64_t>(blockIdx);
            sStep = static_cast<uint64_t>(usedCores);
        } else {
            const uint64_t numGroups = (superOuter + ogSlices - 1ULL) / ogSlices;
            const uint64_t baseG = numGroups / usedCores;
            const uint64_t remG = numGroups % usedCores;
            const uint64_t gStart = static_cast<uint64_t>(blockIdx) * baseG + ((blockIdx < remG) ? blockIdx : remG);
            const uint64_t gCount = baseG + ((blockIdx < remG) ? 1ULL : 0ULL);
            sStart = gStart * ogSlices;
            sEnd = (gStart + gCount) * ogSlices;
            if (sEnd > superOuter) { sEnd = superOuter; }
            if (sStart >= sEnd) { return; }
        }

        const uint32_t padMode = tiling->padMode;
        const int64_t nI = static_cast<int64_t>(outInner);
        const int64_t fI = padFront[dInner];
        const int64_t bI = padBack[dInner];
        const uint32_t superDims = rank - 2U;
        const bool innerSinglePeriodNoEdge = (padMode != PAD_MODE_EDGE) && (fI <= nI) && (bI <= nI);

        AxisSrcIter iters[PADV3GRAD_MAX_DIMS];
        int64_t yCoord[PADV3GRAD_MAX_DIMS];

        for (uint64_t s = sStart; s < sEnd; s += sStep) {
            if (superDims > 0U && (useCyclic || s == sStart)) { PadCommon::UnpackCoord(superDims, s, outShape, yCoord); }

            if (superDims == 0U) {
                PadCommon::CopyGmToUbBytes(
                    this->xBytesPtr_, static_cast<uint32_t>(inInner), contigElems * sizeof(T), 0ULL, inSliceI8);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if constexpr (kSameAcc) {
                    DataCopy(inPlaneAcc.template ReinterpretCast<int8_t>(), inSliceI8,
                             static_cast<uint32_t>(inPlaneElems * sizeof(T)));
                } else { PadCommon::CastTToF32Chunked(inPlaneAcc, inSliceT, inPlaneElems); }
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
                    PadCommon::CopyGmToUbBytes( this->xBytesPtr_ + inElemOff * sizeof(T),
                        static_cast<uint32_t>(inInner), contigElems * sizeof(T), 0ULL, inSliceI8);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                    if constexpr (kSameAcc) {
                        LocalTensor<AccT> inSliceAcc = inSliceBuf.Get<AccT>();
                        if (firstSrc) {
                            DataCopy(inPlaneAcc.template ReinterpretCast<int8_t>(), inSliceI8,
                                     static_cast<uint32_t>(inPlaneElems * sizeof(T)));
                        } else { PadCommon::AddChunked<AccT>(inPlaneAcc, inPlaneAcc, inSliceAcc, inPlaneElems); }
                    } else {
                        if (firstSrc) {
                            PadCommon::CastTToF32Chunked(inPlaneAcc, inSliceT, inPlaneElems);
                        } else {
                            LocalTensor<float> workF32 = workBuf.Get<float>();
                            uint64_t rDone = 0ULL;
                            while (rDone < inInner) {
                                const uint32_t rCur = ((inInner - rDone) > castChunkRows)
                                                          ? static_cast<uint32_t>(castChunkRows)
                                                          : static_cast<uint32_t>(inInner - rDone);
                                const uint64_t chunkElems = static_cast<uint64_t>(rCur) * contigStride;
                                PadCommon::CastTToF32Chunked(workF32, inSliceT[rDone * contigStride], chunkElems);
                                PipeBarrier<PIPE_V>();
                                PadCommon::AddChunked(inPlaneAcc[rDone * contigStride],
                                                 inPlaneAcc[rDone * contigStride], workF32, chunkElems);
                                PipeBarrier<PIPE_V>();
                                rDone += rCur;
                            }
                        }
                    }
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    firstSrc = false;

                    done = PadCommon::AdvanceAxisIters( superDims, iters, yCoord, outShape, padFront, padBack, padMode);
                }
            }

            if (padMode != PAD_MODE_CONSTANT) {
                if (nI == 1) {
                    for (uint64_t j = 1ULL; j < inInner; ++j) {
                        PadCommon::AddChunked<AccT>( inPlaneAcc, inPlaneAcc, inPlaneAcc[j * contigStride], contigElems);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    for (int64_t j = 0; j < fI; ++j) {
                        const int64_t y = PadCommon::Map1D(j, nI, fI, padMode);
                        const uint64_t dstRow = static_cast<uint64_t>(fI + y) * contigStride;
                        PadCommon::AddChunked<AccT>( inPlaneAcc[dstRow], inPlaneAcc[dstRow],
                            inPlaneAcc[static_cast<uint64_t>(j) * contigStride], contigElems);
                        if (!innerSinglePeriodNoEdge) { PipeBarrier<PIPE_V>(); }
                    }
                    if (innerSinglePeriodNoEdge && fI > 0 && bI > 0) { PipeBarrier<PIPE_V>(); }
                    for (int64_t j = fI + nI; j < static_cast<int64_t>(inInner); ++j) {
                        const int64_t y = PadCommon::Map1D(j, nI, fI, padMode);
                        const uint64_t dstRow = static_cast<uint64_t>(fI + y) * contigStride;
                        PadCommon::AddChunked<AccT>( inPlaneAcc[dstRow], inPlaneAcc[dstRow],
                            inPlaneAcc[static_cast<uint64_t>(j) * contigStride], contigElems);
                        if (!innerSinglePeriodNoEdge) { PipeBarrier<PIPE_V>(); }
                    }
                    if (innerSinglePeriodNoEdge && (fI > 0 || bI > 0)) { PipeBarrier<PIPE_V>(); }
                }
            }

            const uint64_t outElemOff = s * outInner * contigElems;
            const uint64_t centerRowOff =
                (nI == 1 && padMode != PAD_MODE_CONSTANT) ? 0ULL : (static_cast<uint64_t>(fI) * contigStride);
            if constexpr (kSameAcc) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                PadCommon::CopyUbToGmBytes(this->yBytesPtr_ + outElemOff * sizeof(T),
                                      static_cast<uint32_t>(outInner), contigElems * sizeof(T), 0ULL,
                                      inPlaneAcc[centerRowOff].template ReinterpretCast<int8_t>());
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            } else {
                PadCommon::CastF32ToTChunked(inSliceT, inPlaneAcc[centerRowOff], outPlaneElems);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                PadCommon::CopyUbToGmBytes(this->yBytesPtr_ + outElemOff * sizeof(T),
                                      static_cast<uint32_t>(outInner), contigElems * sizeof(T), 0ULL, inSliceI8);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            }

            if (!useCyclic && superDims > 0U) { PadCommon::AdvanceCoord(superDims, outShape, yCoord); }
        }
    }

    __aicore__ inline void RunWholeInnerSlice( const PadV3GradTilingData* tiling, TPipe* pipe,
        uint32_t rank, uint32_t blockIdx, uint32_t usedCores,
        const uint64_t* inShape, const uint64_t* outShape, const uint64_t* inStride,
        const int64_t* padFront, const int64_t* padBack)
    {
        bool canNativeHalf = false;
        if constexpr (IsSameType<T, half>::value) {
            canNativeHalf = true;
            for (uint32_t d = 0U; d + 1U < rank; ++d) {
                if (padFront[d] > static_cast<int64_t>(outShape[d]) ||
                    padBack[d] > static_cast<int64_t>(outShape[d])) {
                    canNativeHalf = false;
                    break;
                }
            }
        }
        if constexpr (IsSameType<T, half>::value) {
            if (canNativeHalf) {
                RunWholeInnerSliceImpl<half>( tiling, pipe, rank, blockIdx, usedCores,
                    inShape, outShape, inStride, padFront, padBack);
                return;
            }
        }
        RunWholeInnerSliceImpl<float>( tiling, pipe, rank, blockIdx, usedCores,
            inShape, outShape, inStride, padFront, padBack);
    }

    __aicore__ inline void RunBulkContigBatch( const PadV3GradTilingData* tiling, TPipe* pipe,
        uint32_t rank, uint32_t blockIdx, uint32_t usedCores,
        const uint64_t* inShape, const uint64_t* outShape, const uint64_t* inStride,
        const int64_t* padFront, const int64_t* padBack)
    {
        const uint64_t contigElems = outShape[rank - 1U];
        const uint32_t rowsPerBatch = tiling->rowsPerBatch;
        const uint64_t alignElems = 32ULL / sizeof(T);
        const uint64_t strideAlign = (alignElems > 8ULL) ? alignElems : 8ULL;
        const uint64_t rowStride = PadCommon::AlignUp(contigElems, strideAlign);
        bool canNativeHalf = false;
        if constexpr (IsSameType<T, half>::value) {
            canNativeHalf = true;
            for (uint32_t d = 0U; d + 1U < rank; ++d) {
                if (padFront[d] > static_cast<int64_t>(outShape[d]) ||
                    padBack[d] > static_cast<int64_t>(outShape[d])) {
                    canNativeHalf = false;
                    break;
                }
            }
        }
        const uint64_t qBytes = static_cast<uint64_t>(rowsPerBatch) * rowStride * sizeof(T);
        const uint64_t accBytes = static_cast<uint64_t>(rowsPerBatch) * rowStride * (canNativeHalf ? 2ULL : 4ULL);

        TQue<QuePosition::VECIN, 2> inQueue;
        TQue<QuePosition::VECOUT, 1> outQueue1;
        TBuf<TPosition::VECCALC> rowAccBuf;
        TBuf<TPosition::VECCALC> workBuf;
        pipe->InitBuffer(inQueue, 2, static_cast<uint32_t>(qBytes));
        if constexpr (sizeof(T) == 2U) {
            if (!canNativeHalf) { pipe->InitBuffer(outQueue1, 1, static_cast<uint32_t>(qBytes)); }
        }
        pipe->InitBuffer(rowAccBuf, static_cast<uint32_t>(accBytes));
        if constexpr (sizeof(T) == 2U) {
            if (!canNativeHalf) { pipe->InitBuffer(workBuf, static_cast<uint32_t>(rowStride * sizeof(float))); }
        }

        uint64_t rowStart = 0ULL;
        uint64_t rowEnd = 0ULL;
        PadCommon::ComputeCoreTaskRange(contigElems * sizeof(T), 1ULL, tiling->outerOutCount, blockIdx, usedCores, rowStart, rowEnd);
        if (rowStart >= rowEnd) { return; }

        const uint32_t padMode = tiling->padMode;
        const uint32_t outerDims = rank - 1U;
        bool outerAllNoPad = true;
        for (uint32_t d = 0U; d < outerDims; ++d) {
            if (padFront[d] != 0 || padBack[d] != 0) {
                outerAllNoPad = false;
                break;
            }
        }

        const uint64_t inReadyRowElems = PadCommon::AlignUp32(contigElems * sizeof(T)) / sizeof(T);
        const bool inWMultipleOf8 = ((contigElems & 7ULL) == 0ULL);

        AxisSrcIter iters[PADV3GRAD_MAX_DIMS];
        int64_t yCoord[PADV3GRAD_MAX_DIMS];
        if (!outerAllNoPad && outerDims > 0U) { PadCommon::UnpackCoord(outerDims, rowStart, outShape, yCoord); }

        if constexpr (IsSameType<T, half>::value) {
            if (canNativeHalf && inReadyRowElems == rowStride) {
                LocalTensor<half> rowAccHalf = rowAccBuf.Get<half>();
                for (uint64_t r = rowStart; r < rowEnd; r += rowsPerBatch) {
                    const uint32_t curRows = static_cast<uint32_t>(
                        ((rowEnd - r) > rowsPerBatch) ? rowsPerBatch : (rowEnd - r));
                    this->RunStageABulkFoldBatchHalf( r, curRows, rowsPerBatch, outerDims, outerAllNoPad,
                        contigElems, rowStride, padMode, inShape, outShape, inStride, padFront, padBack,
                        iters, yCoord, inQueue, rowAccHalf);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
                    PadCommon::CopyUbToGmBytes(this->yBytesPtr_ + r * contigElems * 2ULL, curRows, contigElems * 2ULL, 0ULL,
                                          rowAccHalf.ReinterpretCast<int8_t>());
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
                }
                return;
            }
        }

        LocalTensor<float> rowAcc = rowAccBuf.Get<float>();
        LocalTensor<float> workF32 = (sizeof(T) == 2U) ? workBuf.Get<float>() : rowAcc;

        for (uint64_t r = rowStart; r < rowEnd; r += rowsPerBatch) {
            const uint32_t curRows = static_cast<uint32_t>(
                ((rowEnd - r) > rowsPerBatch) ? rowsPerBatch : (rowEnd - r));

            this->RunStageABulkFoldBatch( r, curRows, rowsPerBatch, outerDims, outerAllNoPad,
                contigElems, inReadyRowElems, rowStride, inWMultipleOf8,
                padMode, inShape, outShape, inStride, padFront, padBack, iters, yCoord, inQueue, rowAcc, workF32);

            if constexpr (sizeof(T) == 4U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
                PadCommon::CopyUbToGmBytes(this->yBytesPtr_ + r * contigElems * 4ULL, curRows, contigElems * 4ULL, 0ULL,
                                      rowAcc.ReinterpretCast<int8_t>());
                SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
            } else {
                LocalTensor<T> outLocal = outQueue1.AllocTensor<T>();
                PadCommon::CastF32ToTChunked(outLocal, rowAcc, static_cast<uint64_t>(curRows) * rowStride);
                outQueue1.EnQue(outLocal);

                LocalTensor<T> outReady = outQueue1.DeQue<T>();
                PadCommon::CopyUbToGmBytes(this->yBytesPtr_ + r * contigElems * 2ULL, curRows, contigElems * 2ULL, 0ULL,
                                      outReady.template ReinterpretCast<int8_t>());
                outQueue1.FreeTensor(outReady);
            }
        }
    }

public:
    __aicore__ inline void Run( GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        if (tiling == nullptr) { return; }
        const uint32_t usedCores = (tiling->usedCores > 0U) ? tiling->usedCores : 1U;
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t rank = tiling->rank;
        if (blockIdx >= usedCores || rank == 0U || rank > PADV3GRAD_MAX_DIMS) { return; }
        const uint32_t rowsPerBatch = tiling->rowsPerBatch;
        const uint32_t colTileRaw = tiling->colTileElems;

        uint64_t inShape[PADV3GRAD_MAX_DIMS];
        uint64_t outShape[PADV3GRAD_MAX_DIMS];
        uint64_t inStride[PADV3GRAD_MAX_DIMS];
        int64_t padFront[PADV3GRAD_MAX_DIMS];
        int64_t padBack[PADV3GRAD_MAX_DIMS];
        this->InitShapeAndPaddings(x, paddings, y, tiling, pipe, rank, inShape, outShape, inStride, padFront, padBack);

        if (rowsPerBatch == 0U && rank >= 2U) {
            RunWholeInnerSlice(tiling, pipe, rank, blockIdx, usedCores, inShape, outShape, inStride, padFront, padBack);
            return;
        }
        if (rowsPerBatch > 1U && colTileRaw == outShape[rank - 1U]) {
            RunBulkContigBatch(tiling, pipe, rank, blockIdx, usedCores, inShape, outShape, inStride, padFront, padBack);
            return;
        }

        const uint32_t colTileElems = (colTileRaw > 0U) ? colTileRaw : 16U;
        const uint64_t qBytes = PadCommon::AlignUp32(static_cast<uint64_t>(colTileElems) * sizeof(T));
        const uint64_t accBytes = PadCommon::AlignUp32(static_cast<uint64_t>(colTileElems) * sizeof(float));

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

        const uint64_t contigElems = outShape[rank - 1U];
        const uint64_t colTile = static_cast<uint64_t>(colTileElems);
        const uint64_t numColBlocks = (contigElems + colTile - 1ULL) / colTile;
        const uint32_t padMode = tiling->padMode;

        uint64_t tStart = 0ULL;
        uint64_t tEnd = 0ULL;
        PadCommon::ComputeCoreTaskRange(contigElems * sizeof(T), numColBlocks, tiling->outerOutCount, blockIdx, usedCores, tStart, tEnd);
        if (tStart >= tEnd) { return; }

        LocalTensor<float> accF32 = rowAccBuf.Get<float>();
        const uint32_t outerDims = rank - 1U;
        AxisSrcIter iters[PADV3GRAD_MAX_DIMS];
        int64_t yCoord[PADV3GRAD_MAX_DIMS];

        uint64_t outOuterPrev = (tStart / numColBlocks);
        if (outerDims > 0U) { PadCommon::UnpackCoord(outerDims, outOuterPrev, outShape, yCoord); }

        for (uint64_t t = tStart; t < tEnd; ++t) {
            const uint64_t outOuter = t / numColBlocks;
            if (outOuter != outOuterPrev && outerDims > 0U) {
                PadCommon::AdvanceCoord(outerDims, outShape, yCoord);
                outOuterPrev = outOuter;
            }

            const uint64_t cb = t % numColBlocks;
            const uint64_t colStart = cb * colTile;
            const uint32_t curCols = static_cast<uint32_t>(
                ((contigElems - colStart) > colTile) ? colTile : (contigElems - colStart));
            const uint64_t outElemOff = outOuter * contigElems + colStart;

            bool isSingle = true;
            for (uint32_t d = 0U; d < outerDims; ++d) {
                iters[d].Init(yCoord[d], static_cast<int64_t>(outShape[d]), padFront[d], padBack[d], padMode);
                if (!iters[d].IsSingleSource()) { isSingle = false; }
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
                const uint32_t copyBlocks = static_cast<uint32_t>(PadCommon::AlignUp32(static_cast<uint64_t>(curCols) * sizeof(T)) >> 5);
                DataCopy(outLocal.template ReinterpretCast<int8_t>(), inReady.template ReinterpretCast<int8_t>(),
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
                        const uint32_t copyBytes = static_cast<uint32_t>(PadCommon::AlignUp32(static_cast<uint64_t>(curCols) * 4ULL));
                        DataCopy(accF32.ReinterpretCast<int8_t>(), inF32.ReinterpretCast<int8_t>(), copyBytes);
                    } else { Add(accF32, accF32, inF32, static_cast<int32_t>(curCols)); }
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

                done = PadCommon::AdvanceAxisIters( outerDims, iters, yCoord, outShape, padFront, padBack, padMode);
            }

            if constexpr (sizeof(T) == 4U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
                PadCommon::CopyUbToGmBytes(this->yBytesPtr_ + outElemOff * 4ULL, 1U,
                                      static_cast<uint64_t>(curCols) * 4ULL, 0ULL, accF32.ReinterpretCast<int8_t>());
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

    struct SpStep {
        uint32_t countAligned = 0U;
        uint32_t idxOff = 0U;
        bool isCenter = false;
        bool swapAfter = false;
    };

    __attribute__((noinline)) __aicore__ void RunSuperPlane( const PadV3GradTilingData* tiling, TPipe* pipe,
        uint32_t rank, uint32_t blockIdx, uint32_t usedCores,
        const uint64_t* inShape, const uint64_t* outShape, const uint64_t* inStride,
        const int64_t* padFront, const int64_t* padBack)
    {
        const uint32_t sd = tiling->superSplitDim;
        uint64_t subInElems = 1ULL;
        uint64_t subOutElems = 1ULL;
        for (uint32_t d = sd; d < rank; ++d) {
            subInElems *= inShape[d];
            subOutElems *= outShape[d];
        }
        uint64_t superOuter = 1ULL;
        for (uint32_t d = 0U; d < sd; ++d) { superOuter *= outShape[d]; }

        const uint64_t f32Elems = PadCommon::AlignUp(subInElems, 8ULL) + 8ULL;
        const uint64_t sentinelFloatOff = f32Elems - 8ULL;
        const uint32_t sentinelByteOff = static_cast<uint32_t>(sentinelFloatOff * 4ULL);
        const uint64_t f32Bytes = f32Elems * 4ULL;
        const uint64_t outRawBytes = (sizeof(T) == 2U) ? PadCommon::AlignUp32(subOutElems * 2ULL) : 0ULL;
        const uint64_t dataUbBytes = f32Bytes * 3ULL + outRawBytes;
        const uint64_t availIdx = (tiling->ubBudgetBytes > dataUbBytes + 1024ULL)
                                      ? (tiling->ubBudgetBytes - dataUbBytes - 1024ULL)
                                      : 1024ULL;
        const uint64_t idxBufBytes = (availIdx > 49152ULL) ? 49152ULL : PadCommon::AlignDown32(availIdx);
        const uint64_t idxBufCapElems = idxBufBytes / 4ULL;

        TBuf<TPosition::VECCALC> ubBuf;
        TBuf<TPosition::VECCALC> idxBuf;
        pipe->InitBuffer(ubBuf, static_cast<uint32_t>(dataUbBytes));
        pipe->InitBuffer(idxBuf, static_cast<uint32_t>(idxBufBytes));

        uint64_t sStart = 0ULL;
        uint64_t sEnd = 0ULL;
        PadCommon::ComputeCoreTaskRange(subOutElems * sizeof(T), 1ULL, superOuter, blockIdx, usedCores, sStart, sEnd);
        if (sStart >= sEnd) { return; }

        LocalTensor<int8_t> allI8 = ubBuf.Get<int8_t>();
        LocalTensor<float> ping = allI8[0].template ReinterpretCast<float>();
        LocalTensor<float> pong = allI8[static_cast<uint32_t>(f32Bytes)].template ReinterpretCast<float>();
        LocalTensor<int8_t> scratchI8 = allI8[static_cast<uint32_t>(f32Bytes * 2ULL)];
        LocalTensor<T> inRawT = scratchI8.ReinterpretCast<T>();
        LocalTensor<float> scratchF32 = scratchI8.ReinterpretCast<float>();
        LocalTensor<int8_t> outRawI8 = allI8[static_cast<uint32_t>(f32Bytes * 3ULL)];
        LocalTensor<uint32_t> idxTensor = idxBuf.Get<uint32_t>();

        Duplicate(ping[sentinelFloatOff], 0.0f, 8);
        Duplicate(pong[sentinelFloatOff], 0.0f, 8);
        PipeBarrier<PIPE_V>();

        const uint32_t padMode = tiling->padMode;
        const uint64_t inLast = inShape[rank - 1U];
        const uint64_t outLast = outShape[rank - 1U];
        const uint64_t lastColOuter = (inLast > 0ULL) ? (subInElems / inLast) : 0ULL;
        const uint32_t lastColAligned = static_cast<uint32_t>(PadCommon::AlignUp(lastColOuter, 8ULL));
        const bool foldLastOut1First = (outLast == 1ULL) && (inLast <= 8ULL) && ((rank - 1U) > sd) &&
            (padMode != PAD_MODE_CONSTANT) &&
            (inLast * static_cast<uint64_t>(lastColAligned) <= idxBufCapElems);
        const uint32_t effRank = foldLastOut1First ? (rank - 1U) : rank;
        const uint64_t effSubElems = foldLastOut1First ? lastColOuter : subInElems;

        constexpr uint32_t MAX_SP_STEPS = 64U;
        SpStep steps[MAX_SP_STEPS];
        uint32_t numSteps = 0U;
        bool allPrecomputed = true;
        {
            uint64_t usedIdx = 0ULL;
            if (foldLastOut1First) {
                for (uint64_t j = 0ULL; j < inLast; ++j) {
                    const uint32_t off = static_cast<uint32_t>(usedIdx + j * static_cast<uint64_t>(lastColAligned));
                    Duplicate(idxTensor[off], sentinelByteOff, lastColAligned);
                }
                PipeBarrier<PIPE_V>();
                for (uint64_t j = 0ULL; j < inLast; ++j) {
                    const uint32_t off = static_cast<uint32_t>(usedIdx + j * static_cast<uint64_t>(lastColAligned));
                    ArithProgression<int32_t>( idxTensor[off].template ReinterpretCast<int32_t>(),
                        static_cast<int32_t>(j * 4ULL), static_cast<int32_t>(inLast * 4ULL),
                        static_cast<int32_t>(lastColOuter));
                }
                PipeBarrier<PIPE_V>();
                usedIdx += inLast * static_cast<uint64_t>(lastColAligned);
            }

            uint64_t curOuter = 1ULL;
            uint64_t inner = effSubElems;
            for (uint32_t d = sd; d < effRank && allPrecomputed; ++d) {
                const uint64_t inD = inShape[d];
                const uint64_t outD = outShape[d];
                const int64_t fD = padFront[d];
                const int64_t bD = padBack[d];
                inner /= inD;
                if (fD == 0 && bD == 0) {
                    curOuter *= outD;
                    continue;
                }
                const uint64_t dstElems = curOuter * outD * inner;
                const uint32_t countAligned = static_cast<uint32_t>(PadCommon::AlignUp(dstElems, 8ULL));
                if (usedIdx + countAligned > idxBufCapElems || numSteps >= MAX_SP_STEPS) {
                    allPrecomputed = false;
                    break;
                }
                Duplicate(idxTensor[static_cast<uint32_t>(usedIdx)], sentinelByteOff, countAligned);
                steps[numSteps++] = SpStep{countAligned, static_cast<uint32_t>(usedIdx), true, false};
                usedIdx += countAligned;

                const int64_t rStarts[2] = {0, fD + static_cast<int64_t>(outD)};
                const int64_t rEnds[2] = {fD, static_cast<int64_t>(inD)};
                for (uint32_t side = 0U; side < 2U && allPrecomputed; ++side) {
                    int64_t j = rStarts[side];
                    while (j < rEnds[side]) {
                        int64_t segYMin = 0, segYMax = 0;
                        j = PadCommon::ScanMonotonicSeg(
                            j, rEnds[side], static_cast<int64_t>(outD), fD, padMode, segYMin, segYMax);
                        if (usedIdx + countAligned > idxBufCapElems || numSteps >= MAX_SP_STEPS) {
                            allPrecomputed = false;
                            break;
                        }
                        Duplicate(idxTensor[static_cast<uint32_t>(usedIdx)], sentinelByteOff, countAligned);
                        steps[numSteps++] = SpStep{countAligned, static_cast<uint32_t>(usedIdx), false, false};
                        usedIdx += countAligned;
                    }
                }
                if (allPrecomputed && numSteps > 0U) { steps[numSteps - 1U].swapAfter = true; }
                curOuter *= outD;
            }

            if (allPrecomputed && numSteps > 0U) {
                PipeBarrier<PIPE_V>();
                bool scalarSynced = false;
                uint32_t stepIdx = 0U;
                curOuter = 1ULL;
                inner = effSubElems;
                for (uint32_t d = sd; d < effRank; ++d) {
                    const uint32_t inD = static_cast<uint32_t>(inShape[d]);
                    const uint32_t outD = static_cast<uint32_t>(outShape[d]);
                    const int64_t fD = padFront[d];
                    const int64_t bD = padBack[d];
                    inner /= inD;
                    const uint32_t inner32 = static_cast<uint32_t>(inner);
                    if (fD == 0 && bD == 0) {
                        curOuter *= outD;
                        continue;
                    }
                    if (curOuter == 1ULL) {
                        ArithProgression<int32_t>( idxTensor[steps[stepIdx].idxOff].template ReinterpretCast<int32_t>(),
                            static_cast<int32_t>(static_cast<uint64_t>(fD) * inner * 4ULL), 4,
                            static_cast<int32_t>(outD * inner));
                    } else {
                        if (!scalarSynced) {
                            PipeBarrier<PIPE_V>();
                            SetFlag<HardEvent::V_S>(EVENT_ID4);
                            WaitFlag<HardEvent::V_S>(EVENT_ID4);
                            scalarSynced = true;
                        }
                        const uint32_t baseOff = steps[stepIdx].idxOff;
                        const uint32_t fU = static_cast<uint32_t>(fD);
                        for (uint32_t o = 0U; o < static_cast<uint32_t>(curOuter); ++o) {
                            const uint32_t dstRow = baseOff + o * outD * inner32;
                            const uint32_t srcRow = (o * inD + fU) * inner32;
                            for (uint32_t yk = 0U; yk < outD * inner32; ++yk) {
                                idxTensor.SetValue(dstRow + yk, (srcRow + yk) * 4U);
                            }
                        }
                    }
                    ++stepIdx;

                    const int64_t rStarts[2] = {0, fD + static_cast<int64_t>(outD)};
                    const int64_t rEnds[2] = {fD, static_cast<int64_t>(inD)};
                    for (uint32_t side = 0U; side < 2U; ++side) {
                        int64_t j = rStarts[side];
                        while (j < rEnds[side]) {
                            if (!scalarSynced) {
                                PipeBarrier<PIPE_V>();
                                SetFlag<HardEvent::V_S>(EVENT_ID4);
                                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                                scalarSynced = true;
                            }
                            const int64_t segStartJ = j;
                            int64_t segYMin = 0, segYMax = 0;
                            j = PadCommon::ScanMonotonicSeg(
                                j, rEnds[side], static_cast<int64_t>(outD), fD, padMode, segYMin, segYMax);
                            const uint32_t baseOff = steps[stepIdx].idxOff;
                            for (int64_t jj = segStartJ; jj < j; ++jj) {
                                const uint32_t y = static_cast<uint32_t>(
                                    PadCommon::Map1D(jj, static_cast<int64_t>(outD), fD, padMode));
                                const uint32_t jjU = static_cast<uint32_t>(jj);
                                for (uint32_t o = 0U; o < static_cast<uint32_t>(curOuter); ++o) {
                                    const uint32_t dstBase = baseOff + (o * outD + y) * inner32;
                                    const uint32_t srcBase = (o * inD + jjU) * inner32;
                                    for (uint32_t k = 0U; k < inner32; ++k) {
                                        idxTensor.SetValue(dstBase + k, (srcBase + k) * 4U);
                                    }
                                }
                            }
                            ++stepIdx;
                        }
                    }
                    curOuter *= outD;
                }
                if (scalarSynced) {
                    SetFlag<HardEvent::S_V>(EVENT_ID5);
                    WaitFlag<HardEvent::S_V>(EVENT_ID5);
                } else { PipeBarrier<PIPE_V>(); }
            }
        }

        AxisSrcIter iters[PADV3GRAD_MAX_DIMS];
        int64_t yCoord[PADV3GRAD_MAX_DIMS];
        PadCommon::UnpackCoord(sd, sStart, outShape, yCoord);

        const uint32_t subInBytes32 = static_cast<uint32_t>(PadCommon::AlignUp32(subInElems * 4ULL));
        for (uint64_t s = sStart; s < sEnd; ++s) {
            for (uint32_t d = 0U; d < sd; ++d) {
                iters[d].Init(yCoord[d], static_cast<int64_t>(outShape[d]), padFront[d], padBack[d], padMode);
            }
            bool firstHi = true;
            bool hiDone = false;
            while (!hiDone) {
                uint64_t hiBase = 0ULL;
                for (uint32_t d = 0U; d < sd; ++d) { hiBase += static_cast<uint64_t>(iters[d].Value()) * inStride[d]; }
                PadCommon::CopyGmToUbBytes(
                    this->xBytesPtr_ + hiBase * sizeof(T), 1U, subInElems * sizeof(T), 0ULL, scratchI8);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                if (firstHi) {
                    if constexpr (sizeof(T) == 4U) {
                        DataCopy(ping.ReinterpretCast<int8_t>(), scratchI8, subInBytes32);
                    } else { PadCommon::CastTToF32Chunked(ping, inRawT, subInElems); }
                } else {
                    if constexpr (sizeof(T) == 4U) {
                        PadCommon::AddChunked(ping, ping, scratchF32, subInElems);
                    } else {
                        PadCommon::CastTToF32Chunked(pong, inRawT, subInElems);
                        PipeBarrier<PIPE_V>();
                        PadCommon::AddChunked(ping, ping, pong, subInElems);
                    }
                }
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                firstHi = false;

                hiDone = PadCommon::AdvanceAxisIters(sd, iters, yCoord, outShape, padFront, padBack, padMode);
            }

            bool pingIsSrc = true;
            if (allPrecomputed) {
                if (foldLastOut1First) {
                    PadCommon::GatherChunked<float>(pong, ping, idxTensor, lastColAligned);
                    PipeBarrier<PIPE_V>();
                    for (uint64_t j = 1ULL; j < inLast; ++j) {
                        const uint32_t off = static_cast<uint32_t>(j * static_cast<uint64_t>(lastColAligned));
                        PadCommon::GatherChunked<float>(scratchF32, ping, idxTensor[off], lastColAligned);
                        PipeBarrier<PIPE_V>();
                        PadCommon::AddChunked<float>(pong, pong, scratchF32, lastColAligned);
                        PipeBarrier<PIPE_V>();
                    }
                    pingIsSrc = false;
                }
                for (uint32_t st = 0U; st < numSteps; ++st) {
                    LocalTensor<float> srcBuf = pingIsSrc ? ping : pong;
                    LocalTensor<float> dstBuf = pingIsSrc ? pong : ping;
                    if (steps[st].isCenter) {
                        PadCommon::GatherChunked(dstBuf, srcBuf, idxTensor[steps[st].idxOff], steps[st].countAligned);
                        PipeBarrier<PIPE_V>();
                    } else {
                        PadCommon::GatherChunked(scratchF32, srcBuf, idxTensor[steps[st].idxOff], steps[st].countAligned);
                        PipeBarrier<PIPE_V>();
                        PadCommon::AddChunked(dstBuf, dstBuf, scratchF32, steps[st].countAligned);
                        PipeBarrier<PIPE_V>();
                    }
                    if (steps[st].swapAfter) { pingIsSrc = !pingIsSrc; }
                }
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            } else {
                SetFlag<HardEvent::V_S>(EVENT_ID4);
                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                uint64_t curOuter = 1ULL;
                uint64_t inner = subInElems;
                for (uint32_t d = sd; d < rank; ++d) {
                    const uint64_t inD = inShape[d];
                    const uint64_t outD = outShape[d];
                    const int64_t fD = padFront[d];
                    const int64_t bD = padBack[d];
                    inner /= inD;
                    if (fD == 0 && bD == 0) {
                        curOuter *= outD;
                        continue;
                    }
                    LocalTensor<float> srcBuf = pingIsSrc ? ping : pong;
                    LocalTensor<float> dstBuf = pingIsSrc ? pong : ping;
                    const uint64_t dstElems = curOuter * outD * inner;
                    for (uint64_t k = 0ULL; k < dstElems; ++k) { dstBuf.SetValue(static_cast<uint32_t>(k), 0.0f); }
                    for (uint64_t o = 0ULL; o < curOuter; ++o) {
                        for (uint64_t j = 0ULL; j < inD; ++j) {
                            const uint64_t y = static_cast<uint64_t>(
                                PadCommon::Map1D(static_cast<int64_t>(j), static_cast<int64_t>(outD), fD, padMode));
                            const uint32_t sBase = static_cast<uint32_t>((o * inD + j) * inner);
                            const uint32_t dBase = static_cast<uint32_t>((o * outD + y) * inner);
                            for (uint64_t k = 0ULL; k < inner; ++k) {
                                dstBuf.SetValue(dBase + static_cast<uint32_t>(k),
                                                dstBuf.GetValue(dBase + static_cast<uint32_t>(k)) +
                                                    srcBuf.GetValue(sBase + static_cast<uint32_t>(k)));
                            }
                        }
                    }
                    pingIsSrc = !pingIsSrc;
                    curOuter *= outD;
                }
                SetFlag<HardEvent::S_V>(EVENT_ID5);
                WaitFlag<HardEvent::S_V>(EVENT_ID5);
            }

            LocalTensor<float> finalF32 = pingIsSrc ? ping : pong;
            if constexpr (sizeof(T) == 4U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
                PadCommon::CopyUbToGmBytes(this->yBytesPtr_ + s * subOutElems * 4ULL, 1U, subOutElems * 4ULL, 0ULL,
                                      finalF32.ReinterpretCast<int8_t>());
                SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
            } else {
                LocalTensor<T> outRawT = outRawI8.ReinterpretCast<T>();
                PadCommon::CastF32ToTChunked(outRawT, finalF32, subOutElems);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
                PadCommon::CopyUbToGmBytes(this->yBytesPtr_ + s * subOutElems * 2ULL, 1U, subOutElems * 2ULL, 0ULL,
                                      outRawI8);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
            }

            PadCommon::AdvanceCoord(sd, outShape, yCoord);
        }
    }

    __aicore__ inline void AddBorderRowsInPlace( const LocalTensor<T>& slotBase, const LocalTensor<T>& borderBase,
        const LocalTensor<float>& borderF32A, const LocalTensor<float>& borderF32B,
        uint32_t count, uint64_t slotRowElems, uint64_t borderRowElems) const
    {
        if constexpr (IsNativeVecAccumType<T>::value) {
            if (count > 1U && slotRowElems == borderRowElems) {
                PadCommon::AddChunked<T>(slotBase, slotBase, borderBase, static_cast<uint64_t>(count) * borderRowElems);
            } else {
                for (uint32_t i = 0U; i < count; ++i) {
                    const LocalTensor<T> dst = slotBase[static_cast<uint64_t>(i) * slotRowElems];
                    const LocalTensor<T> src = borderBase[static_cast<uint64_t>(i) * borderRowElems];
                    PadCommon::AddChunked<T>(dst, dst, src, borderRowElems);
                }
            }
            PipeBarrier<PIPE_V>();
        } else {
            for (uint32_t i = 0U; i < count; ++i) {
                const LocalTensor<T> dst = slotBase[static_cast<uint64_t>(i) * slotRowElems];
                const LocalTensor<T> src = borderBase[static_cast<uint64_t>(i) * borderRowElems];
                PadCommon::CastTToF32Chunked(borderF32A, dst, borderRowElems);
                PadCommon::CastTToF32Chunked(borderF32B, src, borderRowElems);
                PipeBarrier<PIPE_V>();
                PadCommon::AddChunked<float>(borderF32A, borderF32A, borderF32B, borderRowElems);
                PipeBarrier<PIPE_V>();
                PadCommon::CastF32ToTChunked(dst, borderF32A, borderRowElems);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void RunInPlaceLeftPadBatch( const PadV3GradTilingData* tiling, TPipe* pipe,
        uint32_t rank, uint32_t blockIdx, uint32_t usedCores,
        const uint64_t* inShape, const uint64_t* outShape, const uint64_t* inStride,
        const int64_t* padFront, const int64_t* padBack)
    {
        const uint32_t padMode = tiling->padMode;
        const uint32_t rowsPerBatchRaw = tiling->rowsPerBatch;
        const uint32_t rowsPerBatch = (rowsPerBatchRaw > 0U) ? rowsPerBatchRaw : 1U;
        const uint64_t outerOutCount = tiling->outerOutCount;
        const uint64_t inW = inShape[rank - 1U];
        const uint64_t outW = outShape[rank - 1U];
        const int64_t fW = padFront[rank - 1U];
        const int64_t bW = padBack[rank - 1U];
        const uint64_t alignElems = 32ULL / sizeof(T);
        const uint32_t leftPad = static_cast<uint32_t>(
            (alignElems - (static_cast<uint64_t>(fW) % alignElems)) % alignElems);
        const uint64_t totalValid = static_cast<uint64_t>(leftPad) + inW;
        const uint64_t alignedValid = PadCommon::AlignUp(totalValid, alignElems);
        const uint32_t rightPad = static_cast<uint32_t>(alignedValid - totalValid);

        uint64_t slotRowElems = alignedValid;
        if (tiling->hasHostPaddings != 0U) {
            if (leftPad == 0U && rightPad == 0U) { slotRowElems += alignElems; }
        } else { slotRowElems = PadCommon::AlignUp(inW + (alignElems - 1ULL), alignElems) + alignElems; }

        const uint32_t outerDims = rank - 1U;
        const uint64_t slotRowBytes = slotRowElems * sizeof(T);
        const uint64_t slotBufBytes = static_cast<uint64_t>(rowsPerBatch) * slotRowBytes;
        const uint64_t inExactRowBytes = PadCommon::AlignUp32(inW * sizeof(T));
        const uint64_t maxBorderCap = (slotRowBytes <= 1024ULL) ? 32ULL : 8ULL;
        const uint64_t borderCapRaw = 32768ULL / ((slotRowBytes > 32ULL) ? slotRowBytes : 32ULL);
        const uint64_t borderCap = (borderCapRaw > maxBorderCap)
            ? maxBorderCap
            : ((borderCapRaw < 1ULL) ? 1ULL : borderCapRaw);
        const uint64_t borderRowMaxBytes = (slotRowBytes > inExactRowBytes) ? slotRowBytes : inExactRowBytes;
        const uint64_t borderInBytes =
            (borderCap * borderRowMaxBytes > 256ULL) ? (borderCap * borderRowMaxBytes) : 256ULL;
        const uint64_t borderAccF32Bytes = (sizeof(T) == 2U)
            ? PadCommon::AlignUp32((slotRowElems + 16ULL) * 4ULL)
            : 256ULL;
        const uint64_t padTotal = (inW >= outW) ? (inW - outW) : 0ULL;
        const uint64_t maxSideCand = padTotal + 2ULL * alignElems;
        const uint64_t maxSideLim = outW + alignElems;
        const uint64_t maxSide = (maxSideCand < maxSideLim) ? maxSideCand : maxSideLim;
        const uint64_t packWorkRows =
            (slotRowElems <= 32ULL && outerOutCount >= 16ULL && padMode != PAD_MODE_EDGE && IsNativeVecAccumType<T>::value)
                ? 32ULL
                : 1ULL;
        const uint64_t packWorkBytes = packWorkRows * PadCommon::AlignUp32(maxSide * sizeof(T));
        const uint64_t stageRowsTarget = (outerOutCount < 32ULL) ? outerOutCount : 32ULL;
        const uint64_t stageWorkCandRaw = IsNativeVecAccumType<T>::value
            ? (stageRowsTarget * PadCommon::AlignUp32(maxSide * sizeof(T)))
            : (stageRowsTarget * (PadCommon::AlignUp32(maxSide * 2ULL) + 2ULL * PadCommon::AlignUp32(maxSide * 4ULL)));
        const uint64_t stageWorkCand = (stageWorkCandRaw > 16384ULL) ? 16384ULL : stageWorkCandRaw;
        const uint64_t edgeWorkBytes = (padMode == PAD_MODE_EDGE)
            ? PadCommon::AlignUp32((maxSide * 2ULL + 64ULL) * 4ULL)
            : 256ULL;

        const bool usePackOut = (outW * sizeof(T) < 32ULL) && (outerOutCount >= 16ULL);
        const uint64_t ceilCoreRows = (outerOutCount + usedCores - 1ULL) / usedCores;
        const uint64_t packOutRows = usePackOut ? ((ceilCoreRows > 512ULL) ? 512ULL : ceilCoreRows) : 0ULL;
        const uint64_t packOutWorkBytes = (packOutRows > 0ULL) ? PadCommon::AlignUp32(packOutRows * outW * sizeof(T)) : 0ULL;
        const uint64_t packOutIdxBytes = (packOutRows > 0ULL) ? PadCommon::AlignUp32(packOutRows * outW * 4ULL) : 256ULL;

        uint64_t workBytesCand = (packWorkBytes > stageWorkCand) ? packWorkBytes : stageWorkCand;
        if (borderAccF32Bytes * 2ULL > workBytesCand) { workBytesCand = borderAccF32Bytes * 2ULL; }
        if (edgeWorkBytes > workBytesCand) { workBytesCand = edgeWorkBytes; }
        if (packOutWorkBytes > workBytesCand) { workBytesCand = packOutWorkBytes; }
        const uint64_t workBytes = (workBytesCand > 1024ULL) ? workBytesCand : 1024ULL;
        const uint64_t idxBytesEach = ((packWorkRows * PadCommon::AlignUp32(maxSide * 4ULL)) > 256ULL)
                                          ? (packWorkRows * PadCommon::AlignUp32(maxSide * 4ULL))
                                          : 256ULL;

        TBuf<TPosition::VECCALC> slot0Buf;
        TBuf<TPosition::VECCALC> slot1Buf;
        TBuf<TPosition::VECCALC> borderInBuf;
        TBuf<TPosition::VECCALC> workBuf;
        TBuf<TPosition::VECCALC> foldIdx0Buf;
        TBuf<TPosition::VECCALC> foldIdx1Buf;
        TBuf<TPosition::VECCALC> packOutIdxBuf;
        pipe->InitBuffer(slot0Buf, static_cast<uint32_t>(slotBufBytes));
        pipe->InitBuffer(slot1Buf, static_cast<uint32_t>(slotBufBytes));
        pipe->InitBuffer(borderInBuf, static_cast<uint32_t>(borderInBytes));
        pipe->InitBuffer(workBuf, static_cast<uint32_t>(workBytes));
        pipe->InitBuffer(foldIdx0Buf, static_cast<uint32_t>(idxBytesEach));
        pipe->InitBuffer(foldIdx1Buf, static_cast<uint32_t>(idxBytesEach));
        if (usePackOut) { pipe->InitBuffer(packOutIdxBuf, static_cast<uint32_t>(packOutIdxBytes)); }

        bool useCyclicBatches = false;
        uint64_t rowStart = 0ULL, rowEnd = 0ULL, coreRows = 0ULL, totalCoreBatches = 0ULL;
        const uint64_t totalBatchesAll = (outerOutCount + rowsPerBatch - 1ULL) / rowsPerBatch;
        if (!PadCommon::ComputeBatchSchedule( outW * sizeof(T), outerOutCount, rowsPerBatch, blockIdx, usedCores,
                totalBatchesAll >= 2ULL * static_cast<uint64_t>(usedCores),
                useCyclicBatches, rowStart, rowEnd, coreRows, totalCoreBatches)) {
            return;
        }

        LocalTensor<T> slots[2] = {slot0Buf.Get<T>(), slot1Buf.Get<T>()};
        LocalTensor<T> borderInT = borderInBuf.Get<T>();
        LocalTensor<T> workT = workBuf.Get<T>();
        LocalTensor<float> workF32 = workBuf.Get<float>();
        LocalTensor<float> borderF32A = workF32;
        LocalTensor<float> borderF32B = workF32[static_cast<uint32_t>(borderAccF32Bytes / 4ULL)];
        LocalTensor<uint32_t> foldIdx0 = foldIdx0Buf.Get<uint32_t>();
        LocalTensor<uint32_t> foldIdx1 = foldIdx1Buf.Get<uint32_t>();

        const uint32_t lf = leftPad + static_cast<uint32_t>(fW);
        const uint32_t sentinelByteOff = (leftPad > 0U)
                                             ? 0U
                                             : static_cast<uint32_t>(inW * sizeof(T));
        if (leftPad == 0U && rightPad == 0U) {
            const uint64_t activeElems = ((coreRows < rowsPerBatch) ? coreRows : rowsPerBatch) * slotRowElems;
            PadCommon::DuplicateZero<T>(slots[0], activeElems);
            if (totalCoreBatches > 1ULL) { PadCommon::DuplicateZero<T>(slots[1], activeElems); }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
        }

        const uint64_t idxCapElems = idxBytesEach / sizeof(uint32_t);
        const uint64_t workCapElems = workBytes / sizeof(T);
        const uint64_t workCapF32 = workBytes / 4ULL;
        bool usePackedStageB = false;
        bool useVecFold = true;
        uint32_t packRows = 1U;
        uint32_t outWAlign = static_cast<uint32_t>(PadCommon::AlignUp(outW, alignElems));
        uint32_t bWAligned = 0U;
        PadCommon::FoldSeg segs[MAX_FOLD_SEGS];
        uint32_t numSegs = 0U;
        uint64_t usedIdx = 0ULL;

        if (padMode == PAD_MODE_EDGE) {
            for (uint32_t k = 0U; k < 8U; ++k) { foldIdx1.SetValue(k, 0U); }
            if (bW > 0) {
                bWAligned = static_cast<uint32_t>(PadCommon::AlignUp(static_cast<uint64_t>(bW), alignElems));
                if (bWAligned <= idxCapElems) {
                    for (uint32_t k = 0U; k < bWAligned; ++k) {
                        foldIdx0.SetValue(k, (k < static_cast<uint32_t>(bW))
                                                 ? static_cast<uint32_t>((static_cast<uint64_t>(lf) + outW + k) * sizeof(T))
                                                 : sentinelByteOff);
                    }
                } else { useVecFold = false; }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID5);
            WaitFlag<HardEvent::S_V>(EVENT_ID5);
        } else if (padMode != PAD_MODE_CONSTANT) {
            const int64_t n = static_cast<int64_t>(outW);
            const int64_t dLen = static_cast<int64_t>(inW);
            bool okL = PadCommon::BuildFoldSegments(
                0, fW, n, fW, leftPad, alignElems, padMode, static_cast<uint32_t>(sizeof(T)),
                MAX_FOLD_SEGS, sentinelByteOff, idxCapElems, foldIdx0, segs, numSegs, usedIdx, true);
            bool okR = okL && PadCommon::BuildFoldSegments(
                fW + n, dLen, n, fW, leftPad, alignElems, padMode, static_cast<uint32_t>(sizeof(T)),
                MAX_FOLD_SEGS, sentinelByteOff, idxCapElems, foldIdx0, segs, numSegs, usedIdx, true);
            useVecFold = okR;
            if (IsNativeVecAccumType<T>::value &&
                useVecFold && numSegs > 0U && numSegs <= 2U &&
                slotRowElems <= 32ULL && coreRows >= 64ULL && rowsPerBatch >= 32ULL &&
                (32ULL * slotRowElems <= workCapElems) && (32ULL * slotRowElems <= idxCapElems)) {
                usePackedStageB = true;
                packRows = 32U;
                PadCommon::InitPackedStageBIdx<T>( foldIdx0, foldIdx1, segs, numSegs, packRows, slotRowElems,
                    n, fW, padMode, leftPad, sentinelByteOff);
            }
            if (useVecFold && numSegs > 0U) {
                SetFlag<HardEvent::S_V>(EVENT_ID5);
                WaitFlag<HardEvent::S_V>(EVENT_ID5);
            }
        }

        const uint32_t packOutCapRows = static_cast<uint32_t>(packOutRows);
        LocalTensor<uint32_t> packOutIdx;
        if (usePackOut && packOutCapRows > 0U) {
            packOutIdx = packOutIdxBuf.Get<uint32_t>();
            PadCommon::InitPackOutIdx<T>(
                packOutIdx, packOutCapRows, static_cast<uint32_t>(outW), slotRowBytes, lf, alignElems);
            SetFlag<HardEvent::S_V>(EVENT_ID5);
            WaitFlag<HardEvent::S_V>(EVENT_ID5);
        }

        AxisSrcIter iters[PADV3GRAD_MAX_DIMS];
        int64_t yCoord[PADV3GRAD_MAX_DIMS];
        if (!useCyclicBatches && outerDims > 0U) { PadCommon::UnpackCoord(outerDims, rowStart, outShape, yCoord); }

        bool slotMte3Active[2] = {false, false};
        const uint32_t borderCap32 = static_cast<uint32_t>(borderCap);

        if (totalCoreBatches == 0ULL) { return; }

        for (uint64_t bIdx = 0ULL; bIdx < totalCoreBatches; ++bIdx) {
            const uint32_t s = static_cast<uint32_t>(bIdx & 1ULL);
            const event_t ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
            const uint64_t r = useCyclicBatches
                ? ((static_cast<uint64_t>(blockIdx) + bIdx * usedCores) * rowsPerBatch)
                : (rowStart + bIdx * rowsPerBatch);
            const uint64_t curLimit = useCyclicBatches ? outerOutCount : rowEnd;
            const uint32_t curRows = static_cast<uint32_t>(
                ((curLimit - r) > rowsPerBatch) ? rowsPerBatch : (curLimit - r));
            LocalTensor<T> curSlot = slots[s];

            if (useCyclicBatches && outerDims > 0U) { PadCommon::UnpackCoord(outerDims, r, outShape, yCoord); }

            {
                if (slotMte3Active[s]) {
                    WaitFlag<HardEvent::MTE3_MTE2>(ev);
                    slotMte3Active[s] = false;
                }
                const uint32_t dLast = outerDims - 1U;
                const uint64_t outLenLast = outShape[dLast];
                const int64_t fLast = padFront[dLast];
                const int64_t bLast = padBack[dLast];
                const int64_t jRightBegin = fLast + static_cast<int64_t>(outLenLast);
                const int64_t jRightEnd = static_cast<int64_t>(inShape[dLast]);
                uint32_t offset = 0U;
                while (offset < curRows) {
                    const uint64_t yLast0 = static_cast<uint64_t>(yCoord[dLast]);
                    const uint64_t remInAxis = outLenLast - yLast0;
                    const uint32_t runLen = ((curRows - offset) < remInAxis)
                                                ? (curRows - offset)
                                                : static_cast<uint32_t>(remInAxis);
                    const uint64_t runEnd = yLast0 + runLen;
                    const bool needLeft = this->LeftPadOverlapsRun(yLast0, runEnd, outLenLast, fLast, padMode);
                    const bool needRight = this->RightPadOverlapsRun(yLast0, runEnd, outLenLast, bLast, padMode);

                    for (uint32_t d = 0U; d < dLast; ++d) {
                        iters[d].Init(yCoord[d], static_cast<int64_t>(outShape[d]), padFront[d], padBack[d], padMode);
                    }

                    bool firstHi = true;
                    bool hiDone = false;
                    while (!hiDone) {
                        uint64_t hiBase = 0ULL;
                        for (uint32_t d = 0U; d < dLast; ++d) {
                            hiBase += static_cast<uint64_t>(iters[d].Value()) * inStride[d];
                        }
                        const uint64_t centerInOff = hiBase + (yLast0 + static_cast<uint64_t>(fLast)) * inW;
                        if (firstHi) {
                            PadCommon::CopyGmToUbInPlace<T>( this->xBytesPtr_ + centerInOff * sizeof(T),
                                runLen, inW, leftPad, rightPad, slotRowElems,
                                curSlot[static_cast<uint64_t>(offset) * slotRowElems]);
                            SetFlag<HardEvent::MTE2_V>(ev);
                            WaitFlag<HardEvent::MTE2_V>(ev);
                            firstHi = false;
                        } else {
                            uint32_t done = 0U;
                            while (done < runLen) {
                                const uint32_t cLen = ((runLen - done) > borderCap32) ? borderCap32 : (runLen - done);
                                PadCommon::CopyGmToUbInPlace<T>(
                                    this->xBytesPtr_ + (centerInOff + static_cast<uint64_t>(done) * inW) * sizeof(T),
                                    cLen, inW, leftPad, rightPad, alignedValid, borderInT);
                                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                                AddBorderRowsInPlace( curSlot[static_cast<uint64_t>(offset + done) * slotRowElems],
                                    borderInT, borderF32A, borderF32B, cLen, slotRowElems, alignedValid);
                                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                                done += cLen;
                            }
                        }

                        const bool needSide[2] = {needLeft, needRight};
                        const int64_t sideStart[2] = {0, jRightBegin};
                        const int64_t sideEnd[2] = {fLast, jRightEnd};
                        const bool canDisjointAdd = IsNativeVecAccumType<T>::value &&
                            padMode != PAD_MODE_EDGE &&
                            fLast <= static_cast<int64_t>(outLenLast) &&
                            bLast <= static_cast<int64_t>(outLenLast);
                        for (uint32_t side = 0U; side < 2U; ++side) {
                            if (!needSide[side]) { continue; }
                            int64_t jCur = sideStart[side];
                            while (jCur < sideEnd[side]) {
                                const int64_t rem = sideEnd[side] - jCur;
                                const uint32_t cLen = (rem > static_cast<int64_t>(borderCap32))
                                                          ? borderCap32
                                                          : static_cast<uint32_t>(rem);
                                PadCommon::CopyGmToUbInPlace<T>(
                                    this->xBytesPtr_ + (hiBase + static_cast<uint64_t>(jCur) * inW) * sizeof(T),
                                    cLen, inW, leftPad, rightPad, alignedValid, borderInT);
                                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                                bool anyDisjointAdded = false;
                                for (uint32_t k = 0U; k < cLen; ++k) {
                                    const int64_t y = PadCommon::Map1D(
                                        jCur + static_cast<int64_t>(k), static_cast<int64_t>(outLenLast), fLast, padMode);
                                    if (y >= static_cast<int64_t>(yLast0) && y < static_cast<int64_t>(runEnd)) {
                                        const uint32_t dstRowIdx = offset + static_cast<uint32_t>(static_cast<uint64_t>(y) - yLast0);
                                        if (canDisjointAdd) {
                                            PadCommon::AddChunked<T>(
                                                curSlot[static_cast<uint64_t>(dstRowIdx) * slotRowElems],
                                                curSlot[static_cast<uint64_t>(dstRowIdx) * slotRowElems],
                                                borderInT[static_cast<uint64_t>(k) * alignedValid], alignedValid);
                                            anyDisjointAdded = true;
                                        } else {
                                            AddBorderRowsInPlace(
                                                curSlot[static_cast<uint64_t>(dstRowIdx) * slotRowElems],
                                                borderInT[static_cast<uint64_t>(k) * alignedValid],
                                                borderF32A, borderF32B, 1U, slotRowElems, alignedValid);
                                        }
                                    }
                                }
                                if (canDisjointAdd && anyDisjointAdded) { PipeBarrier<PIPE_V>(); }
                                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                                jCur += static_cast<int64_t>(cLen);
                            }
                        }

                        hiDone = PadCommon::AdvanceAxisIters(
                            dLast, iters, yCoord, outShape, padFront, padBack, padMode);
                    }

                    offset += runLen;
                    PadCommon::AdvanceCoord(dLast + 1U, outShape, yCoord, runLen);
                }
            }

            // ---- In-Place Stage B: batch-stage folding with WholeReduceSum (EDGE) & zero per-row PipeBarrier ----
            if (padMode == PAD_MODE_EDGE) {
                const uint64_t slotRowBlocks = slotRowBytes >> 5;
                const uint32_t tailIdx = lf + static_cast<uint32_t>(outW) - 1U;
                const uint32_t bStartElem = lf + static_cast<uint32_t>(outW);
                const uint32_t bAlignMask = static_cast<uint32_t>(alignElems) - 1U;
                const uint32_t bAlignElem = bStartElem & ~bAlignMask;
                const uint32_t bOffInBlk = bStartElem & bAlignMask;
                const uint32_t lF32Stride = (fW > 0 && lf <= 64U) ? static_cast<uint32_t>(PadCommon::AlignUp(lf, 8ULL)) : 0U;
                const uint32_t rEndInBlk = bOffInBlk + static_cast<uint32_t>(bW);
                const uint32_t rF32Stride = (bW > 0 && rEndInBlk <= 64U) ? static_cast<uint32_t>(PadCommon::AlignUp(rEndInBlk, 8ULL)) : 0U;
                uint32_t wholeMaxRows = (sizeof(T) == 4U) ? 128U : 64U;
                if constexpr (IsSameType<T, half>::value) {
                    const uint32_t workCapF32Edge = static_cast<uint32_t>(workBytes >> 2);
                    const uint32_t perRowCast = lF32Stride + rF32Stride;
                    if (workCapF32Edge <= 128U || perRowCast == 0U) {
                        wholeMaxRows = 0U;
                    } else {
                        const uint32_t fitRows = (workCapF32Edge - 128U) / perRowCast;
                        wholeMaxRows = (fitRows > 64U) ? 64U : fitRows;
                    }
                }
                const bool useWholeL = IsNativeVecAccumType<T>::value && (fW > 0) &&
                    (slotRowBlocks <= 255ULL) && (lf <= 64U) && (workBytes >= 1024ULL) && (wholeMaxRows > 0U);
                const bool useWholeR = IsNativeVecAccumType<T>::value && (bW > 0) &&
                    (slotRowBlocks <= 255ULL) && (static_cast<uint64_t>(bOffInBlk) + static_cast<uint64_t>(bW) <= 64ULL) &&
                    (workBytes >= 1024ULL) && (wholeMaxRows > 0U);
                if (useWholeL || useWholeR) {
                    PadCommon::EdgeWholeFoldInPlace<T>(
                        curSlot, workF32, curRows, slotRowElems, slotRowBytes, outW, lf, fW, bW,
                        wholeMaxRows, lF32Stride, rF32Stride, bAlignElem, bOffInBlk, useWholeL, useWholeR);
                }
                if (fW > 0 && !useWholeL) {
                    const uint32_t lStride = (sizeof(T) == 4U) ? 0U : static_cast<uint32_t>(PadCommon::AlignUp(lf + 16ULL, 8ULL));
                    const uint32_t rTmpStride = static_cast<uint32_t>(PadCommon::AlignUp(lf, 8ULL));
                    const uint32_t perRowL = lStride + rTmpStride + 8U;
                    const uint32_t maxKL = (workCapF32 >= perRowL) ? static_cast<uint32_t>(workCapF32 / perRowL) : 0U;
                    if (maxKL > 0U) {
                        for (uint32_t i = 0U; i < curRows; i += maxKL) {
                            const uint32_t kRows = ((curRows - i) > maxKL) ? maxKL : (curRows - i);
                            LocalTensor<float> lF32Base = workF32;
                            LocalTensor<float> rTmpBase = workF32[kRows * lStride];
                            LocalTensor<float> rOutBase = workF32[kRows * (lStride + rTmpStride)];
                            if constexpr (sizeof(T) != 4U) {
                                for (uint32_t k = 0U; k < kRows; ++k) {
                                    Cast(lF32Base[k * lStride], curSlot[static_cast<uint64_t>(i + k) * slotRowElems],
                                         RoundMode::CAST_NONE, static_cast<int32_t>(lf + 16U));
                                }
                                PipeBarrier<PIPE_V>();
                            }
                            for (uint32_t k = 0U; k < kRows; ++k) {
                                LocalTensor<float> srcRow = (sizeof(T) == 4U)
                                    ? curSlot[static_cast<uint64_t>(i + k) * slotRowElems].template ReinterpretCast<float>()
                                    : lF32Base[k * lStride];
                                ReduceSum<float>(rOutBase[k * 8U], srcRow, rTmpBase[k * rTmpStride], static_cast<int32_t>(lf));
                            }
                            PipeBarrier<PIPE_V>();
                            SetVectorMask<float>(0, 1ULL);
                            PipeBarrier<PIPE_V>();
                            for (uint32_t k = 0U; k < kRows; ++k) {
                                LocalTensor<float> dstPt = (sizeof(T) == 4U)
                                    ? curSlot[static_cast<uint64_t>(i + k) * slotRowElems + lf].template ReinterpretCast<float>()
                                    : lF32Base[k * lStride + lf];
                                Add<float, false>(dstPt, dstPt, rOutBase[k * 8U], MASK_PLACEHOLDER, 1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                            }
                            ResetMask();
                            PipeBarrier<PIPE_V>();
                            if constexpr (sizeof(T) != 4U) {
                                for (uint32_t k = 0U; k < kRows; ++k) {
                                    Cast(curSlot[static_cast<uint64_t>(i + k) * slotRowElems + lf],
                                         lF32Base[k * lStride + lf], RoundMode::CAST_RINT, 16);
                                }
                                PipeBarrier<PIPE_V>();
                            }
                        }
                    } else { PadCommon::EdgeScalarSideFold<T>(curSlot, curRows, slotRowElems, lf, leftPad, fW); }
                }
                if (bW > 0 && !useWholeR) {
                    const uint32_t tailBase16 = tailIdx & ~15U;
                    const uint32_t tailBase8 = tailIdx & ~7U;
                    const uint64_t tailMask8 = 1ULL << (tailIdx & 7U);
                    const uint32_t rHalfF32 = (sizeof(T) == 4U) ? 0U : static_cast<uint32_t>(PadCommon::AlignUp(bWAligned, 16ULL) / 2ULL);
                    const uint32_t perRowR = (sizeof(T) == 4U) ? (bWAligned * 2U + 16U) : (rHalfF32 + bWAligned * 2U + 32U);
                    const uint32_t maxKR = (useVecFold && workCapF32 >= perRowR) ? static_cast<uint32_t>(workCapF32 / perRowR) : 0U;
                    if (maxKR > 0U) {
                        for (uint32_t i = 0U; i < curRows; i += maxKR) {
                            const uint32_t kRows = ((curRows - i) > maxKR) ? maxKR : (curRows - i);
                            const uint32_t f32Hdr = (sizeof(T) == 4U) ? 0U : 16U;
                            LocalTensor<float> tailF32Base = workF32;
                            LocalTensor<float> rOutBase = workF32[kRows * (f32Hdr + bWAligned * 2U)];
                            LocalTensor<float> rVecBase = workF32[kRows * (f32Hdr + 8U + bWAligned * 2U)];
                            LocalTensor<float> bF32Base = workF32[kRows * f32Hdr];
                            LocalTensor<float> rTmpBase = workF32[kRows * (f32Hdr + bWAligned)];
                            if constexpr (sizeof(T) == 4U) {
                                rOutBase = workF32;
                                rVecBase = workF32[kRows * 8U];
                                bF32Base = workF32[kRows * 16U];
                                rTmpBase = workF32[kRows * (16U + bWAligned)];
                                for (uint32_t k = 0U; k < kRows; ++k) {
                                    PadCommon::GatherChunked<float>(bF32Base[k * bWAligned],
                                        curSlot[static_cast<uint64_t>(i + k) * slotRowElems].template ReinterpretCast<float>(), foldIdx0, bWAligned);
                                }
                                PipeBarrier<PIPE_V>();
                            } else {
                                LocalTensor<uint16_t> bHalfBase = workF32[kRows * (32U + bWAligned * 2U)].template ReinterpretCast<uint16_t>();
                                for (uint32_t k = 0U; k < kRows; ++k) {
                                    LocalTensor<T> inRow = curSlot[static_cast<uint64_t>(i + k) * slotRowElems];
                                    PadCommon::GatherChunked<uint16_t>(bHalfBase[k * bWAligned], inRow.template ReinterpretCast<uint16_t>(), foldIdx0, bWAligned);
                                    Cast(tailF32Base[k * 16U], inRow[tailBase16], RoundMode::CAST_NONE, 16);
                                }
                                PipeBarrier<PIPE_V>();
                                for (uint32_t k = 0U; k < kRows; ++k) {
                                    Cast(bF32Base[k * bWAligned], bHalfBase[k * bWAligned].template ReinterpretCast<T>(), RoundMode::CAST_NONE, static_cast<int32_t>(bWAligned));
                                }
                                PipeBarrier<PIPE_V>();
                            }
                            for (uint32_t k = 0U; k < kRows; ++k) {
                                ReduceSum<float>(rOutBase[k * 8U], bF32Base[k * bWAligned], rTmpBase[k * bWAligned], static_cast<int32_t>(bW));
                            }
                            PipeBarrier<PIPE_V>();
                            for (uint32_t k = 0U; k < kRows; ++k) {
                                Gather(rVecBase[k * 8U], rOutBase[k * 8U], foldIdx1, 0U, 8U);
                            }
                            PipeBarrier<PIPE_V>();
                            SetVectorMask<float>(0, tailMask8);
                            PipeBarrier<PIPE_V>();
                            for (uint32_t k = 0U; k < kRows; ++k) {
                                LocalTensor<float> dstTail = (sizeof(T) == 4U)
                                    ? curSlot[static_cast<uint64_t>(i + k) * slotRowElems + tailBase8].template ReinterpretCast<float>()
                                    : tailF32Base[k * 16U + (tailBase8 - tailBase16)];
                                Add<float, false>(dstTail, dstTail, rVecBase[k * 8U], MASK_PLACEHOLDER, 1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                            }
                            ResetMask();
                            PipeBarrier<PIPE_V>();
                            if constexpr (sizeof(T) != 4U) {
                                for (uint32_t k = 0U; k < kRows; ++k) {
                                    Cast(curSlot[static_cast<uint64_t>(i + k) * slotRowElems + tailBase16],
                                         tailF32Base[k * 16U], RoundMode::CAST_RINT, 16);
                                }
                                PipeBarrier<PIPE_V>();
                            }
                        }
                    } else {
                        PadCommon::EdgeScalarSideFold<T>(curSlot, curRows, slotRowElems, tailIdx, lf + static_cast<uint32_t>(outW), bW);
                    }
                }
            } else if (padMode != PAD_MODE_CONSTANT) {
                if (useVecFold && numSegs > 0U) {
                    PadCommon::FoldVecSegmentsInPlace<T>( curSlot, workT, workF32, foldIdx0, foldIdx1, segs, numSegs,
                        curRows, slotRowElems, lf, leftPad, packRows, outWAlign,
                        workCapElems, workCapF32, outW, fW, padMode, usePackedStageB);
                } else if (!useVecFold) {
                    PadCommon::ScalarFoldInPlace<T>(
                        curSlot, workF32, curRows, slotRowElems, inW, outW, fW, padMode, leftPad, lf, true);
                }
            }

            // ---- In-Place Stage C: UB Pack-Write (for narrow <32B rows like p20) or Strided 2D CopyOut ----
            PadCommon::PackOutSlotRows<T>( this->yBytesPtr_, curSlot, workT, packOutIdx, r, curRows,
                usePackOut ? packOutCapRows : 0U, rowsPerBatch,
                slotRowElems, slotRowBytes, outW, alignElems, lf, ev, slotMte3Active[s]);

        }

        if (slotMte3Active[0]) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
        if (slotMte3Active[1]) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
    }

    __attribute__((noinline)) __aicore__ void RunGeneralPadAccum( const PadV3GradTilingData* tiling, TPipe* pipe,
        uint32_t rank, uint32_t blockIdx, uint32_t usedCores,
        const uint64_t* inShape, const uint64_t* outShape, const uint64_t* inStride,
        const int64_t* padFront, const int64_t* padBack)
    {
        const uint32_t padMode = tiling->padMode;
        const uint32_t rowsPerBatchRaw = tiling->rowsPerBatch;
        const uint64_t outerOutCount = tiling->outerOutCount;

        const uint64_t inW = inShape[rank - 1U];
        const uint64_t outW = outShape[rank - 1U];
        const uint64_t alignElems = 32ULL / sizeof(T);
        const uint64_t strideAlign = (alignElems > 8ULL) ? alignElems : 8ULL;
        const uint64_t inRowStride = PadCommon::AlignUp(inW + 1ULL, strideAlign);
        const uint64_t outRowStride = PadCommon::AlignUp(outW, strideAlign);
        const uint64_t perRowUbGen =
            2ULL * inRowStride * sizeof(T) + ((sizeof(T) == 2U) ? (outRowStride * sizeof(T)) : 0ULL) +
            inRowStride * 4ULL + outRowStride * 4ULL;
        const uint64_t maxSafeRows = (tiling->ubBudgetBytes > 40960ULL && perRowUbGen > 0ULL)
            ? ((tiling->ubBudgetBytes - 40960ULL) / perRowUbGen)
            : 1ULL;
        uint32_t rowsPerBatch = (rowsPerBatchRaw > 0U) ? rowsPerBatchRaw : 1U;
        if (static_cast<uint64_t>(rowsPerBatch) > maxSafeRows) {
            rowsPerBatch = (maxSafeRows >= 1ULL) ? static_cast<uint32_t>(maxSafeRows) : 1U;
        }
        const uint64_t inQueueBytes = static_cast<uint64_t>(rowsPerBatch) * inRowStride * sizeof(T);
        const uint64_t outQueueBytes = static_cast<uint64_t>(rowsPerBatch) * outRowStride * sizeof(T);
        const uint64_t rowAccBytes = static_cast<uint64_t>(rowsPerBatch) * inRowStride * sizeof(float);
        const uint64_t outAccBytes = static_cast<uint64_t>(rowsPerBatch) * outRowStride * sizeof(float);
        const bool reservePackedStageB = (inRowStride <= 32ULL && outRowStride <= 32ULL && outerOutCount >= 16ULL &&
             padMode != PAD_MODE_EDGE && outW > 1ULL);
        uint64_t workBytes = (inRowStride * sizeof(float) * 2ULL + 256ULL > 256ULL)
                                 ? (inRowStride * sizeof(float) * 2ULL + 256ULL)
                                 : 256ULL;
        if (reservePackedStageB) {
            const uint64_t packWorkBytes = 64ULL * outRowStride * sizeof(float) + 256ULL;
            if (packWorkBytes > workBytes) { workBytes = packWorkBytes; }
        }
        const uint64_t padTotal = (inW >= outW) ? (inW - outW) : 0ULL;
        const uint64_t foldIdxCapElems = reservePackedStageB
            ? MAX_FOLD_IDX_ELEMS
            : ((PadCommon::AlignUp(padTotal * 2ULL + 256ULL, 8ULL) < MAX_FOLD_IDX_ELEMS)
                   ? PadCommon::AlignUp(padTotal * 2ULL + 256ULL, 8ULL)
                   : MAX_FOLD_IDX_ELEMS);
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

        const int64_t fW = padFront[rank - 1U];
        const int64_t bW = padBack[rank - 1U];

        const uint32_t outerDims = rank - 1U;
        bool outerAllNoPad = true;
        for (uint32_t d = 0U; d < outerDims; ++d) {
            if (padFront[d] != 0 || padBack[d] != 0) {
                outerAllNoPad = false;
                break;
            }
        }

        bool useCyclicBatches = false;
        uint64_t rowStart = 0ULL, rowEnd = 0ULL, coreRows = 0ULL, totalCoreBatches = 0ULL;
        if (!PadCommon::ComputeBatchSchedule(
                outW * sizeof(T), outerOutCount, rowsPerBatch, blockIdx, usedCores, !outerAllNoPad,
                useCyclicBatches, rowStart, rowEnd, coreRows, totalCoreBatches)) {
            return;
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
        const bool isTinyWorkload = (coreRows * inW <= 128ULL) && (padTotal <= 16ULL) && (outW > 1ULL);
        const uint32_t sentinelByteOff = static_cast<uint32_t>(inW * 4ULL);
        const bool alignedCenter = ((fW & 7LL) == 0LL);

        bool useVecFold = false;
        bool usePackedStageB = false;
        uint32_t packRows = 1U;
        PadCommon::FoldSeg segs[MAX_FOLD_SEGS];
        uint32_t numSegs = 0U;
        uint32_t bWAligned = 0U;
        if (outW > 1ULL && !isTinyWorkload) {
            if (padMode == PAD_MODE_EDGE) {
                useVecFold = true;
                for (uint32_t k = 0U; k < 8U; ++k) { foldIdx.SetValue(k, 0U); }
                if (bW > 0) {
                    bWAligned = static_cast<uint32_t>(PadCommon::AlignUp(static_cast<uint64_t>(bW), 8ULL));
                    if (8ULL + bWAligned <= foldIdxCapElems) {
                        for (uint32_t k = 0U; k < bWAligned; ++k) { foldIdx.SetValue(8U + k, sentinelByteOff); }
                        for (int64_t k = 0; k < bW; ++k) {
                            foldIdx.SetValue(8U + static_cast<uint32_t>(k),
                                             static_cast<uint32_t>((fW + static_cast<int64_t>(outW) + k) * 4LL));
                        }
                    } else { useVecFold = false; }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID5);
                WaitFlag<HardEvent::S_V>(EVENT_ID5);
            } else {
                const int64_t n = static_cast<int64_t>(outW);
                const int64_t dLen = static_cast<int64_t>(inW);
                uint64_t usedIdx = 0ULL;
                const bool tryPack = reservePackedStageB && (coreRows >= 128ULL) && (rowsPerBatch >= 64ULL);
                if (tryPack) {
                    bool okL = PadCommon::BuildFoldSegments(
                        0, fW, n, fW, 0U, 8ULL, padMode, 4U, MAX_FOLD_SEGS, sentinelByteOff, foldIdxCapElems, foldIdx, segs, numSegs, usedIdx, false);
                    bool okR = okL && PadCommon::BuildFoldSegments(
                        fW + n, dLen, n, fW, 0U, 8ULL, padMode, 4U, MAX_FOLD_SEGS, sentinelByteOff, foldIdxCapElems, foldIdx, segs, numSegs, usedIdx, false);
                    if (okR && numSegs > 0U) {
                        const uint64_t perRowIdx = static_cast<uint64_t>(1U + numSegs) * outRowStride;
                        uint64_t maxPack = foldIdxCapElems / perRowIdx;
                        if (maxPack > 64ULL) { maxPack = 64ULL; }
                        if (maxPack > rowsPerBatch) { maxPack = rowsPerBatch; }
                        if (maxPack >= 4ULL) {
                            usePackedStageB = true;
                            useVecFold = true;
                            packRows = static_cast<uint32_t>(maxPack);
                            PadCommon::InitGeneralPackedStageBIdx(
                                foldIdx, segs, numSegs, packRows, inRowStride, outRowStride,
                                static_cast<uint32_t>(outW), fW, sentinelByteOff, padMode);
                        }
                    }
                }
                if (!usePackedStageB) {
                    numSegs = 0U;
                    usedIdx = 0ULL;
                    bool okL = PadCommon::BuildFoldSegments(
                        0, fW, n, fW, 0U, 8ULL, padMode, 4U, MAX_FOLD_SEGS, sentinelByteOff, foldIdxCapElems, foldIdx, segs, numSegs, usedIdx, true);
                    bool okR = okL && PadCommon::BuildFoldSegments(
                        fW + n, dLen, n, fW, 0U, 8ULL, padMode, 4U, MAX_FOLD_SEGS, sentinelByteOff, foldIdxCapElems, foldIdx, segs, numSegs, usedIdx, true);
                    useVecFold = okR;
                    if (numSegs > 0U && useVecFold) {
                        SetFlag<HardEvent::S_V>(EVENT_ID5);
                        WaitFlag<HardEvent::S_V>(EVENT_ID5);
                    }
                }
            }
        }
        if (outW > 1ULL && !isTinyWorkload && !alignedCenter && !usePackedStageB) {
            PadCommon::DuplicateChunked<uint32_t>(centerIdx, sentinelByteOff, outRowStride);
            PipeBarrier<PIPE_V>();
            ArithProgression<int32_t>( centerIdx.ReinterpretCast<int32_t>(),
                static_cast<int32_t>(fW * 4LL), 4, static_cast<int32_t>(outW));
            ResetMask();
            PipeBarrier<PIPE_V>();
        }

        const uint64_t inReadyRowBytes = PadCommon::AlignUp32(inW * sizeof(T));
        const uint64_t inReadyRowElems = inReadyRowBytes / sizeof(T);
        const bool inWMultipleOf8 = ((inW & 7ULL) == 0ULL);

        AxisSrcIter iters[PADV3GRAD_MAX_DIMS];
        int64_t yCoord[PADV3GRAD_MAX_DIMS];
        if (!useCyclicBatches && !outerAllNoPad && outerDims > 0U) {
            PadCommon::UnpackCoord(outerDims, rowStart, outShape, yCoord);
        }

        const uint64_t zeroRows = (coreRows < rowsPerBatch) ? coreRows : rowsPerBatch;
        PadCommon::DuplicateChunked<float>(rowAcc, 0.0f, zeroRows * inRowStride);
        PipeBarrier<PIPE_V>();

        for (uint64_t bIdx = 0ULL; bIdx < totalCoreBatches; ++bIdx) {
            const uint64_t r = useCyclicBatches
                ? ((static_cast<uint64_t>(blockIdx) + bIdx * usedCores) * rowsPerBatch)
                : (rowStart + bIdx * rowsPerBatch);
            const uint64_t curLimit = useCyclicBatches ? outerOutCount : rowEnd;
            const uint32_t curRows = static_cast<uint32_t>(
                ((curLimit - r) > rowsPerBatch) ? rowsPerBatch : (curLimit - r));
            if (useCyclicBatches && !outerAllNoPad && outerDims > 0U) {
                PadCommon::UnpackCoord(outerDims, r, outShape, yCoord);
            }

            // ---- Stage A: Outer folding into rowAcc[0..curRows-1, 0..inW-1] ----
            this->RunStageABulkFoldBatch( r, curRows, rowsPerBatch, outerDims, outerAllNoPad,
                inW, inReadyRowElems, inRowStride, inWMultipleOf8,
                padMode, inShape, outShape, inStride, padFront, padBack, iters, yCoord, inQueue, rowAcc, workF32);

            // ---- Stage B: Vectorized last-dim 1D folding rowAcc -> outAcc ----
            if (outW < outRowStride && !usePackedStageB) {
                PadCommon::DuplicateChunked<float>(outAcc, 0.0f, static_cast<uint64_t>(curRows) * outRowStride);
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
                    const uint32_t copyBytes = static_cast<uint32_t>(PadCommon::AlignUp32(outW * 4ULL));
                    for (uint32_t i = 0U; i < curRows; ++i) {
                        LocalTensor<float> inRow = rowAcc[i * inRowStride];
                        LocalTensor<float> outRow = outAcc[i * outRowStride];
                        DataCopy(outRow.ReinterpretCast<int8_t>(),
                                 inRow[static_cast<uint32_t>(fW)].template ReinterpretCast<int8_t>(), copyBytes);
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
                            outRow.SetValue(static_cast<uint32_t>(y), inRow.GetValue(static_cast<uint32_t>(fW + y)));
                        }
                    }
                    PadCommon::ScalarFoldF32Borders(inRow, outRow, fW, n, dLen, padMode);
                }
                SetFlag<HardEvent::S_V>(EVENT_ID5);
                WaitFlag<HardEvent::S_V>(EVENT_ID5);
            } else if (usePackedStageB) {
                const uint32_t packElems = packRows * static_cast<uint32_t>(outRowStride);
                uint32_t i = 0U;
                while (i < curRows) {
                    const uint32_t kRows = ((curRows - i) > packRows) ? packRows : (curRows - i);
                    const uint32_t kElems = kRows * static_cast<uint32_t>(outRowStride);
                    LocalTensor<float> inBase = rowAcc[i * inRowStride];
                    LocalTensor<float> outBase = outAcc[i * outRowStride];
                    PadCommon::GatherChunked(outBase, inBase, foldIdx, kElems);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t s = 0U; s < numSegs; ++s) {
                        const uint32_t segBase = (1U + s) * packElems;
                        PadCommon::GatherChunked(workF32, inBase, foldIdx[segBase], kElems);
                        PipeBarrier<PIPE_V>();
                        PadCommon::AddChunked(outBase, outBase, workF32, kElems);
                        PipeBarrier<PIPE_V>();
                    }
                    i += kRows;
                }
            } else {
                // Step B1: center slice outRow[0..outW-1] = inRow[fW..fW+outW-1]
                if (alignedCenter) {
                    const uint32_t copyBytes = static_cast<uint32_t>(PadCommon::AlignUp32(outW * 4ULL));
                    for (uint32_t i = 0U; i < curRows; ++i) {
                        LocalTensor<float> inRow = rowAcc[i * inRowStride];
                        LocalTensor<float> outRow = outAcc[i * outRowStride];
                        DataCopy(outRow.ReinterpretCast<int8_t>(),
                                 inRow[static_cast<uint32_t>(fW)].template ReinterpretCast<int8_t>(), copyBytes);
                    }
                } else {
                    for (uint32_t i = 0U; i < curRows; ++i) {
                        LocalTensor<float> inRow = rowAcc[i * inRowStride];
                        LocalTensor<float> outRow = outAcc[i * outRowStride];
                        PadCommon::GatherChunked(outRow, inRow, centerIdx, static_cast<uint32_t>(outRowStride));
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
                                PadCommon::GatherChunked(workF32, inRow, foldIdx[8U], bWAligned);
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
                                PadCommon::GatherChunked(workF32, inRow, foldIdx[segs[s].idxOff], segs[s].vecLen);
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
                        PadCommon::ScalarFoldF32Borders(
                            rowAcc[i * inRowStride], outAcc[i * outRowStride], fW, n, dLen, padMode);
                    }
                    SetFlag<HardEvent::S_V>(EVENT_ID5);
                    WaitFlag<HardEvent::S_V>(EVENT_ID5);
                }
            }

            // ---- Stage C: Batched Cast (if 2B) + Direct 2D CopyOut ----
            __gm__ uint8_t* dstGmPtr = this->yBytesPtr_ + r * outW * sizeof(T);
            const uint64_t outCopyBytes = outW * sizeof(T);
            if constexpr (sizeof(T) == 4U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
                PadCommon::CopyUbToGmBytes(dstGmPtr, curRows, outCopyBytes, 0ULL, outAcc.ReinterpretCast<int8_t>());
                SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
            } else {
                LocalTensor<T> outLocal = outQueue1.AllocTensor<T>();
                Cast(outLocal, outAcc, RoundMode::CAST_RINT, static_cast<int32_t>(curRows * outRowStride));
                outQueue1.EnQue(outLocal);
                LocalTensor<T> outReady = outQueue1.DeQue<T>();
                PadCommon::CopyUbToGmBytes(dstGmPtr, curRows, outCopyBytes, 0ULL, outReady.template ReinterpretCast<int8_t>());
                outQueue1.FreeTensor(outReady);
            }
        }
    }

public:
    __aicore__ inline void Run( GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        if (tiling == nullptr) { return; }
        const uint32_t usedCores = (tiling->usedCores > 0U) ? tiling->usedCores : 1U;
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t rank = tiling->rank;
        if (blockIdx >= usedCores || rank == 0U || rank > PADV3GRAD_MAX_DIMS) { return; }
        const uint32_t hasHostPaddings = tiling->hasHostPaddings;
        const uint32_t superSplitDim = tiling->superSplitDim;

        uint64_t inShape[PADV3GRAD_MAX_DIMS];
        uint64_t outShape[PADV3GRAD_MAX_DIMS];
        uint64_t inStride[PADV3GRAD_MAX_DIMS];
        int64_t padFront[PADV3GRAD_MAX_DIMS];
        int64_t padBack[PADV3GRAD_MAX_DIMS];
        this->InitShapeAndPaddings(x, paddings, y, tiling, pipe, rank, inShape, outShape, inStride, padFront, padBack);

        if (superSplitDim > 0U && superSplitDim <= rank - 2U && rank >= 3U) {
            RunSuperPlane(tiling, pipe, rank, blockIdx, usedCores, inShape, outShape, inStride, padFront, padBack);
            return;
        }
        bool canInPlace = (tiling->useInPlacePad != 0U);
        if (canInPlace && hasHostPaddings == 0U) {
            const uint64_t outW = outShape[rank - 1U];
            const int64_t fW = padFront[rank - 1U];
            const int64_t bW = padBack[rank - 1U];
            const uint32_t pm = tiling->padMode;
            canInPlace = (pm == PAD_MODE_REFLECT)
                ? (fW < static_cast<int64_t>(outW) && bW < static_cast<int64_t>(outW))
                : (fW <= static_cast<int64_t>(outW) && bW <= static_cast<int64_t>(outW));
        }
        if (canInPlace) {
            RunInPlaceLeftPadBatch(tiling, pipe, rank, blockIdx, usedCores,
                                   inShape, outShape, inStride, padFront, padBack);
            return;
        }
        RunGeneralPadAccum(tiling, pipe, rank, blockIdx, usedCores, inShape, outShape, inStride, padFront, padBack);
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
        if (r != 0 && ((r < 0) != (b < 0))) { --q; }
        return q;
    }

    __aicore__ inline float ReduceGmRangeToScalar( uint64_t gmElemStart, int64_t count,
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
                PadCommon::CastTToF32Chunked(tmpF32, inReady, cur);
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

    __aicore__ inline void AddSegment(
        bool isReverse, uint64_t inRowElemBase, int64_t jStart, int64_t yLocalRef, int64_t segLen,
        const LocalTensor<float>& accF32, const LocalTensor<float>& srcF32,
        const LocalTensor<float>& gatherDst, const LocalTensor<uint32_t>& gatherIdx, uint32_t sentinelByteOff)
    {
        if (segLen <= 0) { return; }
        LocalTensor<T> inLocal = inQueue_.AllocTensor<T>();
        this->CopyGmToUbElems(inRowElemBase + static_cast<uint64_t>(jStart), static_cast<uint32_t>(segLen), inLocal);
        inQueue_.EnQue(inLocal);
        LocalTensor<T> inReady = inQueue_.DeQue<T>();
        if (!isReverse && yLocalRef == 0) {
            if constexpr (sizeof(T) == 4U) {
                PadCommon::AddChunked(accF32, accF32, inReady.template ReinterpretCast<float>(), static_cast<uint64_t>(segLen));
            } else {
                PadCommon::CastTToF32Chunked(srcF32, inReady, static_cast<uint64_t>(segLen));
                PipeBarrier<PIPE_V>();
                PadCommon::AddChunked(accF32, accF32, srcF32, static_cast<uint64_t>(segLen));
            }
            PipeBarrier<PIPE_V>();
            inQueue_.FreeTensor(inReady);
            return;
        }
        if constexpr (sizeof(T) == 4U) {
            uint64_t done = 0ULL;
            while (done < static_cast<uint64_t>(segLen)) {
                const uint32_t cur = ((static_cast<uint64_t>(segLen) - done) > 8192ULL)
                                         ? 8192U : static_cast<uint32_t>(static_cast<uint64_t>(segLen) - done);
                Adds(srcF32[done], inReady.template ReinterpretCast<float>()[done], 0.0f, static_cast<int32_t>(cur));
                done += cur;
            }
        } else { PadCommon::CastTToF32Chunked(srcF32, inReady, static_cast<uint64_t>(segLen)); }
        PipeBarrier<PIPE_V>();

        const uint32_t yMin = static_cast<uint32_t>(isReverse ? (yLocalRef - (segLen - 1)) : yLocalRef);
        const uint32_t yMax = static_cast<uint32_t>(isReverse ? yLocalRef : (yLocalRef + segLen - 1));
        const uint32_t yAlign = yMin & ~7U;
        const uint32_t validLen = yMax - yAlign + 1U;
        const uint32_t vecLen = static_cast<uint32_t>(PadCommon::AlignUp(static_cast<uint64_t>(validLen), 8ULL));
        const uint32_t pre = yMin - yAlign;
        const int32_t initVal = isReverse
            ? static_cast<int32_t>((yLocalRef - static_cast<int64_t>(yAlign)) * 4LL)
            : static_cast<int32_t>(-static_cast<int64_t>(pre) * 4LL);
        ArithProgression<int32_t>(gatherIdx.ReinterpretCast<int32_t>(), initVal, isReverse ? -4 : 4, static_cast<int32_t>(validLen));
        ResetMask();
        PipeBarrier<PIPE_V>();
        if (pre > 0U || validLen < vecLen) {
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            for (uint32_t p = 0U; p < pre; ++p) { gatherIdx.SetValue(p, sentinelByteOff); }
            for (uint32_t p = validLen; p < vecLen; ++p) { gatherIdx.SetValue(p, sentinelByteOff); }
            SetFlag<HardEvent::S_V>(EVENT_ID5);
            WaitFlag<HardEvent::S_V>(EVENT_ID5);
        }
        PadCommon::GatherChunked(gatherDst, srcF32, gatherIdx, vecLen);
        PipeBarrier<PIPE_V>();
        PadCommon::AddChunked(accF32[yAlign], accF32[yAlign], gatherDst, vecLen);
        PipeBarrier<PIPE_V>();
        inQueue_.FreeTensor(inReady);
    }

    __aicore__ inline void AddPeriodicAxisSegments(
        bool isReverse, uint64_t inRowElemBase, int64_t dLen, int64_t period,
        int64_t offLo, int64_t offHi, int64_t revBaseOffset, int64_t wStart,
        const LocalTensor<float>& accF32, const LocalTensor<float>& srcF32,
        const LocalTensor<float>& gatherDst, const LocalTensor<uint32_t>& gatherIdx, uint32_t sentinelByteOff)
    {
        const int64_t kMin = -FloorDivSigned(offHi, period);
        const int64_t kMax = FloorDivSigned(dLen - 1 - offLo, period);
        for (int64_t k = kMin; k <= kMax; ++k) {
            const int64_t segLo = k * period + offLo;
            const int64_t segHi = k * period + offHi;
            const int64_t jL = (segLo < 0) ? 0 : segLo;
            const int64_t jR = (segHi >= dLen) ? (dLen - 1) : segHi;
            if (jL <= jR) {
                const int64_t yRef = isReverse ? (k * period + revBaseOffset - jL - wStart) : (jL - segLo);
                AddSegment(isReverse, inRowElemBase, jL, yRef, jR - jL + 1,
                           accF32, srcF32, gatherDst, gatherIdx, sentinelByteOff);
            }
        }
    }

    __aicore__ inline void AccumulateHugeRowSlice( uint64_t inRowElemBase, int64_t wStart, int64_t curW,
        const LocalTensor<float>& accF32, const LocalTensor<float>& srcF32,
        const LocalTensor<float>& gatherDst, const LocalTensor<float>& reduceTmp,
        const LocalTensor<float>& reduceOut, const LocalTensor<uint32_t>& gatherIdx, uint32_t sentinelByteOff)
    {
        const int64_t n = static_cast<int64_t>(outShape_[rank_ - 1U]);
        const int64_t dLen = static_cast<int64_t>(inShape_[rank_ - 1U]);
        const int64_t f = padFront_[rank_ - 1U];
        const int64_t b = padBack_[rank_ - 1U];

        if (padMode_ == PAD_MODE_CONSTANT) {
            AddSegment(false, inRowElemBase, f + wStart, 0, curW, accF32, srcF32, gatherDst, gatherIdx, sentinelByteOff);
            return;
        }
        if (n == 1) {
            const float sumVal = ReduceGmRangeToScalar(inRowElemBase, dLen, srcF32, reduceTmp, reduceOut);
            SetFlag<HardEvent::V_S>(EVENT_ID4); WaitFlag<HardEvent::V_S>(EVENT_ID4);
            accF32.SetValue(0U, accF32.GetValue(0U) + sumVal);
            SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
            return;
        }
        if (padMode_ == PAD_MODE_EDGE) {
            AddSegment(false, inRowElemBase, f + wStart, 0, curW, accF32, srcF32, gatherDst, gatherIdx, sentinelByteOff);
            if (wStart == 0 && f > 0) {
                const float sumL = ReduceGmRangeToScalar(inRowElemBase, f, srcF32, reduceTmp, reduceOut);
                SetFlag<HardEvent::V_S>(EVENT_ID4); WaitFlag<HardEvent::V_S>(EVENT_ID4);
                accF32.SetValue(0U, accF32.GetValue(0U) + sumL);
                SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
            }
            if (wStart + curW == n && b > 0) {
                const float sumR = ReduceGmRangeToScalar(inRowElemBase + static_cast<uint64_t>(f + n), b, srcF32, reduceTmp, reduceOut);
                SetFlag<HardEvent::V_S>(EVENT_ID4); WaitFlag<HardEvent::V_S>(EVENT_ID4);
                accF32.SetValue(static_cast<uint32_t>(curW - 1), accF32.GetValue(static_cast<uint32_t>(curW - 1)) + sumR);
                SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
            }
            return;
        }
        if (padMode_ == PAD_MODE_CIRCULAR) {
            AddPeriodicAxisSegments(false, inRowElemBase, dLen, n, f + wStart, f + wStart + curW - 1, 0, wStart,
                                    accF32, srcF32, gatherDst, gatherIdx, sentinelByteOff);
            return;
        }
        const bool isReflect = (padMode_ == PAD_MODE_REFLECT);
        const int64_t period = isReflect ? (2 * (n - 1)) : (2 * n);
        AddPeriodicAxisSegments(false, inRowElemBase, dLen, period, f + wStart, f + wStart + curW - 1, 0, wStart,
                                accF32, srcF32, gatherDst, gatherIdx, sentinelByteOff);
        const int64_t yLo = isReflect ? ((wStart < 1) ? 1 : wStart) : wStart;
        const int64_t yHi = isReflect ? (((wStart + curW - 1) > (n - 2)) ? (n - 2) : (wStart + curW - 1)) : (wStart + curW - 1);
        if (yLo <= yHi) {
            const int64_t revBase = f + (isReflect ? period : (period - 1));
            AddPeriodicAxisSegments(true, inRowElemBase, dLen, period, revBase - yHi, revBase - yLo, revBase, wStart,
                                    accF32, srcF32, gatherDst, gatherIdx, sentinelByteOff);
        }
    }

    __aicore__ inline void LoadFallbackPaddingsFromGm( GM_ADDR paddings, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        const uint32_t r = tiling->rawRank;
        const uint32_t pBytes = tiling->paddingsElemBytes;
        const uint32_t pContig = tiling->paddingsContiguous;
        const uint32_t idxScale = (pContig != 0U) ? 2U : 1U;
        const uint32_t idxOffset = (pContig != 0U) ? 1U : r;

        TBuf<TPosition::VECCALC> padBuf;
        pipe->InitBuffer(padBuf, 256U);
        LocalTensor<int8_t> padUb = padBuf.Get<int8_t>();
        const uint64_t readBytes = static_cast<uint64_t>(r) * 2ULL * static_cast<uint64_t>(pBytes);
        PadCommon::CopyGmToUbBytes(reinterpret_cast<__gm__ uint8_t*>(paddings), 1U, readBytes, 0ULL, padUb);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);

        LocalTensor<int32_t> p32Ub = padUb.ReinterpretCast<int32_t>();
        LocalTensor<int64_t> p64Ub = padUb.ReinterpretCast<int64_t>();

        uint64_t totalOut = 1ULL;
        for (uint32_t d = 0U; d < r; ++d) {
            int64_t pf = 0;
            int64_t pb = 0;
            if (pBytes == 4U) {
                pf = static_cast<int64_t>(p32Ub.GetValue(d * idxScale));
                pb = static_cast<int64_t>(p32Ub.GetValue(d * idxScale + idxOffset));
            } else {
                pf = p64Ub.GetValue(d * idxScale);
                pb = p64Ub.GetValue(d * idxScale + idxOffset);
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
        } else { outerOutCount_ = totalOut_ / outShape_[r - 1U]; }
    }

public:
    __aicore__ inline void Run( GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        if (tiling == nullptr) { return; }
        const uint32_t usedCores = (tiling->usedCores > 0U) ? tiling->usedCores : 1U;
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        rank_ = tiling->rank;
        if (blockIdx >= usedCores || rank_ == 0U || rank_ > PADV3GRAD_MAX_DIMS) { return; }
        const uint32_t hasHostPaddings = tiling->hasHostPaddings;
        const uint32_t hasHostOutShape = tiling->hasHostOutShape;
        padMode_ = tiling->padMode;
        totalOut_ = tiling->totalOut;
        outerOutCount_ = tiling->outerOutCount;
        colTileElems_ = (tiling->colTileElems > 0U) ? tiling->colTileElems : 16U;

        this->InitShapeAndPaddings(x, paddings, y, tiling, pipe, rank_, inShape_, outShape_, inStride_,
                                   padFront_, padBack_, hasHostOutShape != 0U);
        if (hasHostPaddings == 0U && hasHostOutShape == 0U) { LoadFallbackPaddingsFromGm(paddings, tiling, pipe); }

        const uint64_t tileAligned = PadCommon::AlignUp(static_cast<uint64_t>(colTileElems_), 16ULL);
        const uint64_t qBytes = PadCommon::AlignUp32(tileAligned * sizeof(T));
        const uint64_t accBytes = PadCommon::AlignUp32(tileAligned * sizeof(float));
        const uint64_t workBytes = (accBytes * 2ULL + 768ULL > 1024ULL) ? (accBytes * 2ULL + 768ULL) : 1024ULL;
        const uint64_t idxBytes = accBytes;
        pipe->InitBuffer(inQueue_, 2, static_cast<uint32_t>(qBytes));
        if constexpr (sizeof(T) == 2U) {
            pipe->InitBuffer(outQueue1_, 1, static_cast<uint32_t>(qBytes));
        }
        pipe->InitBuffer(rowAccBuf_, static_cast<uint32_t>(accBytes));
        pipe->InitBuffer(workBuf_, static_cast<uint32_t>(workBytes));
        pipe->InitBuffer(gatherIdxBuf_, static_cast<uint32_t>(idxBytes));

        if (totalOut_ == 0ULL || outerOutCount_ == 0ULL) { return; }

        const uint64_t outW = outShape_[rank_ - 1U];
        const uint64_t colTile = static_cast<uint64_t>(colTileElems_);
        const uint64_t numColBlocks = (outW + colTile - 1ULL) / colTile;

        uint64_t tStart = 0ULL;
        uint64_t tEnd = 0ULL;
        PadCommon::ComputeCoreTaskRange(outW * sizeof(T), numColBlocks, outerOutCount_, blockIdx, usedCores, tStart, tEnd);
        if (tStart >= tEnd) { return; }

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
        if (outerDims > 0U) { PadCommon::UnpackCoord(outerDims, outOuterPrev, outShape_, yCoord); }

        for (uint64_t t = tStart; t < tEnd; ++t) {
            const uint64_t outOuter = t / numColBlocks;
            if (outOuter != outOuterPrev && outerDims > 0U) {
                PadCommon::AdvanceCoord(outerDims, outShape_, yCoord);
                outOuterPrev = outOuter;
            }

            const uint64_t cb = t % numColBlocks;
            const int64_t wStart = static_cast<int64_t>(cb * colTile);
            const int64_t curW = static_cast<int64_t>(
                ((outW - static_cast<uint64_t>(wStart)) > colTile) ? colTile : (outW - static_cast<uint64_t>(wStart)));
            const uint32_t curWAligned = static_cast<uint32_t>(PadCommon::AlignUp(static_cast<uint64_t>(curW), 8ULL));

            PadCommon::DuplicateChunked<float>(accF32, 0.0f, curWAligned);
            PipeBarrier<PIPE_V>();

            if (outerDims == 0U) {
                AccumulateHugeRowSlice(0ULL, wStart, curW, accF32, srcF32, gatherDst, reduceTmp, reduceOut, gatherIdx, sentinelByteOff);
            } else {
                for (uint32_t d = 0U; d < outerDims; ++d) {
                    iters[d].Init(yCoord[d], static_cast<int64_t>(outShape_[d]), padFront_[d], padBack_[d], padMode_);
                }

                bool done = false;
                while (!done) {
                    uint64_t inRowBase = 0ULL;
                    for (uint32_t d = 0U; d < outerDims; ++d) {
                        inRowBase += static_cast<uint64_t>(iters[d].Value()) * inStride_[d];
                    }
                    AccumulateHugeRowSlice(inRowBase, wStart, curW, accF32, srcF32, gatherDst, reduceTmp, reduceOut, gatherIdx, sentinelByteOff);

                    done = PadCommon::AdvanceAxisIters(
                        outerDims, iters, yCoord, outShape_, padFront_, padBack_, padMode_);
                }
            }

            if constexpr (sizeof(T) == 4U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
                PadCommon::CopyUbToGmBytes( this->yBytesPtr_ + (outOuter * outW + static_cast<uint64_t>(wStart)) * 4ULL,
                    1U, static_cast<uint64_t>(curW) * 4ULL, 0ULL, accF32.ReinterpretCast<int8_t>());
                SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
            } else {
                LocalTensor<T> outLocal = outQueue1_.AllocTensor<T>();
                PadCommon::CastF32ToTChunked(outLocal, accF32, static_cast<uint64_t>(curW));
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
// RouteGroup 5: ROUTE_SMALL_WHOLE (100% standalone ultra-tiny single-TBuf kernel)
// ============================================================================
template <typename T>
class PadV3GradUltraTinyKernel {
private:
    __aicore__ inline void CopyOutBytes(GM_ADDR y, uint32_t outBytes, const LocalTensor<int8_t>& srcUb) const
    {
        GlobalTensor<int8_t> yGm;
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y), outBytes);
        DataCopyExtParams yExt{1U, outBytes, 0U, 0U, 0U};
        DataCopyPad(yGm, srcUb, yExt);
    }

    __aicore__ inline void CastAndCopyOut( GM_ADDR y, uint32_t totalOut, LocalTensor<int8_t>& allI8,
        LocalTensor<float>& outF32, uint32_t outBufOff, bool needSV) const
    {
        if constexpr (sizeof(T) == 4U) {
            if (needSV) {
                SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
            } else {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            }
            CopyOutBytes(y, totalOut * 4U, outF32.ReinterpretCast<int8_t>());
        } else {
            LocalTensor<int8_t> outUb = allI8[outBufOff];
            if (needSV) {
                SetFlag<HardEvent::S_V>(EVENT_ID2);
                WaitFlag<HardEvent::S_V>(EVENT_ID2);
            }
            Cast(outUb.ReinterpretCast<T>(), outF32, RoundMode::CAST_RINT, static_cast<int32_t>(totalOut));
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            CopyOutBytes(y, totalOut * 2U, outUb);
        }
    }

    __aicore__ static inline uint32_t MapOuterRow(
        uint32_t rank, const uint32_t* xCoord, const int32_t* outS, const int32_t* padF,
        const uint32_t* outRowSt, uint32_t padMode)
    {
        uint32_t idx = 0U;
        for (uint32_t d = 0U; d + 1U < rank; ++d) {
            idx += static_cast<uint32_t>(PadCommon::Map1D(static_cast<int32_t>(xCoord[d]), outS[d], padF[d], padMode)) * outRowSt[d];
        }
        return idx;
    }

    __aicore__ static inline void StepU32Coord(uint32_t rank, uint32_t* xCoord, const int32_t* inS)
    {
        for (int32_t d = static_cast<int32_t>(rank) - 2; d >= 0; --d) {
            if (++xCoord[d] < static_cast<uint32_t>(inS[d])) { break; }
            xCoord[d] = 0U;
        }
    }

public:
    __aicore__ inline void Run( GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        if (tiling == nullptr) { return; }
        const uint32_t totalIn = static_cast<uint32_t>(tiling->totalIn);
        const uint32_t totalOut = static_cast<uint32_t>(tiling->totalOut);
        const uint32_t rank = tiling->rank;
        if (totalIn == 0U || totalOut == 0U || static_cast<uint32_t>(GetBlockIdx()) > 0U ||
            rank == 0U || rank > PADV3GRAD_MAX_DIMS) {
            return;
        }
        const uint32_t padMode = tiling->padMode;
        const uint32_t hasHostPaddings = tiling->hasHostPaddings;
        const uint32_t inRawBytes = (totalIn * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U;
        const uint32_t f32InBytes = (sizeof(T) == 2U && padMode != PAD_MODE_CONSTANT) ? ((totalIn * 4U + 31U) & ~31U) : 0U;
        const uint32_t f32OutBytes = (sizeof(T) == 4U && rank <= 2U && padMode != PAD_MODE_CONSTANT)
                                         ? 0U
                                         : ((totalOut * 4U + 31U) & ~31U);
        const uint32_t outRawBytes = (sizeof(T) == 2U) ? ((totalOut * 2U + 31U) & ~31U) : 0U;
        const uint32_t padBufOff = inRawBytes + f32InBytes + f32OutBytes + outRawBytes;

        TBuf<TPosition::VECCALC> ubBuf;
        pipe->InitBuffer(ubBuf, padBufOff + 128U);
        LocalTensor<int8_t> allI8 = ubBuf.Get<int8_t>();
        LocalTensor<int8_t> padUb = allI8[padBufOff];

        {
            const uint32_t inBytes = totalIn * static_cast<uint32_t>(sizeof(T));
            GlobalTensor<int8_t> xGm;
            xGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x), inBytes);
            DataCopyExtParams xExt{1U, inBytes, 0U, 0U, 0U};
            DataCopyPadExtParams<int8_t> padNone{false, 0U, 0U, 0};
            DataCopyPad(allI8, xGm, xExt, padNone);
            if constexpr (sizeof(T) == 2U) {
                if (padMode != PAD_MODE_CONSTANT) { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
            }
            if (hasHostPaddings == 0U) {
                const uint32_t padBytes = tiling->rawRank * 2U * tiling->paddingsElemBytes;
                GlobalTensor<int8_t> pGm;
                pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(paddings), padBytes);
                DataCopyExtParams pExt{1U, padBytes, 0U, 0U, 0U};
                DataCopyPad(padUb, pGm, pExt, padNone);
            }
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }

        int32_t inS[PADV3GRAD_MAX_DIMS];
        int32_t outS[PADV3GRAD_MAX_DIMS];
        int32_t padF[PADV3GRAD_MAX_DIMS];
        int32_t padB[PADV3GRAD_MAX_DIMS];
        bool allZeroPad = true;
        if (hasHostPaddings != 0U) {
            for (uint32_t d = 0U; d < rank; ++d) {
                inS[d] = static_cast<int32_t>(tiling->inShape[d]);
                outS[d] = static_cast<int32_t>(tiling->outShape[d]);
                padF[d] = static_cast<int32_t>(tiling->padFront[d]);
                padB[d] = static_cast<int32_t>(tiling->padBack[d]);
                if (padF[d] != 0 || padB[d] != 0) { allZeroPad = false; }
            }
        } else {
            const uint32_t r = tiling->rawRank;
            const uint32_t pBytes = tiling->paddingsElemBytes;
            const uint32_t idxScale = (tiling->paddingsContiguous != 0U) ? 2U : 1U;
            const int64_t scaleTail = static_cast<int64_t>((tiling->constTailScale > 1ULL) ? tiling->constTailScale : 1ULL);
            LocalTensor<int32_t> p32 = padUb.ReinterpretCast<int32_t>();
            LocalTensor<int64_t> p64 = padUb.ReinterpretCast<int64_t>();
            for (uint32_t d = 0U; d < rank; ++d) {
                inS[d] = static_cast<int32_t>(tiling->inShape[d]);
                outS[d] = static_cast<int32_t>(tiling->outShape[d]);
                const uint32_t rawD = static_cast<uint32_t>(tiling->compRawDim[d]);
                if (rawD == 0xFFU || rawD >= r) {
                    padF[d] = 0;
                    padB[d] = 0;
                    continue;
                }
                int64_t pf = (pBytes == 4U) ? static_cast<int64_t>(p32.GetValue(rawD * idxScale))
                                            : p64.GetValue(rawD * idxScale);
                const int64_t scale = (d + 1U == rank) ? scaleTail : 1LL;
                const int64_t rawSum = static_cast<int64_t>(inS[d] - outS[d]) / scale;
                if (pf < 0) { pf = 0; }
                if (pf > rawSum) { pf = rawSum; }
                padF[d] = static_cast<int32_t>(pf * scale);
                padB[d] = static_cast<int32_t>((rawSum - pf) * scale);
                if (padF[d] != 0 || padB[d] != 0) { allZeroPad = false; }
            }
        }

        if (allZeroPad) {
            if constexpr (sizeof(T) == 2U) {
                if (padMode != PAD_MODE_CONSTANT) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
            CopyOutBytes(y, totalOut * static_cast<uint32_t>(sizeof(T)), allI8);
            return;
        }

        if (padMode == PAD_MODE_CONSTANT) {
            uint32_t inSt[PADV3GRAD_MAX_DIMS];
            inSt[rank - 1U] = 1U;
            for (int32_t d = static_cast<int32_t>(rank) - 2; d >= 0; --d) {
                inSt[d] = inSt[d + 1] * static_cast<uint32_t>(inS[d + 1]);
            }
            const uint32_t outW = static_cast<uint32_t>(outS[rank - 1U]);
            const uint32_t outerCnt = totalOut / outW;
            const uint32_t outBufOff = inRawBytes + f32InBytes + f32OutBytes;
            uint32_t yCoord[PADV3GRAD_MAX_DIMS] = {0U};
            LocalTensor<int8_t> outI8 = (sizeof(T) == 4U) ? allI8[inRawBytes] : allI8[outBufOff];
            LocalTensor<uint32_t> inU32 = allI8.ReinterpretCast<uint32_t>();
            LocalTensor<uint32_t> outU32 = outI8.ReinterpretCast<uint32_t>();
            LocalTensor<uint16_t> inU16 = allI8.ReinterpretCast<uint16_t>();
            LocalTensor<uint16_t> outU16 = outI8.ReinterpretCast<uint16_t>();
            for (uint32_t r = 0U; r < outerCnt; ++r) {
                uint32_t srcBase = static_cast<uint32_t>(padF[rank - 1U]);
                for (uint32_t d = 0U; d + 1U < rank; ++d) {
                    srcBase += (yCoord[d] + static_cast<uint32_t>(padF[d])) * inSt[d];
                }
                const uint32_t dstBase = r * outW;
                for (uint32_t j = 0U; j < outW; ++j) {
                    if constexpr (sizeof(T) == 4U) {
                        outU32.SetValue(dstBase + j, inU32.GetValue(srcBase + j));
                    } else { outU16.SetValue(dstBase + j, inU16.GetValue(srcBase + j)); }
                }
                for (int32_t d = static_cast<int32_t>(rank) - 2; d >= 0; --d) {
                    if (++yCoord[d] < static_cast<uint32_t>(outS[d])) { break; }
                    yCoord[d] = 0U;
                }
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
            CopyOutBytes(y, totalOut * static_cast<uint32_t>(sizeof(T)), outI8);
            return;
        }

        if constexpr (sizeof(T) == 2U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            LocalTensor<float> inF32Cast = allI8[inRawBytes].template ReinterpretCast<float>();
            Cast(inF32Cast, allI8.ReinterpretCast<T>(), RoundMode::CAST_NONE, static_cast<int32_t>(totalIn));
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
        }

        LocalTensor<float> inF32 = (sizeof(T) == 4U) ? allI8.ReinterpretCast<float>()
                                                    : allI8[inRawBytes].template ReinterpretCast<float>();
        if (rank <= 2U && padF[0] >= 0 && padB[0] >= 0 && (rank == 1U || (padF[1] >= 0 && padB[1] >= 0))) {
            if (rank == 1U) {
                const int32_t inW = inS[0];
                const int32_t outW = outS[0];
                const int32_t f = padF[0];
                for (int32_t j = 0; j < f; ++j) {
                    const uint32_t dst = static_cast<uint32_t>(f + PadCommon::Map1D(j, outW, f, padMode));
                    inF32.SetValue(dst, inF32.GetValue(dst) + inF32.GetValue(static_cast<uint32_t>(j)));
                }
                for (int32_t j = f + outW; j < inW; ++j) {
                    const uint32_t dst = static_cast<uint32_t>(f + PadCommon::Map1D(j, outW, f, padMode));
                    inF32.SetValue(dst, inF32.GetValue(dst) + inF32.GetValue(static_cast<uint32_t>(j)));
                }
                if (f > 0) {
                    for (int32_t i = 0; i < outW; ++i) {
                        inF32.SetValue(static_cast<uint32_t>(i), inF32.GetValue(static_cast<uint32_t>(f + i)));
                    }
                }
            } else {
                const int32_t inH = inS[0];
                const int32_t inW = inS[1];
                const int32_t outH = outS[0];
                const int32_t outW = outS[1];
                const int32_t fH = padF[0];
                const int32_t fW = padF[1];
                const int32_t rowBeg[2] = {0, fH + outH};
                const int32_t rowEnd[2] = {fH, inH};
                for (uint32_t side = 0U; side < 2U; ++side) {
                    for (int32_t r = rowBeg[side]; r < rowEnd[side]; ++r) {
                        const uint32_t dBase = static_cast<uint32_t>((fH + PadCommon::Map1D(r, outH, fH, padMode)) * inW);
                        const uint32_t sBase = static_cast<uint32_t>(r * inW);
                        for (int32_t c = 0; c < inW; ++c) { inF32.SetValue(dBase + c, inF32.GetValue(dBase + c) + inF32.GetValue(sBase + c)); }
                    }
                }
                const int32_t colBeg[2] = {0, fW + outW};
                const int32_t colEnd[2] = {fW, inW};
                for (int32_t yr = 0; yr < outH; ++yr) {
                    const int32_t rBase = (fH + yr) * inW;
                    for (uint32_t side = 0U; side < 2U; ++side) {
                        for (int32_t c = colBeg[side]; c < colEnd[side]; ++c) {
                            const uint32_t dst = static_cast<uint32_t>(rBase + fW + PadCommon::Map1D(c, outW, fW, padMode));
                            inF32.SetValue(dst, inF32.GetValue(dst) + inF32.GetValue(static_cast<uint32_t>(rBase + c)));
                        }
                    }
                }
                if (fH > 0 || fW > 0 || inW > outW) {
                    uint32_t dst = 0U;
                    for (int32_t yr = 0; yr < outH; ++yr) {
                        const uint32_t sBase = static_cast<uint32_t>((fH + yr) * inW + fW);
                        for (int32_t c = 0; c < outW; ++c) { inF32.SetValue(dst++, inF32.GetValue(sBase + c)); }
                    }
                }
            }
            CastAndCopyOut(y, totalOut, allI8, inF32, inRawBytes + f32InBytes + f32OutBytes, true);
            return;
        }

        // Compact N-D fallback (rank >= 3 or negative paddings): vectorize when last dim is 32B-aligned & unpadded
        LocalTensor<float> outF32 = allI8[inRawBytes + f32InBytes].template ReinterpretCast<float>();
        const uint32_t inW = static_cast<uint32_t>(inS[rank - 1U]);
        const uint32_t inOuterCnt = totalIn / inW;
        uint32_t outRowSt[PADV3GRAD_MAX_DIMS];
        outRowSt[rank - 1U] = 1U;
        if (rank >= 2U) {
            outRowSt[rank - 2U] = 1U;
            for (int32_t d = static_cast<int32_t>(rank) - 3; d >= 0; --d) { outRowSt[d] = outRowSt[d + 1] * static_cast<uint32_t>(outS[d + 1]); }
        }
        const bool useVecRowAdd = (rank >= 2U) && (padF[rank - 1U] == 0) && (padB[rank - 1U] == 0) && ((inW * 4U) % 32U == 0U);
        uint32_t xCoord[PADV3GRAD_MAX_DIMS] = {0U};
        if (useVecRowAdd) {
            SetFlag<HardEvent::S_V>(EVENT_ID1);
            WaitFlag<HardEvent::S_V>(EVENT_ID1);
            Duplicate(outF32, 0.0f, static_cast<int32_t>((totalOut + 7U) & ~7U));
            PipeBarrier<PIPE_V>();
            uint64_t seen[2] = {0ULL, 0ULL};
            for (uint32_t xr = 0U; xr < inOuterCnt; ++xr) {
                const uint32_t outRowIdx = MapOuterRow(rank, xCoord, outS, padF, outRowSt, padMode);
                const uint32_t word = outRowIdx >> 6;
                const uint64_t bit = 1ULL << (outRowIdx & 63U);
                if (word >= 2U || (seen[word] & bit) != 0ULL) { PipeBarrier<PIPE_V>(); }
                if (word < 2U) { seen[word] |= bit; }
                Add(outF32[outRowIdx * inW], outF32[outRowIdx * inW], inF32[xr * inW], static_cast<int32_t>(inW));
                StepU32Coord(rank, xCoord, inS);
            }
            PipeBarrier<PIPE_V>();
            CastAndCopyOut(y, totalOut, allI8, outF32, inRawBytes + f32InBytes + f32OutBytes, false);
            return;
        }

        for (uint32_t k = 0U; k < totalOut; ++k) { outF32.SetValue(k, 0.0f); }
        uint32_t mapLast[128];
        for (uint32_t j = 0U; j < inW; ++j) { mapLast[j] = static_cast<uint32_t>(PadCommon::Map1D(static_cast<int32_t>(j), outS[rank - 1U], padF[rank - 1U], padMode)); }
        const uint32_t outW = static_cast<uint32_t>(outS[rank - 1U]);
        for (uint32_t xr = 0U; xr < inOuterCnt; ++xr) {
            const uint32_t dyOuter = MapOuterRow(rank, xCoord, outS, padF, outRowSt, padMode) * outW;
            const uint32_t srcBase = xr * inW;
            for (uint32_t j = 0U; j < inW; ++j) {
                const uint32_t dy = dyOuter + mapLast[j];
                outF32.SetValue(dy, outF32.GetValue(dy) + inF32.GetValue(srcBase + j));
            }
            StepU32Coord(rank, xCoord, inS);
        }
        CastAndCopyOut(y, totalOut, allI8, outF32, inRawBytes + f32InBytes + f32OutBytes, true);
    }
};

// ============================================================================
// Standalone 5HD Helpers + MiniHW + LargeHSmallW Kernels (zero inheritance)
// ============================================================================
namespace TransData5HDHelpers {

template <typename U>
__aicore__ inline void Transpose2D5HD( const LocalTensor<U>& dst, uint64_t dstOff, uint64_t dstStride,
    const LocalTensor<U>& src, uint64_t srcOff, uint64_t srcStride, uint32_t rows16, uint32_t cols16)
{
    uint64_t srcList[16];
    uint64_t dstList[16];
    TransDataTo5HDParams params;
    params.dstHighHalf = false;
    params.srcHighHalf = false;
    const uint32_t rep = rows16 >> 4;
    params.repeatTimes = static_cast<uint8_t>(rep);

    if constexpr (sizeof(U) == 2U) {
        params.srcRepStride = (rep > 1U) ? static_cast<uint16_t>(srcStride) : 0U;
        params.dstRepStride = (rep > 1U) ? 1U : 0U;
        const uint32_t colBlocks = cols16 >> 4;
        for (uint32_t t = 0U; t < colBlocks; ++t) {
            const uint64_t cBase = static_cast<uint64_t>(t) << 4;
            for (uint32_t i = 0U; i < 16U; ++i) {
                srcList[i] = reinterpret_cast<uint64_t>(src[srcOff + static_cast<uint64_t>(i) * srcStride + cBase].GetPhyAddr());
                dstList[i] = reinterpret_cast<uint64_t>(dst[dstOff + (cBase + static_cast<uint64_t>(i)) * dstStride].GetPhyAddr());
            }
            TransDataTo5HD<U>(dstList, srcList, params);
        }
    } else {
        params.srcRepStride = (rep > 1U) ? static_cast<uint16_t>(2ULL * srcStride) : 0U;
        params.dstRepStride = (rep > 1U) ? 2U : 0U;
        const uint32_t colBlocks = cols16 >> 3;
        for (uint32_t t = 0U; t < colBlocks; ++t) {
            const uint64_t cBase = static_cast<uint64_t>(t) << 3;
            for (uint32_t i = 0U; i < 16U; ++i) {
                srcList[i] = reinterpret_cast<uint64_t>(src[srcOff + static_cast<uint64_t>(i) * srcStride + cBase].GetPhyAddr());
            }
            for (uint32_t i = 0U; i < 8U; ++i) {
                const uint64_t rOff = dstOff + (cBase + static_cast<uint64_t>(i)) * dstStride;
                dstList[2U * i] = reinterpret_cast<uint64_t>(dst[rOff].GetPhyAddr());
                dstList[2U * i + 1U] = reinterpret_cast<uint64_t>(dst[rOff + 8ULL].GetPhyAddr());
            }
            TransDataTo5HD<U>(dstList, srcList, params);
        }
    }
}

template <typename U>
__aicore__ inline void FoldAxis5HD( const LocalTensor<U>& buf, uint32_t vecLen, uint32_t inN, uint32_t outN,
    int32_t f, uint32_t stride, uint32_t padMode)
{
    const int32_t nOut = static_cast<int32_t>(outN);
    const int32_t nIn = static_cast<int32_t>(inN);
    const bool needRowBarrier = (padMode == PAD_MODE_EDGE) || (outN == 1U) ||
        (static_cast<uint32_t>(f) > outN) || ((inN - static_cast<uint32_t>(f) - outN) > outN);
    for (int32_t r = 0; r < f; ++r) {
        const uint64_t dstRow = static_cast<uint64_t>(f + PadCommon::Map1D(r, nOut, f, padMode));
        const uint64_t dstOff = dstRow * stride;
        Add(buf[dstOff], buf[dstOff], buf[static_cast<uint64_t>(r) * stride], vecLen);
        if (needRowBarrier && (r + 1 < f)) { PipeBarrier<PIPE_V>(); }
    }
    const int32_t botStart = f + nOut;
    if (f > 0 && botStart < nIn) { PipeBarrier<PIPE_V>(); }
    for (int32_t r = botStart; r < nIn; ++r) {
        const uint64_t dstRow = static_cast<uint64_t>(f + PadCommon::Map1D(r, nOut, f, padMode));
        const uint64_t dstOff = dstRow * stride;
        Add(buf[dstOff], buf[dstOff], buf[static_cast<uint64_t>(r) * stride], vecLen);
        if (needRowBarrier && (r + 1 < nIn)) { PipeBarrier<PIPE_V>(); }
    }
}

template <typename WorkT>
__aicore__ inline void FoldAndTransposePlane5HD( const LocalTensor<WorkT>& xWork, const LocalTensor<WorkT>& transWork,
    uint32_t inH, uint32_t outH, uint32_t outH16, uint32_t inW, uint32_t outW, uint32_t outW16,
    uint32_t C16, int32_t fH, int32_t fW, uint32_t padMode)
{
    FoldAxis5HD<WorkT>(xWork, C16, inH, outH, fH, C16, padMode);
    PipeBarrier<PIPE_V>();
    Transpose2D5HD<WorkT>(transWork, 0ULL, outH16, xWork, static_cast<uint64_t>(fH) * C16, C16, outH16, C16);
    PipeBarrier<PIPE_V>();
    FoldAxis5HD<WorkT>(transWork, outH16, inW, outW, fW, outH16, padMode);
    PipeBarrier<PIPE_V>();
    Transpose2D5HD<WorkT>(xWork, 0ULL, C16, transWork, static_cast<uint64_t>(fW) * outH16, outH16, outW16, outH16);
}

template <typename WorkT>
__aicore__ inline void ScalarFoldPlane5HD( const LocalTensor<WorkT>& dst, const LocalTensor<WorkT>& src,
    uint32_t inH, uint32_t outH, uint32_t inW, uint32_t outW, uint32_t C16, int32_t fH, int32_t fW, uint32_t padMode)
{
    for (uint32_t r = 0U; r < inH; ++r) {
        const int32_t yh = PadCommon::Map1D(static_cast<int32_t>(r), static_cast<int32_t>(outH), fH, padMode);
        for (uint32_t c = 0U; c < inW; ++c) {
            const int32_t xw = PadCommon::Map1D(static_cast<int32_t>(c), static_cast<int32_t>(outW), fW, padMode);
            const uint32_t dIdx = static_cast<uint32_t>(yh) * C16 + static_cast<uint32_t>(xw);
            dst.SetValue(dIdx, static_cast<WorkT>(static_cast<float>(dst.GetValue(dIdx)) + static_cast<float>(src.GetValue(r * C16 + c))));
        }
    }
}

} // namespace TransData5HDHelpers

template <typename T>
class PadV3GradMiniHWKernel {
private:
    template <typename WorkT>
    __aicore__ inline void RunTyped(
        GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        constexpr bool kNeedCast = !IsSameType<T, WorkT>::value;
        const uint32_t rank = tiling->rank;
        const uint32_t inH = static_cast<uint32_t>(tiling->inShape[rank - 2U]);
        const uint32_t outH = static_cast<uint32_t>(tiling->outShape[rank - 2U]);
        const uint32_t inW = static_cast<uint32_t>(tiling->inShape[rank - 1U]);
        const uint32_t outW = static_cast<uint32_t>(tiling->outShape[rank - 1U]);
        const uint32_t R16 = tiling->rowsPerBatch;
        const uint32_t C16 = tiling->colTileElems;
        const uint32_t outH16 = PadCommon::AlignUp16(outH);
        const uint32_t outW16 = PadCommon::AlignUp16(outW);
        const uint32_t allocH = R16 + 16U;
        const uint32_t allocC = C16 + 16U;

        const uint32_t rawBytes = kNeedCast ? (R16 * C16 * static_cast<uint32_t>(sizeof(T))) : 0U;
        const uint32_t workBytes = allocH * C16 * static_cast<uint32_t>(sizeof(WorkT));
        const uint32_t transBytes = outH16 * allocC * static_cast<uint32_t>(sizeof(WorkT));
        const uint32_t padOff = rawBytes + workBytes + transBytes;
        const uint32_t totalUb = padOff + ((tiling->hasHostPaddings == 0U) ? 128U : 0U);

        TBuf<TPosition::VECCALC> ubBuf;
        pipe->InitBuffer(ubBuf, totalUb);
        LocalTensor<int8_t> ubI8 = ubBuf.Get<int8_t>();
        LocalTensor<T> rawUb = ubI8.ReinterpretCast<T>();
        LocalTensor<WorkT> xWork = ubI8[rawBytes].ReinterpretCast<WorkT>();
        LocalTensor<WorkT> transWork = ubI8[rawBytes + workBytes].ReinterpretCast<WorkT>();
        LocalTensor<int8_t> padUb = ubI8[padOff];

        const uint64_t nc = tiling->outerOutCount;
        const uint64_t usedCores = tiling->usedCores;
        const uint64_t blk = static_cast<uint64_t>(GetBlockIdx());
        const uint64_t per = nc / usedCores;
        const uint64_t rem = nc % usedCores;
        const uint64_t pStart = blk * per + ((blk < rem) ? blk : rem);
        const uint64_t pCount = per + ((blk < rem) ? 1ULL : 0ULL);
        if (pCount == 0ULL) { return; }

        const uint64_t planeInElems = static_cast<uint64_t>(inH) * inW;
        const uint64_t planeOutElems = static_cast<uint64_t>(outH) * outW;
        const uint32_t inRowBytes = inW * static_cast<uint32_t>(sizeof(T));
        const uint32_t outRowBytes = outW * static_cast<uint32_t>(sizeof(T));
        const uint32_t ubInGapBlk = (C16 * static_cast<uint32_t>(sizeof(T)) - PadCommon::AlignUp32U32(inRowBytes)) >> 5;
        const uint32_t ubOutGapBlk = (C16 * static_cast<uint32_t>(sizeof(T)) - PadCommon::AlignUp32U32(outRowBytes)) >> 5;
        const uint32_t padMode = tiling->padMode;

        GlobalTensor<int8_t> xGm;
        GlobalTensor<int8_t> yGm;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x), tiling->totalIn * sizeof(T));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y), tiling->totalOut * sizeof(T));
        DataCopyExtParams xExt{static_cast<uint16_t>(inH), inRowBytes, 0U, ubInGapBlk, 0U};
        DataCopyExtParams yExt{static_cast<uint16_t>(outH), outRowBytes, ubOutGapBlk, 0U, 0U};
        DataCopyPadExtParams<int8_t> padNone{false, 0U, 0U, 0};

        // Overlap GM paddings read (EVENT_ID1) with first plane GM x read (EVENT_ID0)
        PadCommon::IssueReadPaddings(paddings, tiling, padUb);
        DataCopyPad(ubI8[kNeedCast ? 0U : rawBytes], xGm[pStart * planeInElems * sizeof(T)], xExt, padNone);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        int32_t fH = 0, bH = 0, fW = 0, bW = 0;
        const bool singlePeriod = PadCommon::FinishRead2DPaddings( tiling, padUb, inH, outH, inW, outW, fH, bH, fW, bW);

        for (uint64_t p = pStart; p < pStart + pCount; ++p) {
            if (p > pStart) {
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                const uint64_t xByteOff = p * planeInElems * sizeof(T);
                DataCopyPad(ubI8[kNeedCast ? 0U : rawBytes], xGm[xByteOff], xExt, padNone);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if constexpr (kNeedCast) {
                Cast(xWork, rawUb, RoundMode::CAST_NONE, inH * C16);
                PipeBarrier<PIPE_V>();
            }

            if (singlePeriod) {
                TransData5HDHelpers::FoldAndTransposePlane5HD<WorkT>(
                    xWork, transWork, inH, outH, outH16, inW, outW, outW16, C16, fH, fW, padMode);
            } else {
                Duplicate<WorkT>(transWork, static_cast<WorkT>(0), outH * C16);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                TransData5HDHelpers::ScalarFoldPlane5HD<WorkT>(
                    transWork, xWork, inH, outH, inW, outW, C16, fH, fW, padMode);
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                DataCopy(xWork, transWork, outH * C16);
                PipeBarrier<PIPE_V>();
            }

            if constexpr (kNeedCast) {
                PipeBarrier<PIPE_V>();
                Cast(rawUb, xWork, RoundMode::CAST_RINT, outH * C16);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            const uint64_t yByteOff = p * planeOutElems * sizeof(T);
            DataCopyPad(yGm[yByteOff], ubI8[kNeedCast ? 0U : rawBytes], yExt);
            if (p + 1ULL < pStart + pCount) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
        }
    }

public:
    __aicore__ inline void Run( GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        if (tiling == nullptr || tiling->totalIn == 0ULL || tiling->totalOut == 0ULL ||
            static_cast<uint32_t>(GetBlockIdx()) >= tiling->usedCores) {
            return;
        }
        if constexpr (IsSameType<T, bfloat16_t>::value) {
            RunTyped<float>(x, paddings, y, tiling, pipe);
        } else if constexpr (IsSameType<T, half>::value) {
            if (tiling->padMode == PAD_MODE_EDGE) {
                RunTyped<float>(x, paddings, y, tiling, pipe);
            } else { RunTyped<half>(x, paddings, y, tiling, pipe); }
        } else { RunTyped<float>(x, paddings, y, tiling, pipe); }
    }
};

template <typename T>
class PadV3GradMini3DKernel {
private:
    template <typename WorkT>
    __aicore__ inline void LoadAddDBorderPlane( const LocalTensor<WorkT>& xWork, const LocalTensor<T>& dBorderRawUb,
        const LocalTensor<WorkT>& dBorderWorkUb, const LocalTensor<int8_t>& dBorderDstI8,
        const GlobalTensor<int8_t>& srcGm, const DataCopyExtParams& xExt,
        const DataCopyPadExtParams<int8_t>& padNone, uint32_t planeVecElems, bool& dBorderDirty)
    {
        constexpr bool kNeedCast = !IsSameType<T, WorkT>::value;
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        DataCopyPad(dBorderDstI8, srcGm, xExt, padNone);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if constexpr (kNeedCast) {
            Cast(dBorderWorkUb, dBorderRawUb, RoundMode::CAST_NONE, planeVecElems);
            PipeBarrier<PIPE_V>();
        }
        PadCommon::AddChunked<WorkT>(xWork, xWork, dBorderWorkUb, planeVecElems);
        PipeBarrier<PIPE_V>();
        dBorderDirty = true;
    }

    template <typename WorkT>
    __aicore__ inline void RunTyped(
        GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        constexpr bool kNeedCast = !IsSameType<T, WorkT>::value;
        const uint32_t rank = tiling->rank;
        const uint32_t inD = static_cast<uint32_t>(tiling->inShape[rank - 3U]);
        const uint32_t outD = static_cast<uint32_t>(tiling->outShape[rank - 3U]);
        const uint32_t inH = static_cast<uint32_t>(tiling->inShape[rank - 2U]);
        const uint32_t outH = static_cast<uint32_t>(tiling->outShape[rank - 2U]);
        const uint32_t inW = static_cast<uint32_t>(tiling->inShape[rank - 1U]);
        const uint32_t outW = static_cast<uint32_t>(tiling->outShape[rank - 1U]);
        const uint32_t R16 = tiling->rowsPerBatch;
        const uint32_t C16 = tiling->colTileElems;
        const uint32_t outH16 = PadCommon::AlignUp16(outH);
        const uint32_t outW16 = PadCommon::AlignUp16(outW);
        const uint32_t allocH = R16 + 16U;
        const uint32_t allocC = C16 + 16U;

        const uint32_t rawBytes = kNeedCast ? (R16 * C16 * static_cast<uint32_t>(sizeof(T))) : 0U;
        const uint32_t workBytes = allocH * C16 * static_cast<uint32_t>(sizeof(WorkT));
        const uint32_t transBytes = outH16 * allocC * static_cast<uint32_t>(sizeof(WorkT));
        const uint32_t dBorderRawBytes = R16 * C16 * static_cast<uint32_t>(sizeof(T));
        const uint32_t dBorderWorkBytes = kNeedCast ? (R16 * C16 * static_cast<uint32_t>(sizeof(WorkT))) : 0U;
        const uint32_t dBorderRawOff = rawBytes + workBytes + transBytes;
        const uint32_t dBorderWorkOff = dBorderRawOff + dBorderRawBytes;
        const uint32_t padOff = dBorderWorkOff + dBorderWorkBytes;
        const uint32_t totalUb = padOff + ((tiling->hasHostPaddings == 0U) ? 128U : 0U);

        TBuf<TPosition::VECCALC> ubBuf;
        pipe->InitBuffer(ubBuf, totalUb);
        LocalTensor<int8_t> ubI8 = ubBuf.Get<int8_t>();
        LocalTensor<T> rawUb = ubI8.ReinterpretCast<T>();
        LocalTensor<WorkT> xWork = ubI8[rawBytes].ReinterpretCast<WorkT>();
        LocalTensor<WorkT> transWork = ubI8[rawBytes + workBytes].ReinterpretCast<WorkT>();
        LocalTensor<T> dBorderRawUb = ubI8[dBorderRawOff].ReinterpretCast<T>();
        LocalTensor<WorkT> dBorderWorkUb = ubI8[kNeedCast ? dBorderWorkOff : dBorderRawOff].ReinterpretCast<WorkT>();
        LocalTensor<int8_t> padUb = ubI8[padOff];

        const uint64_t nc = tiling->outerOutCount;
        const uint64_t totalPlanes = nc * static_cast<uint64_t>(outD);
        const uint64_t usedCores = tiling->usedCores;
        const uint64_t blk = static_cast<uint64_t>(GetBlockIdx());
        const uint64_t per = totalPlanes / usedCores;
        const uint64_t rem = totalPlanes % usedCores;
        const uint64_t pStart = blk * per + ((blk < rem) ? blk : rem);
        const uint64_t pCount = per + ((blk < rem) ? 1ULL : 0ULL);
        if (pCount == 0ULL) { return; }

        const uint64_t planeInElems = static_cast<uint64_t>(inH) * inW;
        const uint64_t planeOutElems = static_cast<uint64_t>(outH) * outW;
        const uint32_t inRowBytes = inW * static_cast<uint32_t>(sizeof(T));
        const uint32_t outRowBytes = outW * static_cast<uint32_t>(sizeof(T));
        const uint32_t ubInGapBlk = (C16 * static_cast<uint32_t>(sizeof(T)) - PadCommon::AlignUp32U32(inRowBytes)) >> 5;
        const uint32_t ubOutGapBlk = (C16 * static_cast<uint32_t>(sizeof(T)) - PadCommon::AlignUp32U32(outRowBytes)) >> 5;
        const uint32_t padMode = tiling->padMode;
        const uint32_t planeVecElems = inH * C16;

        GlobalTensor<int8_t> xGm;
        GlobalTensor<int8_t> yGm;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x), tiling->totalIn * sizeof(T));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y), tiling->totalOut * sizeof(T));
        DataCopyExtParams xExt{static_cast<uint16_t>(inH), inRowBytes, 0U, ubInGapBlk, 0U};
        DataCopyExtParams yExt{static_cast<uint16_t>(outH), outRowBytes, ubOutGapBlk, 0U, 0U};
        DataCopyPadExtParams<int8_t> padNone{false, 0U, 0U, 0};

        PadCommon::IssueReadPaddings(paddings, tiling, padUb);
        int32_t fD = 0, bD = 0, fH = 0, bH = 0, fW = 0, bW = 0;
        const bool singlePeriod = PadCommon::FinishRead3DPaddings(
            tiling, padUb, inD, outD, inH, outH, inW, outW, fD, bD, fH, bH, fW, bW);

        bool dBorderDirty = false;
        for (uint64_t p = pStart; p < pStart + pCount; ++p) {
            const uint64_t outerIdx = p / outD;
            const uint32_t yd = static_cast<uint32_t>(p % outD);
            const uint64_t inOuterBase = outerIdx * static_cast<uint64_t>(inD) * planeInElems * sizeof(T);

            if (p > pStart) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }

            if (singlePeriod) {
                const uint64_t centerByteOff = inOuterBase + static_cast<uint64_t>(static_cast<int32_t>(yd) + fD) * planeInElems * sizeof(T);
                DataCopyPad(ubI8[kNeedCast ? 0U : rawBytes], xGm[centerByteOff], xExt, padNone);

                // O(1) border D discovery for REFLECT/SYMMETRIC/CIRCULAR, or range [0,fD)/[fD+outD,inD) for EDGE
                int32_t dFront = -1;
                int32_t dBack = -1;
                const int32_t ydi = static_cast<int32_t>(yd);
                const int32_t outDi = static_cast<int32_t>(outD);
                if (padMode == PAD_MODE_REFLECT) {
                    if (ydi >= 1 && ydi <= fD) { dFront = fD - ydi; }
                    if (ydi >= outDi - 1 - bD && ydi <= outDi - 2) { dBack = fD + 2 * outDi - 2 - ydi; }
                } else if (padMode == PAD_MODE_SYMMETRIC) {
                    if (ydi < fD) { dFront = fD - 1 - ydi; }
                    if (ydi >= outDi - bD) { dBack = fD + 2 * outDi - 1 - ydi; }
                } else if (padMode == PAD_MODE_CIRCULAR) {
                    if (ydi >= outDi - fD) { dFront = ydi - (outDi - fD); }
                    if (ydi < bD) { dBack = fD + outDi + ydi; }
                }

                int32_t firstD = -1;
                if (padMode == PAD_MODE_EDGE) {
                    if (yd == 0U && fD > 0) { firstD = 0; }
                    else if (yd == outD - 1U && bD > 0) { firstD = fD + outDi; }
                } else {
                    if (dFront >= 0) { firstD = dFront; }
                    else if (dBack >= 0) { firstD = dBack; }
                }

                if (firstD >= 0) {
                    if (dBorderDirty) {
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                        dBorderDirty = false;
                    }
                    const uint64_t bOff = inOuterBase + static_cast<uint64_t>(firstD) * planeInElems * sizeof(T);
                    DataCopyPad(ubI8[dBorderRawOff], xGm[bOff], xExt, padNone);
                }

                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                if constexpr (kNeedCast) {
                    Cast(xWork, rawUb, RoundMode::CAST_NONE, planeVecElems);
                }
                if (firstD >= 0) {
                    if constexpr (kNeedCast) {
                        Cast(dBorderWorkUb, dBorderRawUb, RoundMode::CAST_NONE, planeVecElems);
                    }
                    PipeBarrier<PIPE_V>();
                    PadCommon::AddChunked<WorkT>(xWork, xWork, dBorderWorkUb, planeVecElems);
                    PipeBarrier<PIPE_V>();
                    dBorderDirty = true;
                } else if constexpr (kNeedCast) {
                    PipeBarrier<PIPE_V>();
                }

                // Handle any remaining matching border D planes (EDGE front/back or REFLECT/SYM/CIRC dBack when dFront also matched)
                if (padMode == PAD_MODE_EDGE) {
                    if (yd == 0U) {
                        for (int32_t d = 1; d < fD; ++d) {
                            LoadAddDBorderPlane<WorkT>( xWork, dBorderRawUb, dBorderWorkUb, ubI8[dBorderRawOff],
                                xGm[inOuterBase + static_cast<uint64_t>(d) * planeInElems * sizeof(T)],
                                xExt, padNone, planeVecElems, dBorderDirty);
                        }
                    }
                    if (yd == outD - 1U && bD > 0) {
                        const int32_t bStartD = (firstD == fD + outDi) ? (fD + outDi + 1) : (fD + outDi);
                        for (int32_t d = bStartD; d < static_cast<int32_t>(inD); ++d) {
                            LoadAddDBorderPlane<WorkT>( xWork, dBorderRawUb, dBorderWorkUb, ubI8[dBorderRawOff],
                                xGm[inOuterBase + static_cast<uint64_t>(d) * planeInElems * sizeof(T)],
                                xExt, padNone, planeVecElems, dBorderDirty);
                        }
                    }
                } else if (dFront >= 0 && dBack >= 0) {
                    LoadAddDBorderPlane<WorkT>( xWork, dBorderRawUb, dBorderWorkUb, ubI8[dBorderRawOff],
                        xGm[inOuterBase + static_cast<uint64_t>(dBack) * planeInElems * sizeof(T)],
                        xExt, padNone, planeVecElems, dBorderDirty);
                }

                TransData5HDHelpers::FoldAndTransposePlane5HD<WorkT>(
                    xWork, transWork, inH, outH, outH16, inW, outW, outW16, C16, fH, fW, padMode);
            } else {
                Duplicate<WorkT>(transWork, static_cast<WorkT>(0), outH * C16);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                for (uint32_t d = 0U; d < inD; ++d) {
                    if (PadCommon::Map1D(static_cast<int32_t>(d), static_cast<int32_t>(outD), fD, padMode) != static_cast<int32_t>(yd)) {
                        continue;
                    }
                    DataCopyPad(ubI8[kNeedCast ? 0U : rawBytes], xGm[inOuterBase + static_cast<uint64_t>(d) * planeInElems * sizeof(T)], xExt, padNone);
                    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    if constexpr (kNeedCast) {
                        Cast(xWork, rawUb, RoundMode::CAST_NONE, planeVecElems);
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_S>(EVENT_ID1);
                        WaitFlag<HardEvent::V_S>(EVENT_ID1);
                    }
                    TransData5HDHelpers::ScalarFoldPlane5HD<WorkT>(
                        transWork, xWork, inH, outH, inW, outW, C16, fH, fW, padMode);
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                DataCopy(xWork, transWork, outH * C16);
                PipeBarrier<PIPE_V>();
            }

            if constexpr (kNeedCast) {
                PipeBarrier<PIPE_V>();
                Cast(rawUb, xWork, RoundMode::CAST_RINT, outH * C16);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            const uint64_t yByteOff = p * planeOutElems * sizeof(T);
            DataCopyPad(yGm[yByteOff], ubI8[kNeedCast ? 0U : rawBytes], yExt);
            if (p + 1ULL < pStart + pCount) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
        }
    }

public:
    __aicore__ inline void Run( GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        if (tiling == nullptr || tiling->totalIn == 0ULL || tiling->totalOut == 0ULL ||
            static_cast<uint32_t>(GetBlockIdx()) >= tiling->usedCores) {
            return;
        }
        if constexpr (IsSameType<T, bfloat16_t>::value) {
            RunTyped<float>(x, paddings, y, tiling, pipe);
        } else if constexpr (IsSameType<T, half>::value) {
            if (tiling->padMode == PAD_MODE_EDGE) {
                RunTyped<float>(x, paddings, y, tiling, pipe);
            } else { RunTyped<half>(x, paddings, y, tiling, pipe); }
        } else { RunTyped<float>(x, paddings, y, tiling, pipe); }
    }
};

template <typename T>
class PadV3GradLargeHSmallWKernel {
private:
    template <typename WorkT>
    __aicore__ inline void FlushBorderChunk( const LocalTensor<WorkT>& xWork, const LocalTensor<T>& rawUb,
        const LocalTensor<T>& borderRawUb, const LocalTensor<WorkT>& borderWorkUb,
        const LocalTensor<T>& packUb, const LocalTensor<uint32_t>& inGatherIdx, const LocalTensor<int8_t>& xSrcTargetI8,
        const uint32_t* matchedDst, uint32_t& slot, bool& centerReady,
        uint32_t batchH, uint32_t C16, uint32_t padMode, bool useBurst1D, bool moreComing)
    {
        constexpr bool kNeedCast = !IsSameType<T, WorkT>::value;
        if (!centerReady) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (useBurst1D) {
                if constexpr (sizeof(T) == 4U) {
                    PadCommon::GatherChunked<float>( xSrcTargetI8.ReinterpretCast<float>(),
                        packUb.template ReinterpretCast<float>(), inGatherIdx, batchH * C16);
                } else {
                    PadCommon::GatherChunked<uint16_t>( xSrcTargetI8.ReinterpretCast<uint16_t>(),
                        packUb.template ReinterpretCast<uint16_t>(), inGatherIdx, batchH * C16);
                }
                ResetMask();
                PipeBarrier<PIPE_V>();
            }
            if constexpr (kNeedCast) {
                Cast(xWork, rawUb, RoundMode::CAST_NONE, batchH * C16);
                PipeBarrier<PIPE_V>();
            }
            centerReady = true;
        } else if (slot > 0U) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        if (slot > 0U) {
            if constexpr (kNeedCast) {
                Cast(borderWorkUb, borderRawUb, RoundMode::CAST_NONE, slot * C16);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t k = 0U; k < slot; ++k) {
                const uint64_t dOff = static_cast<uint64_t>(matchedDst[k]) * C16;
                Add(xWork[dOff], xWork[dOff], borderWorkUb[static_cast<uint64_t>(k) * C16], C16);
                if (k + 1U < slot && (padMode == PAD_MODE_EDGE || padMode == PAD_MODE_CIRCULAR)) {
                    PipeBarrier<PIPE_V>();
                }
            }
            PipeBarrier<PIPE_V>();
            slot = 0U;
            if (moreComing) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            }
        }
    }

    template <typename WorkT>
    __aicore__ inline void RunTyped(
        GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        constexpr bool kNeedCast = !IsSameType<T, WorkT>::value;
        const uint32_t rank = tiling->rank;
        const uint32_t inH = static_cast<uint32_t>(tiling->inShape[rank - 2U]);
        const uint32_t outH = static_cast<uint32_t>(tiling->outShape[rank - 2U]);
        const uint32_t inW = static_cast<uint32_t>(tiling->inShape[rank - 1U]);
        const uint32_t outW = static_cast<uint32_t>(tiling->outShape[rank - 1U]);
        const uint32_t ubFactorH = tiling->rowsPerBatch;
        const uint32_t C16 = tiling->colTileElems;
        const uint32_t outW16 = PadCommon::AlignUp16(outW);
        const uint32_t allocC = C16 + 16U;
        const uint32_t inRowBytes = inW * static_cast<uint32_t>(sizeof(T));
        const uint32_t outRowBytes = outW * static_cast<uint32_t>(sizeof(T));
        const bool allowBurst1D = (inRowBytes < 64U);

        const uint32_t rawBytes = kNeedCast ? (ubFactorH * C16 * static_cast<uint32_t>(sizeof(T))) : 0U;
        const uint32_t workBytes = ubFactorH * C16 * static_cast<uint32_t>(sizeof(WorkT));
        const uint32_t transBytes = ubFactorH * allocC * static_cast<uint32_t>(sizeof(WorkT));
        const uint32_t borderRawBytes = 16U * C16 * static_cast<uint32_t>(sizeof(T));
        const uint32_t borderWorkBytes = kNeedCast ? (16U * C16 * static_cast<uint32_t>(sizeof(WorkT))) : 0U;
        const uint32_t borderRawOff = rawBytes + workBytes + transBytes;
        const uint32_t borderWorkOff = borderRawOff + borderRawBytes;
        const uint32_t padOff = borderWorkOff + borderWorkBytes;
        const uint32_t packOff = padOff + ((tiling->hasHostPaddings == 0U) ? 128U : 0U);
        const uint32_t packElems = (ubFactorH * inW > PadCommon::AlignUp16(ubFactorH * outW))
            ? (ubFactorH * inW)
            : PadCommon::AlignUp16(ubFactorH * outW);
        const uint32_t packBytes = allowBurst1D ? PadCommon::AlignUp32U32(packElems * static_cast<uint32_t>(sizeof(T))) : 0U;
        const uint32_t inIdxBytes = allowBurst1D ? (ubFactorH * C16 * 4U) : 0U;
        const uint32_t outIdxBytes = allowBurst1D ? (PadCommon::AlignUp16(ubFactorH * outW) * 4U) : 0U;
        const uint32_t inIdxOff = packOff + packBytes;
        const uint32_t outIdxOff = inIdxOff + inIdxBytes;
        const uint32_t totalUb = outIdxOff + outIdxBytes;

        TBuf<TPosition::VECCALC> ubBuf;
        pipe->InitBuffer(ubBuf, totalUb);
        LocalTensor<int8_t> ubI8 = ubBuf.Get<int8_t>();
        LocalTensor<T> rawUb = ubI8.ReinterpretCast<T>();
        LocalTensor<WorkT> xWork = ubI8[rawBytes].ReinterpretCast<WorkT>();
        LocalTensor<WorkT> transWork = ubI8[rawBytes + workBytes].ReinterpretCast<WorkT>();
        LocalTensor<T> borderRawUb = ubI8[borderRawOff].ReinterpretCast<T>();
        LocalTensor<WorkT> borderWorkUb = ubI8[kNeedCast ? borderWorkOff : borderRawOff].ReinterpretCast<WorkT>();
        LocalTensor<int8_t> padUb = ubI8[padOff];
        LocalTensor<int8_t> xSrcTargetI8 = ubI8[kNeedCast ? 0U : rawBytes];
        LocalTensor<T> packUb = ubI8[allowBurst1D ? packOff : 0U].ReinterpretCast<T>();
        LocalTensor<uint32_t> inGatherIdx = ubI8[allowBurst1D ? inIdxOff : 0U].ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> outGatherIdx = ubI8[allowBurst1D ? outIdxOff : 0U].ReinterpretCast<uint32_t>();

        const uint64_t nc = tiling->outerOutCount;
        const uint64_t totalOutRows = nc * static_cast<uint64_t>(outH);
        const uint64_t usedCores = tiling->usedCores;
        const uint64_t blk = static_cast<uint64_t>(GetBlockIdx());
        const uint64_t per = totalOutRows / usedCores;
        const uint64_t rem = totalOutRows % usedCores;
        const uint64_t gStart = blk * per + ((blk < rem) ? blk : rem);
        const uint64_t gEnd = gStart + per + ((blk < rem) ? 1ULL : 0ULL);
        if (gStart >= gEnd) { return; }

        // Overlap GM paddings read (EVENT_ID1) with scalar stride/gather-idx setup
        PadCommon::IssueReadPaddings(paddings, tiling, padUb);

        if (allowBurst1D) {
            const uint64_t coreRows = gEnd - gStart;
            const uint32_t initH = (coreRows < static_cast<uint64_t>(ubFactorH)) ? static_cast<uint32_t>(coreRows) : ubFactorH;
            for (uint32_t c = 0U; c < inW; ++c) { inGatherIdx.SetValue(c, c * static_cast<uint32_t>(sizeof(T))); }
            for (uint32_t c = inW; c < C16; ++c) { inGatherIdx.SetValue(c, 0U); }
            const uint32_t gRows = (initH >= 8U) ? 8U : initH;
            uint32_t outPos = 0U;
            for (uint32_t r = 0U; r < gRows; ++r) {
                uint32_t rowByteOff = r * C16 * static_cast<uint32_t>(sizeof(T));
                for (uint32_t c = 0U; c < outW; ++c) {
                    outGatherIdx.SetValue(outPos++, rowByteOff);
                    rowByteOff += static_cast<uint32_t>(sizeof(T));
                }
            }
            const uint32_t outGatherTotal = initH * outW;
            const uint32_t outGatherAligned = PadCommon::AlignUp16(outGatherTotal);
            for (uint32_t k = outGatherTotal; k < outGatherAligned; ++k) { outGatherIdx.SetValue(k, 0U); }
        }

        const uint64_t planeInElems = static_cast<uint64_t>(inH) * inW;
        const uint64_t planeOutElems = static_cast<uint64_t>(outH) * outW;
        const uint32_t ubInGapBlk = (C16 * static_cast<uint32_t>(sizeof(T)) - PadCommon::AlignUp32U32(inRowBytes)) >> 5;
        const uint32_t ubOutGapBlk = (C16 * static_cast<uint32_t>(sizeof(T)) - PadCommon::AlignUp32U32(outRowBytes)) >> 5;
        const uint32_t padMode = tiling->padMode;

        GlobalTensor<int8_t> xGm;
        GlobalTensor<int8_t> yGm;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x), tiling->totalIn * sizeof(T));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y), tiling->totalOut * sizeof(T));
        DataCopyExtParams rowExt{1U, inRowBytes, 0U, 0U, 0U};
        DataCopyPadExtParams<int8_t> padNone{false, 0U, 0U, 0};

        int32_t fH = 0, bH = 0, fW = 0, bW = 0;
        const bool singlePeriod = PadCommon::FinishRead2DPaddings( tiling, padUb, inH, outH, inW, outW, fH, bH, fW, bW);
        const bool useBurst1D = allowBurst1D && singlePeriod;
        if (useBurst1D) {
            SetFlag<HardEvent::S_V>(EVENT_ID2);
            WaitFlag<HardEvent::S_V>(EVENT_ID2);
            const uint64_t coreRows = gEnd - gStart;
            const uint32_t initH = (coreRows < static_cast<uint64_t>(ubFactorH)) ? static_cast<uint32_t>(coreRows) : ubFactorH;
            LocalTensor<int32_t> tmpIdx = ubI8[rawBytes].ReinterpretCast<int32_t>();
            LocalTensor<int32_t> inIdxI32 = inGatherIdx.ReinterpretCast<int32_t>();
            LocalTensor<int32_t> outIdxI32 = outGatherIdx.ReinterpretCast<int32_t>();
            uint32_t step = 1U;
            while (step < initH) {
                const uint32_t cur = ((initH - step) < step) ? (initH - step) : step;
                const uint32_t cnt = cur * C16;
                Duplicate<int32_t>(tmpIdx, static_cast<int32_t>(step * inRowBytes), cnt);
                PipeBarrier<PIPE_V>();
                Add<int32_t>(inIdxI32[step * C16], inIdxI32, tmpIdx, cnt);
                PipeBarrier<PIPE_V>();
                step <<= 1;
            }
            if (initH > 8U) {
                step = 8U;
                while (step < initH) {
                    const uint32_t cur = ((initH - step) < step) ? (initH - step) : step;
                    const uint32_t cnt = cur * outW;
                    Duplicate<int32_t>(tmpIdx, static_cast<int32_t>(step * C16 * static_cast<uint32_t>(sizeof(T))), cnt);
                    PipeBarrier<PIPE_V>();
                    Add<int32_t>(outIdxI32[step * outW], outIdxI32, tmpIdx, cnt);
                    PipeBarrier<PIPE_V>();
                    step <<= 1;
                }
            }
            ResetMask();
            PipeBarrier<PIPE_V>();
        }

        uint32_t matchedDst[16];
        uint64_t g = gStart;
        while (g < gEnd) {
            const uint64_t planeIdx = g / outH;
            const uint32_t yh0 = static_cast<uint32_t>(g % outH);
            const uint32_t remInPlane = outH - yh0;
            const uint64_t remTask64 = gEnd - g;
            const uint32_t remTask = (remTask64 < static_cast<uint64_t>(ubFactorH)) ? static_cast<uint32_t>(remTask64) : ubFactorH;
            const uint32_t batchH = (remInPlane < remTask) ? remInPlane : remTask;
            const uint32_t R16 = PadCommon::AlignUp16(batchH);

            if (g > gStart) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }

            const uint64_t inPlaneByteBase = planeIdx * planeInElems * sizeof(T);
            const uint64_t outPlaneByteBase = planeIdx * planeOutElems * sizeof(T);

            if (singlePeriod) {
                const uint64_t centerByteOff = inPlaneByteBase + static_cast<uint64_t>(static_cast<int32_t>(yh0) + fH) * inRowBytes;
                if (useBurst1D) {
                    DataCopyExtParams burstInExt{1U, batchH * inRowBytes, 0U, 0U, 0U};
                    DataCopyPad(ubI8[packOff], xGm[centerByteOff], burstInExt, padNone);
                } else {
                    DataCopyExtParams centerExt{static_cast<uint16_t>(batchH), inRowBytes, 0U, ubInGapBlk, 0U};
                    DataCopyPad(xSrcTargetI8, xGm[centerByteOff], centerExt, padNone);
                }

                bool centerReady = false;
                uint32_t slot = 0U;
                const int32_t yhEnd = static_cast<int32_t>(yh0 + batchH);
                bool needTop = (fH > 0);
                bool needBot = (bH > 0);
                if (padMode == PAD_MODE_EDGE) {
                    needTop = (fH > 0) && (yh0 == 0U);
                    needBot = (bH > 0) && (yhEnd == static_cast<int32_t>(outH));
                } else if (padMode == PAD_MODE_REFLECT) {
                    needTop = (fH > 0) && (yh0 <= static_cast<uint32_t>(fH));
                    needBot = (bH > 0) && (yhEnd >= static_cast<int32_t>(outH) - bH);
                } else if (padMode == PAD_MODE_SYMMETRIC) {
                    needTop = (fH > 0) && (yh0 < static_cast<uint32_t>(fH));
                    needBot = (bH > 0) && (yhEnd > static_cast<int32_t>(outH) - bH);
                } else if (padMode == PAD_MODE_CIRCULAR) {
                    needTop = (fH > 0) && (yhEnd > static_cast<int32_t>(outH) - fH);
                    needBot = (bH > 0) && (yh0 < static_cast<uint32_t>(bH));
                }
                const bool needSide[2] = {needTop, needBot};
                const int32_t sideStart[2] = {0, fH + static_cast<int32_t>(outH)};
                const int32_t sideEnd[2] = {fH, static_cast<int32_t>(inH)};
                for (uint32_t side = 0U; side < 2U; ++side) {
                    if (!needSide[side]) { continue; }
                    if (side == 1U && slot > 0U) {
                        FlushBorderChunk<WorkT>(xWork, rawUb, borderRawUb, borderWorkUb, packUb, inGatherIdx, xSrcTargetI8, matchedDst, slot, centerReady, batchH, C16, padMode, useBurst1D, true);
                    }
                    for (int32_t r = sideStart[side]; r < sideEnd[side]; ++r) {
                        const int32_t dstH = PadCommon::Map1D(r, static_cast<int32_t>(outH), fH, padMode);
                        if (dstH >= static_cast<int32_t>(yh0) && dstH < yhEnd) {
                            if (slot == 16U) {
                                FlushBorderChunk<WorkT>(xWork, rawUb, borderRawUb, borderWorkUb, packUb, inGatherIdx, xSrcTargetI8, matchedDst, slot, centerReady, batchH, C16, padMode, useBurst1D, true);
                            }
                            DataCopyPad(ubI8[borderRawOff + slot * C16 * static_cast<uint32_t>(sizeof(T))],
                                        xGm[inPlaneByteBase + static_cast<uint64_t>(r) * inRowBytes], rowExt, padNone);
                            matchedDst[slot++] = static_cast<uint32_t>(dstH - static_cast<int32_t>(yh0));
                        }
                    }
                }
                FlushBorderChunk<WorkT>(xWork, rawUb, borderRawUb, borderWorkUb, packUb, inGatherIdx, xSrcTargetI8, matchedDst, slot, centerReady, batchH, C16, padMode, useBurst1D, false);

                TransData5HDHelpers::Transpose2D5HD<WorkT>(transWork, 0ULL, R16, xWork, 0ULL, C16, R16, C16);
                PipeBarrier<PIPE_V>();
                TransData5HDHelpers::FoldAxis5HD<WorkT>(transWork, R16, inW, outW, fW, R16, padMode);
                PipeBarrier<PIPE_V>();
                TransData5HDHelpers::Transpose2D5HD<WorkT>(
                    xWork, 0ULL, C16, transWork, static_cast<uint64_t>(fW) * R16, R16, outW16, R16);
            } else {
                Duplicate<WorkT>(xWork, static_cast<WorkT>(0), batchH * C16);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                const int32_t yhEnd = static_cast<int32_t>(yh0 + batchH);
                for (uint32_t r = 0U; r < inH; ++r) {
                    const int32_t dstH = PadCommon::Map1D(static_cast<int32_t>(r), static_cast<int32_t>(outH), fH, padMode);
                    if (dstH < static_cast<int32_t>(yh0) || dstH >= yhEnd) { continue; }
                    DataCopyPad(ubI8[borderRawOff], xGm[inPlaneByteBase + static_cast<uint64_t>(r) * inRowBytes], rowExt, padNone);
                    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    if constexpr (kNeedCast) {
                        Cast(borderWorkUb, borderRawUb, RoundMode::CAST_NONE, C16);
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_S>(EVENT_ID1);
                        WaitFlag<HardEvent::V_S>(EVENT_ID1);
                    }
                    const uint32_t localH = static_cast<uint32_t>(dstH - static_cast<int32_t>(yh0));
                    for (uint32_t c = 0U; c < inW; ++c) {
                        const int32_t xw = PadCommon::Map1D(static_cast<int32_t>(c), static_cast<int32_t>(outW), fW, padMode);
                        const uint32_t dIdx = localH * C16 + static_cast<uint32_t>(xw);
                        xWork.SetValue(dIdx, static_cast<WorkT>(static_cast<float>(xWork.GetValue(dIdx)) + static_cast<float>(borderWorkUb.GetValue(c))));
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
            }

            if constexpr (kNeedCast) {
                PipeBarrier<PIPE_V>();
                Cast(rawUb, xWork, RoundMode::CAST_RINT, batchH * C16);
            }
            if (useBurst1D) {
                PipeBarrier<PIPE_V>();
                const uint32_t outElems = batchH * outW;
                const uint32_t alignMask = (32U / static_cast<uint32_t>(sizeof(T))) - 1U;
                const uint32_t outGatherCount = (outElems + alignMask) & ~alignMask;
                if constexpr (sizeof(T) == 4U) {
                    PadCommon::GatherChunked<float>( packUb.template ReinterpretCast<float>(),
                        xSrcTargetI8.ReinterpretCast<float>(), outGatherIdx, outGatherCount);
                } else {
                    PadCommon::GatherChunked<uint16_t>( packUb.template ReinterpretCast<uint16_t>(),
                        xSrcTargetI8.ReinterpretCast<uint16_t>(), outGatherIdx, outGatherCount);
                }
                ResetMask();
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            const uint64_t yByteOff = outPlaneByteBase + static_cast<uint64_t>(yh0) * outRowBytes;
            if (useBurst1D) {
                DataCopyExtParams yBurstExt{1U, batchH * outRowBytes, 0U, 0U, 0U};
                DataCopyPad(yGm[yByteOff], ubI8[packOff], yBurstExt);
            } else {
                DataCopyExtParams yExt{static_cast<uint16_t>(batchH), outRowBytes, ubOutGapBlk, 0U, 0U};
                DataCopyPad(yGm[yByteOff], xSrcTargetI8, yExt);
            }

            g += batchH;
            if (g < gEnd) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
        }
    }

public:
    __aicore__ inline void Run( GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        if (tiling == nullptr || tiling->totalIn == 0ULL || tiling->totalOut == 0ULL ||
            static_cast<uint32_t>(GetBlockIdx()) >= tiling->usedCores) {
            return;
        }
        if constexpr (IsSameType<T, bfloat16_t>::value) {
            RunTyped<float>(x, paddings, y, tiling, pipe);
        } else if constexpr (IsSameType<T, half>::value) {
            if (tiling->padMode == PAD_MODE_EDGE) {
                RunTyped<float>(x, paddings, y, tiling, pipe);
            } else { RunTyped<half>(x, paddings, y, tiling, pipe); }
        } else { RunTyped<float>(x, paddings, y, tiling, pipe); }
    }
};

template <typename T>
class PadV3GradWPadOnlyKernel {
public:
    __aicore__ inline void Run( GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
    {
        if (tiling == nullptr || tiling->totalIn == 0ULL || tiling->totalOut == 0ULL) { return; }
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t usedCores = tiling->usedCores;
        if (blockIdx >= usedCores) { return; }
        const uint32_t rank = tiling->rank;
        const uint32_t padMode = tiling->padMode;
        const uint32_t rowsPerBatch = (tiling->rowsPerBatch > 0U) ? tiling->rowsPerBatch : 1U;
        const uint64_t outerOutCount = tiling->outerOutCount;
        const uint64_t inW = tiling->inShape[rank - 1U];
        const uint64_t outW = tiling->outShape[rank - 1U];

        uint64_t rowStart = 0ULL;
        uint64_t rowEnd = 0ULL;
        PadCommon::ComputeCoreTaskRange(outW * sizeof(T), 1ULL, outerOutCount, blockIdx, usedCores, rowStart, rowEnd);
        if (rowStart >= rowEnd) { return; }
        const uint64_t coreRows = rowEnd - rowStart;
        const uint64_t totalCoreBatches = (coreRows + rowsPerBatch - 1ULL) / rowsPerBatch;

        const uint64_t alignElems = 32ULL / sizeof(T);
        uint64_t slotRowElems = PadCommon::AlignUp(inW + alignElems - 1ULL, alignElems) + alignElems;
        if (tiling->hasHostPaddings != 0U) {
            const uint64_t fW0 = static_cast<uint64_t>(tiling->padFront[rank - 1U]);
            const uint64_t lp0 = (alignElems - (fW0 % alignElems)) % alignElems;
            const uint64_t tv0 = lp0 + inW;
            const uint64_t av0 = PadCommon::AlignUp(tv0, alignElems);
            const uint64_t rp0 = av0 - tv0;
            slotRowElems = (lp0 == 0U && rp0 == 0U) ? (av0 + alignElems) : av0;
        }

        const uint64_t slotRowBytes = slotRowElems * sizeof(T);
        const uint64_t slotBufBytes = static_cast<uint64_t>(rowsPerBatch) * slotRowBytes;
        const uint64_t padTotal = (inW >= outW) ? (inW - outW) : 0ULL;
        const uint64_t maxSide = ((padTotal + 2ULL * alignElems) < (outW + alignElems)) ? (padTotal + 2ULL * alignElems) : (outW + alignElems);
        const uint64_t packWorkRows = (slotRowElems <= 32ULL && outerOutCount >= 16ULL && padMode != PAD_MODE_EDGE && IsNativeVecAccumType<T>::value) ? 32ULL : 1ULL;
        const uint64_t packWorkBytes = packWorkRows * PadCommon::AlignUp32U32(static_cast<uint32_t>(maxSide * sizeof(T)));
        const uint64_t stageRowsTarget = (outerOutCount < 32ULL) ? outerOutCount : 32ULL;
        const uint64_t stageWorkCandRaw = IsNativeVecAccumType<T>::value
            ? (stageRowsTarget * PadCommon::AlignUp32U32(static_cast<uint32_t>(maxSide * sizeof(T))))
            : (stageRowsTarget * (PadCommon::AlignUp32U32(static_cast<uint32_t>(maxSide * 2ULL)) + 2ULL * PadCommon::AlignUp32U32(static_cast<uint32_t>(maxSide * 4ULL))));
        const uint64_t stageWorkCand = (stageWorkCandRaw > 16384ULL) ? 16384ULL : stageWorkCandRaw;
        const uint64_t edgeWorkBytes = (padMode == PAD_MODE_EDGE) ? PadCommon::AlignUp32U32(static_cast<uint32_t>((maxSide * 2ULL + 64ULL) * 4ULL)) : 256ULL;
        const bool usePackOutCand = (outW * sizeof(T) < 32ULL) && (outerOutCount >= 16ULL);
        const uint64_t ceilCoreRows = (outerOutCount + usedCores - 1ULL) / usedCores;
        const uint64_t packOutRows = usePackOutCand ? ((ceilCoreRows > 512ULL) ? 512ULL : ceilCoreRows) : 0ULL;
        const uint64_t packOutWorkBytes = (packOutRows > 0ULL) ? PadCommon::AlignUp32U32(static_cast<uint32_t>(packOutRows * outW * sizeof(T))) : 0ULL;
        const uint64_t packOutIdxBytes = (packOutRows > 0ULL) ? PadCommon::AlignUp32U32(static_cast<uint32_t>(packOutRows * outW * 4ULL)) : 0ULL;

        uint64_t workBytes = (packWorkBytes > stageWorkCand) ? packWorkBytes : stageWorkCand;
        if (edgeWorkBytes > workBytes) { workBytes = edgeWorkBytes; }
        if (packOutWorkBytes > workBytes) { workBytes = packOutWorkBytes; }
        if (workBytes < 1024ULL) { workBytes = 1024ULL; }
        const uint64_t idxBytesEach = ((packWorkRows * PadCommon::AlignUp32U32(static_cast<uint32_t>(maxSide * 4ULL))) > 256ULL)
            ? (packWorkRows * PadCommon::AlignUp32U32(static_cast<uint32_t>(maxSide * 4ULL))) : 256ULL;

        const uint64_t slot0Off = 0ULL;
        const uint64_t slot1Off = slotBufBytes;
        const uint64_t workOff = slot1Off + slotBufBytes;
        const uint64_t idx0Off = workOff + workBytes;
        const uint64_t idx1Off = idx0Off + idxBytesEach;
        const uint64_t packOutIdxOff = idx1Off + idxBytesEach;
        const uint64_t padOff = packOutIdxOff + packOutIdxBytes;
        const uint64_t totalUb = padOff + ((tiling->hasHostPaddings == 0U) ? 128ULL : 0ULL);

        TBuf<TPosition::VECCALC> tbBuf;
        pipe->InitBuffer(tbBuf, static_cast<uint32_t>(totalUb));
        LocalTensor<int8_t> ubI8 = tbBuf.Get<int8_t>();
        LocalTensor<T> slots[2] = {ubI8[slot0Off].ReinterpretCast<T>(), ubI8[slot1Off].ReinterpretCast<T>()};
        LocalTensor<T> workT = ubI8[workOff].ReinterpretCast<T>();
        LocalTensor<float> workF32 = ubI8[workOff].ReinterpretCast<float>();
        LocalTensor<uint32_t> foldIdx0 = ubI8[idx0Off].ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> foldIdx1 = ubI8[idx1Off].ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> packOutIdx = ubI8[usePackOutCand ? packOutIdxOff : 0ULL].ReinterpretCast<uint32_t>();
        LocalTensor<int8_t> padUb = ubI8[padOff];

        PadCommon::IssueReadPaddings(paddings, tiling, padUb);

        __gm__ uint8_t* xPtr = reinterpret_cast<__gm__ uint8_t*>(x);
        __gm__ uint8_t* yPtr = reinterpret_cast<__gm__ uint8_t*>(y);
        bool slotMte3Active[2] = {false, false};
        const uint32_t curRows0 = static_cast<uint32_t>(((rowEnd - rowStart) > rowsPerBatch) ? rowsPerBatch : (rowEnd - rowStart));
        const uint64_t idxCap = idxBytesEach / sizeof(uint32_t);
        const uint64_t workCapElems = workBytes / sizeof(T);
        const uint64_t workCapF32 = workBytes / 4ULL;
        const uint32_t outWAlign = static_cast<uint32_t>(PadCommon::AlignUp(outW, alignElems));

        int64_t fW = tiling->padFront[rank - 1U];
        int64_t bW = tiling->padBack[rank - 1U];
        bool canInPlace = true;
        if (tiling->hasHostPaddings == 0U) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            const uint32_t rawD = static_cast<uint32_t>(tiling->compRawDim[rank - 1U]);
            int32_t f32 = 0, b32 = 0;
            PadCommon::ReadOneAxisPad( padUb.ReinterpretCast<int32_t>(), padUb.ReinterpretCast<int64_t>(),
                rawD, tiling->rawRank, tiling->paddingsElemBytes, tiling->paddingsContiguous, f32, b32);
            fW = static_cast<int64_t>(f32);
            bW = static_cast<int64_t>(b32);
            canInPlace = (fW >= 0 && bW >= 0 && static_cast<uint64_t>(fW + bW) == (inW - outW)) &&
                         ((padMode == PAD_MODE_REFLECT) ? (fW < static_cast<int64_t>(outW) && bW < static_cast<int64_t>(outW))
                                                        : (fW <= static_cast<int64_t>(outW) && bW <= static_cast<int64_t>(outW)));
        }

        const uint32_t leftPad = canInPlace
            ? static_cast<uint32_t>((alignElems - (static_cast<uint64_t>(fW) % alignElems)) % alignElems)
            : 0U;
        const uint64_t totalValid = static_cast<uint64_t>(leftPad) + inW;
        const uint64_t alignedValid = PadCommon::AlignUp(totalValid, alignElems);
        const uint32_t rightPad = static_cast<uint32_t>(alignedValid - totalValid);
        const uint32_t lf = canInPlace ? (leftPad + static_cast<uint32_t>(fW)) : 0U;
        const uint32_t sentinelOff = (leftPad > 0U) ? 0U : static_cast<uint32_t>(inW * sizeof(T));
        const bool usePackOut = usePackOutCand && canInPlace;

        if (leftPad == 0U && rightPad == 0U) {
            const uint64_t activeElems = ((coreRows < rowsPerBatch) ? coreRows : rowsPerBatch) * slotRowElems;
            PadCommon::DuplicateZero<T>(slots[0], activeElems);
            if (totalCoreBatches > 1ULL) { PadCommon::DuplicateZero<T>(slots[1], activeElems); }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
        }

        // Overlap first batch GM->UB MTE2 with BuildSegments & packOutIdx scalar setup
        PadCommon::CopyGmToUbInPlace<T>(xPtr + rowStart * inW * sizeof(T), curRows0, inW, leftPad, rightPad, slotRowElems, slots[0]);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        bool useVecFold = canInPlace && (padMode != PAD_MODE_CONSTANT);
        bool usePackedStageB = false;
        uint32_t packRows = 1U;
        PadCommon::FoldSeg segs[16];
        uint32_t numSegs = 0U;
        uint64_t usedIdx = 0ULL;
        bool needSV = false;
        if (useVecFold && padMode != PAD_MODE_EDGE) {
            const int32_t n = static_cast<int32_t>(outW);
            const int32_t dLen = static_cast<int32_t>(inW);
            useVecFold = PadCommon::BuildFoldSegments(0, fW, n, fW, leftPad, alignElems, padMode, static_cast<uint32_t>(sizeof(T)), 16U, sentinelOff, idxCap, foldIdx0, segs, numSegs, usedIdx, true) &&
                         PadCommon::BuildFoldSegments(fW + n, dLen, n, fW, leftPad, alignElems, padMode, static_cast<uint32_t>(sizeof(T)), 16U, sentinelOff, idxCap, foldIdx0, segs, numSegs, usedIdx, true);
            if (IsNativeVecAccumType<T>::value && useVecFold && numSegs > 0U && numSegs <= 2U &&
                slotRowElems <= 32ULL && coreRows >= 64ULL && rowsPerBatch >= 32ULL &&
                32ULL * slotRowElems <= workCapElems && 32ULL * slotRowElems <= idxCap) {
                usePackedStageB = true;
                packRows = 32U;
                PadCommon::InitPackedStageBIdx<T>( foldIdx0, foldIdx1, segs, numSegs, packRows, slotRowElems,
                    n, fW, padMode, leftPad, sentinelOff);
            }
            if (useVecFold && numSegs > 0U) { needSV = true; }
        }

        const uint32_t packOutCap = static_cast<uint32_t>(packOutRows);
        if (usePackOut && packOutCap > 0U) {
            PadCommon::InitPackOutIdx<T>(
                packOutIdx, packOutCap, static_cast<uint32_t>(outW), slotRowBytes, lf, alignElems);
            needSV = true;
        }
        if (needSV) {
            SetFlag<HardEvent::S_V>(EVENT_ID5);
            WaitFlag<HardEvent::S_V>(EVENT_ID5);
        }

        for (uint64_t bIdx = 0ULL; bIdx < totalCoreBatches; ++bIdx) {
            const uint32_t s = static_cast<uint32_t>(bIdx & 1ULL);
            const event_t ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
            const uint64_t r = rowStart + bIdx * rowsPerBatch;
            const uint32_t curRows = static_cast<uint32_t>(((rowEnd - r) > rowsPerBatch) ? rowsPerBatch : (rowEnd - r));
            LocalTensor<T> curSlot = slots[s];
            WaitFlag<HardEvent::MTE2_V>(ev);
            if (bIdx + 1ULL < totalCoreBatches) {
                const uint64_t nextR = r + curRows;
                const uint32_t nextS = s ^ 1U;
                const event_t nextEv = (nextS == 0U) ? EVENT_ID0 : EVENT_ID1;
                if (slotMte3Active[nextS]) { WaitFlag<HardEvent::MTE3_MTE2>(nextEv); slotMte3Active[nextS] = false; }
                const uint32_t nextRows = static_cast<uint32_t>(((rowEnd - nextR) > rowsPerBatch) ? rowsPerBatch : (rowEnd - nextR));
                PadCommon::CopyGmToUbInPlace<T>(xPtr + nextR * inW * sizeof(T), nextRows, inW, leftPad, rightPad, slotRowElems, slots[nextS]);
                SetFlag<HardEvent::MTE2_V>(nextEv);
            }

            if (canInPlace && padMode == PAD_MODE_EDGE) {
                const uint64_t slotRowBlocks = slotRowBytes >> 5;
                const uint32_t bStart = lf + static_cast<uint32_t>(outW);
                const uint32_t bMask = static_cast<uint32_t>(alignElems) - 1U;
                const uint32_t bAlign = bStart & ~bMask;
                const uint32_t bOff = bStart & bMask;
                const uint32_t lF32S = (fW > 0 && lf <= 64U) ? static_cast<uint32_t>(PadCommon::AlignUp(lf, 8ULL)) : 0U;
                const uint32_t rF32S = (bW > 0 && bOff + bW <= 64ULL) ? static_cast<uint32_t>(PadCommon::AlignUp(bOff + bW, 8ULL)) : 0U;
                const uint32_t wCapF32 = static_cast<uint32_t>(workBytes >> 2);
                uint32_t wholeMax = (sizeof(T) == 4U) ? 128U : ((wCapF32 > 128U && (lF32S + rF32S) > 0U) ? ((wCapF32 - 128U) / (lF32S + rF32S)) : 0U);
                if (wholeMax > 64U && sizeof(T) == 2U) { wholeMax = 64U; }
                const bool useWL = IsNativeVecAccumType<T>::value && (fW > 0) && (slotRowBlocks <= 255ULL) && (lf <= 64U) && (wholeMax > 0U);
                const bool useWR = IsNativeVecAccumType<T>::value && (bW > 0) && (slotRowBlocks <= 255ULL) && (bOff + bW <= 64ULL) && (wholeMax > 0U);
                if ((useWL || useWR) && (fW == 0 || useWL) && (bW == 0 || useWR)) {
                    PadCommon::EdgeWholeFoldInPlace<T>(
                        curSlot, workF32, curRows, slotRowElems, slotRowBytes, outW, lf, fW, bW,
                        wholeMax, lF32S, rF32S, bAlign, bOff, useWL, useWR);
                } else {
                    if (fW > 0) { PadCommon::EdgeScalarSideFold<T>(curSlot, curRows, slotRowElems, lf, leftPad, fW); }
                    if (bW > 0) { PadCommon::EdgeScalarSideFold<T>(curSlot, curRows, slotRowElems, lf + static_cast<uint32_t>(outW) - 1U, lf + static_cast<uint32_t>(outW), bW); }
                }
            } else if (useVecFold && numSegs > 0U) {
                PadCommon::FoldVecSegmentsInPlace<T>( curSlot, workT, workF32, foldIdx0, foldIdx1, segs, numSegs,
                    curRows, slotRowElems, lf, leftPad, packRows, outWAlign,
                    workCapElems, workCapF32, outW, fW, padMode, usePackedStageB);
            } else if (!useVecFold && padMode != PAD_MODE_CONSTANT) {
                PadCommon::ScalarFoldInPlace<T>(
                    curSlot, workF32, curRows, slotRowElems, inW, outW, fW, padMode, leftPad, lf, canInPlace);
            }

            PadCommon::PackOutSlotRows<T>( yPtr, curSlot, workT, packOutIdx, r, curRows,
                usePackOut ? packOutCap : 0U, rowsPerBatch,
                slotRowElems, slotRowBytes, outW, alignElems, lf, ev, slotMte3Active[s]);
        }
        if (slotMte3Active[0]) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
        if (slotMte3Active[1]) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); }
    }
};

// ============================================================================
// Route dispatcher (instantiates only RouteGroup kRoute per tilingKey)
// ============================================================================
template <typename T, uint32_t RouteGroup>
class PadV3GradKernel {
public:
    __aicore__ inline void Run( GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tiling, TPipe* pipe)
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
        } else if constexpr (RouteGroup == 4U) {
            PadV3GradGenericHugeKernel<T> kernel;
            kernel.Run(x, paddings, y, tiling, pipe);
        } else if constexpr (RouteGroup == 5U) {
            PadV3GradUltraTinyKernel<T> kernel;
            kernel.Run(x, paddings, y, tiling, pipe);
        } else if constexpr (RouteGroup == 6U) {
            PadV3GradMiniHWKernel<T> kernel;
            kernel.Run(x, paddings, y, tiling, pipe);
        } else if constexpr (RouteGroup == 7U) {
            PadV3GradLargeHSmallWKernel<T> kernel;
            kernel.Run(x, paddings, y, tiling, pipe);
        } else if constexpr (RouteGroup == 8U) {
            PadV3GradWPadOnlyKernel<T> kernel;
            kernel.Run(x, paddings, y, tiling, pipe);
        } else {
            PadV3GradMini3DKernel<T> kernel;
            kernel.Run(x, paddings, y, tiling, pipe);
        }
    }
};

} // namespace NsPadV3Grad
#endif // PADV3GRAD_H
