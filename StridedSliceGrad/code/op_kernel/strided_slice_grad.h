/*!
 * \file strided_slice_grad.h
 * \brief StridedSliceGrad 算子 kernel 类定义（Ascend 910B3 五路无 SyncAll 32B 所有权分区实现）
 */

#ifndef STRIDEDSLICEGRAD_H
#define STRIDEDSLICEGRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "strided_slice_grad_tiling_data.h"
#include "strided_slice_grad_tiling_key.h"

namespace NsStridedSliceGrad {

using namespace AscendC;

constexpr uint32_t MAX_PAD_BLOCK_COUNT = 4095U;
constexpr uint64_t MAX_DATACOPY_BLOCKS = 65535ULL;
constexpr uint64_t MAX_U32_STRIDE = 0xFFFFFFFFULL;
constexpr uint64_t PARAM_BUF_BYTES = 512ULL;       // 4 × 128B (<=16 × 8B)
constexpr uint64_t SPARSE_MAX_DY_ELEMS = 16384ULL;
constexpr uint64_t ALIGN_32B = 32ULL;

template <typename T>
class StridedSliceGrad {
public:
    __aicore__ inline StridedSliceGrad() {}

    __aicore__ inline void Init(
        GM_ADDR shape, GM_ADDR begin, GM_ADDR end, GM_ADDR strides,
        GM_ADDR dy, GM_ADDR y, const StridedSliceGradTilingData* tilingData);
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

    __aicore__ inline uint64_t CeilDivU64(uint64_t a, uint64_t b) const
    {
        return (b == 0ULL) ? 0ULL : ((a + b - 1ULL) / b);
    }

    __aicore__ inline int64_t ClampI64(int64_t val, int64_t lo, int64_t hi) const
    {
        if (val < lo) {
            return lo;
        }
        if (val > hi) {
            return hi;
        }
        return val;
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

    __aicore__ inline void PartitionRange32B(
        uint64_t totalBytes, uint64_t& outStartByte, uint64_t& outEndByte) const
    {
        const uint64_t totalBlocks = CeilDivU64(totalBytes, ALIGN_32B);
        const uint64_t baseBlocks = totalBlocks / static_cast<uint64_t>(usedCores_);
        const uint64_t remBlocks = totalBlocks % static_cast<uint64_t>(usedCores_);
        const uint64_t idx = static_cast<uint64_t>(blockIdx_);
        const uint64_t startBlock = idx * baseBlocks + ((idx < remBlocks) ? idx : remBlocks);
        const uint64_t myBlocks = baseBlocks + ((idx < remBlocks) ? 1ULL : 0ULL);
        outStartByte = startBlock * ALIGN_32B;
        const uint64_t rawEnd = (startBlock + myBlocks) * ALIGN_32B;
        outEndByte = (rawEnd < totalBytes) ? rawEnd : totalBytes;
    }

    __aicore__ inline void CopyGmToUbBytes(
        __gm__ uint8_t* srcPtr, uint32_t rows, uint64_t rowBytes, uint64_t srcGapBytes,
        const LocalTensor<int8_t>& localBuf) const;

    __aicore__ inline void CopyUbToGmBytes(
        __gm__ uint8_t* dstPtr, uint32_t rows, uint64_t rowBytes, uint64_t dstGapBytes,
        const LocalTensor<int8_t>& localBuf) const;

    __aicore__ inline void ZeroGmRangeBytes(
        __gm__ uint8_t* dstPtr, uint64_t totalBytes,
        const LocalTensor<int8_t>& zeroBuf, uint64_t zeroBufBytes) const;

    __aicore__ inline void CopyGmRangeBytes(
        __gm__ uint8_t* dstPtr, __gm__ uint8_t* srcPtr, uint64_t totalBytes,
        const LocalTensor<int8_t>& buf0, const LocalTensor<int8_t>& buf1, uint64_t slotBytes,
        event_t evMte2ToMte3[2], event_t evMte3ToMte2[2]) const;

    __aicore__ inline void LoadParamsFromGmAndNormalize(
        GM_ADDR shape, GM_ADDR begin, GM_ADDR end, GM_ADDR strides);

    __aicore__ inline void BuildOuterStrides();
    __aicore__ inline bool MapOuterRowToDy(uint64_t yOuterIdx, uint64_t& outDyOuterIdx) const;

    __aicore__ inline void ProcessEmptyClear();
    __aicore__ inline void ProcessContiguousCopy();
    __aicore__ inline void ProcessLastDimContiguous();
    __aicore__ inline void ProcessStridedUbScatter();
    __aicore__ inline void ProcessSparseClearScatter();

    __aicore__ inline void ScatterTileForRow(
        uint64_t yRowBaseByte, uint64_t dyOuterIdx,
        uint64_t colStart, uint64_t colEnd,
        const LocalTensor<int8_t>& zeroBufI8, uint64_t zeroBufBytes,
        const LocalTensor<int8_t>& inBufI8,
        const LocalTensor<int8_t>& outBufI8,
        const LocalTensor<uint32_t>& idxBufU32,
        event_t evMte2ToV, event_t evVToMte2,
        event_t evVToS, event_t evSToV,
        event_t evVToMte3, event_t evMte3ToV,
        event_t evMte2ToS, event_t evSToMte2, event_t evSToMte3) const;

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> paramBuf_;
    TBuf<TPosition::VECCALC> zeroBuf_;
    TBuf<TPosition::VECCALC> copyBuf_;
    TBuf<TPosition::VECCALC> scatterInBuf_;
    TBuf<TPosition::VECCALC> scatterOutBuf_;
    TBuf<TPosition::VECCALC> scatterIdxBuf_;

    __gm__ uint8_t* dyBytesPtr_ = nullptr;
    __gm__ uint8_t* yBytesPtr_ = nullptr;

    const StridedSliceGradTilingData* tiling_ = nullptr;
    uint32_t blockIdx_ = 0U;
    uint32_t usedCores_ = 1U;
    uint32_t routeMode_ = ROUTE_EMPTY_CLEAR;
    uint32_t effRank_ = 0U;
    uint64_t totalOutElems_ = 0ULL;
    uint64_t totalDyElems_ = 0ULL;

    uint64_t zeroBufBytes_ = 32ULL;
    uint64_t copySlotBytes_ = 32ULL;
    uint64_t scatterTileBytes_ = 32ULL;

    int64_t yShape_[MAX_SSG_DIMS] = {0};
    int64_t dyShape_[MAX_SSG_DIMS] = {0};
    int64_t normBegin_[MAX_SSG_DIMS] = {0};
    int64_t normEnd_[MAX_SSG_DIMS] = {0};
    int64_t normStrides_[MAX_SSG_DIMS] = {0};
    uint64_t yOuterStride_[MAX_SSG_DIMS] = {0};
    uint64_t dyOuterStride_[MAX_SSG_DIMS] = {0};
    uint64_t yFullStride_[MAX_SSG_DIMS] = {0};
    uint64_t dyFullStride_[MAX_SSG_DIMS] = {0};
};

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::CopyGmToUbBytes(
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

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::CopyUbToGmBytes(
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

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::ZeroGmRangeBytes(
    __gm__ uint8_t* dstPtr, uint64_t totalBytes,
    const LocalTensor<int8_t>& zeroBuf, uint64_t zeroBufBytes) const
{
    if (totalBytes == 0ULL) {
        return;
    }
    uint64_t offset = 0ULL;
    const uint64_t misalign = reinterpret_cast<uint64_t>(dstPtr) & 31ULL;
    if (misalign != 0ULL && totalBytes > ALIGN_32B) {
        const uint64_t headBytes = ALIGN_32B - misalign;
        CopyUbToGmBytes(dstPtr, 1U, headBytes, 0ULL, zeroBuf);
        offset += headBytes;
    }

    while (offset < totalBytes) {
        const uint64_t rem = totalBytes - offset;
        uint64_t chunk = (rem > zeroBufBytes) ? zeroBufBytes : rem;
        if (chunk > ALIGN_32B && (chunk & 31ULL) != 0ULL) {
            chunk = AlignDown32(chunk);
        }
        CopyUbToGmBytes(dstPtr + offset, 1U, chunk, 0ULL, zeroBuf);
        offset += chunk;
    }
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::CopyGmRangeBytes(
    __gm__ uint8_t* dstPtr, __gm__ uint8_t* srcPtr, uint64_t totalBytes,
    const LocalTensor<int8_t>& buf0, const LocalTensor<int8_t>& buf1, uint64_t slotBytes,
    event_t evMte2ToMte3[2], event_t evMte3ToMte2[2]) const
{
    if (totalBytes == 0ULL) {
        return;
    }

    uint64_t offset = 0ULL;
    uint32_t slot = 0U;
    bool slotInFlight[2] = {false, false};

    while (offset < totalBytes) {
        const uint64_t rem = totalBytes - offset;
        const uint64_t chunk = (rem > slotBytes) ? slotBytes : rem;
        const LocalTensor<int8_t>& curBuf = (slot == 0U) ? buf0 : buf1;

        if (slotInFlight[slot]) {
            WaitFlag<HardEvent::MTE3_MTE2>(evMte3ToMte2[slot]);
            slotInFlight[slot] = false;
        }

        CopyGmToUbBytes(srcPtr + offset, 1U, chunk, 0ULL, curBuf);
        SetFlag<HardEvent::MTE2_MTE3>(evMte2ToMte3[slot]);
        WaitFlag<HardEvent::MTE2_MTE3>(evMte2ToMte3[slot]);

        CopyUbToGmBytes(dstPtr + offset, 1U, chunk, 0ULL, curBuf);
        SetFlag<HardEvent::MTE3_MTE2>(evMte3ToMte2[slot]);
        slotInFlight[slot] = true;

        offset += chunk;
        slot ^= 1U;
    }

    for (uint32_t s = 0U; s < 2U; ++s) {
        if (slotInFlight[s]) {
            WaitFlag<HardEvent::MTE3_MTE2>(evMte3ToMte2[s]);
        }
    }
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::LoadParamsFromGmAndNormalize(
    GM_ADDR shape, GM_ADDR begin, GM_ADDR end, GM_ADDR strides)
{
    (void)shape;
    const uint32_t origRank = tiling_->origRank;
    const uint32_t specLen = tiling_->specLen;
    const uint32_t indexTypeMask = tiling_->indexTypeMask;

    if (origRank == 0U) {
        effRank_ = 1U;
        yShape_[0] = 1;
        dyShape_[0] = 1;
        normBegin_[0] = 0;
        normEnd_[0] = 1;
        normStrides_[0] = 1;
        routeMode_ = ROUTE_CONTIGUOUS_COPY;
        return;
    }

    const uint32_t beginBytes = ((indexTypeMask & INDEX_MASK_BEGIN_I64) != 0U) ? 8U : 4U;
    const uint32_t endBytes = ((indexTypeMask & INDEX_MASK_END_I64) != 0U) ? 8U : 4U;
    const uint32_t stridesBytes = ((indexTypeMask & INDEX_MASK_STRIDES_I64) != 0U) ? 8U : 4U;

    LocalTensor<int8_t> paramI8 = paramBuf_.Get<int8_t>();
    CopyGmToUbBytes(
        reinterpret_cast<__gm__ uint8_t*>(begin), 1U,
        static_cast<uint64_t>(specLen) * beginBytes, 0ULL, paramI8[128]);
    CopyGmToUbBytes(
        reinterpret_cast<__gm__ uint8_t*>(end), 1U,
        static_cast<uint64_t>(specLen) * endBytes, 0ULL, paramI8[256]);
    CopyGmToUbBytes(
        reinterpret_cast<__gm__ uint8_t*>(strides), 1U,
        static_cast<uint64_t>(specLen) * stridesBytes, 0ULL, paramI8[384]);

    event_t evMte2ToS = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_S>());
    SetFlag<HardEvent::MTE2_S>(evMte2ToS);
    WaitFlag<HardEvent::MTE2_S>(evMte2ToS);
    pipe_.ReleaseEventID<HardEvent::MTE2_S>(static_cast<TEventID>(evMte2ToS));

    int64_t rawShape[MAX_SSG_DIMS] = {0};
    int64_t rawBegin[MAX_SSG_SPEC_LEN] = {0};
    int64_t rawEnd[MAX_SSG_SPEC_LEN] = {0};
    int64_t rawStrides[MAX_SSG_SPEC_LEN] = {0};

    // 直接使用经 Host 校验过的输出张量 shape，避免 shape GM 异常导致越界写 y
    for (uint32_t i = 0U; i < origRank; ++i) {
        rawShape[i] = tiling_->yShape[i];
    }

    LocalTensor<int32_t> p32 = paramBuf_.Get<int32_t>();
    LocalTensor<int64_t> p64 = paramBuf_.Get<int64_t>();
    for (uint32_t i = 0U; i < specLen; ++i) {
        rawBegin[i] = (beginBytes == 4U) ? static_cast<int64_t>(p32.GetValue(32U + i)) : p64.GetValue(16U + i);
        rawEnd[i] = (endBytes == 4U) ? static_cast<int64_t>(p32.GetValue(64U + i)) : p64.GetValue(32U + i);
        rawStrides[i] = (stridesBytes == 4U) ? static_cast<int64_t>(p32.GetValue(96U + i)) : p64.GetValue(48U + i);
    }

    const uint64_t beginMask = tiling_->beginMask;
    const uint64_t endMask = tiling_->endMask;
    const uint64_t ellipsisMask = tiling_->ellipsisMask;
    const uint64_t newAxisMask = tiling_->newAxisMask;
    const uint64_t shrinkAxisMask = tiling_->shrinkAxisMask;

    int64_t yDim[MAX_SSG_DIMS] = {0};
    int64_t pDim[MAX_SSG_DIMS] = {0};
    int64_t nBegin[MAX_SSG_DIMS] = {0};
    int64_t nEnd[MAX_SSG_DIMS] = {0};
    int64_t nStride[MAX_SSG_DIMS] = {0};
    bool isEmptySlice = false;

    for (uint32_t attempt = 0U; attempt < 2U; ++attempt) {
        const uint64_t curNewAxisMask = (attempt == 0U) ? newAxisMask : 0ULL;
        isEmptySlice = false;

        // Step 1: BuildSparseSpec
        int32_t ellipsisIdx = -1;
        for (uint32_t i = 0U; i < specLen; ++i) {
            if (((ellipsisMask >> i) & 1ULL) != 0ULL) {
                ellipsisIdx = static_cast<int32_t>(i);
                break;
            }
        }
        uint32_t effSpecLen = specLen;
        uint64_t effEllipsisMask = ellipsisMask;
        uint32_t numAddAxisAfterEllipsis = 0U;
        if (ellipsisIdx < 0) {
            effEllipsisMask |= (1ULL << specLen);
            effSpecLen = specLen + 1U;
        } else {
            for (uint32_t i = static_cast<uint32_t>(ellipsisIdx) + 1U; i < specLen; ++i) {
                if (((curNewAxisMask >> i) & 1ULL) != 0ULL) {
                    ++numAddAxisAfterEllipsis;
                }
            }
        }

        // Step 2: BuildDenseSpec
        int64_t denseBegin[MAX_SSG_DIMS] = {0};
        int64_t denseEnd[MAX_SSG_DIMS] = {0};
        int64_t denseStrides[MAX_SSG_DIMS] = {0};
        uint64_t denseBeginMask = 0ULL;
        uint64_t denseEndMask = 0ULL;
        uint64_t denseShrinkMask = 0ULL;

        uint32_t fullIndex = 0U;
        for (uint32_t i = 0U; i < effSpecLen; ++i) {
            if (((effEllipsisMask >> i) & 1ULL) != 0ULL) {
                int64_t nextIndex = static_cast<int64_t>(origRank) -
                                    static_cast<int64_t>(effSpecLen - i) + 1 +
                                    static_cast<int64_t>(numAddAxisAfterEllipsis);
                if (nextIndex < static_cast<int64_t>(fullIndex)) {
                    nextIndex = static_cast<int64_t>(fullIndex);
                }
                if (nextIndex > static_cast<int64_t>(origRank)) {
                    nextIndex = static_cast<int64_t>(origRank);
                }
                for (; fullIndex < static_cast<uint32_t>(nextIndex); ++fullIndex) {
                    denseBegin[fullIndex] = 0;
                    denseEnd[fullIndex] = 0;
                    denseStrides[fullIndex] = 1;
                    denseBeginMask |= (1ULL << fullIndex);
                    denseEndMask |= (1ULL << fullIndex);
                }
            } else if (((curNewAxisMask >> i) & 1ULL) != 0ULL) {
                continue;
            } else if (fullIndex < origRank) {
                denseBegin[fullIndex] = rawBegin[i];
                denseEnd[fullIndex] = rawEnd[i];
                denseStrides[fullIndex] = rawStrides[i];
                if (((beginMask >> i) & 1ULL) != 0ULL) {
                    denseBeginMask |= (1ULL << fullIndex);
                }
                if (((endMask >> i) & 1ULL) != 0ULL) {
                    denseEndMask |= (1ULL << fullIndex);
                }
                if (((shrinkAxisMask >> i) & 1ULL) != 0ULL) {
                    denseShrinkMask |= (1ULL << fullIndex);
                }
                ++fullIndex;
            }
        }
        for (; fullIndex < origRank; ++fullIndex) {
            denseBegin[fullIndex] = 0;
            denseEnd[fullIndex] = 0;
            denseStrides[fullIndex] = 1;
            denseBeginMask |= (1ULL << fullIndex);
            denseEndMask |= (1ULL << fullIndex);
        }

        // Step 3: BuildProcessingData
        uint64_t expectedDyElems = 1ULL;
        for (uint32_t d = 0U; d < origRank; ++d) {
            const int64_t dim = rawShape[d];
            const int64_t stride = denseStrides[d];
            yDim[d] = dim;

            if (((denseShrinkMask >> d) & 1ULL) != 0ULL) {
                int64_t b = denseBegin[d];
                if (b < 0) {
                    b += dim;
                }
                if (b < 0 || b >= dim) {
                    pDim[d] = 0;
                    isEmptySlice = true;
                } else {
                    nBegin[d] = b;
                    nEnd[d] = b + 1;
                    nStride[d] = 1;
                    pDim[d] = 1;
                }
            } else if (stride == 0) {
                pDim[d] = 0;
                isEmptySlice = true;
            } else if (stride > 0) {
                int64_t b = 0;
                if (((denseBeginMask >> d) & 1ULL) == 0ULL) {
                    b = denseBegin[d];
                    if (b < 0) {
                        b += dim;
                    }
                    b = ClampI64(b, 0, dim);
                }
                int64_t e = dim;
                if (((denseEndMask >> d) & 1ULL) == 0ULL) {
                    e = denseEnd[d];
                    if (e < 0) {
                        e += dim;
                    }
                    e = ClampI64(e, 0, dim);
                }
                nBegin[d] = b;
                nEnd[d] = e;
                nStride[d] = stride;
                if (e <= b) {
                    pDim[d] = 0;
                    isEmptySlice = true;
                } else {
                    pDim[d] = (e - b - 1) / stride + 1;
                }
            } else {
                const int64_t step = -stride;
                int64_t b = dim - 1;
                if (((denseBeginMask >> d) & 1ULL) == 0ULL) {
                    b = denseBegin[d];
                    if (b < 0) {
                        b += dim;
                    }
                    b = ClampI64(b, -1, dim - 1);
                }
                int64_t e = -1;
                if (((denseEndMask >> d) & 1ULL) == 0ULL) {
                    e = denseEnd[d];
                    if (e < 0) {
                        e += dim;
                    }
                    e = ClampI64(e, -1, dim - 1);
                }
                nBegin[d] = b;
                nEnd[d] = e;
                nStride[d] = stride;
                if (e >= b) {
                    pDim[d] = 0;
                    isEmptySlice = true;
                } else {
                    pDim[d] = (b - e - 1) / step + 1;
                }
            }
            if (pDim[d] == 1) {
                nEnd[d] = nBegin[d] + 1;
                nStride[d] = 1;
            }
            if (isEmptySlice) {
                expectedDyElems = 0ULL;
            } else {
                expectedDyElems *= static_cast<uint64_t>(pDim[d]);
            }
        }

        if (expectedDyElems == totalDyElems_ || curNewAxisMask == 0ULL) {
            break;
        }
    }

    if (isEmptySlice) {
        effRank_ = 0U;
        routeMode_ = ROUTE_EMPTY_CLEAR;
        return;
    }

    // Step 4: 剔除退化全 1 轴 + 无损合并相邻连续轴
    uint32_t rank = 0U;
    for (uint32_t d = 0U; d < origRank; ++d) {
        if (yDim[d] == 1 && pDim[d] == 1 && nBegin[d] == 0) {
            continue;
        }
        yShape_[rank] = yDim[d];
        dyShape_[rank] = pDim[d];
        normBegin_[rank] = nBegin[d];
        normEnd_[rank] = nEnd[d];
        normStrides_[rank] = nStride[d];
        ++rank;
    }
    if (rank == 0U) {
        rank = 1U;
        yShape_[0] = 1;
        dyShape_[0] = 1;
        normBegin_[0] = 0;
        normEnd_[0] = 1;
        normStrides_[0] = 1;
    }

    uint32_t writeIdx = 0U;
    for (uint32_t readIdx = 1U; readIdx < rank; ++readIdx) {
        const bool curFullSlice =
            (normBegin_[readIdx] == 0 && normEnd_[readIdx] == yShape_[readIdx] && normStrides_[readIdx] == 1);
        const bool prevContiguous = (normStrides_[writeIdx] == 1);
        if (prevContiguous && curFullSlice) {
            const int64_t nextDim = yShape_[readIdx];
            yShape_[writeIdx] *= nextDim;
            dyShape_[writeIdx] *= nextDim;
            normBegin_[writeIdx] *= nextDim;
            normEnd_[writeIdx] *= nextDim;
        } else {
            ++writeIdx;
            if (writeIdx != readIdx) {
                yShape_[writeIdx] = yShape_[readIdx];
                dyShape_[writeIdx] = dyShape_[readIdx];
                normBegin_[writeIdx] = normBegin_[readIdx];
                normEnd_[writeIdx] = normEnd_[readIdx];
                normStrides_[writeIdx] = normStrides_[readIdx];
            }
        }
    }
    effRank_ = writeIdx + 1U;

    if (effRank_ == 1U && normStrides_[0] == 1 && normBegin_[0] == 0 && normEnd_[0] == yShape_[0]) {
        routeMode_ = ROUTE_CONTIGUOUS_COPY;
    } else if (normStrides_[effRank_ - 1U] == 1) {
        routeMode_ = ROUTE_LAST_DIM_CONTIGUOUS;
    } else if (totalOutElems_ > 8ULL * totalDyElems_ && totalDyElems_ <= SPARSE_MAX_DY_ELEMS) {
        routeMode_ = ROUTE_SPARSE_CLEAR_SCATTER;
    } else {
        routeMode_ = ROUTE_STRIDED_UB_SCATTER;
    }
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::BuildOuterStrides()
{
    if (effRank_ == 0U) {
        return;
    }
    yFullStride_[effRank_ - 1U] = 1ULL;
    dyFullStride_[effRank_ - 1U] = 1ULL;
    for (int32_t d = static_cast<int32_t>(effRank_) - 2; d >= 0; --d) {
        yFullStride_[d] = yFullStride_[d + 1] * static_cast<uint64_t>(yShape_[d + 1]);
        dyFullStride_[d] = dyFullStride_[d + 1] * static_cast<uint64_t>(dyShape_[d + 1]);
    }
    if (effRank_ >= 2U) {
        yOuterStride_[effRank_ - 2U] = 1ULL;
        dyOuterStride_[effRank_ - 2U] = 1ULL;
        for (int32_t d = static_cast<int32_t>(effRank_) - 3; d >= 0; --d) {
            yOuterStride_[d] = yOuterStride_[d + 1] * static_cast<uint64_t>(yShape_[d + 1]);
            dyOuterStride_[d] = dyOuterStride_[d + 1] * static_cast<uint64_t>(dyShape_[d + 1]);
        }
    }
}

template <typename T>
__aicore__ inline bool StridedSliceGrad<T>::MapOuterRowToDy(uint64_t yOuterIdx, uint64_t& outDyOuterIdx) const
{
    if (effRank_ <= 1U) {
        outDyOuterIdx = 0ULL;
        return true;
    }
    uint64_t rem = yOuterIdx;
    uint64_t dyIdx = 0ULL;
    for (uint32_t d = 0U; d + 1U < effRank_; ++d) {
        const uint64_t stride = yOuterStride_[d];
        const int64_t coord = static_cast<int64_t>(rem / stride);
        rem %= stride;

        const int64_t b = normBegin_[d];
        const int64_t e = normEnd_[d];
        const int64_t s = normStrides_[d];
        int64_t j = 0;
        if (s > 0) {
            if (coord < b || coord >= e) {
                return false;
            }
            const int64_t diff = coord - b;
            if ((diff % s) != 0) {
                return false;
            }
            j = diff / s;
        } else {
            if (coord > b || coord <= e) {
                return false;
            }
            const int64_t diff = b - coord;
            const int64_t step = -s;
            if ((diff % step) != 0) {
                return false;
            }
            j = diff / step;
        }
        dyIdx += static_cast<uint64_t>(j) * dyOuterStride_[d];
    }
    outDyOuterIdx = dyIdx;
    return true;
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::Init(
    GM_ADDR shape, GM_ADDR begin, GM_ADDR end, GM_ADDR strides,
    GM_ADDR dy, GM_ADDR y, const StridedSliceGradTilingData* tilingData)
{
    tiling_ = tilingData;
    blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
    dyBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(dy);
    yBytesPtr_ = reinterpret_cast<__gm__ uint8_t*>(y);

    if (tiling_ == nullptr || tiling_->totalOutElems == 0ULL) {
        totalOutElems_ = 0ULL;
        return;
    }

    usedCores_ = (tiling_->usedCores > 0U) ? tiling_->usedCores : 1U;
    if (blockIdx_ >= usedCores_) {
        totalOutElems_ = 0ULL;
        return;
    }

    totalOutElems_ = tiling_->totalOutElems;
    totalDyElems_ = tiling_->totalDyElems;

    uint64_t availUb = tiling_->ubBudgetBytes;
    if (tiling_->hasHostParams != 0U) {
        routeMode_ = tiling_->routeMode;
        effRank_ = tiling_->effRank;
        for (uint32_t i = 0U; i < effRank_ && i < MAX_SSG_DIMS; ++i) {
            yShape_[i] = tiling_->yShape[i];
            dyShape_[i] = tiling_->dyShape[i];
            normBegin_[i] = tiling_->normBegin[i];
            normEnd_[i] = tiling_->normEnd[i];
            normStrides_[i] = tiling_->normStrides[i];
        }
    } else {
        pipe_.InitBuffer(paramBuf_, static_cast<uint32_t>(PARAM_BUF_BYTES));
        if (availUb > PARAM_BUF_BYTES) {
            availUb -= PARAM_BUF_BYTES;
        }
        LoadParamsFromGmAndNormalize(shape, begin, end, strides);
    }

    BuildOuterStrides();

    // 按选定路由分配 UB 缓冲区（均来自运行时 ubBudget，零硬编码）
    switch (routeMode_) {
        case ROUTE_EMPTY_CLEAR: {
            zeroBufBytes_ = AlignDown32((availUb > 65536ULL) ? 65536ULL : availUb);
            if (zeroBufBytes_ < ALIGN_32B) {
                zeroBufBytes_ = ALIGN_32B;
            }
            pipe_.InitBuffer(zeroBuf_, static_cast<uint32_t>(zeroBufBytes_));
            break;
        }
        case ROUTE_CONTIGUOUS_COPY: {
            copySlotBytes_ = AlignDown32(availUb / 2ULL);
            if (copySlotBytes_ > 65536ULL) {
                copySlotBytes_ = 65536ULL;
            }
            if (copySlotBytes_ < ALIGN_32B) {
                copySlotBytes_ = ALIGN_32B;
            }
            pipe_.InitBuffer(copyBuf_, static_cast<uint32_t>(copySlotBytes_ * 2ULL));
            break;
        }
        case ROUTE_LAST_DIM_CONTIGUOUS: {
            zeroBufBytes_ = AlignDown32((availUb / 8ULL > 16384ULL) ? 16384ULL : (availUb / 8ULL));
            if (zeroBufBytes_ < ALIGN_32B) {
                zeroBufBytes_ = ALIGN_32B;
            }
            const uint64_t remUb = (availUb > zeroBufBytes_) ? (availUb - zeroBufBytes_) : (ALIGN_32B * 2ULL);
            copySlotBytes_ = AlignDown32(remUb / 2ULL);
            if (copySlotBytes_ > 65536ULL) {
                copySlotBytes_ = 65536ULL;
            }
            if (copySlotBytes_ < ALIGN_32B) {
                copySlotBytes_ = ALIGN_32B;
            }
            pipe_.InitBuffer(zeroBuf_, static_cast<uint32_t>(zeroBufBytes_));
            pipe_.InitBuffer(copyBuf_, static_cast<uint32_t>(copySlotBytes_ * 2ULL));
            break;
        }
        case ROUTE_STRIDED_UB_SCATTER: {
            // 预留 zeroBuf (<=32KB) + inBuf (32B + tile) + outBuf (tile) + idxBuf (<=2*tile)
            zeroBufBytes_ = AlignDown32((availUb / 4ULL > 32768ULL) ? 32768ULL : (availUb / 4ULL));
            if (zeroBufBytes_ < ALIGN_32B) {
                zeroBufBytes_ = ALIGN_32B;
            }
            const uint64_t remUb = (availUb > zeroBufBytes_ + ALIGN_32B) ? (availUb - zeroBufBytes_ - ALIGN_32B) : 256ULL;
            // 最坏 2B 时 idxBuf 占 2*tile，总需 4*tile；按 remUb / 4 并封顶 8192B
            scatterTileBytes_ = AlignDown32(remUb / 4ULL);
            if (scatterTileBytes_ > 8192ULL) {
                scatterTileBytes_ = 8192ULL;
            }
            if (scatterTileBytes_ < ALIGN_32B) {
                scatterTileBytes_ = ALIGN_32B;
            }
            pipe_.InitBuffer(zeroBuf_, static_cast<uint32_t>(zeroBufBytes_));
            pipe_.InitBuffer(scatterInBuf_, static_cast<uint32_t>(scatterTileBytes_ + ALIGN_32B));
            pipe_.InitBuffer(scatterOutBuf_, static_cast<uint32_t>(scatterTileBytes_));
            if constexpr (sizeof(T) >= 2U) {
                const uint64_t maxElems = scatterTileBytes_ / sizeof(T);
                const uint64_t idxCount = (sizeof(T) == 8U) ? (maxElems * 2ULL) : maxElems;
                const uint64_t idxBytes = AlignUp32(idxCount * sizeof(uint32_t));
                pipe_.InitBuffer(scatterIdxBuf_, static_cast<uint32_t>(idxBytes));
            }
            break;
        }
        case ROUTE_SPARSE_CLEAR_SCATTER: {
            zeroBufBytes_ = AlignDown32((availUb > 65536ULL + 256ULL) ? 65536ULL : (availUb - 256ULL));
            if (zeroBufBytes_ < ALIGN_32B) {
                zeroBufBytes_ = ALIGN_32B;
            }
            pipe_.InitBuffer(zeroBuf_, static_cast<uint32_t>(zeroBufBytes_));
            pipe_.InitBuffer(copyBuf_, 256U); // 标量单元素暂存槽
            break;
        }
        default:
            break;
    }
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::ProcessEmptyClear()
{
    const uint64_t totalOutBytes = totalOutElems_ * sizeof(T);
    uint64_t startByte = 0ULL;
    uint64_t endByte = 0ULL;
    PartitionRange32B(totalOutBytes, startByte, endByte);
    if (startByte >= endByte) {
        return;
    }

    LocalTensor<uint32_t> zeroU32 = zeroBuf_.Get<uint32_t>();
    Duplicate<uint32_t>(zeroU32, 0U, static_cast<int32_t>(zeroBufBytes_ >> 2));
    event_t evVToMte3 = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE3>());
    SetFlag<HardEvent::V_MTE3>(evVToMte3);
    WaitFlag<HardEvent::V_MTE3>(evVToMte3);
    pipe_.ReleaseEventID<HardEvent::V_MTE3>(static_cast<TEventID>(evVToMte3));

    LocalTensor<int8_t> zeroI8 = zeroBuf_.Get<int8_t>();
    ZeroGmRangeBytes(yBytesPtr_ + startByte, endByte - startByte, zeroI8, zeroBufBytes_);
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::ProcessContiguousCopy()
{
    const uint64_t totalOutBytes = totalOutElems_ * sizeof(T);
    uint64_t startByte = 0ULL;
    uint64_t endByte = 0ULL;
    PartitionRange32B(totalOutBytes, startByte, endByte);
    if (startByte >= endByte) {
        return;
    }

    LocalTensor<int8_t> bufAll = copyBuf_.Get<int8_t>();
    LocalTensor<int8_t> buf0 = bufAll[0];
    LocalTensor<int8_t> buf1 = bufAll[static_cast<uint32_t>(copySlotBytes_)];

    event_t evMte2ToMte3[2] = {
        static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE3>()),
        static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE3>())};
    event_t evMte3ToMte2[2] = {
        static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>()),
        static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>())};

    CopyGmRangeBytes(
        yBytesPtr_ + startByte, dyBytesPtr_ + startByte, endByte - startByte,
        buf0, buf1, copySlotBytes_, evMte2ToMte3, evMte3ToMte2);

    pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(static_cast<TEventID>(evMte2ToMte3[0]));
    pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(static_cast<TEventID>(evMte2ToMte3[1]));
    pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(static_cast<TEventID>(evMte3ToMte2[0]));
    pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(static_cast<TEventID>(evMte3ToMte2[1]));
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::ProcessLastDimContiguous()
{
    const uint32_t lastAxis = effRank_ - 1U;
    const uint64_t yLastDim = static_cast<uint64_t>(yShape_[lastAxis]);
    const uint64_t dyLastDim = static_cast<uint64_t>(dyShape_[lastAxis]);
    const uint64_t bLast = static_cast<uint64_t>(normBegin_[lastAxis]);
    const uint64_t eLast = static_cast<uint64_t>(normEnd_[lastAxis]);
    const uint64_t yRowBytes = yLastDim * sizeof(T);
    const uint64_t dyRowBytes = dyLastDim * sizeof(T);
    const uint64_t yOuterRows = totalOutElems_ / yLastDim;
    const uint64_t sliceStartByte = bLast * sizeof(T);
    const uint64_t sliceEndByte = eLast * sizeof(T);

    LocalTensor<uint32_t> zeroU32 = zeroBuf_.Get<uint32_t>();
    Duplicate<uint32_t>(zeroU32, 0U, static_cast<int32_t>(zeroBufBytes_ >> 2));
    event_t evVToMte3 = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE3>());
    SetFlag<HardEvent::V_MTE3>(evVToMte3);
    WaitFlag<HardEvent::V_MTE3>(evVToMte3);
    pipe_.ReleaseEventID<HardEvent::V_MTE3>(static_cast<TEventID>(evVToMte3));

    LocalTensor<int8_t> zeroI8 = zeroBuf_.Get<int8_t>();
    LocalTensor<int8_t> bufAll = copyBuf_.Get<int8_t>();
    LocalTensor<int8_t> buf0 = bufAll[0];
    LocalTensor<int8_t> buf1 = bufAll[static_cast<uint32_t>(copySlotBytes_)];

    event_t evMte2ToMte3[2] = {
        static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE3>()),
        static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE3>())};
    event_t evMte3ToMte2[2] = {
        static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>()),
        static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>())};

    const uint64_t ogRows = CalcRowAlign32(yRowBytes);
    const uint64_t totalGroups = CeilDivU64(yOuterRows, ogRows);
    const bool splitByColumns =
        (yOuterRows == 1ULL) ||
        (totalGroups < static_cast<uint64_t>(usedCores_) && ((yRowBytes & 31ULL) == 0ULL) && yRowBytes >= 65536ULL);

    if (splitByColumns) {
        uint64_t colStartByte = 0ULL;
        uint64_t colEndByte = 0ULL;
        PartitionRange32B(yRowBytes, colStartByte, colEndByte);
        if (colStartByte < colEndByte) {
            const uint64_t colSpanBytes = colEndByte - colStartByte;
            for (uint64_t r = 0ULL; r < yOuterRows; ++r) {
                __gm__ uint8_t* yRowBase = yBytesPtr_ + r * yRowBytes;
                uint64_t dyOuterIdx = 0ULL;
                if (!MapOuterRowToDy(r, dyOuterIdx)) {
                    ZeroGmRangeBytes(yRowBase + colStartByte, colSpanBytes, zeroI8, zeroBufBytes_);
                    continue;
                }
                const uint64_t leadEnd = (colEndByte < sliceStartByte) ? colEndByte : sliceStartByte;
                if (colStartByte < leadEnd) {
                    ZeroGmRangeBytes(yRowBase + colStartByte, leadEnd - colStartByte, zeroI8, zeroBufBytes_);
                }
                const uint64_t copyStart = (colStartByte > sliceStartByte) ? colStartByte : sliceStartByte;
                const uint64_t copyEnd = (colEndByte < sliceEndByte) ? colEndByte : sliceEndByte;
                if (copyStart < copyEnd) {
                    CopyGmRangeBytes(
                        yRowBase + copyStart,
                        dyBytesPtr_ + dyOuterIdx * dyRowBytes + (copyStart - sliceStartByte),
                        copyEnd - copyStart,
                        buf0, buf1, copySlotBytes_, evMte2ToMte3, evMte3ToMte2);
                }
                const uint64_t trailStart = (colStartByte > sliceEndByte) ? colStartByte : sliceEndByte;
                if (trailStart < colEndByte) {
                    ZeroGmRangeBytes(yRowBase + trailStart, colEndByte - trailStart, zeroI8, zeroBufBytes_);
                }
            }
        }
    } else {
        const uint64_t baseGroups = totalGroups / static_cast<uint64_t>(usedCores_);
        const uint64_t remGroups = totalGroups % static_cast<uint64_t>(usedCores_);
        const uint64_t idx = static_cast<uint64_t>(blockIdx_);
        const uint64_t groupStart = idx * baseGroups + ((idx < remGroups) ? idx : remGroups);
        const uint64_t myGroups = baseGroups + ((idx < remGroups) ? 1ULL : 0ULL);
        const uint64_t rowStart = groupStart * ogRows;
        const uint64_t rawRowEnd = (groupStart + myGroups) * ogRows;
        const uint64_t rowEnd = (rawRowEnd < yOuterRows) ? rawRowEnd : yOuterRows;

        uint64_t zeroRunStartByte = 0ULL;
        uint64_t zeroRunBytes = 0ULL;
        for (uint64_t r = rowStart; r < rowEnd; ++r) {
            uint64_t dyOuterIdx = 0ULL;
            if (!MapOuterRowToDy(r, dyOuterIdx)) {
                if (zeroRunBytes == 0ULL) {
                    zeroRunStartByte = r * yRowBytes;
                }
                zeroRunBytes += yRowBytes;
                continue;
            }
            if (zeroRunBytes > 0ULL) {
                ZeroGmRangeBytes(yBytesPtr_ + zeroRunStartByte, zeroRunBytes, zeroI8, zeroBufBytes_);
                zeroRunBytes = 0ULL;
            }
            __gm__ uint8_t* yRowPtr = yBytesPtr_ + r * yRowBytes;
            if (sliceStartByte > 0ULL) {
                ZeroGmRangeBytes(yRowPtr, sliceStartByte, zeroI8, zeroBufBytes_);
            }
            CopyGmRangeBytes(
                yRowPtr + sliceStartByte,
                dyBytesPtr_ + dyOuterIdx * dyRowBytes,
                dyRowBytes,
                buf0, buf1, copySlotBytes_, evMte2ToMte3, evMte3ToMte2);
            if (sliceEndByte < yRowBytes) {
                ZeroGmRangeBytes(yRowPtr + sliceEndByte, yRowBytes - sliceEndByte, zeroI8, zeroBufBytes_);
            }
        }
        if (zeroRunBytes > 0ULL) {
            ZeroGmRangeBytes(yBytesPtr_ + zeroRunStartByte, zeroRunBytes, zeroI8, zeroBufBytes_);
        }
    }

    pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(static_cast<TEventID>(evMte2ToMte3[0]));
    pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(static_cast<TEventID>(evMte2ToMte3[1]));
    pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(static_cast<TEventID>(evMte3ToMte2[0]));
    pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(static_cast<TEventID>(evMte3ToMte2[1]));
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::ScatterTileForRow(
    uint64_t yRowBaseByte, uint64_t dyOuterIdx,
    uint64_t colStart, uint64_t colEnd,
    const LocalTensor<int8_t>& zeroBufI8, uint64_t zeroBufBytes,
    const LocalTensor<int8_t>& inBufI8,
    const LocalTensor<int8_t>& outBufI8,
    const LocalTensor<uint32_t>& idxBufU32,
    event_t evMte2ToV, event_t evVToMte2,
    event_t evVToS, event_t evSToV,
    event_t evVToMte3, event_t evMte3ToV,
    event_t evMte2ToS, event_t evSToMte2, event_t evSToMte3) const
{
    const uint32_t lastAxis = effRank_ - 1U;
    const int64_t bLast = normBegin_[lastAxis];
    const int64_t sLast = normStrides_[lastAxis];
    const int64_t dyLastDim = dyShape_[lastAxis];
    const uint64_t colCount = colEnd - colStart;
    const uint64_t colBytes = colCount * sizeof(T);
    __gm__ uint8_t* yTilePtr = yBytesPtr_ + yRowBaseByte + colStart * sizeof(T);

    // 计算落入 [colStart, colEnd) 的 dy 末维索引闭区间 [jMin, jMax]
    int64_t jMin = 0;
    int64_t jMax = -1;
    const int64_t cStart = static_cast<int64_t>(colStart);
    const int64_t cEnd = static_cast<int64_t>(colEnd);

    if (sLast > 0) {
        if (cStart <= bLast) {
            jMin = 0;
        } else {
            jMin = (cStart - bLast - 1) / sLast + 1;
        }
        if (cEnd > bLast) {
            jMax = (cEnd - 1 - bLast) / sLast;
            if (jMax >= dyLastDim) {
                jMax = dyLastDim - 1;
            }
        }
    } else {
        const int64_t step = -sLast;
        if (bLast <= cEnd - 1) {
            jMin = 0;
        } else {
            jMin = (bLast - (cEnd - 1) - 1) / step + 1;
        }
        if (bLast >= cStart) {
            jMax = (bLast - cStart) / step;
            if (jMax >= dyLastDim) {
                jMax = dyLastDim - 1;
            }
        }
    }

    if (jMin > jMax || jMin >= dyLastDim || jMax < 0) {
        ZeroGmRangeBytes(yTilePtr, colBytes, zeroBufI8, zeroBufBytes);
        return;
    }

    const uint64_t hitCount = static_cast<uint64_t>(jMax - jMin + 1);
    __gm__ uint8_t* dyTilePtr =
        dyBytesPtr_ + (dyOuterIdx * static_cast<uint64_t>(dyLastDim) + static_cast<uint64_t>(jMin)) * sizeof(T);

    if constexpr (sizeof(T) == 1U) {
        // 1B 路径：910B3 不支持 1B Gather，采用 UB 零基底 + 标量散射 + 一次性写回
        CopyGmToUbBytes(dyTilePtr, 1U, hitCount, 0ULL, inBufI8);
        SetFlag<HardEvent::MTE2_S>(evMte2ToS);

        LocalTensor<uint32_t> outU32 = outBufI8.ReinterpretCast<uint32_t>();
        Duplicate<uint32_t>(outU32, 0U, static_cast<int32_t>(AlignUp32(colBytes) >> 2));
        SetFlag<HardEvent::V_S>(evVToS);

        WaitFlag<HardEvent::MTE2_S>(evMte2ToS);
        WaitFlag<HardEvent::V_S>(evVToS);

        LocalTensor<uint8_t> inU8 = inBufI8.ReinterpretCast<uint8_t>();
        LocalTensor<uint8_t> outU8 = outBufI8.ReinterpretCast<uint8_t>();
        for (uint64_t k = 0ULL; k < hitCount; ++k) {
            const uint32_t outLocal = static_cast<uint32_t>((bLast + (jMin + static_cast<int64_t>(k)) * sLast) - cStart);
            outU8.SetValue(outLocal, inU8.GetValue(static_cast<uint32_t>(k)));
        }
        SetFlag<HardEvent::S_MTE2>(evSToMte2);
        WaitFlag<HardEvent::S_MTE2>(evSToMte2);

        SetFlag<HardEvent::S_MTE3>(evSToMte3);
        WaitFlag<HardEvent::S_MTE3>(evSToMte3);

        CopyUbToGmBytes(yTilePtr, 1U, colBytes, 0ULL, outBufI8);
        SetFlag<HardEvent::MTE3_V>(evMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(evMte3ToV);
    } else if constexpr (sizeof(T) == 2U || sizeof(T) == 4U) {
        // 2B / 4B 路径：inBuf[0..31] 为预清零哨兵，dy 搬入 inBuf[32..]，硬件 Gather 一步合成
        CopyGmToUbBytes(dyTilePtr, 1U, hitCount * sizeof(T), 0ULL, inBufI8[32]);
        SetFlag<HardEvent::MTE2_V>(evMte2ToV);

        Duplicate<uint32_t>(idxBufU32, 0U, static_cast<int32_t>(colCount));
        SetFlag<HardEvent::V_S>(evVToS);
        WaitFlag<HardEvent::V_S>(evVToS);

        for (uint64_t k = 0ULL; k < hitCount; ++k) {
            const uint32_t outLocal = static_cast<uint32_t>((bLast + (jMin + static_cast<int64_t>(k)) * sLast) - cStart);
            idxBufU32.SetValue(outLocal, static_cast<uint32_t>(ALIGN_32B + k * sizeof(T)));
        }
        SetFlag<HardEvent::S_V>(evSToV);
        WaitFlag<HardEvent::S_V>(evSToV);
        WaitFlag<HardEvent::MTE2_V>(evMte2ToV);

        LocalTensor<T> inT = inBufI8.ReinterpretCast<T>();
        LocalTensor<T> outT = outBufI8.ReinterpretCast<T>();
        Gather(outT, inT, idxBufU32, 0U, static_cast<uint32_t>(colCount));

        SetFlag<HardEvent::V_MTE2>(evVToMte2);
        WaitFlag<HardEvent::V_MTE2>(evVToMte2);
        SetFlag<HardEvent::V_MTE3>(evVToMte3);
        WaitFlag<HardEvent::V_MTE3>(evVToMte3);

        CopyUbToGmBytes(yTilePtr, 1U, colBytes, 0ULL, outBufI8);
        SetFlag<HardEvent::MTE3_V>(evMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(evMte3ToV);
    } else {
        // 8B 路径：拆分为 2 × uint32_t 走硬件 Gather
        CopyGmToUbBytes(dyTilePtr, 1U, hitCount * sizeof(T), 0ULL, inBufI8[32]);
        SetFlag<HardEvent::MTE2_V>(evMte2ToV);

        const uint32_t gatherCount = static_cast<uint32_t>(colCount * 2ULL);
        Duplicate<uint32_t>(idxBufU32, 0U, static_cast<int32_t>(gatherCount));
        SetFlag<HardEvent::V_S>(evVToS);
        WaitFlag<HardEvent::V_S>(evVToS);

        for (uint64_t k = 0ULL; k < hitCount; ++k) {
            const uint32_t outLocal = static_cast<uint32_t>((bLast + (jMin + static_cast<int64_t>(k)) * sLast) - cStart);
            const uint32_t srcByteOff = static_cast<uint32_t>(ALIGN_32B + k * 8ULL);
            idxBufU32.SetValue(outLocal * 2U, srcByteOff);
            idxBufU32.SetValue(outLocal * 2U + 1U, srcByteOff + 4U);
        }
        SetFlag<HardEvent::S_V>(evSToV);
        WaitFlag<HardEvent::S_V>(evSToV);
        WaitFlag<HardEvent::MTE2_V>(evMte2ToV);

        LocalTensor<uint32_t> inU32 = inBufI8.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> outU32 = outBufI8.ReinterpretCast<uint32_t>();
        Gather(outU32, inU32, idxBufU32, 0U, gatherCount);

        SetFlag<HardEvent::V_MTE2>(evVToMte2);
        WaitFlag<HardEvent::V_MTE2>(evVToMte2);
        SetFlag<HardEvent::V_MTE3>(evVToMte3);
        WaitFlag<HardEvent::V_MTE3>(evVToMte3);

        CopyUbToGmBytes(yTilePtr, 1U, colBytes, 0ULL, outBufI8);
        SetFlag<HardEvent::MTE3_V>(evMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(evMte3ToV);
    }
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::ProcessStridedUbScatter()
{
    const uint32_t lastAxis = effRank_ - 1U;
    const uint64_t yLastDim = static_cast<uint64_t>(yShape_[lastAxis]);
    const uint64_t yRowBytes = yLastDim * sizeof(T);
    const uint64_t yOuterRows = totalOutElems_ / yLastDim;
    const uint64_t maxTileElems = scatterTileBytes_ / sizeof(T);

    LocalTensor<uint32_t> zeroU32 = zeroBuf_.Get<uint32_t>();
    Duplicate<uint32_t>(zeroU32, 0U, static_cast<int32_t>(zeroBufBytes_ >> 2));
    if constexpr (sizeof(T) >= 2U) {
        // 预清零 scatterInBuf_ 头部 [0, 32B) 作为 Gather 零哨兵
        LocalTensor<uint32_t> inHeadU32 = scatterInBuf_.Get<uint32_t>();
        Duplicate<uint32_t>(inHeadU32, 0U, 8);
    }

    event_t evVToMte3Init = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE3>());
    SetFlag<HardEvent::V_MTE3>(evVToMte3Init);
    WaitFlag<HardEvent::V_MTE3>(evVToMte3Init);
    pipe_.ReleaseEventID<HardEvent::V_MTE3>(static_cast<TEventID>(evVToMte3Init));
    PipeBarrier<PIPE_V>();

    LocalTensor<int8_t> zeroI8 = zeroBuf_.Get<int8_t>();
    LocalTensor<int8_t> inBufI8 = scatterInBuf_.Get<int8_t>();
    LocalTensor<int8_t> outBufI8 = scatterOutBuf_.Get<int8_t>();
    LocalTensor<uint32_t> idxBufU32;
    if constexpr (sizeof(T) >= 2U) {
        idxBufU32 = scatterIdxBuf_.Get<uint32_t>();
    }

    event_t evMte2ToV = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>());
    event_t evVToMte2 = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE2>());
    event_t evVToS = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_S>());
    event_t evSToV = static_cast<event_t>(pipe_.AllocEventID<HardEvent::S_V>());
    event_t evVToMte3 = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE3>());
    event_t evMte3ToV = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_V>());
    event_t evMte2ToS = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_S>());
    event_t evSToMte2 = static_cast<event_t>(pipe_.AllocEventID<HardEvent::S_MTE2>());
    event_t evSToMte3 = static_cast<event_t>(pipe_.AllocEventID<HardEvent::S_MTE3>());

    const uint64_t ogRows = CalcRowAlign32(yRowBytes);
    const uint64_t totalGroups = CeilDivU64(yOuterRows, ogRows);
    const bool splitByColumns =
        (yOuterRows == 1ULL) ||
        (totalGroups < static_cast<uint64_t>(usedCores_) && ((yRowBytes & 31ULL) == 0ULL) && yRowBytes >= 65536ULL);

    if (splitByColumns) {
        uint64_t colStartByte = 0ULL;
        uint64_t colEndByte = 0ULL;
        PartitionRange32B(yRowBytes, colStartByte, colEndByte);
        const uint64_t colStart = colStartByte / sizeof(T);
        const uint64_t colEnd = colEndByte / sizeof(T);
        if (colStart < colEnd) {
            for (uint64_t r = 0ULL; r < yOuterRows; ++r) {
                uint64_t dyOuterIdx = 0ULL;
                if (!MapOuterRowToDy(r, dyOuterIdx)) {
                    ZeroGmRangeBytes(
                        yBytesPtr_ + r * yRowBytes + colStartByte,
                        colEndByte - colStartByte, zeroI8, zeroBufBytes_);
                    continue;
                }
                for (uint64_t c = colStart; c < colEnd; c += maxTileElems) {
                    const uint64_t cEnd = ((c + maxTileElems) < colEnd) ? (c + maxTileElems) : colEnd;
                    ScatterTileForRow(
                        r * yRowBytes, dyOuterIdx, c, cEnd,
                        zeroI8, zeroBufBytes_, inBufI8, outBufI8, idxBufU32,
                        evMte2ToV, evVToMte2, evVToS, evSToV,
                        evVToMte3, evMte3ToV, evMte2ToS, evSToMte2, evSToMte3);
                }
            }
        }
    } else {
        const uint64_t baseGroups = totalGroups / static_cast<uint64_t>(usedCores_);
        const uint64_t remGroups = totalGroups % static_cast<uint64_t>(usedCores_);
        const uint64_t idx = static_cast<uint64_t>(blockIdx_);
        const uint64_t groupStart = idx * baseGroups + ((idx < remGroups) ? idx : remGroups);
        const uint64_t myGroups = baseGroups + ((idx < remGroups) ? 1ULL : 0ULL);
        const uint64_t rowStart = groupStart * ogRows;
        const uint64_t rawRowEnd = (groupStart + myGroups) * ogRows;
        const uint64_t rowEnd = (rawRowEnd < yOuterRows) ? rawRowEnd : yOuterRows;

        uint64_t zeroRunStartByte = 0ULL;
        uint64_t zeroRunBytes = 0ULL;
        for (uint64_t r = rowStart; r < rowEnd; ++r) {
            uint64_t dyOuterIdx = 0ULL;
            if (!MapOuterRowToDy(r, dyOuterIdx)) {
                if (zeroRunBytes == 0ULL) {
                    zeroRunStartByte = r * yRowBytes;
                }
                zeroRunBytes += yRowBytes;
                continue;
            }
            if (zeroRunBytes > 0ULL) {
                ZeroGmRangeBytes(yBytesPtr_ + zeroRunStartByte, zeroRunBytes, zeroI8, zeroBufBytes_);
                zeroRunBytes = 0ULL;
            }
            for (uint64_t c = 0ULL; c < yLastDim; c += maxTileElems) {
                const uint64_t cEnd = ((c + maxTileElems) < yLastDim) ? (c + maxTileElems) : yLastDim;
                ScatterTileForRow(
                    r * yRowBytes, dyOuterIdx, c, cEnd,
                    zeroI8, zeroBufBytes_, inBufI8, outBufI8, idxBufU32,
                    evMte2ToV, evVToMte2, evVToS, evSToV,
                    evVToMte3, evMte3ToV, evMte2ToS, evSToMte2, evSToMte3);
            }
        }
        if (zeroRunBytes > 0ULL) {
            ZeroGmRangeBytes(yBytesPtr_ + zeroRunStartByte, zeroRunBytes, zeroI8, zeroBufBytes_);
        }
    }

    pipe_.ReleaseEventID<HardEvent::MTE2_V>(static_cast<TEventID>(evMte2ToV));
    pipe_.ReleaseEventID<HardEvent::V_MTE2>(static_cast<TEventID>(evVToMte2));
    pipe_.ReleaseEventID<HardEvent::V_S>(static_cast<TEventID>(evVToS));
    pipe_.ReleaseEventID<HardEvent::S_V>(static_cast<TEventID>(evSToV));
    pipe_.ReleaseEventID<HardEvent::V_MTE3>(static_cast<TEventID>(evVToMte3));
    pipe_.ReleaseEventID<HardEvent::MTE3_V>(static_cast<TEventID>(evMte3ToV));
    pipe_.ReleaseEventID<HardEvent::MTE2_S>(static_cast<TEventID>(evMte2ToS));
    pipe_.ReleaseEventID<HardEvent::S_MTE2>(static_cast<TEventID>(evSToMte2));
    pipe_.ReleaseEventID<HardEvent::S_MTE3>(static_cast<TEventID>(evSToMte3));
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::ProcessSparseClearScatter()
{
    const uint64_t totalOutBytes = totalOutElems_ * sizeof(T);
    uint64_t startByte = 0ULL;
    uint64_t endByte = 0ULL;
    PartitionRange32B(totalOutBytes, startByte, endByte);
    if (startByte >= endByte) {
        return;
    }

    LocalTensor<uint32_t> zeroU32 = zeroBuf_.Get<uint32_t>();
    Duplicate<uint32_t>(zeroU32, 0U, static_cast<int32_t>(zeroBufBytes_ >> 2));
    event_t evVToMte3 = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE3>());
    SetFlag<HardEvent::V_MTE3>(evVToMte3);
    WaitFlag<HardEvent::V_MTE3>(evVToMte3);
    pipe_.ReleaseEventID<HardEvent::V_MTE3>(static_cast<TEventID>(evVToMte3));

    // 1. 先清零本核独占的 32B 对齐区间 [startByte, endByte)
    LocalTensor<int8_t> zeroI8 = zeroBuf_.Get<int8_t>();
    ZeroGmRangeBytes(yBytesPtr_ + startByte, endByte - startByte, zeroI8, zeroBufBytes_);
    PipeBarrier<PIPE_MTE3>();

    // 2. 仅散射落入本核 [startByte, endByte) 的 dy 元素（零核间冲突、零 SyncAll）
    LocalTensor<int8_t> scratchI8 = copyBuf_.Get<int8_t>();
    event_t evMte2ToMte3 = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE3>());
    event_t evMte3ToMte2 = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>());

    for (uint64_t dyIdx = 0ULL; dyIdx < totalDyElems_; ++dyIdx) {
        uint64_t rem = dyIdx;
        uint64_t yElemIdx = 0ULL;
        for (uint32_t d = 0U; d < effRank_; ++d) {
            const uint64_t j = rem / dyFullStride_[d];
            rem %= dyFullStride_[d];
            const int64_t yCoord = normBegin_[d] + static_cast<int64_t>(j) * normStrides_[d];
            yElemIdx += static_cast<uint64_t>(yCoord) * yFullStride_[d];
        }
        const uint64_t yByteOff = yElemIdx * sizeof(T);
        if (yByteOff >= startByte && yByteOff < endByte) {
            CopyGmToUbBytes(dyBytesPtr_ + dyIdx * sizeof(T), 1U, sizeof(T), 0ULL, scratchI8);
            SetFlag<HardEvent::MTE2_MTE3>(evMte2ToMte3);
            WaitFlag<HardEvent::MTE2_MTE3>(evMte2ToMte3);
            CopyUbToGmBytes(yBytesPtr_ + yByteOff, 1U, sizeof(T), 0ULL, scratchI8);
            SetFlag<HardEvent::MTE3_MTE2>(evMte3ToMte2);
            WaitFlag<HardEvent::MTE3_MTE2>(evMte3ToMte2);
        }
    }

    pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(static_cast<TEventID>(evMte2ToMte3));
    pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(static_cast<TEventID>(evMte3ToMte2));
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::Process()
{
    if (totalOutElems_ == 0ULL) {
        return;
    }

    switch (routeMode_) {
        case ROUTE_EMPTY_CLEAR:
            ProcessEmptyClear();
            break;
        case ROUTE_CONTIGUOUS_COPY:
            ProcessContiguousCopy();
            break;
        case ROUTE_LAST_DIM_CONTIGUOUS:
            ProcessLastDimContiguous();
            break;
        case ROUTE_STRIDED_UB_SCATTER:
            ProcessStridedUbScatter();
            break;
        case ROUTE_SPARSE_CLEAR_SCATTER:
            ProcessSparseClearScatter();
            break;
        default:
            break;
    }
}

} // namespace NsStridedSliceGrad
#endif // STRIDEDSLICEGRAD_H
