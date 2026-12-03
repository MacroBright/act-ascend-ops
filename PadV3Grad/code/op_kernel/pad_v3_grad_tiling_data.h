/*!
 * \file pad_v3_grad_tiling_data.h
 * \brief PadV3Grad tiling data struct (200B, natural 2/4/8-byte alignment, zero implicit padding)
 */

#ifndef PADV3GRAD_TILING_DATA_H
#define PADV3GRAD_TILING_DATA_H

#include <cstdint>

constexpr uint32_t PADV3GRAD_MAX_DIMS = 8U;

enum PadV3GradMode : uint8_t {
    PAD_MODE_CONSTANT  = 0U,
    PAD_MODE_REFLECT   = 1U,
    PAD_MODE_EDGE      = 2U, // edge / replicate
    PAD_MODE_SYMMETRIC = 3U,
    PAD_MODE_CIRCULAR  = 4U,
};

enum PadV3GradRouteMode : uint8_t {
    ROUTE_EMPTY                 = 0U,
    ROUTE_ZERO_PAD_COPY         = 1U,
    ROUTE_CONST_SLICE           = 2U,
    ROUTE_LAST_DIM_CONTIG_ACCUM = 3U,
    ROUTE_LAST_DIM_PAD_ACCUM    = 4U,
    ROUTE_GENERIC_ND_HUGE       = 5U,
    ROUTE_SMALL_WHOLE           = 6U,
    ROUTE_MINI_HW_5HD           = 7U,
    ROUTE_LARGE_H_SMALL_W_5HD   = 8U,
    ROUTE_W_PAD_ONLY            = 9U,
    ROUTE_MINI_3D_5HD           = 10U,
};

struct PadV3GradTilingData {
    uint8_t  routeMode = 0U;          // PadV3GradRouteMode (offset 0)
    uint8_t  padMode = 1U;            // PadV3GradMode (default: reflect)
    uint8_t  elemBytes = 4U;          // 2 (half/bf16) or 4 (float)
    uint8_t  paddingsElemBytes = 4U;  // 4 (int32) or 8 (int64)
    uint8_t  paddingsContiguous = 1U; // 1: [f0,b0,...], 0: [f0..fn,b0..bn]
    uint8_t  hasHostPaddings = 1U;    // 1: Host populated padFront/padBack; 0: Kernel reads GM paddings
    uint8_t  hasHostOutShape = 0U;    // 1: Host populated outShape & routing from yStorageShape
    uint8_t  rank = 0U;               // Compressed rank (<= PADV3GRAD_MAX_DIMS)

    uint8_t  rawRank = 0U;            // Original input rank (offset 8)
    uint8_t  superSplitDim = 0U;      // >0: ND narrow-tail Super-Plane split dim (offset 9)
    uint8_t  useInPlacePad = 0U;      // 1: PadAccum in-place leftPadding + native T + ping-pong
    uint8_t  reserved2 = 0U;
    uint16_t usedCores = 1U;          // Active AIV cores (offset 12)
    uint16_t rowsPerBatch = 1U;       // Rows per UB batch (<= 4095) (offset 14)

    uint8_t  compRawDim[PADV3GRAD_MAX_DIMS] = {
        0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU}; // 8B (offset 16)

    uint64_t totalIn = 0ULL;          // grad_y total elements (offset 24)
    uint64_t totalOut = 0ULL;         // grad_x total elements (0 => empty output) (offset 32)
    uint64_t contigElems = 1ULL;      // Innermost contiguous block elements (offset 40)
    uint64_t outerOutCount = 1ULL;    // totalOut / contigElems (offset 48)

    uint32_t colTileElems = 0U;       // Column tile elements (32B aligned) (offset 56)
    uint32_t tileBytes = 0U;          // Single copy/buffer tile bytes (32B aligned) (offset 60)
    uint32_t constTailScale = 1U;     // Tail fold scale for ROUTE_CONST_SLICE compRank-1 (offset 64)
    uint32_t ubBudgetBytes = 0U;      // Runtime usable UB bytes (ubSize - 16KB) (offset 68)

    uint32_t inShape[PADV3GRAD_MAX_DIMS]  = {0U}; // 32B (offset 72)
    uint32_t outShape[PADV3GRAD_MAX_DIMS] = {0U}; // 32B (offset 104)
    int32_t  padFront[PADV3GRAD_MAX_DIMS] = {0};  // 32B (offset 136)
    int32_t  padBack[PADV3GRAD_MAX_DIMS]  = {0};  // 32B (offset 168) -> 200B total
};

inline bool ComputeSuperPlaneSplit(
    uint32_t rank, uint64_t elemBytes, uint64_t ubBudgetBytes, uint64_t targetCores,
    const uint32_t* inShape, const uint32_t* outShape,
    uint32_t& splitDimOut, uint64_t& subInElemsOut, uint64_t& subOutElemsOut, uint64_t& superOuterOut)
{
    if (rank < 3U || inShape[rank - 1U] > 16U) {
        return false;
    }
    for (uint32_t sd = 1U; sd <= rank - 2U; ++sd) {
        uint64_t subIn = 1ULL;
        uint64_t subOut = 1ULL;
        for (uint32_t d = sd; d < rank; ++d) {
            subIn *= static_cast<uint64_t>(inShape[d]);
            subOut *= static_cast<uint64_t>(outShape[d]);
        }
        if (subIn == 0ULL || subOut == 0ULL || subIn * 4ULL > 32768ULL) {
            continue;
        }
        uint64_t superOuter = 1ULL;
        for (uint32_t d = 0U; d < sd; ++d) {
            superOuter *= static_cast<uint64_t>(outShape[d]);
        }
        if (superOuter < targetCores || superOuter == 0ULL) {
            continue;
        }
        const uint64_t f32Elems = ((subIn + 7ULL) & ~7ULL) + 8ULL;
        const uint64_t f32Bytes = f32Elems * 4ULL;
        const uint64_t outRawBytes = (elemBytes == 2ULL) ? ((subOut * 2ULL + 31ULL) & ~31ULL) : 0ULL;
        const uint64_t totalUb = f32Bytes * 3ULL + outRawBytes + 2048ULL;
        if (totalUb <= ubBudgetBytes) {
            splitDimOut = sd;
            subInElemsOut = subIn;
            subOutElemsOut = subOut;
            superOuterOut = superOuter;
            return true;
        }
    }
    return false;
}

#endif // PADV3GRAD_TILING_DATA_H
