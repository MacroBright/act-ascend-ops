/*!
 * \file pad_v3_grad_tiling_data.h
 * \brief PadV3Grad tiling data struct (576B, natural 8-byte alignment, zero implicit padding)
 */

#ifndef PADV3GRAD_TILING_DATA_H
#define PADV3GRAD_TILING_DATA_H

#include <cstdint>

constexpr uint32_t PADV3GRAD_MAX_DIMS = 8U;

enum PadV3GradMode : uint32_t {
    PAD_MODE_CONSTANT  = 0U,
    PAD_MODE_REFLECT   = 1U,
    PAD_MODE_EDGE      = 2U, // edge / replicate
    PAD_MODE_SYMMETRIC = 3U,
    PAD_MODE_CIRCULAR  = 4U,
};

enum PadV3GradRouteMode : uint32_t {
    ROUTE_EMPTY                 = 0U,
    ROUTE_ZERO_PAD_COPY         = 1U,
    ROUTE_CONST_SLICE           = 2U,
    ROUTE_LAST_DIM_CONTIG_ACCUM = 3U,
    ROUTE_LAST_DIM_PAD_ACCUM    = 4U,
    ROUTE_GENERIC_ND_HUGE       = 5U,
};

struct PadV3GradTilingData {
    uint32_t routeMode = 0U;          // PadV3GradRouteMode
    uint32_t padMode = 1U;            // PadV3GradMode (default: reflect)
    uint32_t elemBytes = 4U;          // 2 (half/bf16) or 4 (float)
    uint32_t paddingsElemBytes = 4U;  // 4 (int32) or 8 (int64)
    uint32_t paddingsContiguous = 1U; // 1: [f0,b0,...], 0: [f0..fn,b0..bn]
    uint32_t hasHostPaddings = 1U;    // 1: Host populated padFront/padBack; 0: Kernel reads GM paddings
    uint32_t usedCores = 1U;          // Active AIV cores
    uint32_t rank = 0U;               // Compressed rank (<= PADV3GRAD_MAX_DIMS)
    uint32_t rawRank = 0U;            // Original input rank (for hasHostPaddings == 0)
    uint32_t hasHostOutShape = 0U;    // 1: Host populated outShape & routing from yStorageShape

    uint64_t totalIn = 0ULL;          // grad_y total elements
    uint64_t totalOut = 0ULL;         // grad_x total elements (0 => empty output)
    uint64_t ubBudgetBytes = 0ULL;    // Runtime usable UB bytes (ubSize - 16KB)
    uint64_t tileBytes = 0ULL;        // Single copy/buffer tile bytes (32B aligned)

    uint64_t contigElems = 1ULL;      // Innermost contiguous block elements
    uint64_t outerOutCount = 1ULL;    // totalOut / contigElems
    uint32_t rowsPerBatch = 1U;       // Rows per UB batch (<= 4095)
    uint32_t colTileElems = 0U;       // Column tile elements (32B aligned)

    uint64_t inShape[PADV3GRAD_MAX_DIMS]      = {0ULL};
    uint64_t outShape[PADV3GRAD_MAX_DIMS]     = {0ULL};
    uint64_t inStride[PADV3GRAD_MAX_DIMS]     = {0ULL};
    uint64_t outStride[PADV3GRAD_MAX_DIMS]    = {0ULL};
    int64_t  padFront[PADV3GRAD_MAX_DIMS]     = {0LL};
    int64_t  padBack[PADV3GRAD_MAX_DIMS]      = {0LL};
    uint32_t compRawDim[PADV3GRAD_MAX_DIMS]   = {0U};
    uint64_t compPadScale[PADV3GRAD_MAX_DIMS] = {1ULL, 1ULL, 1ULL, 1ULL, 1ULL, 1ULL, 1ULL, 1ULL};
};

#endif // PADV3GRAD_TILING_DATA_H
