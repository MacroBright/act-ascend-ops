/*!
 * \file p_relu_grad_update_tiling_data.h
 * \brief PReluGradUpdate tiling data struct (0 implicit padding, 8-byte aligned)
 */

#ifndef _PRELUGRADUPDATE_TILING_DATA_H_
#define _PRELUGRADUPDATE_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t MAX_PRELU_DIMS = 8U;

enum PReluGradRouteMode : uint32_t {
    ROUTE_SCALAR_WEIGHT_1D = 0U,     // grads == features, scalar weight (weightNumel == 1 or C == 1)
    ROUTE_CHANNEL_SLICE_SCALAR = 1U, // grads == features, channel weight C > 1, large spatial S
    ROUTE_CHANNEL_PACKED_2D = 2U,    // grads == features, channel weight C > 1, S == 1 or small S
    ROUTE_GENERIC_ND_BROADCAST = 3U, // grads != features generic collapsed ND broadcast
};

enum PReluGradRoute2SubMode : uint32_t {
    ROUTE2_SUB_2A_SPLIT_N = 0U, // S == 1 ([N, C]), split N across cores
    ROUTE2_SUB_2A_SPLIT_C = 1U, // S == 1 ([1, C]), split C across cores
    ROUTE2_SUB_2B_SHORT_S = 2U, // 1 < S < 64 and S * elemBytes < 256 ([N, C, S])
};

struct PReluGradUpdateTilingData {
    uint32_t routeMode = 0U;          // PReluGradRouteMode
    uint32_t elemBytes = 4U;          // 2 (fp16/bf16) or 4 (fp32)
    uint32_t usedCores = 1U;          // launched AIV core count
    uint32_t weightIsScalar = 0U;     // 1 if weightNumel == 1

    uint64_t totalOut = 0ULL;         // total output elements (0 => empty tensor)
    uint64_t ubTileElems = 64ULL;     // max elements per UB tile (multiple of 64)
    uint64_t blockFormer = 0ULL;      // Route 0: elems/core (64-aligned); Route 1/2/3: tasks/core

    // 3D [N, C, S] parameters (Route 1 & Route 2)
    uint64_t dimN = 1ULL;
    uint64_t dimC = 1ULL;
    uint64_t dimS = 1ULL;
    uint64_t sChunks = 1ULL;          // Route 1 / Route 3 aligned-inner: ceil(inner / ubTileElems); 0 if grouped
    uint64_t taskCount = 1ULL;        // Route 1/2/3 total task units

    uint32_t ubPitchElems = 64U;      // Route 2: 32B-aligned per-row/slice elements in UB
    uint32_t rowsPerBatch = 1U;       // Route 2: max rows/slices per batch (<= 4095)
    uint32_t cacheWeightsInUb = 0U;   // Route 1/2: 1 if weights[0..C-1] cached in UB
    uint32_t splitGroupSize = 1U;     // Route 1/2/3: 32B-aligned multi-core group size (1..16)

    uint32_t route2SubMode = 0U;      // PReluGradRoute2SubMode
    uint32_t cTileElems = 64U;        // Route 2A: column chunk size
    uint32_t ndRank = 0U;             // Route 3: collapsed rank (1..8)
    uint32_t rsv0 = 0U;               // explicit alignment padding

    uint64_t ndOutDims[MAX_PRELU_DIMS] = {0ULL};
    uint64_t ndGradsStrides[MAX_PRELU_DIMS] = {0ULL};
    uint64_t ndFeaturesStrides[MAX_PRELU_DIMS] = {0ULL};
    uint64_t ndWeightsStrides[MAX_PRELU_DIMS] = {0ULL};
};

#endif // _PRELUGRADUPDATE_TILING_DATA_H_
