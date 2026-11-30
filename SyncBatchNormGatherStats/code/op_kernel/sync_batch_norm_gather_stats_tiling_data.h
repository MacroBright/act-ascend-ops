/*!
 * \file sync_batch_norm_gather_stats_tiling_data.h
 * \brief SyncBatchNormGatherStats tiling data struct (72B POD, zero implicit padding)
 */

#ifndef _SYNCBATCHNORMGATHERSTATS_TILING_DATA_H_
#define _SYNCBATCHNORMGATHERSTATS_TILING_DATA_H_

#include <cstdint>

enum SyncBnRouteMode : uint32_t {
    ROUTE_EMPTY = 0U,
    ROUTE_SINGLE_RANK_FAST = 1U,
    ROUTE_MULTI_RANK_C_SPLIT = 2U,
    ROUTE_LARGE_N_GROUP_REDUCE = 3U,
};

constexpr uint32_t SYNC_BN_FLAG_QUANTIZE_FP16 = 1U << 0;
constexpr uint32_t SYNC_BN_FLAG_CLAMP_COUNT_ONE = 1U << 1;

struct SyncBatchNormGatherStatsTilingData {
    uint32_t routeMode = 0U;        // SyncBnRouteMode: 0=Empty, 1=SingleRank, 2=MultiRankCSplit, 3=GroupReduce
    uint32_t blockDim = 1U;         // 实际启动 AIV 核数
    uint32_t cFactor = 0U;          // 单次 UB 处理的 C 方向元素数 (16 对齐)
    uint32_t nFactor = 0U;          // 单次 UB 处理的 N 方向行数 (<= 4095)

    uint64_t nLen = 0ULL;           // N_ranks (total_sum dim0)
    uint64_t cLen = 0ULL;           // C (total_sum dim1)
    uint64_t cPerCore = 0ULL;       // 非尾核分配的 C 元素数 (16 对齐)
    uint64_t cLastCore = 0ULL;      // 尾核分配的 C 元素数

    uint32_t cBlocks = 1U;          // 沿 C 切分的核组数 (Route 3 下 blockDim = cBlocks * groupR)
    uint32_t groupR = 1U;           // Route 3 下沿 N 归约的分组核数 (Route 0/1/2 为 1)
    uint32_t wsSlotBytes = 0U;      // Route 3 workspace 单槽位字节数 (64B 对齐)
    uint32_t flags = 0U;            // bit0: quantizeFp16, bit1: clampCountOne

    float momentum = 0.1f;          // EMA 动量高部 momHi = float(mom64)
    float eps = 1e-5f;              // 防除零 eps
    float oneMinusMom = 0.9f;       // 1 - mom64 高部 oneMinusMomHi = float(1.0 - mom64)
    float momLo = 0.0f;             // mom64 低部 float(mom64 - double(momHi))
    float oneMinusMomLo = 0.0f;     // (1 - mom64) 低部 float((1.0 - mom64) - double(oneMinusMomHi))
    float pad0 = 0.0f;              // 显式 8B 对齐填充
};

static_assert(sizeof(SyncBatchNormGatherStatsTilingData) == 88U,
              "SyncBatchNormGatherStatsTilingData must be 88 bytes with no implicit padding");

#endif
