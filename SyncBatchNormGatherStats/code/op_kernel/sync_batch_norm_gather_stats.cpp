/*!
 * \file sync_batch_norm_gather_stats.cpp
 * \brief SyncBatchNormGatherStats 算子 kernel 入口
 */

#include "sync_batch_norm_gather_stats.h"

enum class SyncBatchNormGatherStatsTilingKey : uint32_t {
    TILING_KEY_FP32_INT32 = 0U,
    TILING_KEY_FP32_INT64 = 1U,
    TILING_KEY_FP16_INT32 = 2U,
    TILING_KEY_FP16_INT64 = 3U,
};

template <uint32_t schMode>
__global__ __aicore__ void sync_batch_norm_gather_stats(
    GM_ADDR total_sum, GM_ADDR total_square_sum, GM_ADDR sample_count,
    GM_ADDR mean, GM_ADDR variance,
    GM_ADDR batch_mean, GM_ADDR batch_invstd, GM_ADDR new_mean, GM_ADDR new_variance,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SyncBatchNormGatherStatsTilingData);
    GET_TILING_DATA_WITH_STRUCT(SyncBatchNormGatherStatsTilingData, tilingData, tiling);
    GM_ADDR userWorkspace = (tilingData.routeMode == ROUTE_LARGE_N_GROUP_REDUCE)
                                ? AscendC::GetUserWorkspace(workspace)
                                : nullptr;

    if constexpr (schMode == static_cast<uint32_t>(SyncBatchNormGatherStatsTilingKey::TILING_KEY_FP32_INT32)) {
        NsSyncBatchNormGatherStats::SyncBatchNormGatherStats<float, int32_t> op;
        op.Init(total_sum, total_square_sum, sample_count, mean, variance,
                batch_mean, batch_invstd, new_mean, new_variance, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(SyncBatchNormGatherStatsTilingKey::TILING_KEY_FP32_INT64)) {
        NsSyncBatchNormGatherStats::SyncBatchNormGatherStats<float, int64_t> op;
        op.Init(total_sum, total_square_sum, sample_count, mean, variance,
                batch_mean, batch_invstd, new_mean, new_variance, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(SyncBatchNormGatherStatsTilingKey::TILING_KEY_FP16_INT32)) {
        NsSyncBatchNormGatherStats::SyncBatchNormGatherStats<half, int32_t> op;
        op.Init(total_sum, total_square_sum, sample_count, mean, variance,
                batch_mean, batch_invstd, new_mean, new_variance, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(SyncBatchNormGatherStatsTilingKey::TILING_KEY_FP16_INT64)) {
        NsSyncBatchNormGatherStats::SyncBatchNormGatherStats<half, int64_t> op;
        op.Init(total_sum, total_square_sum, sample_count, mean, variance,
                batch_mean, batch_invstd, new_mean, new_variance, userWorkspace, &tilingData);
        op.Process();
    }
}
