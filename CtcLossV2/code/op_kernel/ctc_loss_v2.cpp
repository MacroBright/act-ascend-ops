/*!
 * \file ctc_loss_v2.cpp
 * \brief CtcLossV2 算子 kernel 入口 (Ascend 910B3, CANN 9.0.0)
 */

#include "ctc_loss_v2.h"

enum class CtcLossV2TilingKey : uint32_t {
    TILING_KEY_FP32_INT32 = 0U,
    TILING_KEY_FP32_INT64 = 1U,
    TILING_KEY_FP16_INT32 = 2U,
    TILING_KEY_FP16_INT64 = 3U,
    TILING_KEY_BF16_INT32 = 4U,
    TILING_KEY_BF16_INT64 = 5U,
};

template <uint32_t schMode>
__global__ __aicore__ void ctc_loss_v2(
    GM_ADDR log_probs,
    GM_ADDR targets,
    GM_ADDR input_lengths,
    GM_ADDR target_lengths,
    GM_ADDR neg_log_likelihood,
    GM_ADDR log_alpha,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(CtcLossV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(CtcLossV2TilingData, tilingData, tiling);

    GM_ADDR userWorkspace = (tilingData.routeMode == ROUTE_LARGE_S_GM_CHUNK)
                                ? AscendC::GetUserWorkspace(workspace)
                                : nullptr;

    if constexpr (schMode == static_cast<uint32_t>(CtcLossV2TilingKey::TILING_KEY_FP32_INT32)) {
        NsCtcLossV2::CtcLossV2<float, int32_t> op;
        op.Init(log_probs, targets, input_lengths, target_lengths, neg_log_likelihood, log_alpha, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(CtcLossV2TilingKey::TILING_KEY_FP32_INT64)) {
        NsCtcLossV2::CtcLossV2<float, int64_t> op;
        op.Init(log_probs, targets, input_lengths, target_lengths, neg_log_likelihood, log_alpha, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(CtcLossV2TilingKey::TILING_KEY_FP16_INT32)) {
        NsCtcLossV2::CtcLossV2<half, int32_t> op;
        op.Init(log_probs, targets, input_lengths, target_lengths, neg_log_likelihood, log_alpha, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(CtcLossV2TilingKey::TILING_KEY_FP16_INT64)) {
        NsCtcLossV2::CtcLossV2<half, int64_t> op;
        op.Init(log_probs, targets, input_lengths, target_lengths, neg_log_likelihood, log_alpha, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(CtcLossV2TilingKey::TILING_KEY_BF16_INT32)) {
        NsCtcLossV2::CtcLossV2<bfloat16_t, int32_t> op;
        op.Init(log_probs, targets, input_lengths, target_lengths, neg_log_likelihood, log_alpha, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(CtcLossV2TilingKey::TILING_KEY_BF16_INT64)) {
        NsCtcLossV2::CtcLossV2<bfloat16_t, int64_t> op;
        op.Init(log_probs, targets, input_lengths, target_lengths, neg_log_likelihood, log_alpha, userWorkspace, &tilingData);
        op.Process();
    }
}
