/*!
 * \file layer_norm_v3.cpp
 * \brief LayerNormV3 算子 kernel 入口
 */

#include "layer_norm_v3.h"

template <uint32_t schMode>
__global__ __aicore__ void layer_norm_v3(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR y, GM_ADDR mean, GM_ADDR rstd,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LayerNormV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(LayerNormV3TilingData, tilingData, tiling);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);

    if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_0) {
        NsLayerNormV3::LayerNormV3<half, half> op;
        op.Init(x, gamma, beta, y, mean, rstd, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_1 || schMode == LAYERNORMV3_TPL_REPEAT_F32) {
        NsLayerNormV3::LayerNormV3<float, float, schMode == LAYERNORMV3_TPL_REPEAT_F32> op;
        op.Init(x, gamma, beta, y, mean, rstd, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == LAYERNORMV3_TPL_BATCH_STATS_F32) {
        NsLayerNormV3::LayerNormV3<float, float, false, false, true> op;
        op.Init(x, gamma, beta, y, mean, rstd, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == LAYERNORMV3_TPL_ALIGNED_REPEAT_DMA_F32) {
        NsLayerNormV3::LayerNormV3<float, float, true, true> op;
        op.Init(x, gamma, beta, y, mean, rstd, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_2) {
        NsLayerNormV3::LayerNormV3<bfloat16_t, bfloat16_t> op;
        op.Init(x, gamma, beta, y, mean, rstd, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_3 || schMode == LAYERNORMV3_TPL_REPEAT_F16) {
        NsLayerNormV3::LayerNormV3<half, float, schMode == LAYERNORMV3_TPL_REPEAT_F16> op;
        op.Init(x, gamma, beta, y, mean, rstd, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == LAYERNORMV3_TPL_SCH_MODE_4 || schMode == LAYERNORMV3_TPL_REPEAT_BF16) {
        NsLayerNormV3::LayerNormV3<bfloat16_t, float, schMode == LAYERNORMV3_TPL_REPEAT_BF16> op;
        op.Init(x, gamma, beta, y, mean, rstd, userWorkspace, &tilingData);
        op.Process();
    }
}
