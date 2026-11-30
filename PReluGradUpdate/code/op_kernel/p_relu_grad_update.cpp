/*!
 * \file p_relu_grad_update.cpp
 * \brief PReluGradUpdate 算子 kernel 入口
 */

#include "p_relu_grad_update.h"

template <uint32_t schMode>
__global__ __aicore__ void p_relu_grad_update(
    GM_ADDR grads, GM_ADDR features, GM_ADDR weights,
    GM_ADDR dx, GM_ADDR update,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(PReluGradUpdateTilingData);
    GET_TILING_DATA_WITH_STRUCT(PReluGradUpdateTilingData, tilingData, tiling);
    if (tilingData.totalOut == 0ULL) {
        return;
    }

    if constexpr (schMode == PRELUGRADUPDATE_TPL_SCH_MODE_0) {
        NsPReluGradUpdate::PReluGradUpdate<half> op;
        op.Init(grads, features, weights, dx, update, &tilingData);
        op.Process();
    } else if constexpr (schMode == PRELUGRADUPDATE_TPL_SCH_MODE_1) {
        NsPReluGradUpdate::PReluGradUpdate<float> op;
        op.Init(grads, features, weights, dx, update, &tilingData);
        op.Process();
    } else if constexpr (schMode == PRELUGRADUPDATE_TPL_SCH_MODE_2) {
        NsPReluGradUpdate::PReluGradUpdate<bfloat16_t> op;
        op.Init(grads, features, weights, dx, update, &tilingData);
        op.Process();
    }
}
