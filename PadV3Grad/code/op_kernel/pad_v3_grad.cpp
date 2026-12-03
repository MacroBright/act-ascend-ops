/*!
 * \file pad_v3_grad.cpp
 * \brief PadV3Grad kernel entry point (18-key specialization + AIV-only)
 */

#include "pad_v3_grad.h"

template <uint32_t schMode>
__global__ __aicore__ void pad_v3_grad(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;
    REGISTER_TILING_DEFAULT(PadV3GradTilingData);
    GET_TILING_DATA_WITH_STRUCT(PadV3GradTilingData, tilingData, tiling);
    constexpr uint32_t kDtype = schMode / 10U;
    constexpr uint32_t kRoute = schMode % 10U;
    AscendC::TPipe pipe;
    if constexpr (kDtype == 0U) {
        NsPadV3Grad::PadV3GradKernel<half, kRoute> op;
        op.Run(x, paddings, y, &tilingData, &pipe);
    } else if constexpr (kDtype == 1U) {
        NsPadV3Grad::PadV3GradKernel<float, kRoute> op;
        op.Run(x, paddings, y, &tilingData, &pipe);
    } else if constexpr (kDtype == 2U) {
        NsPadV3Grad::PadV3GradKernel<bfloat16_t, kRoute> op;
        op.Run(x, paddings, y, &tilingData, &pipe);
    }
}
