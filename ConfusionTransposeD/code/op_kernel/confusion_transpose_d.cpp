/*!
 * \file confusion_transpose_d.cpp
 * \brief ConfusionTransposeD 算子 kernel 入口
 */

#include "confusion_transpose_d.h"

template <uint32_t schMode>
__global__ __aicore__ void confusion_transpose_d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(ConfusionTransposeDTilingData);
    GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDTilingData, tilingData, tiling);
    if constexpr (schMode == CONFUSIONTRANSPOSED_TPL_SCH_MODE_0) {
        NsConfusionTransposeD::ConfusionTransposeD<uint8_t> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == CONFUSIONTRANSPOSED_TPL_SCH_MODE_1) {
        NsConfusionTransposeD::ConfusionTransposeD<uint16_t> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == CONFUSIONTRANSPOSED_TPL_SCH_MODE_2) {
        NsConfusionTransposeD::ConfusionTransposeD<uint32_t> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == CONFUSIONTRANSPOSED_TPL_TRANSPOSE_B32) {
        NsConfusionTransposeD::ConfusionTransposeD<uint32_t, true> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else if constexpr (schMode == CONFUSIONTRANSPOSED_TPL_SCH_MODE_3) {
        NsConfusionTransposeD::ConfusionTransposeD<uint64_t> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
