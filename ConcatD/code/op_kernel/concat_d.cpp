/*!
 * \file concat_d.cpp
 * \brief ConcatD 算子 kernel 入口
 *
 * 模板参数 schMode 与 concat_d_tiling_key.h 中 ASCENDC_TPL_ARGS_DECL 对应。
 * ConcatD 按字节搬运、与 dtype 无关，因此只有 schMode = 0 一种实例。
 */

#include "concat_d.h"

template <uint32_t schMode>
__global__ __aicore__ void concat_d(GM_ADDR input_values, GM_ADDR output_data, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(ConcatDTilingData);
    GET_TILING_DATA_WITH_STRUCT(ConcatDTilingData, tilingData, tiling);
    if constexpr (schMode == 0U) {
        NsConcatD::ConcatD<true> op;
        op.Init(input_values, output_data, &tilingData);
        op.Process();
    } else if constexpr (schMode == 1U) {
        NsConcatD::ConcatD<false> op;
        op.Init(input_values, output_data, &tilingData);
        op.Process();
    }
}