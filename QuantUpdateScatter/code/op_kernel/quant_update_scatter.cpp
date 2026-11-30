/*!
 * \file quant_update_scatter.cpp
 * \brief QuantUpdateScatter 算子 kernel 入口（16 模板实例分发）
 */

#include "quant_update_scatter.h"

namespace {

template <bool Cond, typename TrueT, typename FalseT>
struct SelectType {
    using Type = TrueT;
};

template <typename TrueT, typename FalseT>
struct SelectType<false, TrueT, FalseT> {
    using Type = FalseT;
};

} // namespace

template <uint32_t dtypeMode, uint32_t indicesMode, uint32_t divMode>
__global__ __aicore__ void quant_update_scatter(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
    GM_ADDR quant_scales, GM_ADDR quant_zero_points,
    GM_ADDR var_out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(QuantUpdateScatterTilingData);
    GET_TILING_DATA_WITH_STRUCT(QuantUpdateScatterTilingData, tilingData, tiling);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    (void)userWorkspace;

    constexpr bool kIsFp16 = (dtypeMode == QUANTUPDATESCATTER_DTYPE_FP16_ZP) ||
                             (dtypeMode == QUANTUPDATESCATTER_DTYPE_FP16_NOZP);
    constexpr bool kHasZp = (dtypeMode == QUANTUPDATESCATTER_DTYPE_FP16_ZP) ||
                            (dtypeMode == QUANTUPDATESCATTER_DTYPE_BF16_ZP);
    constexpr bool kIsIdxInt32 = (indicesMode == QUANTUPDATESCATTER_INDICES_INT32);
    constexpr bool kIsMul = (divMode == QUANTUPDATESCATTER_DIV_MODE_MUL);

    using UpdatesT = typename SelectType<kIsFp16, half, bfloat16_t>::Type;
    using ScalesT = typename SelectType<kIsFp16, float, bfloat16_t>::Type;
    using ZpT = typename SelectType<kIsFp16, int32_t, bfloat16_t>::Type;
    using IndicesT = typename SelectType<kIsIdxInt32, int32_t, int64_t>::Type;

    NsQuantUpdateScatter::QuantUpdateScatter<UpdatesT, ScalesT, ZpT, IndicesT, kHasZp, kIsMul> op;
    op.Init(var, indices, updates, quant_scales, quant_zero_points, var_out, &tilingData);
    op.Process();
}
