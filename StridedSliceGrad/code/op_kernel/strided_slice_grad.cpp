/*!
 * \file strided_slice_grad.cpp
 * \brief StridedSliceGrad 算子 kernel 入口（按 sizeof(DTYPE_DY) 编译期位宽分发）
 */

#include "strided_slice_grad.h"

template <uint32_t schMode>
__global__ __aicore__ void strided_slice_grad(
    GM_ADDR shape, GM_ADDR begin, GM_ADDR end, GM_ADDR strides,
    GM_ADDR dy, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)schMode;
    REGISTER_TILING_DEFAULT(StridedSliceGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(StridedSliceGradTilingData, tilingData, tiling);
    if constexpr (sizeof(DTYPE_DY) == 1U) {
        NsStridedSliceGrad::StridedSliceGrad<uint8_t> op;
        op.Init(shape, begin, end, strides, dy, y, &tilingData);
        op.Process();
    } else if constexpr (sizeof(DTYPE_DY) == 2U) {
        NsStridedSliceGrad::StridedSliceGrad<uint16_t> op;
        op.Init(shape, begin, end, strides, dy, y, &tilingData);
        op.Process();
    } else if constexpr (sizeof(DTYPE_DY) == 4U) {
        NsStridedSliceGrad::StridedSliceGrad<uint32_t> op;
        op.Init(shape, begin, end, strides, dy, y, &tilingData);
        op.Process();
    } else {
        NsStridedSliceGrad::StridedSliceGrad<uint64_t> op;
        op.Init(shape, begin, end, strides, dy, y, &tilingData);
        op.Process();
    }
}
