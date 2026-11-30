/*!
 * \file strided_slice_grad_tiling_key.h
 * \brief StridedSliceGrad Tiling 模板参数定义（单 TilingKey，Kernel 内按 sizeof(DTYPE_DY) 编译期分发）
 */

#ifndef __STRIDEDSLICEGRAD_TILING_KEY_H__
#define __STRIDEDSLICEGRAD_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define STRIDEDSLICEGRAD_TPL_SCH_MODE_0 0

ASCENDC_TPL_ARGS_DECL(
    StridedSliceGrad,
    ASCENDC_TPL_UINT_DECL(
        schMode, 1, ASCENDC_TPL_UI_LIST,
        STRIDEDSLICEGRAD_TPL_SCH_MODE_0));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(
        schMode, ASCENDC_TPL_UI_LIST,
        STRIDEDSLICEGRAD_TPL_SCH_MODE_0)));

#endif
