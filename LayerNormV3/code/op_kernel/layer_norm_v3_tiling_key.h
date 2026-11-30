/*!
 * \file layer_norm_v3_tiling_key.h
 * \brief LayerNormV3 Tiling 模板参数定义
 */

#ifndef __LAYERNORMV3_TILING_KEY_H__
#define __LAYERNORMV3_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define LAYERNORMV3_TPL_SCH_MODE_0 0 // T=half,       U=half
#define LAYERNORMV3_TPL_SCH_MODE_1 1 // T=float,      U=float
#define LAYERNORMV3_TPL_SCH_MODE_2 2 // T=bfloat16_t, U=bfloat16_t
#define LAYERNORMV3_TPL_SCH_MODE_3 3 // T=half,       U=float
#define LAYERNORMV3_TPL_SCH_MODE_4 4 // T=bfloat16_t, U=float

ASCENDC_TPL_ARGS_DECL(
    LayerNormV3,
    ASCENDC_TPL_UINT_DECL(
        schMode, 3, ASCENDC_TPL_UI_LIST,
        LAYERNORMV3_TPL_SCH_MODE_0,
        LAYERNORMV3_TPL_SCH_MODE_1,
        LAYERNORMV3_TPL_SCH_MODE_2,
        LAYERNORMV3_TPL_SCH_MODE_3,
        LAYERNORMV3_TPL_SCH_MODE_4));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(
        schMode, ASCENDC_TPL_UI_LIST,
        LAYERNORMV3_TPL_SCH_MODE_0,
        LAYERNORMV3_TPL_SCH_MODE_1,
        LAYERNORMV3_TPL_SCH_MODE_2,
        LAYERNORMV3_TPL_SCH_MODE_3,
        LAYERNORMV3_TPL_SCH_MODE_4)));

#endif // __LAYERNORMV3_TILING_KEY_H__
