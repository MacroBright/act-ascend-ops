/*!
 * \file p_relu_grad_update_tiling_key.h
 * \brief PReluGradUpdate Tiling 模板参数定义 (FP16 / FP32 / BF16)
 */

#ifndef __PRELUGRADUPDATE_TILING_KEY_H__
#define __PRELUGRADUPDATE_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define PRELUGRADUPDATE_TPL_SCH_MODE_0 0 // DT_FLOAT16 (half, FP32 compute)
#define PRELUGRADUPDATE_TPL_SCH_MODE_1 1 // DT_FLOAT   (float, native FP32 compute)
#define PRELUGRADUPDATE_TPL_SCH_MODE_2 2 // DT_BF16    (bfloat16_t, FP32 compute)

ASCENDC_TPL_ARGS_DECL(
    PReluGradUpdate,
    ASCENDC_TPL_UINT_DECL(
        schMode, 2, ASCENDC_TPL_UI_LIST,
        PRELUGRADUPDATE_TPL_SCH_MODE_0,
        PRELUGRADUPDATE_TPL_SCH_MODE_1,
        PRELUGRADUPDATE_TPL_SCH_MODE_2));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(
        schMode, ASCENDC_TPL_UI_LIST,
        PRELUGRADUPDATE_TPL_SCH_MODE_0,
        PRELUGRADUPDATE_TPL_SCH_MODE_1,
        PRELUGRADUPDATE_TPL_SCH_MODE_2)));

#endif // __PRELUGRADUPDATE_TILING_KEY_H__
