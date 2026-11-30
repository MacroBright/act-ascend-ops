/*!
 * \file ctc_loss_v2_tiling_key.h
 * \brief CtcLossV2 Tiling 模板参数定义 (6 种 log_probs × index 类型组合)
 */

#ifndef __CTCLOSSV2_TILING_KEY_H__
#define __CTCLOSSV2_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define CTCLOSSV2_TPL_SCH_MODE_0 0 // float      + int32_t
#define CTCLOSSV2_TPL_SCH_MODE_1 1 // float      + int64_t
#define CTCLOSSV2_TPL_SCH_MODE_2 2 // half       + int32_t
#define CTCLOSSV2_TPL_SCH_MODE_3 3 // half       + int64_t
#define CTCLOSSV2_TPL_SCH_MODE_4 4 // bfloat16_t + int32_t
#define CTCLOSSV2_TPL_SCH_MODE_5 5 // bfloat16_t + int64_t

ASCENDC_TPL_ARGS_DECL(
    CtcLossV2,
    ASCENDC_TPL_UINT_DECL(
        schMode, 3, ASCENDC_TPL_UI_LIST,
        CTCLOSSV2_TPL_SCH_MODE_0,
        CTCLOSSV2_TPL_SCH_MODE_1,
        CTCLOSSV2_TPL_SCH_MODE_2,
        CTCLOSSV2_TPL_SCH_MODE_3,
        CTCLOSSV2_TPL_SCH_MODE_4,
        CTCLOSSV2_TPL_SCH_MODE_5));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(
        schMode, ASCENDC_TPL_UI_LIST,
        CTCLOSSV2_TPL_SCH_MODE_0,
        CTCLOSSV2_TPL_SCH_MODE_1,
        CTCLOSSV2_TPL_SCH_MODE_2,
        CTCLOSSV2_TPL_SCH_MODE_3,
        CTCLOSSV2_TPL_SCH_MODE_4,
        CTCLOSSV2_TPL_SCH_MODE_5)));

#endif // __CTCLOSSV2_TILING_KEY_H__
