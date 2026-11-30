/*!
 * \file concat_d_tiling_key.h
 * \brief Tiling 模板参数定义
 *
 * ConcatD 按字节搬运、与 dtype 无关，按 32B 对齐路由拆分两个模板实例以瘦身核内指令缓存：
 *   schMode = 0: 全 32B 对齐纯 DataCopy 极速路径
 *   schMode = 1: 通用 DataCopyPad 路径
 */

#ifndef __CONCATD_TILING_KEY_H__
#define __CONCATD_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define CONCATD_TPL_SCH_MODE_0 0
#define CONCATD_TPL_SCH_MODE_1 1

ASCENDC_TPL_ARGS_DECL(
    ConcatD,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, CONCATD_TPL_SCH_MODE_0, CONCATD_TPL_SCH_MODE_1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, CONCATD_TPL_SCH_MODE_0, CONCATD_TPL_SCH_MODE_1)));

#endif