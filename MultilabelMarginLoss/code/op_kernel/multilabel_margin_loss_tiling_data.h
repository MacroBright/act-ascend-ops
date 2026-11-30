/*!
 * \file multilabel_margin_loss_tiling_data.h
 * \brief MultilabelMarginLoss Tiling 数据结构定义 (0 隐式 padding, 56 字节)
 */

#ifndef _MULTILABELMARGINLOSS_TILING_DATA_H_
#define _MULTILABELMARGINLOSS_TILING_DATA_H_

#include <cstdint>

enum MultilabelMarginLossRouteMode : uint32_t {
    ROUTE_EMPTY_BATCH = 0U,
    ROUTE_ROW_FULL_UB = 1U,
    ROUTE_LARGE_C_TILED = 2U,
};

enum MultilabelMarginLossReduction : int32_t {
    RED_NONE = 0,
    RED_MEAN = 1,
    RED_SUM = 2,
};

struct MultilabelMarginLossTilingData {
    uint32_t routeMode = 0U;         // 0: EmptyBatch, 1: RowFullUb, 2: LargeCTiled
    uint32_t N = 0U;                 // batch 行数 (1D 输入为 1; 空 batch 为 0)
    uint32_t C = 0U;                 // 类别数 (x 末维, >= 1)
    uint32_t K = 0U;                 // target 末维长度 (默认等于 C)
    int32_t reduction = 1;           // 0=none, 1=mean, 2=sum
    uint32_t usedCoreNum = 1U;       // 实际启用物理核数 (== blockDim)
    uint32_t basePerCore = 0U;       // 每核基础处理行数 (按 32B 行步长对齐)
    uint32_t pivot = 0U;             // 前 pivot 个核各多处理 1 个对齐行组
    uint32_t cFactor = 0U;           // C 方向分段元素数 (FullUB: C; Tiled: 64 对齐分段长)
    uint32_t ubFactor = 64U;         // 逐行损失暂存/汇总分块大小 (8/16 对齐)
    uint32_t wsCoreStride = 8U;      // 每核独占 workspace 槽位跨步 (单位: float, 8 对齐 = 32B 对齐)
    uint32_t reduceTmpBytes = 4096U; // ReduceSum 所需临时空间字节数
    uint32_t labelBlock = 16U;       // 标签分块重归约粒度 (抑制长序列累加误差)
    uint32_t reserved = 0U;          // 显式填充至 56B (8B 对齐)
};

#endif
