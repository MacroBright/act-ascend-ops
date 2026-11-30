/*!
 * \file quant_update_scatter_tiling_data.h
 * \brief QuantUpdateScatter TilingData 结构体定义（0 隐式 padding）
 */

#ifndef _QUANTUPDATESCATTER_TILING_DATA_H_
#define _QUANTUPDATESCATTER_TILING_DATA_H_

#include <cstdint>

enum QuantUpdateScatterRouteMode : uint32_t {
    ROUTE_COPY_ONLY = 0U,
    ROUTE_BS_LITTLE_QUANT = 1U,
    ROUTE_ROW_LITTLE_QUANT = 2U,
    ROUTE_LARGE_QUANT_2D = 3U,
};

struct QuantUpdateScatterTilingData {
    uint32_t routeMode = 0U;           // 0..3 分发路由
    uint32_t indicesRank = 1U;         // 1 或 2
    uint32_t hasZeroPoint = 0U;        // 0 或 1
    uint32_t usedCores = 1U;           // blockDim (== Phase A 参与核数)
    uint32_t scatterCores = 1U;        // Phase B 实际参与散射核数 (<= usedCores)
    uint32_t isLastDim32BAligned = 0U; // L % 32 == 0 标志

    int64_t totalVarBytes = 0;         // var 总字节数 (= var.numel())
    int64_t totalUpdateElems = 0;      // updates 总元素数
    int64_t indexElements = 0;         // indices 总元素数
    int64_t indicesDim0 = 0;           // indices 首维长度

    // MergeDims 后 4D 几何参数: var(V0, V1, V2, V3), updates(U0, U1, U2, U3)
    int64_t varDim0 = 0;
    int64_t varDim1 = 0;               // == updateDim1
    int64_t varDim2 = 0;               // var[absAxis]
    int64_t varDim3 = 0;               // == updateDim3 = K * L
    int64_t updateDim0 = 0;            // U0
    int64_t updateDim1 = 0;            // U1
    int64_t updateDim2 = 0;            // U2 (updates[absAxis])
    int64_t quantLastDim = 0;          // L = quant_scales.numel()
    int64_t quantLastDimAlign = 0;     // L_align = CeilAlign(L, 32) (LargeQuant 下为 tileL)
    int64_t repeatK = 1;               // K = varDim3 / L

    // UB 与任务切分参数
    int64_t ubBudgetBytes = 0;         // 运行时 UB - 16KB
    int64_t batchRows = 1;             // LittleQuant 单批行数 (<= 4095)
    int64_t tileL = 0;                 // LargeQuant 尾轴分片长 (64 对齐)
    int64_t totalTasks = 0;            // Phase B 总任务数 (BS / Rows / 2D Tiles)
};

#endif // _QUANTUPDATESCATTER_TILING_DATA_H_
