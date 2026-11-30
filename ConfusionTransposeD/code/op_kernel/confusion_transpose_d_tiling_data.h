/*!
 * \file confusion_transpose_d_tiling_data.h
 * \brief ConfusionTransposeD tiling data struct
 */

#ifndef _CONFUSIONTRANSPOSED_TILING_DATA_H_
#define _CONFUSIONTRANSPOSED_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t MAX_TRANSPOSE_DIMS = 8;

enum ConfusionTransposeRouteMode : uint32_t {
    ROUTE_LINEAR_COPY = 0,
    ROUTE_LAST_DIM_CONTIGUOUS = 1,
    ROUTE_TRANSPOSE_2D_VEC = 2,
    ROUTE_GENERIC_ND = 3,
};

struct ConfusionTransposeDTilingData {
    uint32_t routeMode = 0;         // 0: LinearCopy, 1: LastDimContig, 2: Trans2DVec, 3: GenericND
    uint32_t elemBytes = 0;         // 1, 2, 4, 8
    uint32_t usedCores = 1;         // 实际分配的 AIV 核数
    uint32_t rank = 0;              // 约简后的等价秩 R* (<= MAX_TRANSPOSE_DIMS)

    uint64_t totalNum = 0;          // 总元素数 (0 表示空张量)
    uint64_t ubBudgetBytes = 0;     // 单核可用 UB 字节预算 (运行时获取并扣除保留区)
    uint64_t tileBytes = 0;         // LinearCopy / LastDimContig 单次搬运字节上限

    // ROUTE_LAST_DIM_CONTIGUOUS 参数
    uint64_t innerElems = 0;        // 末轴连续元素数
    uint64_t outerCount = 0;        // 外层总行数 (totalNum / innerElems)
    uint32_t rowsPerBatch = 1;      // 单批搬运行数 (<= 4095)
    uint32_t reserved0 = 0;         // 显式 8 字节对齐填充

    // ROUTE_TRANSPOSE_2D_VEC 参数 ([transOuter, transM, transK] -> [transOuter, transK, transM])
    uint64_t transOuter = 1;
    uint64_t transM = 0;
    uint64_t transK = 0;
    uint32_t tileM = 16;            // 2D 块转置 M 方向分块 (16 的倍数或对齐保护)
    uint32_t tileK = 16;            // 2D 块转置 K 方向分块 (16 的倍数或对齐保护)

    // 多维通用参数 (约简后)
    uint64_t outShape[MAX_TRANSPOSE_DIMS] = {0};
    uint64_t outStride[MAX_TRANSPOSE_DIMS] = {0};
    uint64_t permInStride[MAX_TRANSPOSE_DIMS] = {0}; // inStride[perm[i]]
};

#endif
