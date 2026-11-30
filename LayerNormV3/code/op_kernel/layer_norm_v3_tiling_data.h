/*!
 * \file layer_norm_v3_tiling_data.h
 * \brief LayerNormV3 tiling data struct (POD, 8B-aligned, zero implicit padding)
 */

#ifndef _LAYERNORMV3_TILING_DATA_H_
#define _LAYERNORMV3_TILING_DATA_H_

#include <cstdint>

enum LayerNormV3RouteMode : uint32_t {
    ROUTE_SINGLE_ROW_FULL   = 0U,
    ROUTE_MULTI_ROW_BATCH   = 1U,
    ROUTE_LARGE_INNER_CHUNK = 2U,
    ROUTE_CROSS_CORE_REDUCE = 3U,
};

enum LayerNormV3ParamsMode : uint32_t {
    PARAMS_EQUAL         = 0U, // begin_norm_axis == begin_params_axis: gamma/beta [H]
    PARAMS_SUBSET        = 1U, // begin_norm_axis <  begin_params_axis: gamma/beta [R2], H = R1 * R2
    PARAMS_SUPERSET      = 2U, // begin_norm_axis >  begin_params_axis: gamma/beta [B, H], O = A * B
    PARAMS_GENERAL_BCAST = 3U, // 通用 ND 广播（如 [6, 1]、[1, 8]、[4, 1, 8] 等任意合法广播形状）
};

constexpr uint32_t LAYERNORMV3_MAX_BCAST_RANK = 8U;

struct LayerNormV3TilingData {
    // 调度与路由控制 (8 x uint32_t = 32 bytes, offset 0..31)
    uint32_t routeMode = 0U;        // LayerNormV3RouteMode
    uint32_t paramsMode = 0U;       // LayerNormV3ParamsMode
    uint32_t usedCores = 1U;        // 实际参与计算的 AIV 核数
    uint32_t bufferNum = 2U;        // 1 或 2（双缓冲/单缓冲标记）

    // 可选输入输出开关
    uint32_t hasMean = 1U;          // Output 1 (mean) 是否非空
    uint32_t hasRstd = 1U;          // Output 2 (rstd) 是否非空
    uint32_t hasGamma = 1U;         // Input 1 (gamma) 是否非空
    uint32_t hasBeta = 1U;          // Input 2 (beta) 是否非空

    // 物理归约维度 (9 x uint64_t = 72 bytes, offset 32..103)
    uint64_t outerSize = 0ULL;      // O = prod(x.shape[0..begin_norm_axis-1])
    uint64_t innerSize = 0ULL;      // H = prod(x.shape[begin_norm_axis..rank-1])
    uint64_t innerAlign = 0ULL;     // H 按 UB 行步长对齐后的元素数 (32B 对齐)
    uint64_t paramsB = 1ULL;        // PARAMS_SUPERSET 时的 B 维度
    uint64_t paramsR1 = 1ULL;       // PARAMS_SUBSET 时的 R1 维度
    uint64_t paramsR2 = 0ULL;       // PARAMS_SUBSET/EQUAL/SUPERSET 时的行内参数长度

    // 多核均衡切分
    uint64_t formerCores = 0ULL;    // 前 formerCores 个核每核处理 formerRows 行
    uint64_t formerRows = 0ULL;
    uint64_t tailRows = 0ULL;       // 其余核每核处理 tailRows 行

    // UB 分块与跨核参数 (6 x uint32_t + 2 x float = 32 bytes, offset 104..135)
    uint32_t rowsPerBatch = 1U;     // ROUTE_MULTI_ROW_BATCH 每批行数 (<= 255 <= 4095)
    uint32_t useWholeReduce = 0U;   // 预留：MultiRow WholeReduceSum 开关
    uint32_t chunkCols = 0U;        // ROUTE_LARGE_INNER_CHUNK / CROSS_CORE 每块列数 (16 对齐)
    uint32_t reduceTmpBytes = 4096U;// ReduceSum 所需 tmpBuf 字节数
    uint32_t meanBatchSize = 128U;  // ROUTE_SINGLE_ROW_FULL 写回 mean/rstd 的攒批大小
    uint32_t groupCores = 1U;       // ROUTE_CROSS_CORE_REDUCE 每行协作核数 (<= 128)

    // 数学超参
    float epsilon = 1e-5f;
    float invInnerSize = 0.0f;      // 1.0f / static_cast<float>(innerSize)

    // 通用广播元数据与独立统计输出类型 (uint32_t + 2 x uint16_t + 24 x uint64_t = 200 bytes, 8B 对齐，零隐式 padding)
    uint32_t bcastRank = 0U;
    uint16_t meanDtype = 0U;        // 0: float, 1: half, 2: bfloat16
    uint16_t rstdDtype = 0U;        // 0: float, 1: half, 2: bfloat16
    uint64_t bcastDims[LAYERNORMV3_MAX_BCAST_RANK] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t bcastGammaStrides[LAYERNORMV3_MAX_BCAST_RANK] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t bcastBetaStrides[LAYERNORMV3_MAX_BCAST_RANK] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
};

#endif // _LAYERNORMV3_TILING_DATA_H_
