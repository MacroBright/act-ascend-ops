/*!
 * \file ctc_loss_v2_tiling_data.h
 * \brief CtcLossV2 Tiling 数据结构定义 (全 int64_t 零隐式 padding, 144 B)
 */

#ifndef _CTCLOSSV2_TILING_DATA_H_
#define _CTCLOSSV2_TILING_DATA_H_

#include <cstdint>

enum CtcLossV2RouteMode : int64_t {
    ROUTE_SMALL_S_UB_DP = 0,
    ROUTE_LARGE_S_GM_CHUNK = 1,
};

struct CtcLossV2TilingData {
    int64_t routeMode = 0;         // 0: SMALL_S_UB_DP, 1: LARGE_S_GM_CHUNK
    int64_t usedCores = 1;         // 实际启动 AIV 核数
    int64_t batchSize = 0;         // N
    int64_t timeStep = 0;          // T (log_probs dim 0)
    int64_t numClasses = 0;        // C (log_probs dim 2 or dim 1 for 2D)
    int64_t maxTargetLength = 0;   // s_max_upper (来自 log_alpha dim2 或 target_lengths)
    int64_t alphaLen = 0;          // U = 2 * s_max + 1 (log_alpha 输出精确末维)
    int64_t targetsDimNum = 2;     // 1 (1D 拼接) 或 2 (2D [N, S])
    int64_t targetsDimLen = 0;     // 2D 时为 S，1D 时为 targets 总长度
    int64_t blank = 0;             // blank 标签 ID
    int64_t zeroInfinity = 0;      // 0 or 1
    int64_t is2DLogProbs = 0;      // 0: [T, N, C], 1: [T, C]
    int64_t ubBudgetBytes = 0;     // 运行时获取 UB 容量扣除保留区
    int64_t tileS = 0;             // DP 状态分块上限 (SMALL_S 时为 U_align，LARGE_S 时为 chunk 长度)
    int64_t probBatchT = 1;        // 每次 CopyIn 批量搬运的时间步数 B_t (<= 4095)
    int64_t probSliceLen = 0;      // C 维单次搬运元素数 (C_align 或分片长度)
    int64_t probSliceNum = 1;      // C 维切片数
    int64_t wsPerCoreFloats = 0;   // LARGE_S 模式下每核 ping-pong 区间元素跨步 (2 * U_align8)
    int64_t inLenIsInt64 = 0;      // 1: input_lengths 为 int64, 0: int32
    int64_t tgtLenIsInt64 = 0;     // 1: target_lengths 为 int64, 0: int32
};

#endif // _CTCLOSSV2_TILING_DATA_H_
