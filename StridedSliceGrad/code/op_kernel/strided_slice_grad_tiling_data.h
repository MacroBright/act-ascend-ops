/*!
 * \file strided_slice_grad_tiling_data.h
 * \brief StridedSliceGrad Tiling 数据契约（无隐式 padding，总计 744 字节）
 */

#ifndef _STRIDEDSLICEGRAD_TILING_DATA_H_
#define _STRIDEDSLICEGRAD_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t MAX_SSG_DIMS = 16U;
constexpr uint32_t MAX_SSG_SPEC_LEN = 16U;

constexpr uint32_t INDEX_MASK_SHAPE_I64 = 1U << 0;
constexpr uint32_t INDEX_MASK_BEGIN_I64 = 1U << 1;
constexpr uint32_t INDEX_MASK_END_I64 = 1U << 2;
constexpr uint32_t INDEX_MASK_STRIDES_I64 = 1U << 3;

enum StridedSliceGradRouteMode : uint32_t {
    ROUTE_EMPTY_CLEAR = 0U,          // N_dy == 0 (输出全零) 或 N_out == 0 (空返回)
    ROUTE_CONTIGUOUS_COPY = 1U,      // 满覆盖恒等拷贝 (免背景清零)
    ROUTE_LAST_DIM_CONTIGUOUS = 2U,  // 末维 stride==1 批量行搬运 + 缺口补零
    ROUTE_STRIDED_UB_SCATTER = 3U,   // 末维 stride!=1 (含负步长/逆序) UB 零基底 Gather/散射
    ROUTE_SPARSE_CLEAR_SCATTER = 4U  // 极稀疏高维大步长兜底 (32B 分区清零 + 同核散射)
};

struct StridedSliceGradTilingData {
    uint32_t routeMode = 0U;         // hasHostParams==1 或空张量时生效；否则 Kernel Init() 自推导
    uint32_t elemBytes = 4U;         // dy/y 元素字节数: 1, 2, 4, 8
    uint32_t indexTypeMask = 0U;     // bit0..3 分别表示 shape/begin/end/strides 是否为 DT_INT64
    uint32_t hasHostParams = 0U;     // 1: Host 已完成规范化与轴折叠; 0: Device 从 GM 读取并归一化
    uint32_t origRank = 0U;          // 原始 shape 长度 (0..16)
    uint32_t specLen = 0U;           // begin/end/strides 长度 (0..16)
    uint32_t effRank = 0U;           // 折叠后等价秩 R* (1..16, hasHostParams==1 时有效)
    uint32_t usedCores = 1U;         // 实际调度 AIV 核数

    uint64_t totalOutElems = 0ULL;   // 输出 y 总元素数 N_out
    uint64_t totalDyElems = 0ULL;    // 输入 dy 总元素数 N_dy
    uint64_t ubBudgetBytes = 0ULL;   // 运行时 UB - 16KB 保留区
    uint64_t tileBytes = 0ULL;       // 单槽 UB 切分字节上限

    uint64_t beginMask = 0ULL;
    uint64_t endMask = 0ULL;
    uint64_t ellipsisMask = 0ULL;
    uint64_t newAxisMask = 0ULL;
    uint64_t shrinkAxisMask = 0ULL;

    int64_t yShape[MAX_SSG_DIMS] = {0};       // hasHostParams==1 时为折叠后 yShape*，否则为原始输出 shape
    int64_t dyShape[MAX_SSG_DIMS] = {0};      // hasHostParams==1 时为折叠后 dyShape*，否则为原始 dy shape
    int64_t normBegin[MAX_SSG_DIMS] = {0};    // hasHostParams==1 时为折叠后规范化 begin
    int64_t normEnd[MAX_SSG_DIMS] = {0};      // hasHostParams==1 时为折叠后规范化 end
    int64_t normStrides[MAX_SSG_DIMS] = {0};  // hasHostParams==1 时为折叠后规范化 strides
};

#endif
