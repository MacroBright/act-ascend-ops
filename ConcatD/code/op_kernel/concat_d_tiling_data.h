/*!
 * \file concat_d_tiling_data.h
 * \brief ConcatD Host/Kernel 
 */

#ifndef CONCATD_TILING_DATA_H
#define CONCATD_TILING_DATA_H

#include <cstdint>

constexpr int64_t CONCATD_MAX_INPUTS = 32;        // 动态输入上限（与官方 MAX_INPUTS 对齐）
constexpr int64_t CONCATD_MAX_BLOCK_COUNT = 4095; // DataCopyPad blockCount 硬件上限

struct ConcatDTilingData {
    int64_t tensorNum = 0;        // K：动态输入个数
    int64_t outerCount = 0;       // O：外层行数
    int64_t outputRowBytes = 0;   // W_out：输出行宽（字节）
    int64_t inputRowBytes[CONCATD_MAX_INPUTS] = {}; // W_k：各输入行宽（字节）
    int64_t rowsPerBatch = 1;     // 单次 2D 搬运的行数上限
    int64_t rowBlockCount = 0;    // ceil(O / rowsPerBatch)
    int64_t colChunk = 0;         // 列块宽度上限（字节，最后一列块可为残差）
    int64_t taskCount = 0;        // Σ_k rowBlockCount * colBlocks[k]
    int64_t tileBytes = 0;        // UB 单队列字节预算（已 32B 对齐）
    int64_t blockDim = 1;         // 实际下发核数
};
#endif