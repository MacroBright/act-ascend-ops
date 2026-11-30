/*!
 * \file test_strided_slice_grad.cpp
 * \brief StridedSliceGrad 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "strided_slice_grad_tiling.h"
#include "../../../op_kernel/strided_slice_grad.cpp"

#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

static uint16_t FloatToHalf(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

static uint16_t FloatToBFloat16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    return (uint16_t)(bits >> 16);
}

class StridedSliceGradKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "StridedSliceGradKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "StridedSliceGradKernelTest TearDown" << endl;
    }
};

TEST_F(StridedSliceGradKernelTest, test_kernel_run)
{
    constexpr size_t size = 4;
    constexpr size_t tilingDataSize = sizeof(StridedSliceGradTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t shapeByteSize = 4 * 4;
    constexpr size_t beginByteSize = 4 * 4;
    constexpr size_t endByteSize = 4 * 4;
    constexpr size_t stridesByteSize = 4 * 4;
    constexpr size_t dyByteSize = 180 * 4;
    constexpr size_t yByteSize = 240 * 4;
    std::vector<uint8_t> shapeHost(shapeByteSize);
    std::vector<uint8_t> beginHost(beginByteSize);
    std::vector<uint8_t> endHost(endByteSize);
    std::vector<uint8_t> stridesHost(stridesByteSize);
    std::vector<uint8_t> dyHost(dyByteSize);
    std::vector<uint8_t> yHost(yByteSize);
    
    
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    uint8_t* shape = (uint8_t*)AscendC::GmAlloc(shapeByteSize);
    uint8_t* begin = (uint8_t*)AscendC::GmAlloc(beginByteSize);
    uint8_t* end = (uint8_t*)AscendC::GmAlloc(endByteSize);
    uint8_t* strides = (uint8_t*)AscendC::GmAlloc(stridesByteSize);
    uint8_t* dy = (uint8_t*)AscendC::GmAlloc(dyByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    { std::ifstream f(root + "/input/shape.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(shape), 16); ASSERT_EQ(f.gcount(), 16); }
    { std::ifstream f(root + "/input/begin.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(begin), 16); ASSERT_EQ(f.gcount(), 16); }
    { std::ifstream f(root + "/input/end.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(end), 16); ASSERT_EQ(f.gcount(), 16); }
    { std::ifstream f(root + "/input/strides.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(strides), 16); ASSERT_EQ(f.gcount(), 16); }
    { std::ifstream f(root + "/input/dy.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(dy), 720); ASSERT_EQ(f.gcount(), 720); }
    
    // TODO: 以下 tilingData 字段基于初始模板的 TilingData 结构。
    //       修改 TilingData 结构后请更新字段名和赋值：
    //         参考 op_kernel/strided_slice_grad_tiling_data.h 中的字段定义
    //         参考 op_host/strided_slice_grad_tiling.cpp 中的 tiling 计算逻辑
    StridedSliceGradTilingData* tilingData = reinterpret_cast<StridedSliceGradTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = size;
    
    // TODO: tilingKey 应与 op_host/strided_slice_grad_tiling.cpp 中 SetTilingKey 设置的值一致
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((strided_slice_grad<1>), numBlocks, shape, begin, end, strides, dy, y, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
    
    AscendC::GmFree(shape);
    AscendC::GmFree(begin);
    AscendC::GmFree(end);
    AscendC::GmFree(strides);
    AscendC::GmFree(dy);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
