#include "sample_support.h"
#include "aclnn_pad_v3_grad.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace {

struct CaseDesc {
    const char* name;
    std::vector<int64_t> xShape;
    aclDataType xDtype;
    std::vector<int64_t> padShape;
    aclDataType padDtype;
    const char* mode;
    bool paddingsContiguous;
    std::vector<int64_t> yShape;
};

// 与 samples/sample.py 的 CASES 严格一一对应
const std::vector<CaseDesc>& Cases()
{
    static const std::vector<CaseDesc> cases = {
        // ---- Small (0~5) ----
        {"s0_case0_reflect_4d_fp32", {1, 1, 8, 8}, ACL_FLOAT, {4, 2}, ACL_INT32, "reflect", true, {1, 1, 4, 4}},
        {"s1_reflect_2d_fp16", {1, 64}, ACL_FLOAT16, {2, 2}, ACL_INT32, "reflect", true, {1, 56}},
        {"s2_zeropad_3d_bf16", {2, 4, 8}, ACL_BF16, {3, 2}, ACL_INT64, "reflect", true, {2, 4, 8}},
        {"s3_const_3d_fp32", {4, 8, 8}, ACL_FLOAT, {3, 2}, ACL_INT32, "constant", true, {2, 4, 4}},
        {"s4_edge_contig_3d_fp16", {4, 16, 16}, ACL_FLOAT16, {3, 2}, ACL_INT32, "edge", true, {2, 12, 16}},
        {"s5_reflect_n1_2d_fp32", {2, 7}, ACL_FLOAT, {2, 2}, ACL_INT32, "reflect", true, {2, 1}},
        // ---- Medium (6~11) ----
        {"m6_reflect_3d_fp32", {32, 128, 128}, ACL_FLOAT, {3, 2}, ACL_INT32, "reflect", true, {32, 120, 120}},
        {"m7_sym_noncontig_fp16", {16, 64, 256}, ACL_FLOAT16, {6}, ACL_INT64, "symmetric", false, {14, 60, 248}},
        {"m8_circ_3d_bf16", {64, 64, 64}, ACL_BF16, {3, 2}, ACL_INT32, "circular", true, {60, 60, 60}},
        {"m9_edge_unalign_fp16", {512, 33}, ACL_FLOAT16, {2, 2}, ACL_INT32, "edge", true, {510, 25}},
        {"m10_reflect_narrow_fp32", {1024, 15}, ACL_FLOAT, {2, 2}, ACL_INT32, "reflect", true, {1020, 9}},
        {"m11_reflect_contig_fp16", {128, 256, 64}, ACL_FLOAT16, {3, 2}, ACL_INT32, "reflect", true, {120, 240, 64}},
        // ---- Large (12~17) ----
        {"l12_reflect_large_fp32", {64, 128, 1024}, ACL_FLOAT, {3, 2}, ACL_INT32, "reflect", true, {60, 120, 1000}},
        {"l13_edge_wide_fp16", {32, 256, 2048}, ACL_FLOAT16, {3, 2}, ACL_INT32, "edge", true, {32, 256, 2000}},
        {"l14_const_large_fp16", {64, 256, 1024}, ACL_FLOAT16, {3, 2}, ACL_INT32, "constant", true, {60, 240, 1000}},
        {"l15_zeropad_large_bf16", {64, 256, 1024}, ACL_BF16, {3, 2}, ACL_INT32, "reflect", true, {64, 256, 1024}},
        {"l16_huge_lastdim_fp32", {8, 32, 32768}, ACL_FLOAT, {3, 2}, ACL_INT32, "reflect", true, {8, 28, 32000}},
        {"l17_circ_multiperiod_fp32", {4, 16, 64}, ACL_FLOAT, {3, 2}, ACL_INT64, "circular", true, {4, 16, 12}},
    };
    return cases;
}

size_t ElemBytes(aclDataType type)
{
    switch (type) {
        case ACL_FLOAT16:
        case ACL_BF16:
        case ACL_INT16:
        case ACL_UINT16:
            return 2;
        case ACL_FLOAT:
        case ACL_INT32:
        case ACL_UINT32:
            return 4;
        case ACL_INT64:
        case ACL_UINT64:
        case ACL_DOUBLE:
            return 8;
        default:
            return 1;
    }
}

size_t TensorBytes(const std::vector<int64_t>& shape, aclDataType type)
{
    size_t count = 1;
    for (int64_t dim : shape) {
        count *= static_cast<size_t>(dim);
    }
    return count * ElemBytes(type);
}

void RunCase(const CaseDesc& c, const std::string& root, aclrtStream stream)
{
    const std::string caseRoot = root + "/" + c.name;

    Tensor output(c.yShape, c.xDtype, TensorBytes(c.yShape, c.xDtype), "y.bin", false, false, caseRoot);
    Tensor inputX(c.xShape, c.xDtype, TensorBytes(c.xShape, c.xDtype), "x.bin", true, false, caseRoot);
    Tensor inputPad(c.padShape, c.padDtype, TensorBytes(c.padShape, c.padDtype), "paddings.bin", true, false, caseRoot);

    std::string modeStr(c.mode);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    check(aclnnPadV3GradGetWorkspaceSize(
        inputX.tensor,
        inputPad.tensor,
        modeStr.data(),
        c.paddingsContiguous,
        output.tensor,
        &workspaceSize,
        &executor));
    void* workspace = nullptr;
    if (workspaceSize) {
        check(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    check(aclnnPadV3Grad(workspace, workspaceSize, executor, stream));
    check(aclrtSynchronizeStream(stream));
    output.save(caseRoot);
    if (workspace) {
        check(aclrtFree(workspace));
    }
    std::cout << "case " << c.name << " done" << std::endl;
}

} // namespace

int main(int argc, char** argv)
{
    // 查询用例数（不做设备初始化），供 run.sh 逐 case 起独立进程
    if (argc > 3 && std::string(argv[3]) == "-1") {
        std::cout << Cases().size() << std::endl;
        return 0;
    }
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        size_t begin = 0;
        size_t end = Cases().size();
        if (argc > 3) {
            begin = static_cast<size_t>(std::stoul(argv[3]));
            end = std::min(end, begin + 1);
        }
        for (size_t i = begin; i < end; ++i) {
            RunCase(Cases()[i], root, stream);
        }
        check(aclrtDestroyStream(stream));
        check(aclrtResetDevice(device));
        check(aclFinalize());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}
