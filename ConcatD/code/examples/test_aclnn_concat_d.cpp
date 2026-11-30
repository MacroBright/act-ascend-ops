#include "sample_support.h"
#include "aclnn_concat_d.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace {

struct CaseDesc {
    const char* name;
    std::vector<std::vector<int64_t>> inputs;
    aclDataType dtype;
    int64_t concatDim;
    std::vector<int64_t> outShape;
};

// 与 samples/sample.py 的 CASES 严格一一对应
const std::vector<CaseDesc>& Cases()
{
    static const std::vector<CaseDesc> cases = {
        {"d0_1d_fp32", {{3}, {5}}, ACL_FLOAT, 0, {8}},
        {"d1_2d_fp32", {{2, 3}, {2, 5}}, ACL_FLOAT, 1, {2, 8}},
        {"d2_3d_fp32", {{2, 3, 4}, {2, 3, 6}}, ACL_FLOAT, 2, {2, 3, 10}},
        {"d1_neg_axis_fp16", {{4, 2}, {4, 6}}, ACL_FLOAT16, -1, {4, 8}},
        {"d1_k3_int8", {{2, 4}, {2, 6}, {2, 8}}, ACL_INT8, 1, {2, 18}},
        {"d1_int64", {{3, 7}, {3, 9}}, ACL_INT64, 1, {3, 16}},
        {"d0_large_fp32", {{4096}, {8192}}, ACL_FLOAT, 0, {12288}},
        // ---- 泛化边界 ----
        {"k1_fp32", {{7}}, ACL_FLOAT, 0, {7}},
        {"d0_k4_fp32", {{2}, {3}, {4}, {5}}, ACL_FLOAT, 0, {14}},
        {"d0_empty_axis_fp32", {{0}, {5}}, ACL_FLOAT, 0, {5}},
        {"d1_empty_row_fp32", {{2, 0}, {2, 3}}, ACL_FLOAT, 1, {2, 3}},
        {"d1_zero_outer_fp32", {{0, 3}, {0, 5}}, ACL_FLOAT, 1, {0, 8}},
        {"d3_rank4_fp32", {{2, 2, 2, 3}, {2, 2, 2, 5}}, ACL_FLOAT, 3, {2, 2, 2, 8}},
        // ---- 其余 dtype ----
        {"d1_bf16", {{2, 3}, {2, 5}}, ACL_BF16, 1, {2, 8}},
        {"d1_int16", {{2, 3}, {2, 5}}, ACL_INT16, 1, {2, 8}},
        {"d1_uint8", {{2, 3}, {2, 5}}, ACL_UINT8, 1, {2, 8}},
        {"d1_uint16", {{2, 3}, {2, 5}}, ACL_UINT16, 1, {2, 8}},
        {"d1_uint32", {{2, 3}, {2, 5}}, ACL_UINT32, 1, {2, 8}},
        {"d1_uint64", {{2, 3}, {2, 5}}, ACL_UINT64, 1, {2, 8}},
        {"d1_int32", {{2, 3}, {2, 5}}, ACL_INT32, 1, {2, 8}},
        {"d7_rank8_fp32", {{1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 3}}, ACL_FLOAT, 7,
         {1, 1, 1, 1, 1, 1, 1, 5}},
        // ---- 大张量稳态带宽测试点 ----
        {"8MB_d0_fp32", {{1048576}, {1048576}}, ACL_FLOAT, 0, {2097152}},
        {"16MB_d1_fp32", {{1024, 2048}, {1024, 2048}}, ACL_FLOAT, 1, {1024, 4096}},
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

    // 先建输出：实测发现 aclCreateTensor 的描述符内部缓冲会被后续创建复用，
    // 若最后创建输出，会把首输入的 view shape 覆盖成输出 shape。
    Tensor output(c.outShape, c.dtype, TensorBytes(c.outShape, c.dtype), "output_data.bin", false, false,
                  caseRoot);

    std::vector<std::unique_ptr<Tensor>> inputs;
    std::vector<aclTensor*> tensors;
    inputs.reserve(c.inputs.size());
    tensors.reserve(c.inputs.size());
    for (size_t i = 0; i < c.inputs.size(); ++i) {
        const std::string file = "input_values_" + std::to_string(i) + ".bin";
        auto tensor = std::make_unique<Tensor>(c.inputs[i], c.dtype, TensorBytes(c.inputs[i], c.dtype),
                                               file.c_str(), true, false, caseRoot);
        tensors.push_back(tensor->tensor);
        inputs.push_back(std::move(tensor));
    }

    TensorList inputList(tensors);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    check(aclnnConcatDGetWorkspaceSize(inputList.list, c.concatDim, output.tensor, &workspaceSize, &executor));
    void* workspace = nullptr;
    if (workspaceSize) {
        check(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    check(aclnnConcatD(workspace, workspaceSize, executor, stream));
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
        if (argc > 3) { // 可选第 3 参：只跑指定 case 索引，便于单点定位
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