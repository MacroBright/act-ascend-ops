#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "strided_slice_grad_tiling_data.h"

namespace StridedSliceGradUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "StridedSliceGrad";

struct StridedSliceGradTestParam {
    std::string caseName;
    std::initializer_list<int64_t> shapeShape;
    ge::DataType shapeDtype;
    ge::Format shapeFormat;
    std::initializer_list<int64_t> beginShape;
    ge::DataType beginDtype;
    ge::Format beginFormat;
    std::initializer_list<int64_t> endShape;
    ge::DataType endDtype;
    ge::Format endFormat;
    std::initializer_list<int64_t> stridesShape;
    ge::DataType stridesDtype;
    ge::Format stridesFormat;
    std::initializer_list<int64_t> dyShape;
    ge::DataType dyDtype;
    ge::Format dyFormat;
    std::initializer_list<int64_t> yShape;
    ge::DataType yDtype;
    ge::Format yFormat;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

// TODO: 以下期望值基于初始模板实现，修改 tiling 逻辑后请更新：
//   expectTilingKey:  参考 op_kernel/strided_slice_grad_tiling_key.h 和 op_host/strided_slice_grad_tiling.cpp 中 tilingKey 的逻辑
//   expectTilingData: 参考 op_host/strided_slice_grad_tiling.cpp 中 TilingData 各字段的赋值
//   expectWorkspaces: 参考 op_host/strided_slice_grad_tiling.cpp 中 GetWorkspaceSize 的逻辑
static StridedSliceGradTestParam testCases[] = {
    {"strided_slice_grad_0", {4}, ge::DT_INT32, ge::FORMAT_ND, {4}, ge::DT_INT32, ge::FORMAT_ND, {4}, ge::DT_INT32, ge::FORMAT_ND, {4}, ge::DT_INT32, ge::FORMAT_ND, {2, 3, 5, 6}, ge::DT_FLOAT, ge::FORMAT_ND, {2, 4, 5, 6}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 1UL, "0 1 0 ", {0}, 64, 262144, 4096},
};

class StridedSliceGradTilingTest : public testing::TestWithParam<StridedSliceGradTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "StridedSliceGradTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "StridedSliceGradTilingTest TearDown." << std::endl;
    }
};

struct StridedSliceGradCompileInfo {} compileInfo;

static void TestOneParamCase(const StridedSliceGradTestParam &param)
{
    gert::StorageShape shapeShape = {param.shapeShape, param.shapeShape};
    gert::StorageShape beginShape = {param.beginShape, param.beginShape};
    gert::StorageShape endShape = {param.endShape, param.endShape};
    gert::StorageShape stridesShape = {param.stridesShape, param.stridesShape};
    gert::StorageShape dyShape = {param.dyShape, param.dyShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{shapeShape, param.shapeDtype, param.shapeFormat},
        {beginShape, param.beginDtype, param.beginFormat},
        {endShape, param.endDtype, param.endFormat},
        {stridesShape, param.stridesDtype, param.stridesFormat},
        {dyShape, param.dyDtype, param.dyFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("begin_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(0)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("end_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(0)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("ellipsis_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(0)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("new_axis_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(0)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("shrink_axis_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(0)));
    gert::TilingContextPara tilingContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_,
        attrs_,
        &compileInfo,
        param.maxAIVNum,
        param.ubSize,
        param.tilingDataMaxSize);
    ExecuteTestCase(tilingContextPara, param.status, param.expectTilingKey,
                    param.expectTilingData, param.expectWorkspaces);
}

TEST_P(StridedSliceGradTilingTest, tiling_test)
{
    const StridedSliceGradTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    StridedSliceGradTilingTests,
    StridedSliceGradTilingTest,
    testing::ValuesIn(testCases));

}
