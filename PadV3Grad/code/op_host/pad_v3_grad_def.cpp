/*!
 * \file pad_v3_grad_def.cpp
 * \brief PadV3Grad operator definition (Ascend 910B3)
 */
#include "register/op_def_registry.h"

namespace ops {

static const std::vector<ge::Format> g_padV3GradFormat = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
};
static const std::vector<ge::DataType> g_padV3GradValueDtype = {
    ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT,
    ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT
};
static const std::vector<ge::DataType> g_padV3GradPadDtype = {
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32
};

class PadV3Grad : public OpDef {
public:
    explicit PadV3Grad(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(g_padV3GradValueDtype)
            .Format(g_padV3GradFormat)
            .UnknownShapeFormat(g_padV3GradFormat)
            .AutoContiguous();
        this->Input("paddings")
            .ParamType(REQUIRED)
            .DataType(g_padV3GradPadDtype)
            .Format(g_padV3GradFormat)
            .UnknownShapeFormat(g_padV3GradFormat)
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(g_padV3GradValueDtype)
            .Format(g_padV3GradFormat)
            .UnknownShapeFormat(g_padV3GradFormat)
            .AutoContiguous();
        this->Attr("mode")
            .AttrType(OPTIONAL)
            .String("reflect");
        this->Attr("paddings_contiguous")
            .AttrType(OPTIONAL)
            .Bool(true);
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(PadV3Grad);

} // namespace ops
