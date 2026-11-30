/*!
 * \file ctc_loss_v2_def.cpp
 * \brief CtcLossV2 算子定义 (Ascend 910B3, CANN 9.0.0)
 */
#include <vector>
#include "register/op_def_registry.h"

namespace ops {

// 覆盖 {DT_FLOAT, DT_FLOAT16, DT_BF16} × {DT_INT32, DT_INT64}^3 全部 24 组 dtype 组合
static const std::vector<ge::DataType> g_ctcLossV2ProbDtypes = {
    ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
    ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
    ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
    ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16
};

static const std::vector<ge::DataType> g_ctcLossV2TargetDtypes = {
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64
};

static const std::vector<ge::DataType> g_ctcLossV2InLenDtypes = {
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64
};

static const std::vector<ge::DataType> g_ctcLossV2TgtLenDtypes = {
    ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64
};

static const std::vector<ge::Format> g_ctcLossV2Formats(24U, ge::FORMAT_ND);

class CtcLossV2 : public OpDef {
public:
    explicit CtcLossV2(const char* name) : OpDef(name)
    {
        this->Input("log_probs")
            .ParamType(REQUIRED)
            .DataType(g_ctcLossV2ProbDtypes)
            .Format(g_ctcLossV2Formats)
            .UnknownShapeFormat(g_ctcLossV2Formats)
            .AutoContiguous();
        this->Input("targets")
            .ParamType(REQUIRED)
            .DataType(g_ctcLossV2TargetDtypes)
            .Format(g_ctcLossV2Formats)
            .UnknownShapeFormat(g_ctcLossV2Formats)
            .AutoContiguous();
        this->Input("input_lengths")
            .ParamType(REQUIRED)
            .DataType(g_ctcLossV2InLenDtypes)
            .Format(g_ctcLossV2Formats)
            .UnknownShapeFormat(g_ctcLossV2Formats)
            .AutoContiguous();
        this->Input("target_lengths")
            .ParamType(REQUIRED)
            .DataType(g_ctcLossV2TgtLenDtypes)
            .Format(g_ctcLossV2Formats)
            .UnknownShapeFormat(g_ctcLossV2Formats)
            .AutoContiguous();
        this->Output("neg_log_likelihood")
            .ParamType(REQUIRED)
            .DataType(g_ctcLossV2ProbDtypes)
            .Format(g_ctcLossV2Formats)
            .UnknownShapeFormat(g_ctcLossV2Formats)
            .AutoContiguous();
        this->Output("log_alpha")
            .ParamType(REQUIRED)
            .DataType(g_ctcLossV2ProbDtypes)
            .Format(g_ctcLossV2Formats)
            .UnknownShapeFormat(g_ctcLossV2Formats)
            .AutoContiguous();
        this->Attr("blank")
            .AttrType(OPTIONAL)
            .Int(0);
        this->Attr("reduction")
            .AttrType(OPTIONAL)
            .String("mean");
        this->Attr("zero_infinity")
            .AttrType(OPTIONAL)
            .Bool(false);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(CtcLossV2);

} // namespace ops
