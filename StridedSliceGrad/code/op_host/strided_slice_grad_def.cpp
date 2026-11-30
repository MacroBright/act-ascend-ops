/*!
 * \file strided_slice_grad_def.cpp
 * \brief StridedSliceGrad 算子定义（保留 aclTensor* ABI，扩展全量基础数据类型）
 */
#include <vector>
#include "register/op_def_registry.h"

namespace ops {

namespace {

inline ge::DataType BinGroupValDtype(ge::DataType dt)
{
    switch (dt) {
        case ge::DT_INT8:
        case ge::DT_UINT8:
        case ge::DT_BOOL:
            return ge::DT_INT8;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            return ge::DT_FLOAT16;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
        case ge::DT_COMPLEX32:
            return ge::DT_FLOAT;
        default:
            return ge::DT_INT64;
    }
}

} // namespace

class StridedSliceGrad : public OpDef {
public:
    explicit StridedSliceGrad(const char* name) : OpDef(name)
    {
        // 严禁对 shape/begin/end/strides 添加 ValueDepend，以保持 aclTensor* C API 签名
        // 支持 15 种 dy/y 类型 × 16 组 {INT32,INT64}^4 独立混用索引 = 240 组；
        // 通过 DataTypeForBinQuery 折叠为仅 4 个按位宽特化的二进制 .o (1B/2B/4B/8B)，大幅压缩编译耗时
        const std::vector<ge::DataType> kIdxTypes = {ge::DT_INT32, ge::DT_INT64};
        const std::vector<ge::DataType> kValTypes = {
            ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16,
            ge::DT_INT32, ge::DT_INT64, ge::DT_INT8, ge::DT_UINT8, ge::DT_BOOL,
            ge::DT_INT16, ge::DT_UINT16, ge::DT_UINT32, ge::DT_UINT64, ge::DT_DOUBLE,
            ge::DT_COMPLEX32, ge::DT_COMPLEX64
        };
        const size_t totalCombos = 16U * kValTypes.size();
        std::vector<ge::DataType> shapeDtypes;
        std::vector<ge::DataType> beginDtypes;
        std::vector<ge::DataType> endDtypes;
        std::vector<ge::DataType> stridesDtypes;
        std::vector<ge::DataType> valueDtypes;
        std::vector<ge::DataType> binValDtypes;
        shapeDtypes.reserve(totalCombos);
        beginDtypes.reserve(totalCombos);
        endDtypes.reserve(totalCombos);
        stridesDtypes.reserve(totalCombos);
        valueDtypes.reserve(totalCombos);
        binValDtypes.reserve(totalCombos);
        for (ge::DataType sDt : kIdxTypes) {
            for (ge::DataType bDt : kIdxTypes) {
                for (ge::DataType eDt : kIdxTypes) {
                    for (ge::DataType stDt : kIdxTypes) {
                        for (ge::DataType vDt : kValTypes) {
                            shapeDtypes.push_back(sDt);
                            beginDtypes.push_back(bDt);
                            endDtypes.push_back(eDt);
                            stridesDtypes.push_back(stDt);
                            valueDtypes.push_back(vDt);
                            binValDtypes.push_back(BinGroupValDtype(vDt));
                        }
                    }
                }
            }
        }
        const std::vector<ge::DataType> binIdxDtypes(totalCombos, ge::DT_INT32);
        const std::vector<ge::Format> ndFormats(totalCombos, ge::FORMAT_ND);

        this->Input("shape")
            .ParamType(REQUIRED)
            .DataType(shapeDtypes)
            .DataTypeForBinQuery(binIdxDtypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Input("begin")
            .ParamType(REQUIRED)
            .DataType(beginDtypes)
            .DataTypeForBinQuery(binIdxDtypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Input("end")
            .ParamType(REQUIRED)
            .DataType(endDtypes)
            .DataTypeForBinQuery(binIdxDtypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Input("strides")
            .ParamType(REQUIRED)
            .DataType(stridesDtypes)
            .DataTypeForBinQuery(binIdxDtypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Input("dy")
            .ParamType(REQUIRED)
            .DataType(valueDtypes)
            .DataTypeForBinQuery(binValDtypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(valueDtypes)
            .DataTypeForBinQuery(binValDtypes)
            .Format(ndFormats)
            .UnknownShapeFormat(ndFormats)
            .AutoContiguous();
        this->Attr("begin_mask")
            .AttrType(OPTIONAL)
            .Int(0);
        this->Attr("end_mask")
            .AttrType(OPTIONAL)
            .Int(0);
        this->Attr("ellipsis_mask")
            .AttrType(OPTIONAL)
            .Int(0);
        this->Attr("new_axis_mask")
            .AttrType(OPTIONAL)
            .Int(0);
        this->Attr("shrink_axis_mask")
            .AttrType(OPTIONAL)
            .Int(0);
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(StridedSliceGrad);
} // namespace ops
