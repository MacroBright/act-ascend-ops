/*!
 * \file strided_slice_grad_infershape.cpp
 * \brief StridedSliceGrad 算子形状推导实现
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

namespace {

constexpr size_t IN_SHAPE_IDX = 0;
constexpr size_t IN_BEGIN_IDX = 1;
constexpr size_t IN_END_IDX = 2;
constexpr size_t IN_STRIDES_IDX = 3;
constexpr size_t IN_DY_IDX = 4;
constexpr size_t OUT_Y_IDX = 0;

constexpr size_t ATTR_BEGIN_MASK_IDX = 0;
constexpr size_t ATTR_END_MASK_IDX = 1;
constexpr size_t ATTR_ELLIPSIS_MASK_IDX = 2;
constexpr size_t ATTR_NEW_AXIS_MASK_IDX = 3;
constexpr size_t ATTR_SHRINK_AXIS_MASK_IDX = 4;

constexpr int64_t UNKNOWN_DIM_VALUE = -1;
constexpr int64_t UNKNOWN_RANK_VALUE = -2;

inline bool IsUnknownRankShape(const gert::Shape& shape)
{
    return shape.GetDimNum() == 1U && shape.GetDim(0) == UNKNOWN_RANK_VALUE;
}

inline void SetUnknownRankShape(gert::Shape& shape)
{
    shape.SetDimNum(1U);
    shape.SetDim(0, UNKNOWN_RANK_VALUE);
}

inline void SetUnknownDimsShape(int64_t rank, gert::Shape& shape)
{
    shape.SetDimNum(static_cast<size_t>(rank));
    for (int64_t i = 0; i < rank; ++i) {
        shape.SetDim(static_cast<size_t>(i), UNKNOWN_DIM_VALUE);
    }
}

bool TryInferFromConstShape(gert::InferShapeContext* context, gert::Shape* outputShape)
{
    const gert::Tensor* shapeTensor = context->GetInputTensor(IN_SHAPE_IDX);
    if (shapeTensor == nullptr) {
        return false;
    }
    const gert::TensorPlacement placement = shapeTensor->GetPlacement();
    if (placement != gert::kOnHost && placement != gert::kFollowing) {
        return false;
    }

    const gert::Shape& storageShape = shapeTensor->GetStorageShape();
    if (storageShape.GetDimNum() > 1U) {
        return false;
    }

    const int64_t elemNum = shapeTensor->GetShapeSize();
    if (elemNum < 0) {
        return false;
    }
    if (elemNum == 0) {
        outputShape->SetDimNum(0U);
        return true;
    }

    const ge::DataType dtype = shapeTensor->GetDataType();
    if (dtype == ge::DT_INT32) {
        const int32_t* data = shapeTensor->GetData<int32_t>();
        if (data == nullptr) {
            return false;
        }
        for (int64_t i = 0; i < elemNum; ++i) {
            if (data[i] < 0) {
                return false;
            }
        }
        outputShape->SetDimNum(static_cast<size_t>(elemNum));
        for (int64_t i = 0; i < elemNum; ++i) {
            outputShape->SetDim(static_cast<size_t>(i), static_cast<int64_t>(data[i]));
        }
        return true;
    }
    if (dtype == ge::DT_INT64) {
        const int64_t* data = shapeTensor->GetData<int64_t>();
        if (data == nullptr) {
            return false;
        }
        for (int64_t i = 0; i < elemNum; ++i) {
            if (data[i] < 0) {
                return false;
            }
        }
        outputShape->SetDimNum(static_cast<size_t>(elemNum));
        for (int64_t i = 0; i < elemNum; ++i) {
            outputShape->SetDim(static_cast<size_t>(i), data[i]);
        }
        return true;
    }

    return false;
}

} // namespace

static ge::graphStatus InferShapeStridedSliceGrad(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* outputShape = context->GetOutputShape(OUT_Y_IDX);
    if (outputShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "output shape is null.");
        return ge::GRAPH_FAILED;
    }

    // 1. 优先读取编译态 Const shape 张量值（仅限 Host/Following 内存，避免解引用 Device HBM 指针）
    const gert::Tensor* shapeTensor = context->GetInputTensor(IN_SHAPE_IDX);
    if (shapeTensor != nullptr &&
        (shapeTensor->GetPlacement() == gert::kOnHost || shapeTensor->GetPlacement() == gert::kFollowing) &&
        shapeTensor->GetData<void>() != nullptr) {
        const gert::Shape& storageShape = shapeTensor->GetStorageShape();
        if (storageShape.GetDimNum() > 1U) {
            OP_LOGE(context->GetNodeName(), "shape tensor rank %zu > 1.", storageShape.GetDimNum());
            return ge::GRAPH_FAILED;
        }
        if (!TryInferFromConstShape(context, outputShape)) {
            OP_LOGE(context->GetNodeName(), "invalid const shape tensor data or negative dim.");
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    // 2. 动态图分支：依据 shape 输入形状、dy 形状及 mask 属性推导
    const gert::Shape* shapeInputShape = context->GetInputShape(IN_SHAPE_IDX);
    const gert::Shape* dyShape = context->GetInputShape(IN_DY_IDX);
    if (shapeInputShape == nullptr || dyShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "shape or dy input shape is null.");
        return ge::GRAPH_FAILED;
    }

    if (IsUnknownRankShape(*shapeInputShape)) {
        SetUnknownRankShape(*outputShape);
        return ge::GRAPH_SUCCESS;
    }

    if (shapeInputShape->GetDimNum() > 1U) {
        OP_LOGE(context->GetNodeName(), "shape input rank %zu must be <= 1.", shapeInputShape->GetDimNum());
        return ge::GRAPH_FAILED;
    }

    const int64_t outRank = shapeInputShape->IsScalar() ? 1 : shapeInputShape->GetDim(0);
    if (outRank == 0) {
        outputShape->SetDimNum(0U);
        return ge::GRAPH_SUCCESS;
    }
    if (outRank < 0) {
        SetUnknownRankShape(*outputShape);
        return ge::GRAPH_SUCCESS;
    }

    if (IsUnknownRankShape(*dyShape)) {
        SetUnknownDimsShape(outRank, *outputShape);
        return ge::GRAPH_SUCCESS;
    }

    // 全 mask 为 0 且 beginLen < outRank 且 dy 秩等于 outRank 时，保留 dy 尾部已知维度
    bool allMasksZero = true;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const size_t maskIndices[5] = {
            ATTR_BEGIN_MASK_IDX, ATTR_END_MASK_IDX, ATTR_ELLIPSIS_MASK_IDX,
            ATTR_NEW_AXIS_MASK_IDX, ATTR_SHRINK_AXIS_MASK_IDX};
        for (size_t idx : maskIndices) {
            const int64_t* maskPtr = attrs->GetAttrPointer<int64_t>(idx);
            if (maskPtr != nullptr && *maskPtr != 0) {
                allMasksZero = false;
                break;
            }
        }
    }

    int64_t maxSpecLen = -1;
    const size_t specIndices[3] = {IN_BEGIN_IDX, IN_END_IDX, IN_STRIDES_IDX};
    for (size_t idx : specIndices) {
        const gert::Shape* specShape = context->GetInputShape(idx);
        if (specShape == nullptr) {
            OP_LOGE(context->GetNodeName(), "begin/end/strides input shape is null.");
            return ge::GRAPH_FAILED;
        }
        const int64_t len = specShape->IsScalar() ? 1 : specShape->GetDim(0);
        maxSpecLen = std::max(maxSpecLen, len);
    }

    if (allMasksZero && maxSpecLen > 0 && maxSpecLen < outRank &&
        static_cast<int64_t>(dyShape->GetDimNum()) == outRank) {
        *outputShape = *dyShape;
        for (int64_t dim = 0; dim < maxSpecLen; ++dim) {
            outputShape->SetDim(static_cast<size_t>(dim), UNKNOWN_DIM_VALUE);
        }
        return ge::GRAPH_SUCCESS;
    }

    SetUnknownDimsShape(outRank, *outputShape);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(StridedSliceGrad)
    .InferShape(InferShapeStridedSliceGrad)
    .InputsDataDependency({IN_SHAPE_IDX});

} // namespace ops
