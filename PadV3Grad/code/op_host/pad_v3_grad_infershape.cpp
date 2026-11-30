/*!
 * \file pad_v3_grad_infershape.cpp
 * \brief PadV3Grad operator InferShape implementation
 */

#include <cstdint>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

namespace {
constexpr size_t INDEX_X = 0U;
constexpr size_t INDEX_PADDINGS = 1U;
constexpr size_t INDEX_Y = 0U;
constexpr size_t ATTR_IDX_PADDINGS_CONTIGUOUS = 1U;
constexpr size_t PADV3GRAD_MAX_RANK = 8U;
constexpr int64_t UNKNOWN_DIM_VAL = -1;
constexpr int64_t UNKNOWN_RANK_VAL = -2;

static inline bool IsUnknownRankShape(const gert::Shape& shape)
{
    return (shape.GetDimNum() == 1U) && (shape.GetDim(0) == UNKNOWN_RANK_VAL);
}

static inline void SetUnknownRankShape(gert::Shape& shape)
{
    shape.SetDimNum(1U);
    shape.SetDim(0, UNKNOWN_RANK_VAL);
}

static inline void SetAllUnknownDimShape(size_t rank, gert::Shape* outShape)
{
    outShape->SetDimNum(rank);
    for (size_t i = 0U; i < rank; ++i) {
        outShape->SetDim(i, UNKNOWN_DIM_VAL);
    }
}

static inline bool IsConstPaddingsTensor(const gert::Tensor* tensor)
{
    if (tensor == nullptr) {
        return false;
    }
    const gert::TensorPlacement placement = tensor->GetPlacement();
    if (placement != gert::kOnHost && placement != gert::kFollowing) {
        return false;
    }
    if (tensor->GetAddr() == nullptr) {
        return tensor->GetShapeSize() == 0;
    }
    return true;
}

template <typename PadT>
static ge::graphStatus ComputePadV3GradOutShape(
    const gert::InferShapeContext* context,
    const gert::Shape* xShape,
    const gert::Tensor* paddingsTensor,
    bool paddingsContiguous,
    gert::Shape* yShape)
{
    const PadT* padData = paddingsTensor->GetData<PadT>();
    if (padData == nullptr) {
        SetAllUnknownDimShape(xShape->GetDimNum(), yShape);
        return ge::GRAPH_SUCCESS;
    }

    const size_t rank = xShape->GetDimNum();
    const int64_t padElems = paddingsTensor->GetShapeSize();
    if (padElems != static_cast<int64_t>(rank * 2U)) {
        OP_LOGE(context->GetNodeName(),
                "paddings element count (%ld) != 2 * rank (%zu).",
                padElems, rank * 2U);
        return ge::GRAPH_FAILED;
    }

    yShape->SetDimNum(rank);
    const size_t idxScale = paddingsContiguous ? 2U : 1U;
    const size_t idxOffset = paddingsContiguous ? 1U : rank;

    for (size_t d = 0U; d < rank; ++d) {
        const int64_t padFront = static_cast<int64_t>(padData[d * idxScale]);
        const int64_t padBack = static_cast<int64_t>(padData[d * idxScale + idxOffset]);
        if (padFront < 0 || padBack < 0) {
            OP_LOGE(context->GetNodeName(),
                    "negative padding at dim %zu: front=%ld, back=%ld.",
                    d, padFront, padBack);
            return ge::GRAPH_FAILED;
        }
        const int64_t inDim = xShape->GetDim(d);
        if (inDim == UNKNOWN_DIM_VAL) {
            yShape->SetDim(d, UNKNOWN_DIM_VAL);
        } else {
            const int64_t outDim = inDim - padFront - padBack;
            if (outDim < 0) {
                OP_LOGE(context->GetNodeName(),
                        "output dim %zu is negative (%ld = %ld - %ld - %ld).",
                        d, outDim, inDim, padFront, padBack);
                return ge::GRAPH_FAILED;
            }
            yShape->SetDim(d, outDim);
        }
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus InferShapePadV3Grad(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* xShape = context->GetInputShape(INDEX_X);
    gert::Shape* yShape = context->GetOutputShape(INDEX_Y);
    if (xShape == nullptr || yShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "xShape or yShape is null.");
        return ge::GRAPH_FAILED;
    }

    if (IsUnknownRankShape(*xShape)) {
        SetUnknownRankShape(*yShape);
        return ge::GRAPH_SUCCESS;
    }

    const size_t rank = xShape->GetDimNum();
    if (rank == 0U || rank > PADV3GRAD_MAX_RANK) {
        OP_LOGE(context->GetNodeName(), "input x rank %zu must be in [1, %zu].", rank, PADV3GRAD_MAX_RANK);
        return ge::GRAPH_FAILED;
    }

    const gert::Tensor* paddingsTensor = context->GetInputTensor(INDEX_PADDINGS);
    if (!IsConstPaddingsTensor(paddingsTensor) || paddingsTensor->GetData<void>() == nullptr) {
        SetAllUnknownDimShape(rank, yShape);
        return ge::GRAPH_SUCCESS;
    }

    bool paddingsContiguous = true;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const bool* contigPtr = attrs->GetBool(ATTR_IDX_PADDINGS_CONTIGUOUS);
        if (contigPtr != nullptr) {
            paddingsContiguous = *contigPtr;
        }
    }

    const ge::DataType padDtype = paddingsTensor->GetDataType();
    if (padDtype == ge::DT_INT32) {
        return ComputePadV3GradOutShape<int32_t>(context, xShape, paddingsTensor, paddingsContiguous, yShape);
    }
    if (padDtype == ge::DT_INT64) {
        return ComputePadV3GradOutShape<int64_t>(context, xShape, paddingsTensor, paddingsContiguous, yShape);
    }

    OP_LOGE(context->GetNodeName(), "unsupported paddings dtype: %d.", static_cast<int>(padDtype));
    return ge::GRAPH_FAILED;
}

IMPL_OP_INFERSHAPE(PadV3Grad)
    .InferShape(InferShapePadV3Grad)
    .InputsDataDependency({INDEX_PADDINGS});

} // namespace ops
