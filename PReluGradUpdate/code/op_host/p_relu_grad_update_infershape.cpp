/*!
 * \file p_relu_grad_update_infershape.cpp
 * \brief PReluGradUpdate 算子形状推导实现
 */

#include <algorithm>
#include <cstdint>
#include <limits>

#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

namespace {

constexpr size_t INPUT_IDX_GRADS = 0U;
constexpr size_t INPUT_IDX_FEATURES = 1U;
constexpr size_t INPUT_IDX_WEIGHTS = 2U;

constexpr size_t OUTPUT_IDX_DX = 0U;
constexpr size_t OUTPUT_IDX_UPDATE = 1U;

constexpr size_t MAX_SUPPORTED_RANK = 8U;
constexpr int64_t UNKNOWN_DIM = -1;
constexpr int64_t UNKNOWN_RANK_DIM = -2;

inline bool IsUnknownRankShape(const gert::Shape* shape)
{
    return (shape != nullptr) && (shape->GetDimNum() == 1U) && (shape->GetDim(0) == UNKNOWN_RANK_DIM);
}

inline bool SafeMulInt64(int64_t lhs, int64_t rhs, int64_t& out)
{
    if (lhs == 0 || rhs == 0) {
        out = 0;
        return true;
    }
    if (lhs < 0 || rhs < 0) {
        return false;
    }
    if (lhs > std::numeric_limits<int64_t>::max() / rhs) {
        return false;
    }
    out = lhs * rhs;
    return true;
}

inline bool BroadcastTwoShapes(
    const gert::Shape& lhs,
    const gert::Shape& rhs,
    gert::Shape& out)
{
    const size_t rL = lhs.GetDimNum();
    const size_t rR = rhs.GetDimNum();
    const size_t outRank = std::max(rL, rR);
    if (outRank > MAX_SUPPORTED_RANK) {
        return false;
    }
    out.SetDimNum(outRank);
    for (size_t i = 0U; i < outRank; ++i) {
        const int64_t dL = (i < outRank - rL) ? 1 : lhs.GetDim(i - (outRank - rL));
        const int64_t dR = (i < outRank - rR) ? 1 : rhs.GetDim(i - (outRank - rR));
        if (dL < UNKNOWN_DIM || dR < UNKNOWN_DIM) {
            return false;
        }
        int64_t dOut = UNKNOWN_DIM;
        if (dL == UNKNOWN_DIM || dR == UNKNOWN_DIM) {
            if (dL > 1) {
                dOut = dL;
            } else if (dR > 1) {
                dOut = dR;
            } else {
                dOut = UNKNOWN_DIM;
            }
        } else if (dL == dR) {
            dOut = dL;
        } else if (dL == 1) {
            dOut = dR;
        } else if (dR == 1) {
            dOut = dL;
        } else {
            return false;
        }
        out.SetDim(i, dOut);
    }
    return true;
}

inline bool HasUnknownDim(const gert::Shape& shape)
{
    for (size_t i = 0U; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) < 0) {
            return true;
        }
    }
    return false;
}

inline bool ValidateWeightsShape(const gert::Shape& outShape, const gert::Shape& weightsShape)
{
    if (IsUnknownRankShape(&weightsShape) || HasUnknownDim(outShape) || HasUnknownDim(weightsShape)) {
        return true;
    }

    const size_t wRank = weightsShape.GetDimNum();
    if (wRank > MAX_SUPPORTED_RANK) {
        return false;
    }

    int64_t wNumel = 1;
    for (size_t i = 0U; i < wRank; ++i) {
        if (!SafeMulInt64(wNumel, weightsShape.GetDim(i), wNumel)) {
            return false;
        }
    }

    // Scalar weight ([], [1], [1, 1, ...]) is always valid.
    if (wNumel == 1) {
        return true;
    }

    const size_t outRank = outShape.GetDimNum();
    if (outRank < 2U) {
        return false;
    }
    const int64_t dimC = outShape.GetDim(1U);
    if (wNumel != dimC) {
        return false;
    }

    if (wRank == 1U) {
        return weightsShape.GetDim(0U) == dimC;
    }
    if (wRank == outRank) {
        for (size_t i = 0U; i < wRank; ++i) {
            const int64_t expected = (i == 1U) ? dimC : 1;
            if (weightsShape.GetDim(i) != expected) {
                return false;
            }
        }
        return true;
    }
    if (outRank >= 3U && wRank == outRank - 1U) {
        for (size_t i = 0U; i < wRank; ++i) {
            const int64_t expected = (i == 0U) ? dimC : 1;
            if (weightsShape.GetDim(i) != expected) {
                return false;
            }
        }
        return true;
    }
    return false;
}

} // namespace

static ge::graphStatus InferShapePReluGradUpdate(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* gradsShape = context->GetInputShape(INPUT_IDX_GRADS);
    const gert::Shape* featuresShape = context->GetInputShape(INPUT_IDX_FEATURES);
    const gert::Shape* weightsShape = context->GetInputShape(INPUT_IDX_WEIGHTS);
    gert::Shape* dxShape = context->GetOutputShape(OUTPUT_IDX_DX);
    gert::Shape* updateShape = context->GetOutputShape(OUTPUT_IDX_UPDATE);
    if (gradsShape == nullptr || featuresShape == nullptr || weightsShape == nullptr ||
        dxShape == nullptr || updateShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "PReluGradUpdate InferShape: input or output shape is null.");
        return ge::GRAPH_FAILED;
    }

    if (IsUnknownRankShape(gradsShape)) {
        *dxShape = *gradsShape;
        *updateShape = *gradsShape;
        return ge::GRAPH_SUCCESS;
    }
    if (IsUnknownRankShape(featuresShape)) {
        *dxShape = *featuresShape;
        *updateShape = *featuresShape;
        return ge::GRAPH_SUCCESS;
    }

    gert::Shape outShape;
    if (!BroadcastTwoShapes(*gradsShape, *featuresShape, outShape)) {
        OP_LOGE(context->GetNodeName(), "PReluGradUpdate InferShape: grads and features shapes are not broadcastable.");
        return ge::GRAPH_FAILED;
    }

    if (!ValidateWeightsShape(outShape, *weightsShape)) {
        OP_LOGE(context->GetNodeName(), "PReluGradUpdate InferShape: weights shape is incompatible with output shape.");
        return ge::GRAPH_FAILED;
    }

    *dxShape = outShape;
    *updateShape = outShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(PReluGradUpdate).InferShape(InferShapePReluGradUpdate);

} // namespace ops
