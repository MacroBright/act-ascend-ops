/*!
 * \file layer_norm_v3_infershape.cpp
 * \brief LayerNormV3 算子形状推导实现
 */

#include <cstdint>

#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

namespace {

constexpr size_t INPUT_IDX_X = 0U;
constexpr size_t INPUT_IDX_GAMMA = 1U;
constexpr size_t INPUT_IDX_BETA = 2U;

constexpr size_t OUTPUT_IDX_Y = 0U;
constexpr size_t OUTPUT_IDX_MEAN = 1U;
constexpr size_t OUTPUT_IDX_RSTD = 2U;

constexpr size_t ATTR_IDX_BEGIN_NORM_AXIS = 0U;
constexpr size_t ATTR_IDX_BEGIN_PARAMS_AXIS = 1U;

constexpr int64_t UNKNOWN_RANK_DIM = -2;

inline bool IsUnknownRankShape(const gert::Shape* shape)
{
    return (shape != nullptr) && (shape->GetDimNum() == 1U) && (shape->GetDim(0) == UNKNOWN_RANK_DIM);
}

inline bool ValidateParamShapeSuffix(
    const gert::Shape* xShape,
    const gert::Shape* paramShape,
    int64_t dNorm,
    int64_t xRank)
{
    if (paramShape == nullptr || IsUnknownRankShape(paramShape)) {
        return true;
    }
    const int64_t pRank = static_cast<int64_t>(paramShape->GetDimNum());
    if (pRank == 0) {
        return true;
    }
    if (pRank > xRank) {
        return false;
    }
    // 1. 标准右对齐 NumPy 广播校验
    bool rightOk = true;
    const int64_t off = xRank - pRank;
    for (int64_t i = 0; i < pRank; ++i) {
        const int64_t xDim = xShape->GetDim(static_cast<size_t>(off + i));
        const int64_t pDim = paramShape->GetDim(static_cast<size_t>(i));
        if (xDim >= 0 && pDim >= 0 && pDim != 1 && pDim != xDim) {
            rightOk = false;
            break;
        }
    }
    if (rightOk) {
        return true;
    }
    // 2. 兼容 reference.py 在 gamma.ndim < len(norm_axes) 时的尾部补 1 广播
    const int64_t normRank = xRank - dNorm;
    if (pRank < normRank) {
        bool leftNormOk = true;
        for (int64_t i = 0; i < pRank; ++i) {
            const int64_t xDim = xShape->GetDim(static_cast<size_t>(dNorm + i));
            const int64_t pDim = paramShape->GetDim(static_cast<size_t>(i));
            if (xDim >= 0 && pDim >= 0 && pDim != 1 && pDim != xDim) {
                leftNormOk = false;
                break;
            }
        }
        if (leftNormOk) {
            return true;
        }
    }
    return false;
}

} // namespace

static ge::graphStatus InferShapeLayerNormV3(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* xShape = context->GetInputShape(INPUT_IDX_X);
    gert::Shape* yShape = context->GetOutputShape(OUTPUT_IDX_Y);
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (xShape == nullptr || yShape == nullptr || attrs == nullptr) {
        OP_LOGE(context->GetNodeName(), "xShape, yShape, or attrs is null.");
        return ge::GRAPH_FAILED;
    }

    gert::Shape* meanShape = context->GetOutputShape(OUTPUT_IDX_MEAN);
    gert::Shape* rstdShape = context->GetOutputShape(OUTPUT_IDX_RSTD);

    // 未知秩透传
    if (IsUnknownRankShape(xShape)) {
        *yShape = *xShape;
        if (meanShape != nullptr) {
            *meanShape = *xShape;
        }
        if (rstdShape != nullptr) {
            *rstdShape = *xShape;
        }
        return ge::GRAPH_SUCCESS;
    }

    const int64_t* beginNormAxisPtr = attrs->GetInt(ATTR_IDX_BEGIN_NORM_AXIS);
    const int64_t* beginParamsAxisPtr = attrs->GetInt(ATTR_IDX_BEGIN_PARAMS_AXIS);
    if (beginNormAxisPtr == nullptr || beginParamsAxisPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "begin_norm_axis or begin_params_axis attr is null.");
        return ge::GRAPH_FAILED;
    }

    const int64_t rawRank = static_cast<int64_t>(xShape->GetDimNum());
    const int64_t effRank = (rawRank == 0) ? 1 : rawRank;

    int64_t dNorm = *beginNormAxisPtr;
    if (dNorm < -effRank || dNorm >= effRank) {
        OP_LOGE(context->GetNodeName(), "begin_norm_axis=%ld out of range [-%ld, %ld).",
                dNorm, effRank, effRank);
        return ge::GRAPH_FAILED;
    }
    if (dNorm < 0) {
        dNorm += effRank;
    }

    int64_t dParam = *beginParamsAxisPtr;
    if (dParam < -effRank || dParam > effRank) {
        OP_LOGE(context->GetNodeName(), "begin_params_axis=%ld out of range [-%ld, %ld].",
                dParam, effRank, effRank);
        return ge::GRAPH_FAILED;
    }
    if (dParam < 0) {
        dParam += effRank;
    }

    // 0 维标量按 EnsureNotScalar 语义兼容
    if (rawRank == 0) {
        *yShape = *xShape;
        if (meanShape != nullptr) {
            *meanShape = *xShape;
        }
        if (rstdShape != nullptr) {
            *rstdShape = *xShape;
        }
        return ge::GRAPH_SUCCESS;
    }

    // 校验 gamma / beta 形状与 x 广播兼容性
    const gert::Shape* gammaShape = context->GetInputShape(INPUT_IDX_GAMMA);
    const gert::Shape* betaShape = context->GetInputShape(INPUT_IDX_BETA);
    if (!ValidateParamShapeSuffix(xShape, gammaShape, dNorm, rawRank)) {
        OP_LOGE(context->GetNodeName(), "gamma shape is not broadcast-compatible with x.");
        return ge::GRAPH_FAILED;
    }
    if (!ValidateParamShapeSuffix(xShape, betaShape, dNorm, rawRank)) {
        OP_LOGE(context->GetNodeName(), "beta shape is not broadcast-compatible with x.");
        return ge::GRAPH_FAILED;
    }

    // 推导 y 形状：与 x 一致
    *yShape = *xShape;

    // 推导 mean / rstd 形状（OPTIONAL，需判空）：norm 轴及之后置 1
    if (meanShape != nullptr) {
        meanShape->SetDimNum(static_cast<size_t>(rawRank));
        for (int64_t i = 0; i < rawRank; ++i) {
            meanShape->SetDim(static_cast<size_t>(i), (i < dNorm) ? xShape->GetDim(static_cast<size_t>(i)) : 1);
        }
    }
    if (rstdShape != nullptr) {
        rstdShape->SetDimNum(static_cast<size_t>(rawRank));
        for (int64_t i = 0; i < rawRank; ++i) {
            rstdShape->SetDim(static_cast<size_t>(i), (i < dNorm) ? xShape->GetDim(static_cast<size_t>(i)) : 1);
        }
    }

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LayerNormV3).InferShape(InferShapeLayerNormV3);

} // namespace ops
