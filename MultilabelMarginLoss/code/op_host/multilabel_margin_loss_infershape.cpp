/*!
 * \file multilabel_margin_loss_infershape.cpp
 * \brief MultilabelMarginLoss 算子形状推导实现
 */

#include <cstdint>
#include <cstring>

#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

namespace {

constexpr size_t INPUT_IDX_X = 0U;
constexpr size_t INPUT_IDX_TARGET = 1U;
constexpr size_t OUTPUT_IDX_Y = 0U;
constexpr size_t OUTPUT_IDX_IS_TARGET = 1U;
constexpr size_t ATTR_IDX_REDUCTION = 0U;

constexpr int64_t UNKNOWN_DIM_VAL = -1;
constexpr int64_t UNKNOWN_RANK_VAL = -2;

inline bool IsUnknownRankShape(const gert::Shape* shape)
{
    return (shape != nullptr) && (shape->GetDimNum() == 1U) && (shape->GetDim(0) == UNKNOWN_RANK_VAL);
}

inline void SetUnknownRankShape(gert::Shape* shape)
{
    shape->SetDimNum(1U);
    shape->SetDim(0, UNKNOWN_RANK_VAL);
}

inline bool CheckDimCompatible(int64_t lhs, int64_t rhs)
{
    if (lhs < UNKNOWN_DIM_VAL || rhs < UNKNOWN_DIM_VAL) {
        return false;
    }
    if (lhs == UNKNOWN_DIM_VAL || rhs == UNKNOWN_DIM_VAL) {
        return true;
    }
    return lhs == rhs;
}

} // namespace

static ge::graphStatus InferShapeMultilabelMarginLoss(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* xShape = context->GetInputShape(INPUT_IDX_X);
    const gert::Shape* targetShape = context->GetInputShape(INPUT_IDX_TARGET);
    gert::Shape* yShape = context->GetOutputShape(OUTPUT_IDX_Y);
    gert::Shape* isTargetShape = context->GetOutputShape(OUTPUT_IDX_IS_TARGET);
    if (xShape == nullptr || targetShape == nullptr || yShape == nullptr || isTargetShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "input or output shape pointer is null.");
        return ge::GRAPH_FAILED;
    }

    // 读取并校验 OPTIONAL 属性 reduction（缺省为 "mean"）
    const char* reductionStr = "mean";
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const char* attrStr = attrs->GetStr(ATTR_IDX_REDUCTION);
        if (attrStr != nullptr) {
            reductionStr = attrStr;
        }
    }

    const bool isNone = (std::strcmp(reductionStr, "none") == 0);
    const bool isMean = (std::strcmp(reductionStr, "mean") == 0);
    const bool isSum = (std::strcmp(reductionStr, "sum") == 0);
    if (!isNone && !isMean && !isSum) {
        OP_LOGE(context->GetNodeName(), "invalid reduction attr: %s.", reductionStr);
        return ge::GRAPH_FAILED;
    }

    // 处理未知秩动态图透传
    if (IsUnknownRankShape(xShape) || IsUnknownRankShape(targetShape)) {
        SetUnknownRankShape(isTargetShape);
        if (isNone) {
            SetUnknownRankShape(yShape);
        } else {
            yShape->SetDimNum(1U);
            yShape->SetDim(0, 1);
        }
        return ge::GRAPH_SUCCESS;
    }

    const size_t xRank = xShape->GetDimNum();
    const size_t targetRank = targetShape->GetDimNum();
    if ((xRank != 1U && xRank != 2U) || (targetRank != xRank)) {
        OP_LOGE(context->GetNodeName(), "invalid ranks: x=%zu, target=%zu (expect 1D or 2D with same rank).",
                xRank, targetRank);
        return ge::GRAPH_FAILED;
    }

    // 校验各维度合法性与一致性；类别数 C 不能为 0
    if (xRank == 1U) {
        const int64_t cDim = xShape->GetDim(0);
        const int64_t kDim = targetShape->GetDim(0);
        if (!CheckDimCompatible(cDim, kDim)) {
            OP_LOGE(context->GetNodeName(), "incompatible 1D shapes: x=[%ld], target=[%ld].", cDim, kDim);
            return ge::GRAPH_FAILED;
        }
        if (cDim == 0 || kDim == 0) {
            OP_LOGE(context->GetNodeName(), "class dim C must be > 0, got x=[%ld], target=[%ld].", cDim, kDim);
            return ge::GRAPH_FAILED;
        }
    } else {
        const int64_t xN = xShape->GetDim(0);
        const int64_t xC = xShape->GetDim(1);
        const int64_t tN = targetShape->GetDim(0);
        const int64_t tK = targetShape->GetDim(1);
        if (!CheckDimCompatible(xN, tN) || !CheckDimCompatible(xC, tK)) {
            OP_LOGE(context->GetNodeName(), "incompatible 2D shapes: x=[%ld,%ld], target=[%ld,%ld].",
                    xN, xC, tN, tK);
            return ge::GRAPH_FAILED;
        }
        if (xC == 0 || tK == 0) {
            OP_LOGE(context->GetNodeName(), "class dim C must be > 0, got xC=%ld, tK=%ld.", xC, tK);
            return ge::GRAPH_FAILED;
        }
    }

    // is_target 形状恒与 x 一致
    *isTargetShape = *xShape;

    // y 形状：none + 2D -> {N}；其余（mean / sum / none + 1D）-> {1}
    yShape->SetDimNum(1U);
    if (isNone && xRank == 2U) {
        yShape->SetDim(0, xShape->GetDim(0));
    } else {
        yShape->SetDim(0, 1);
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMultilabelMarginLoss(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // y 数据类型跟随输入 x，is_target 恒为 DT_INT32
    context->SetOutputDataType(OUTPUT_IDX_Y, context->GetInputDataType(INPUT_IDX_X));
    context->SetOutputDataType(OUTPUT_IDX_IS_TARGET, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MultilabelMarginLoss)
    .InferShape(InferShapeMultilabelMarginLoss)
    .InferDataType(InferDataTypeMultilabelMarginLoss);

} // namespace ops
