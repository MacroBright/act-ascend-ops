/*!
 * \file quant_update_scatter_infershape.cpp
 * \brief QuantUpdateScatter 算子形状推导实现
 */

#include <cstdint>

#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

namespace {

constexpr size_t INPUT_IDX_VAR = 0U;
constexpr size_t INPUT_IDX_INDICES = 1U;
constexpr size_t INPUT_IDX_UPDATES = 2U;
constexpr size_t INPUT_IDX_QUANT_SCALES = 3U;
constexpr size_t OUTPUT_IDX_VAR_OUT = 0U;

constexpr int64_t UNKNOWN_RANK_DIM = -2;
constexpr size_t MIN_VAR_RANK = 3U;
constexpr size_t MAX_VAR_RANK = 8U;

inline bool IsUnknownRankShape(const gert::Shape* shape)
{
    return (shape != nullptr) && (shape->GetDimNum() == 1U) && (shape->GetDim(0) == UNKNOWN_RANK_DIM);
}

} // namespace

static ge::graphStatus InferShapeQuantUpdateScatter(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* varShape = context->GetInputShape(INPUT_IDX_VAR);
    const gert::Shape* indicesShape = context->GetInputShape(INPUT_IDX_INDICES);
    const gert::Shape* updatesShape = context->GetInputShape(INPUT_IDX_UPDATES);
    const gert::Shape* scalesShape = context->GetInputShape(INPUT_IDX_QUANT_SCALES);
    gert::Shape* outputShape = context->GetOutputShape(OUTPUT_IDX_VAR_OUT);

    if (varShape == nullptr || indicesShape == nullptr || updatesShape == nullptr ||
        scalesShape == nullptr || outputShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "Required input/output shape is null.");
        return ge::GRAPH_FAILED;
    }

    if (IsUnknownRankShape(varShape)) {
        *outputShape = *varShape;
        return ge::GRAPH_SUCCESS;
    }

    const size_t varRank = varShape->GetDimNum();
    if (varRank < MIN_VAR_RANK || varRank > MAX_VAR_RANK) {
        OP_LOGE(context->GetNodeName(), "var rank %zu out of supported range [%zu, %zu].",
                varRank, MIN_VAR_RANK, MAX_VAR_RANK);
        return ge::GRAPH_FAILED;
    }

    if (!IsUnknownRankShape(updatesShape) && updatesShape->GetDimNum() != varRank) {
        OP_LOGE(context->GetNodeName(), "updates rank %zu != var rank %zu.",
                updatesShape->GetDimNum(), varRank);
        return ge::GRAPH_FAILED;
    }

    if (!IsUnknownRankShape(indicesShape)) {
        const size_t idxRank = indicesShape->GetDimNum();
        if (idxRank != 1U && idxRank != 2U) {
            OP_LOGE(context->GetNodeName(), "indices rank %zu must be 1 or 2.", idxRank);
            return ge::GRAPH_FAILED;
        }
        if (idxRank == 2U) {
            const int64_t idxDim1 = indicesShape->GetDim(1);
            if (idxDim1 >= 0 && idxDim1 != 2) {
                OP_LOGE(context->GetNodeName(), "2D indices dim1=%ld must be 2.", idxDim1);
                return ge::GRAPH_FAILED;
            }
        }
    }

    *outputShape = *varShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(QuantUpdateScatter).InferShape(InferShapeQuantUpdateScatter);

} // namespace ops
