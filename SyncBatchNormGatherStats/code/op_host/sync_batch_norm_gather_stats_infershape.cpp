/*!
 * \file sync_batch_norm_gather_stats_infershape.cpp
 * \brief SyncBatchNormGatherStats 算子形状推导实现
 */

#include <cstdint>

#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

namespace {

constexpr int64_t UNKNOWN_DIM_VAL = -1;
constexpr int64_t UNKNOWN_RANK_VAL = -2;

inline bool IsUnknownRankShape(const gert::Shape* shape)
{
    return (shape->GetDimNum() == 1U) && (shape->GetDim(0) == UNKNOWN_RANK_VAL);
}

inline bool MergeConsistentDim(int64_t dimVal, int64_t& mergedDim)
{
    if (dimVal == UNKNOWN_DIM_VAL) {
        return true;
    }
    if (dimVal < 0) {
        return false;
    }
    if (mergedDim == UNKNOWN_DIM_VAL) {
        mergedDim = dimVal;
        return true;
    }
    return mergedDim == dimVal;
}

} // namespace

static ge::graphStatus InferShapeSyncBatchNormGatherStats(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* sumShape = context->GetInputShape(0);
    const gert::Shape* sqSumShape = context->GetInputShape(1);
    const gert::Shape* countShape = context->GetInputShape(2);
    const gert::Shape* meanShape = context->GetInputShape(3);
    const gert::Shape* varShape = context->GetInputShape(4);
    if (sumShape == nullptr || sqSumShape == nullptr || countShape == nullptr ||
        meanShape == nullptr || varShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "one or more input shapes are null.");
        return ge::GRAPH_FAILED;
    }

    gert::Shape* outShapes[4] = {
        context->GetOutputShape(0),
        context->GetOutputShape(1),
        context->GetOutputShape(2),
        context->GetOutputShape(3),
    };
    for (size_t i = 0; i < 4; ++i) {
        if (outShapes[i] == nullptr) {
            OP_LOGE(context->GetNodeName(), "output[%zu] shape is null.", i);
            return ge::GRAPH_FAILED;
        }
    }

    // 处理 UnknownRank 动态图推导
    if (IsUnknownRankShape(sumShape) || IsUnknownRankShape(sqSumShape) ||
        IsUnknownRankShape(countShape) || IsUnknownRankShape(meanShape) ||
        IsUnknownRankShape(varShape)) {
        int64_t cOut = UNKNOWN_DIM_VAL;
        if (!IsUnknownRankShape(meanShape) && meanShape->GetDimNum() == 1U && meanShape->GetDim(0) >= 0) {
            cOut = meanShape->GetDim(0);
        } else if (!IsUnknownRankShape(varShape) && varShape->GetDimNum() == 1U && varShape->GetDim(0) >= 0) {
            cOut = varShape->GetDim(0);
        }
        for (size_t i = 0; i < 4; ++i) {
            outShapes[i]->SetDimNum(1);
            outShapes[i]->SetDim(0, cOut);
        }
        return ge::GRAPH_SUCCESS;
    }

    // 秩严格校验: total_sum/total_square_sum 为 2D [N, C], sample_count 为 1D [N], mean/variance 为 1D [C]
    if (sumShape->GetDimNum() != 2U || sqSumShape->GetDimNum() != 2U ||
        countShape->GetDimNum() != 1U || meanShape->GetDimNum() != 1U || varShape->GetDimNum() != 1U) {
        OP_LOGE(context->GetNodeName(),
                "invalid input ranks: sum=%zu, sq_sum=%zu, count=%zu, mean=%zu, var=%zu.",
                sumShape->GetDimNum(), sqSumShape->GetDimNum(), countShape->GetDimNum(),
                meanShape->GetDimNum(), varShape->GetDimNum());
        return ge::GRAPH_FAILED;
    }

    // N 维一致性校验 (允许动态维 -1)
    int64_t nMerged = UNKNOWN_DIM_VAL;
    if (!MergeConsistentDim(sumShape->GetDim(0), nMerged) ||
        !MergeConsistentDim(sqSumShape->GetDim(0), nMerged) ||
        !MergeConsistentDim(countShape->GetDim(0), nMerged)) {
        OP_LOGE(context->GetNodeName(),
                "inconsistent N dim: sum[0]=%ld, sq_sum[0]=%ld, count[0]=%ld.",
                sumShape->GetDim(0), sqSumShape->GetDim(0), countShape->GetDim(0));
        return ge::GRAPH_FAILED;
    }

    // C 维一致性校验 (允许动态维 -1)
    int64_t cMerged = UNKNOWN_DIM_VAL;
    if (!MergeConsistentDim(sumShape->GetDim(1), cMerged) ||
        !MergeConsistentDim(sqSumShape->GetDim(1), cMerged) ||
        !MergeConsistentDim(meanShape->GetDim(0), cMerged) ||
        !MergeConsistentDim(varShape->GetDim(0), cMerged)) {
        OP_LOGE(context->GetNodeName(),
                "inconsistent C dim: sum[1]=%ld, sq_sum[1]=%ld, mean[0]=%ld, var[0]=%ld.",
                sumShape->GetDim(1), sqSumShape->GetDim(1), meanShape->GetDim(0), varShape->GetDim(0));
        return ge::GRAPH_FAILED;
    }

    // 全部 4 个输出均为 1D [C]
    for (size_t i = 0; i < 4; ++i) {
        outShapes[i]->SetDimNum(1);
        outShapes[i]->SetDim(0, cMerged);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SyncBatchNormGatherStats).InferShape(InferShapeSyncBatchNormGatherStats);

} // namespace ops
