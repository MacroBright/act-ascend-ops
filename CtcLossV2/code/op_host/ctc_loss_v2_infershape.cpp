/*!
 * \file ctc_loss_v2_infershape.cpp
 * \brief CtcLossV2 算子形状推导实现
 */

#include <cstdint>
#include <limits>

#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

namespace {

constexpr size_t IDX_LOG_PROBS = 0U;
constexpr size_t IDX_TARGETS = 1U;
constexpr size_t IDX_INPUT_LENGTHS = 2U;
constexpr size_t IDX_TARGET_LENGTHS = 3U;
constexpr size_t OUT_NEG_LOG_LIKELIHOOD = 0U;
constexpr size_t OUT_LOG_ALPHA = 1U;
constexpr size_t ATTR_BLANK = 0U;

constexpr int64_t UNKNOWN_DIM_VAL = -1;
constexpr int64_t UNKNOWN_RANK_VAL = -2;

inline bool IsUnknownRankShape(const gert::Shape* shape)
{
    return (shape->GetDimNum() == 1U) && (shape->GetDim(0) == UNKNOWN_RANK_VAL);
}

inline void SetUnknownRankShape(gert::Shape* shape)
{
    shape->SetDimNum(1U);
    shape->SetDim(0, UNKNOWN_RANK_VAL);
}

inline bool IsHostReadableConstTensor(const gert::Tensor* tensor)
{
    if (tensor == nullptr) {
        return false;
    }
    const auto placement = tensor->GetPlacement();
    if (placement != gert::kOnHost && placement != gert::kFollowing) {
        return false;
    }
    if (tensor->GetAddr() == nullptr) {
        return tensor->GetShapeSize() == 0;
    }
    return true;
}

template <typename IdxT>
bool ReadTargetLengthsStats(
    const gert::Tensor* tgtLenTensor,
    int64_t batchSize,
    int64_t& maxTargetLen,
    int64_t& sumTargetLen)
{
    maxTargetLen = 0;
    sumTargetLen = 0;
    if (batchSize <= 0) {
        return true;
    }
    const auto* data = tgtLenTensor->GetData<IdxT>();
    if (data == nullptr) {
        return false;
    }
    for (int64_t i = 0; i < batchSize; ++i) {
        const int64_t val = static_cast<int64_t>(data[i]);
        if (val < 0) {
            return false;
        }
        if (val > maxTargetLen) {
            maxTargetLen = val;
        }
        if (sumTargetLen > std::numeric_limits<int64_t>::max() - val) {
            return false;
        }
        sumTargetLen += val;
    }
    return true;
}

} // namespace

static ge::graphStatus InferShapeCtcLossV2(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* logProbsShape = context->GetInputShape(IDX_LOG_PROBS);
    const gert::Shape* targetsShape = context->GetInputShape(IDX_TARGETS);
    const gert::Shape* inputLenShape = context->GetInputShape(IDX_INPUT_LENGTHS);
    const gert::Shape* targetLenShape = context->GetInputShape(IDX_TARGET_LENGTHS);
    if (logProbsShape == nullptr || targetsShape == nullptr ||
        inputLenShape == nullptr || targetLenShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "one or more input shapes are null.");
        return ge::GRAPH_FAILED;
    }

    gert::Shape* negLogLikelihoodShape = context->GetOutputShape(OUT_NEG_LOG_LIKELIHOOD);
    gert::Shape* logAlphaShape = context->GetOutputShape(OUT_LOG_ALPHA);
    if (negLogLikelihoodShape == nullptr || logAlphaShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "output shape is null.");
        return ge::GRAPH_FAILED;
    }

    if (IsUnknownRankShape(logProbsShape)) {
        SetUnknownRankShape(negLogLikelihoodShape);
        SetUnknownRankShape(logAlphaShape);
        return ge::GRAPH_SUCCESS;
    }

    const size_t lpRank = logProbsShape->GetDimNum();
    if (lpRank != 3U && lpRank != 2U) {
        OP_LOGE(context->GetNodeName(), "log_probs rank must be 2 or 3, got %zu.", lpRank);
        return ge::GRAPH_FAILED;
    }

    const bool is2DLogProbs = (lpRank == 2U);
    const int64_t timeStep = logProbsShape->GetDim(0);
    const int64_t batchSize = is2DLogProbs ? 1 : logProbsShape->GetDim(1);
    const int64_t numClasses = is2DLogProbs ? logProbsShape->GetDim(1) : logProbsShape->GetDim(2);

    const bool isEmptyBatchOrTime = (timeStep == 0 || batchSize == 0);
    if ((timeStep != UNKNOWN_DIM_VAL && timeStep < 0) ||
        (batchSize != UNKNOWN_DIM_VAL && batchSize < 0) ||
        (numClasses != UNKNOWN_DIM_VAL && (numClasses < 0 || (!isEmptyBatchOrTime && numClasses == 0)))) {
        OP_LOGE(context->GetNodeName(), "invalid log_probs dims: T=%ld, N=%ld, C=%ld.",
                timeStep, batchSize, numClasses);
        return ge::GRAPH_FAILED;
    }

    if (!IsUnknownRankShape(targetsShape)) {
        const size_t tgtRank = targetsShape->GetDimNum();
        if (tgtRank != 1U && tgtRank != 2U) {
            OP_LOGE(context->GetNodeName(), "targets rank must be 1 or 2, got %zu.", tgtRank);
            return ge::GRAPH_FAILED;
        }
        if (tgtRank == 2U && batchSize >= 0 && targetsShape->GetDim(0) >= 0 &&
            targetsShape->GetDim(0) != batchSize) {
            OP_LOGE(context->GetNodeName(), "targets dim0 (%ld) != batchSize (%ld).",
                    targetsShape->GetDim(0), batchSize);
            return ge::GRAPH_FAILED;
        }
    }

    if (!IsUnknownRankShape(inputLenShape)) {
        const size_t inLenRank = inputLenShape->GetDimNum();
        if (inLenRank == 1U) {
            if (batchSize >= 0 && inputLenShape->GetDim(0) >= 0 && inputLenShape->GetDim(0) != batchSize) {
                OP_LOGE(context->GetNodeName(), "input_lengths len (%ld) != batchSize (%ld).",
                        inputLenShape->GetDim(0), batchSize);
                return ge::GRAPH_FAILED;
            }
        } else if (!(inLenRank == 0U && (batchSize == 1 || batchSize == UNKNOWN_DIM_VAL))) {
            OP_LOGE(context->GetNodeName(), "input_lengths must be 1D (or 0D when N=1), got %zuD.", inLenRank);
            return ge::GRAPH_FAILED;
        }
    }

    if (!IsUnknownRankShape(targetLenShape)) {
        const size_t tgtLenRank = targetLenShape->GetDimNum();
        if (tgtLenRank == 1U) {
            if (batchSize >= 0 && targetLenShape->GetDim(0) >= 0 && targetLenShape->GetDim(0) != batchSize) {
                OP_LOGE(context->GetNodeName(), "target_lengths len (%ld) != batchSize (%ld).",
                        targetLenShape->GetDim(0), batchSize);
                return ge::GRAPH_FAILED;
            }
        } else if (!(tgtLenRank == 0U && (batchSize == 1 || batchSize == UNKNOWN_DIM_VAL))) {
            OP_LOGE(context->GetNodeName(), "target_lengths must be 1D (or 0D when N=1), got %zuD.", tgtLenRank);
            return ge::GRAPH_FAILED;
        }
    }

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* blankPtr = attrs->GetInt(ATTR_BLANK);
        if (blankPtr != nullptr) {
            const int64_t blank = *blankPtr;
            if (blank < 0 || (numClasses > 0 && blank >= numClasses)) {
                OP_LOGE(context->GetNodeName(), "blank (%ld) out of range [0, %ld).", blank, numClasses);
                return ge::GRAPH_FAILED;
            }
        }
    }

    if (is2DLogProbs) {
        negLogLikelihoodShape->SetDimNum(0U);
    } else {
        negLogLikelihoodShape->SetDimNum(1U);
        negLogLikelihoodShape->SetDim(0, batchSize);
    }

    int64_t alphaLastDim = UNKNOWN_DIM_VAL;
    const gert::Tensor* tgtLenTensor = context->GetInputTensor(IDX_TARGET_LENGTHS);
    if (batchSize >= 0 && IsHostReadableConstTensor(tgtLenTensor)) {
        int64_t maxTargetLen = 0;
        int64_t sumTargetLen = 0;
        bool readOk = false;
        const ge::DataType lenDtype = tgtLenTensor->GetDataType();
        if (lenDtype == ge::DT_INT32) {
            readOk = ReadTargetLengthsStats<int32_t>(tgtLenTensor, batchSize, maxTargetLen, sumTargetLen);
        } else if (lenDtype == ge::DT_INT64) {
            readOk = ReadTargetLengthsStats<int64_t>(tgtLenTensor, batchSize, maxTargetLen, sumTargetLen);
        }
        if (!readOk) {
            OP_LOGE(context->GetNodeName(), "invalid target_lengths values or dtype.");
            return ge::GRAPH_FAILED;
        }
        if (!IsUnknownRankShape(targetsShape)) {
            if (targetsShape->GetDimNum() == 1U && targetsShape->GetDim(0) >= 0 &&
                targetsShape->GetDim(0) < sumTargetLen) {
                OP_LOGE(context->GetNodeName(), "1D targets len (%ld) < sum(target_lengths) (%ld).",
                        targetsShape->GetDim(0), sumTargetLen);
                return ge::GRAPH_FAILED;
            }
            if (targetsShape->GetDimNum() == 2U && targetsShape->GetDim(1) >= 0 &&
                maxTargetLen > targetsShape->GetDim(1)) {
                OP_LOGE(context->GetNodeName(), "max(target_lengths) (%ld) > targets dim1 (%ld).",
                        maxTargetLen, targetsShape->GetDim(1));
                return ge::GRAPH_FAILED;
            }
        }
        alphaLastDim = 2 * maxTargetLen + 1;
    }

    logAlphaShape->SetDimNum(3U);
    logAlphaShape->SetDim(0, batchSize);
    logAlphaShape->SetDim(1, timeStep);
    logAlphaShape->SetDim(2, alphaLastDim);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeCtcLossV2(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType probDtype = context->GetInputDataType(IDX_LOG_PROBS);
    context->SetOutputDataType(OUT_NEG_LOG_LIKELIHOOD, probDtype);
    context->SetOutputDataType(OUT_LOG_ALPHA, probDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CtcLossV2)
    .InferShape(InferShapeCtcLossV2)
    .InferDataType(InferDataTypeCtcLossV2)
    .InputsDataDependency({IDX_INPUT_LENGTHS, IDX_TARGET_LENGTHS});

} // namespace ops
