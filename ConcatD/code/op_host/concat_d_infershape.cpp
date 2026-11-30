/*!
 * \file concat_d_infershape.cpp
 * \brief ConcatD 算子形状推导实现
 *
 * 契约（DESIGN_THOUGHTS.md §2.1）：
 *   1. rank R = 输入 0 的秩，所有输入秩必须相同；
 *   2. concat_dim 先正规化：d = (D + R) % R；
 *   3. 非拼接维必须完全一致，否则 GRAPH_FAILED；
 *   4. 输出 shape = 输入 0 的 shape，仅把第 d 维改为 Σ S_d^(k)。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

constexpr size_t CONCATD_INPUT_IDX = 0;
constexpr size_t CONCATD_ATTR_IDX = 0;
constexpr int64_t CONCATD_MAX_RANK = 8;
constexpr int64_t CONCATD_MAX_INPUTS = 32;

static ge::graphStatus InferShapeConcatD(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // ---- 1. 取 concat_dim 属性 ----
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t* concatDimPtr = attrs->GetAttrPointer<int64_t>(CONCATD_ATTR_IDX);
    if (concatDimPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "concat_dim attr is null.");
        return ge::GRAPH_FAILED;
    }

    // ---- 2. 取动态输入实例数 K ----
    auto computeNodeInfo = context->GetComputeNodeInfo();
    if (computeNodeInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto anchorInfo = computeNodeInfo->GetInputInstanceInfo(CONCATD_INPUT_IDX);
    if (anchorInfo == nullptr) {
        OP_LOGE(context->GetNodeName(), "input instance info is null.");
        return ge::GRAPH_FAILED;
    }
    const int64_t tensorNum = static_cast<int64_t>(anchorInfo->GetInstanceNum());
    if (tensorNum <= 0 || tensorNum > CONCATD_MAX_INPUTS) {
        OP_LOGE(context->GetNodeName(), "dynamic input num is %ld, must be in (0, %ld].", tensorNum, CONCATD_MAX_INPUTS);
        return ge::GRAPH_FAILED;
    }

    // ---- 3. 以输入 0 为基准初始化输出 shape ----
    const gert::Shape* firstShape = context->GetDynamicInputShape(CONCATD_INPUT_IDX, 0);
    if (firstShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "input[0] shape is null.");
        return ge::GRAPH_FAILED;
    }
    gert::Shape* outShape = context->GetOutputShape(0);
    if (outShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "output shape is null.");
        return ge::GRAPH_FAILED;
    }
    *outShape = *firstShape;

    // ---- 4. 正规化拼接轴 ----
    const int64_t rank = static_cast<int64_t>(outShape->GetDimNum());
    if (rank <= 0 || rank > CONCATD_MAX_RANK) {
        OP_LOGE(context->GetNodeName(), "input rank is %ld, must be in [1, %ld].", rank, CONCATD_MAX_RANK);
        return ge::GRAPH_FAILED;
    }
    int64_t axis = *concatDimPtr;
    if (axis < 0) {
        axis += rank;
    }
    if (axis < 0 || axis >= rank) {
        OP_LOGE(context->GetNodeName(), "concat_dim %ld is out of range for rank %ld.", *concatDimPtr, rank);
        return ge::GRAPH_FAILED;
    }

    // ---- 5. 校验非拼接维一致，并累加拼接维 ----
    int64_t concatDimSize = 0;
    for (int64_t k = 0; k < tensorNum; ++k) {
        const gert::Shape* shapeK = context->GetDynamicInputShape(CONCATD_INPUT_IDX, k);
        if (shapeK == nullptr) {
            OP_LOGE(context->GetNodeName(), "input[%ld] shape is null.", k);
            return ge::GRAPH_FAILED;
        }
        if (static_cast<int64_t>(shapeK->GetDimNum()) != rank) {
            OP_LOGE(context->GetNodeName(), "input[%ld] rank %zu != input[0] rank %ld.", k, shapeK->GetDimNum(), rank);
            return ge::GRAPH_FAILED;
        }
        for (int64_t i = 0; i < rank; ++i) {
            if (i == axis) {
                continue;
            }
            const int64_t curDim = shapeK->GetDim(i);
            const int64_t refDim = outShape->GetDim(i);
            if (curDim != refDim) {
                OP_LOGE(context->GetNodeName(), "input[%ld] dim[%ld]=%ld != input[0] dim=%ld (axis=%ld).",
                        k, i, curDim, refDim, axis);
                return ge::GRAPH_FAILED;
            }
        }
        const int64_t axisDim = shapeK->GetDim(axis);
        if (axisDim < 0) {
            // 动态形状：拼接维未知时输出保持未知
            concatDimSize = -1;
        } else if (concatDimSize >= 0) {
            concatDimSize += axisDim;
        }
    }

    outShape->SetDim(axis, concatDimSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConcatD).InferShape(InferShapeConcatD);

} // namespace ops