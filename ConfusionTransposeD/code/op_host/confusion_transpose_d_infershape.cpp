/*!
 * \file confusion_transpose_d_infershape.cpp
 * \brief ConfusionTransposeD 算子形状推导实现
 */

#include <cstdint>
#include <limits>
#include <vector>

#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

namespace {

constexpr size_t ATTR_IDX_PERM = 0;
constexpr size_t ATTR_IDX_SHAPE = 1;
constexpr size_t ATTR_IDX_TRANSPOSE_FIRST = 2;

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

} // namespace

static ge::graphStatus InferShapeConfusionTransposeD(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* inputShape = context->GetInputShape(0);
    gert::Shape* outputShape = context->GetOutputShape(0);
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (inputShape == nullptr || outputShape == nullptr || attrs == nullptr) {
        OP_LOGE(context->GetNodeName(), "inputShape, outputShape, or attrs is null.");
        return ge::GRAPH_FAILED;
    }

    auto permAttr = attrs->GetListInt(ATTR_IDX_PERM);
    auto shapeAttr = attrs->GetListInt(ATTR_IDX_SHAPE);
    auto transposeFirstPtr = attrs->GetBool(ATTR_IDX_TRANSPOSE_FIRST);
    if (permAttr == nullptr || shapeAttr == nullptr || transposeFirstPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "perm, shape, or transpose_first attr is null.");
        return ge::GRAPH_FAILED;
    }

    const bool transposeFirst = *transposeFirstPtr;
    const size_t inRank = inputShape->GetDimNum();
    const size_t permRank = permAttr->GetSize();
    const size_t shapeRank = shapeAttr->GetSize();
    const int64_t* permData = permAttr->GetData();
    const int64_t* shapeData = shapeAttr->GetData();

    if ((permRank > 0 && permData == nullptr) || (shapeRank > 0 && shapeData == nullptr)) {
        OP_LOGE(context->GetNodeName(), "permData or shapeData is null for non-empty attr.");
        return ge::GRAPH_FAILED;
    }

    // 1. 统计输入总元素数（支持 0 维标量 totalNum=1 与零尺寸维 totalNum=0）
    bool hasUnknownInputDim = false;
    int64_t totalNum = 1;
    for (size_t i = 0; i < inRank; ++i) {
        const int64_t d = inputShape->GetDim(i);
        if (d < 0) {
            hasUnknownInputDim = true;
            break;
        }
        if (!SafeMulInt64(totalNum, d, totalNum)) {
            OP_LOGE(context->GetNodeName(), "input element count overflow at dim %zu.", i);
            return ge::GRAPH_FAILED;
        }
    }

    // 2. 解析并推导 shape 属性（允许至多一个 -1）
    std::vector<int64_t> resolvedShape(shapeRank, 0);
    int64_t inferIdx = -1;
    int64_t knownProd = 1;
    for (size_t i = 0; i < shapeRank; ++i) {
        const int64_t s = shapeData[i];
        if (s < -1) {
            OP_LOGE(context->GetNodeName(), "invalid shape dim[%zu]=%ld.", i, s);
            return ge::GRAPH_FAILED;
        }
        if (s == -1) {
            if (inferIdx >= 0) {
                OP_LOGE(context->GetNodeName(), "shape contains more than one -1.");
                return ge::GRAPH_FAILED;
            }
            inferIdx = static_cast<int64_t>(i);
            resolvedShape[i] = -1;
        } else {
            resolvedShape[i] = s;
            if (!SafeMulInt64(knownProd, s, knownProd)) {
                OP_LOGE(context->GetNodeName(), "shape product overflow at dim %zu.", i);
                return ge::GRAPH_FAILED;
            }
        }
    }

    if (!hasUnknownInputDim) {
        if (inferIdx >= 0) {
            if (knownProd == 0) {
                if (totalNum != 0) {
                    OP_LOGE(context->GetNodeName(), "cannot infer -1 when knownProd=0 and totalNum=%ld.", totalNum);
                    return ge::GRAPH_FAILED;
                }
                resolvedShape[static_cast<size_t>(inferIdx)] = 0;
            } else {
                if (totalNum % knownProd != 0) {
                    OP_LOGE(context->GetNodeName(), "totalNum=%ld is not divisible by knownProd=%ld.", totalNum, knownProd);
                    return ge::GRAPH_FAILED;
                }
                resolvedShape[static_cast<size_t>(inferIdx)] = totalNum / knownProd;
            }
        } else {
            if (knownProd != totalNum) {
                OP_LOGE(context->GetNodeName(), "shape product %ld != input totalNum %ld.", knownProd, totalNum);
                return ge::GRAPH_FAILED;
            }
        }
    }

    // 3. 校验 perm 全排列合法性（兼容负轴正规化）
    const size_t expectedPermRank = transposeFirst ? inRank : shapeRank;
    if (permRank != expectedPermRank) {
        OP_LOGE(context->GetNodeName(), "perm rank %zu != expected rank %zu (transpose_first=%d).",
                permRank, expectedPermRank, transposeFirst ? 1 : 0);
        return ge::GRAPH_FAILED;
    }

    std::vector<size_t> normPerm(permRank, 0);
    std::vector<bool> seen(permRank, false);
    for (size_t i = 0; i < permRank; ++i) {
        int64_t p = permData[i];
        if (p < 0) {
            p += static_cast<int64_t>(permRank);
        }
        if (p < 0 || static_cast<size_t>(p) >= permRank) {
            OP_LOGE(context->GetNodeName(), "perm[%zu]=%ld is out of range for rank %zu.", i, permData[i], permRank);
            return ge::GRAPH_FAILED;
        }
        if (seen[static_cast<size_t>(p)]) {
            OP_LOGE(context->GetNodeName(), "duplicate axis %ld in perm.", p);
            return ge::GRAPH_FAILED;
        }
        seen[static_cast<size_t>(p)] = true;
        normPerm[i] = static_cast<size_t>(p);
    }

    // 4. 写入输出形状
    if (transposeFirst) {
        outputShape->SetDimNum(shapeRank);
        for (size_t i = 0; i < shapeRank; ++i) {
            outputShape->SetDim(i, resolvedShape[i]);
        }
    } else {
        outputShape->SetDimNum(permRank);
        for (size_t i = 0; i < permRank; ++i) {
            outputShape->SetDim(i, resolvedShape[normPerm[i]]);
        }
    }

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConfusionTransposeD).InferShape(InferShapeConfusionTransposeD);

} // namespace ops
