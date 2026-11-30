/*!
 * \file multilabel_margin_loss.cpp
 * \brief MultilabelMarginLoss 算子 kernel 入口
 */

#include "multilabel_margin_loss.h"

enum class MultilabelMarginLossTilingKey : uint32_t {
    TILING_KEY_FP32_INT32 = 0U,
    TILING_KEY_FP16_INT32 = 1U,
    TILING_KEY_BF16_INT32 = 2U,
    TILING_KEY_FP32_INT64 = 3U,
    TILING_KEY_FP16_INT64 = 4U,
    TILING_KEY_BF16_INT64 = 5U,
};

template <uint32_t schMode>
__global__ __aicore__ void multilabel_margin_loss(
    GM_ADDR x, GM_ADDR target, GM_ADDR y, GM_ADDR is_target, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MultilabelMarginLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(MultilabelMarginLossTilingData, tilingData, tiling);
    GM_ADDR userWorkspace = (tilingData.usedCoreNum > 1U)
                                ? AscendC::GetUserWorkspace(workspace)
                                : nullptr;

    if constexpr (schMode == static_cast<uint32_t>(MultilabelMarginLossTilingKey::TILING_KEY_FP32_INT32)) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<float, int32_t> op;
        op.Init(x, target, y, is_target, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(MultilabelMarginLossTilingKey::TILING_KEY_FP16_INT32)) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<half, int32_t> op;
        op.Init(x, target, y, is_target, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(MultilabelMarginLossTilingKey::TILING_KEY_BF16_INT32)) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<bfloat16_t, int32_t> op;
        op.Init(x, target, y, is_target, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(MultilabelMarginLossTilingKey::TILING_KEY_FP32_INT64)) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<float, int64_t> op;
        op.Init(x, target, y, is_target, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(MultilabelMarginLossTilingKey::TILING_KEY_FP16_INT64)) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<half, int64_t> op;
        op.Init(x, target, y, is_target, userWorkspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(MultilabelMarginLossTilingKey::TILING_KEY_BF16_INT64)) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<bfloat16_t, int64_t> op;
        op.Init(x, target, y, is_target, userWorkspace, &tilingData);
        op.Process();
    }
}
