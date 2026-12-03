/*!
 * \file pad_v3_grad_tiling.cpp
 * \brief PadV3Grad operator Tiling implementation (Ascend 910B3, 6-route dispatch)
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/pad_v3_grad_tiling_data.h"
#include "../op_kernel/pad_v3_grad_tiling_key.h"

namespace optiling {

namespace {
constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr size_t INDEX_X = 0U;
constexpr size_t INDEX_PADDINGS = 1U;
constexpr size_t INDEX_Y = 0U;
constexpr size_t ATTR_IDX_MODE = 0U;
constexpr size_t ATTR_IDX_PADDINGS_CONTIGUOUS = 1U;

constexpr uint64_t RESERVED_UB_BYTES = 16384ULL;      // 16 KiB safety reserve
constexpr uint64_t MAX_COPY_TILE_BYTES = 65536ULL;    // 64 KiB single-buffer cap
constexpr uint64_t MIN_BYTES_PER_CORE = 16384ULL;     // 16 KiB min work per core (pure copy routes)
constexpr uint64_t MIN_CALC_BYTES_PER_CORE = 2048ULL; // 2 KiB min work per core (compute/accum routes)
constexpr uint64_t MAX_PAD_BLOCK_COUNT = 4095ULL;     // 910B3 DataCopyPad blockCount cap
constexpr uint64_t MAX_ROW_ACCUM_IN_W = 16384ULL;     // Max inW for ROUTE_LAST_DIM_PAD_ACCUM
constexpr uint64_t MAX_FOLD_IDX_ELEMS = 4096ULL;      // Stage B foldIdx UB cap (16 KiB)

static inline uint64_t AlignUpU64(uint64_t val, uint64_t align)
{
    return ((val + align - 1ULL) / align) * align;
}

static inline uint64_t AlignDownU64(uint64_t val, uint64_t align)
{
    return (val / align) * align;
}

static inline uint64_t CeilDivU64(uint64_t a, uint64_t b)
{
    return (a + b - 1ULL) / b;
}

static inline uint64_t CalcRowAlign32(uint64_t rowBytes)
{
    uint64_t a = rowBytes & 31ULL;
    if (a == 0ULL) {
        return 1ULL;
    }
    uint64_t b = 32ULL;
    while (a != 0ULL) {
        const uint64_t t = b % a;
        b = a;
        a = t;
    }
    return 32ULL / b;
}

static inline uint64_t CalcRowGroupSize(uint64_t rowBytes)
{
    return (rowBytes < 64ULL) ? CalcRowAlign32(rowBytes) : 1ULL;
}

static inline bool SafeMulU64(uint64_t a, uint64_t b, uint64_t& out)
{
    if (a == 0ULL || b == 0ULL) {
        out = 0ULL;
        return true;
    }
    if (a > UINT64_MAX / b) {
        return false;
    }
    out = a * b;
    return true;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, uint64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        OP_LOGE(context, "platform info is null.");
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    const uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    if (aivNum == 0U) {
        OP_LOGE(context, "coreNum is 0.");
        return ge::GRAPH_FAILED;
    }
    coreNum = static_cast<uint64_t>(aivNum);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize <= RESERVED_UB_BYTES + 1024ULL) {
        OP_LOGE(context, "ubSize (%lu) is too small.", static_cast<unsigned long>(ubSize));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        OP_LOGE(context, "workspace ptr is null.");
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static bool ParsePadMode(const char* modeStr, uint32_t& padMode)
{
    if (modeStr == nullptr || std::strcmp(modeStr, "reflect") == 0) {
        padMode = PAD_MODE_REFLECT;
        return true;
    }
    if (std::strcmp(modeStr, "constant") == 0) {
        padMode = PAD_MODE_CONSTANT;
        return true;
    }
    if (std::strcmp(modeStr, "edge") == 0 || std::strcmp(modeStr, "replicate") == 0) {
        padMode = PAD_MODE_EDGE;
        return true;
    }
    if (std::strcmp(modeStr, "symmetric") == 0) {
        padMode = PAD_MODE_SYMMETRIC;
        return true;
    }
    if (std::strcmp(modeStr, "circular") == 0) {
        padMode = PAD_MODE_CIRCULAR;
        return true;
    }
    return false;
}

static_assert(sizeof(PadV3GradTilingData) == 200U, "PadV3GradTilingData size mismatch");

static uint64_t MakePadV3GradTilingKey(uint32_t dtypeIdx, uint32_t routeMode)
{
    uint32_t routeGroup = 4U;
    switch (routeMode) {
        case ROUTE_EMPTY:
        case ROUTE_ZERO_PAD_COPY:
            routeGroup = 0U;
            break;
        case ROUTE_CONST_SLICE:
            routeGroup = 1U;
            break;
        case ROUTE_LAST_DIM_CONTIG_ACCUM:
            routeGroup = 2U;
            break;
        case ROUTE_LAST_DIM_PAD_ACCUM:
            routeGroup = 3U;
            break;
        case ROUTE_SMALL_WHOLE:
            routeGroup = 5U;
            break;
        case ROUTE_MINI_HW_5HD:
            routeGroup = 6U;
            break;
        case ROUTE_LARGE_H_SMALL_W_5HD:
            routeGroup = 7U;
            break;
        case ROUTE_W_PAD_ONLY:
            routeGroup = 8U;
            break;
        case ROUTE_MINI_3D_5HD:
            routeGroup = 9U;
            break;
        default:
            routeGroup = 4U;
            break;
    }
    const uint32_t schMode = dtypeIdx * 10U + routeGroup;
    switch (schMode) {
        case 0U:  return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_0);
        case 1U:  return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_1);
        case 2U:  return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_2);
        case 3U:  return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_3);
        case 4U:  return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_4);
        case 5U:  return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_5);
        case 6U:  return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_6);
        case 7U:  return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_7);
        case 8U:  return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_8);
        case 9U:  return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_9);
        case 10U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_10);
        case 11U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_11);
        case 12U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_12);
        case 13U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_13);
        case 14U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_14);
        case 15U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_15);
        case 16U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_16);
        case 17U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_17);
        case 18U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_18);
        case 19U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_19);
        case 20U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_20);
        case 21U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_21);
        case 22U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_22);
        case 23U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_23);
        case 24U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_24);
        case 25U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_25);
        case 26U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_26);
        case 27U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_27);
        case 28U: return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_28);
        default:  return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_29);
    }
}
} // namespace

static ge::graphStatus PadV3GradTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0ULL;
    uint64_t coreNum = 1ULL;
    if (GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (GetWorkspaceSize(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    PadV3GradTilingData* tiling = context->GetTilingData<PadV3GradTilingData>();
    if (tiling == nullptr) {
        OP_LOGE(context, "tiling data ptr is null.");
        return ge::GRAPH_FAILED;
    }
    *tiling = PadV3GradTilingData{};

    // 1. Parse input x dtype and shape
    const gert::CompileTimeTensorDesc* xDesc = context->GetInputDesc(INDEX_X);
    if (xDesc == nullptr) {
        OP_LOGE(context, "input x desc is null.");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType xDtype = xDesc->GetDataType();
    uint32_t elemBytes = 4U;
    uint32_t dtypeIdx = 1U;
    if (xDtype == ge::DT_FLOAT16) {
        elemBytes = 2U;
        dtypeIdx = 0U;
    } else if (xDtype == ge::DT_FLOAT) {
        elemBytes = 4U;
        dtypeIdx = 1U;
    } else if (xDtype == ge::DT_BF16) {
        elemBytes = 2U;
        dtypeIdx = 2U;
    } else {
        OP_LOGE(context, "unsupported input x dtype: %d.", static_cast<int>(xDtype));
        return ge::GRAPH_FAILED;
    }

    const gert::CompileTimeTensorDesc* yDesc = context->GetOutputDesc(INDEX_Y);
    if (yDesc != nullptr && yDesc->GetDataType() != xDtype) {
        OP_LOGE(context, "output y dtype (%d) != input x dtype (%d).",
                static_cast<int>(yDesc->GetDataType()), static_cast<int>(xDtype));
        return ge::GRAPH_FAILED;
    }

    const gert::CompileTimeTensorDesc* padDesc = context->GetInputDesc(INDEX_PADDINGS);
    uint32_t paddingsElemBytes = 4U;
    if (padDesc != nullptr) {
        const ge::DataType padDtype = padDesc->GetDataType();
        if (padDtype == ge::DT_INT32) {
            paddingsElemBytes = 4U;
        } else if (padDtype == ge::DT_INT64) {
            paddingsElemBytes = 8U;
        } else {
            OP_LOGE(context, "unsupported paddings dtype: %d.", static_cast<int>(padDtype));
            return ge::GRAPH_FAILED;
        }
    }

    const gert::StorageShape* xStorageShape = context->GetInputShape(INDEX_X);
    if (xStorageShape == nullptr) {
        OP_LOGE(context, "input x shape is null.");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& xShape = xStorageShape->GetStorageShape();
    const size_t rawRank = xShape.GetDimNum();
    if (rawRank == 0U || rawRank > PADV3GRAD_MAX_DIMS) {
        OP_LOGE(context, "input x rank %zu must be in [1, %u].", rawRank, PADV3GRAD_MAX_DIMS);
        return ge::GRAPH_FAILED;
    }

    // 2. Parse attributes: mode & paddings_contiguous
    uint32_t padMode = PAD_MODE_REFLECT;
    bool paddingsContiguous = true;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const char* modeStr = attrs->GetStr(ATTR_IDX_MODE);
        if (!ParsePadMode(modeStr, padMode)) {
            OP_LOGE(context, "unsupported mode attribute: %s.", modeStr ? modeStr : "null");
            return ge::GRAPH_FAILED;
        }
        const bool* contigPtr = attrs->GetBool(ATTR_IDX_PADDINGS_CONTIGUOUS);
        if (contigPtr != nullptr) {
            paddingsContiguous = *contigPtr;
        }
    }

    const uint64_t ubBudgetBytes = AlignDownU64(ubSize - RESERVED_UB_BYTES, 32ULL);
    tiling->padMode = static_cast<uint8_t>(padMode);
    tiling->elemBytes = static_cast<uint8_t>(elemBytes);
    tiling->paddingsElemBytes = static_cast<uint8_t>(paddingsElemBytes);
    tiling->paddingsContiguous = paddingsContiguous ? 1U : 0U;
    tiling->rawRank = static_cast<uint8_t>(rawRank);
    tiling->ubBudgetBytes = static_cast<uint32_t>(ubBudgetBytes);

    // 3. Extract rawInShape and totalIn
    uint64_t rawInShape[PADV3GRAD_MAX_DIMS] = {0ULL};
    uint64_t totalIn = 1ULL;
    for (size_t d = 0U; d < rawRank; ++d) {
        const int64_t dim = xShape.GetDim(d);
        if (dim < 0 || static_cast<uint64_t>(dim) > UINT32_MAX) {
            OP_LOGE(context, "input x dim[%zu] out of uint32 range (%ld).", d, dim);
            return ge::GRAPH_FAILED;
        }
        rawInShape[d] = static_cast<uint64_t>(dim);
        if (!SafeMulU64(totalIn, rawInShape[d], totalIn)) {
            OP_LOGE(context, "totalIn overflow.");
            return ge::GRAPH_FAILED;
        }
    }
    tiling->totalIn = totalIn;

    // 4. Try reading host-side paddings tensor
    const gert::Tensor* padTensor = context->GetInputTensor(INDEX_PADDINGS);
    bool hasHostPaddings = false;
    int64_t rawPadFront[PADV3GRAD_MAX_DIMS] = {0LL};
    int64_t rawPadBack[PADV3GRAD_MAX_DIMS] = {0LL};

    if (padTensor != nullptr &&
        (padTensor->GetPlacement() == gert::kOnHost || padTensor->GetPlacement() == gert::kFollowing) &&
        padTensor->GetData<void>() != nullptr &&
        padTensor->GetShapeSize() == static_cast<int64_t>(rawRank * 2U)) {
        const ge::DataType dt = padTensor->GetDataType();
        const size_t idxScale = paddingsContiguous ? 2U : 1U;
        const size_t idxOffset = paddingsContiguous ? 1U : rawRank;
        if (dt == ge::DT_INT32) {
            const int32_t* p = padTensor->GetData<int32_t>();
            for (size_t d = 0U; d < rawRank; ++d) {
                rawPadFront[d] = static_cast<int64_t>(p[d * idxScale]);
                rawPadBack[d] = static_cast<int64_t>(p[d * idxScale + idxOffset]);
            }
            paddingsElemBytes = 4U;
            hasHostPaddings = true;
        } else if (dt == ge::DT_INT64) {
            const int64_t* p = padTensor->GetData<int64_t>();
            for (size_t d = 0U; d < rawRank; ++d) {
                rawPadFront[d] = p[d * idxScale];
                rawPadBack[d] = p[d * idxScale + idxOffset];
            }
            paddingsElemBytes = 8U;
            hasHostPaddings = true;
        }
    }
    tiling->paddingsElemBytes = static_cast<uint8_t>(paddingsElemBytes);
    tiling->hasHostPaddings = hasHostPaddings ? 1U : 0U;

    // 5. Try Host output shape when paddings are only available on GM; fallback to 1-core if unknown
    bool hasHostOutShape = false;
    uint64_t rawOutShape[PADV3GRAD_MAX_DIMS] = {0ULL};
    int64_t rawPadSum[PADV3GRAD_MAX_DIMS] = {0LL};
    uint64_t totalOut = 1ULL;
    bool allZeroPad = true;

    if (!hasHostPaddings) {
        const gert::StorageShape* yStorageShape = context->GetOutputShape(INDEX_Y);
        if (yStorageShape != nullptr && yStorageShape->GetStorageShape().GetDimNum() == rawRank) {
            const gert::Shape& yShape = yStorageShape->GetStorageShape();
            bool validOutShape = true;
            uint64_t outProd = 1ULL;
            bool zeroPad = true;
            for (size_t d = 0U; d < rawRank; ++d) {
                const int64_t od = yShape.GetDim(d);
                if (od < 0 || static_cast<uint64_t>(od) > rawInShape[d] || static_cast<uint64_t>(od) > UINT32_MAX) {
                    validOutShape = false;
                    break;
                }
                rawOutShape[d] = static_cast<uint64_t>(od);
                rawPadSum[d] = static_cast<int64_t>(rawInShape[d] - rawOutShape[d]);
                if (rawPadSum[d] != 0) {
                    zeroPad = false;
                }
                if (!SafeMulU64(outProd, rawOutShape[d], outProd)) {
                    OP_LOGE(context, "totalOut overflow.");
                    return ge::GRAPH_FAILED;
                }
            }
            if (validOutShape) {
                hasHostOutShape = true;
                totalOut = outProd;
                allZeroPad = zeroPad;
            }
        }

        if (!hasHostOutShape) {
            tiling->hasHostOutShape = 0U;
            tiling->rank = static_cast<uint8_t>(rawRank);
            for (size_t d = 0U; d < rawRank; ++d) {
                tiling->inShape[d] = static_cast<uint32_t>(rawInShape[d]);
            }

            uint64_t fallbackTotalOut = 0ULL;
            if (yStorageShape != nullptr && yStorageShape->GetStorageShape().GetDimNum() == rawRank) {
                fallbackTotalOut = 1ULL;
                for (size_t d = 0U; d < rawRank; ++d) {
                    const int64_t od = yStorageShape->GetStorageShape().GetDim(d);
                    const uint64_t odU64 = (od > 0 && static_cast<uint64_t>(od) <= UINT32_MAX) ? static_cast<uint64_t>(od) : 0ULL;
                    tiling->outShape[d] = static_cast<uint32_t>(odU64);
                    if (!SafeMulU64(fallbackTotalOut, odU64, fallbackTotalOut)) {
                        fallbackTotalOut = 0ULL;
                        break;
                    }
                }
            }
            tiling->totalOut = fallbackTotalOut;
            tiling->routeMode = (totalIn == 0ULL) ? ROUTE_EMPTY : ROUTE_GENERIC_ND_HUGE;
            tiling->usedCores = 1U;
            const uint64_t perElem = 3ULL * elemBytes + 8ULL;
            const uint64_t maxTileElems = AlignDownU64(ubBudgetBytes / perElem, 16ULL);
            tiling->colTileElems = static_cast<uint32_t>(
                std::max<uint64_t>(16ULL, std::min<uint64_t>(maxTileElems, 4096ULL)));
            tiling->tileBytes = static_cast<uint32_t>(static_cast<uint64_t>(tiling->colTileElems) * elemBytes);
            tiling->rowsPerBatch = 1U;

            context->SetBlockDim(1U);
            context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
            return ge::GRAPH_SUCCESS;
        }
        tiling->hasHostOutShape = 1U;
    } else {
        // 6. Validate host paddings and compute rawOutShape / rawPadSum
        for (size_t d = 0U; d < rawRank; ++d) {
            if (rawPadFront[d] < 0 || rawPadBack[d] < 0 ||
                rawPadFront[d] > INT32_MAX || rawPadBack[d] > INT32_MAX) {
                OP_LOGE(context, "invalid padding at dim %zu: front=%ld, back=%ld.",
                        d, rawPadFront[d], rawPadBack[d]);
                return ge::GRAPH_FAILED;
            }
            const int64_t outDim = static_cast<int64_t>(rawInShape[d]) - rawPadFront[d] - rawPadBack[d];
            if (outDim < 0 || static_cast<uint64_t>(outDim) > UINT32_MAX) {
                OP_LOGE(context, "invalid output dim at dim %zu: %ld.", d, outDim);
                return ge::GRAPH_FAILED;
            }
            rawOutShape[d] = static_cast<uint64_t>(outDim);
            rawPadSum[d] = rawPadFront[d] + rawPadBack[d];
            if (!SafeMulU64(totalOut, rawOutShape[d], totalOut)) {
                OP_LOGE(context, "totalOut overflow.");
                return ge::GRAPH_FAILED;
            }
            if (rawPadSum[d] != 0) {
                allZeroPad = false;
            }
        }
        tiling->hasHostOutShape = 1U;
    }
    tiling->totalOut = totalOut;

    // Route 0: ROUTE_EMPTY
    if (totalIn == 0ULL || totalOut == 0ULL) {
        tiling->routeMode = ROUTE_EMPTY;
        tiling->usedCores = 1U;
        tiling->rank = static_cast<uint8_t>(rawRank);
        context->SetBlockDim(1U);
        context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
        return ge::GRAPH_SUCCESS;
    }

    const uint64_t totalOutBytes = totalOut * elemBytes;
    const uint64_t baseTargetCores = std::min<uint64_t>(
        coreNum, std::max<uint64_t>(1ULL, totalOutBytes / MIN_BYTES_PER_CORE));
    const uint64_t calcBytes = std::max<uint64_t>(totalIn * elemBytes, totalOutBytes);
    const uint64_t calcTargetCores = std::min<uint64_t>(
        coreNum, std::max<uint64_t>(1ULL, calcBytes / MIN_CALC_BYTES_PER_CORE));

    // Route 1: ROUTE_ZERO_PAD_COPY (top priority, prevents hijack into accum path)
    if (allZeroPad) {
        tiling->routeMode = ROUTE_ZERO_PAD_COPY;
        tiling->rank = 1U;
        tiling->inShape[0] = static_cast<uint32_t>(std::min<uint64_t>(totalOut, UINT32_MAX));
        tiling->outShape[0] = static_cast<uint32_t>(std::min<uint64_t>(totalOut, UINT32_MAX));
        tiling->padFront[0] = 0;
        tiling->padBack[0] = 0;
        tiling->contigElems = totalOut;
        tiling->outerOutCount = 1ULL;

        const uint64_t halfUb = AlignDownU64(ubBudgetBytes / 2ULL, 32ULL);
        tiling->tileBytes = static_cast<uint32_t>(std::max<uint64_t>(32ULL, std::min<uint64_t>(MAX_COPY_TILE_BYTES, halfUb)));

        uint64_t usedCores = baseTargetCores;
        if (totalOutBytes < 32ULL) {
            usedCores = 1ULL;
        } else {
            const uint64_t maxAlignedCores = std::max<uint64_t>(1ULL, totalOutBytes / 32ULL);
            usedCores = std::min<uint64_t>(usedCores, maxAlignedCores);
        }
        tiling->usedCores = static_cast<uint16_t>(usedCores);
        context->SetBlockDim(static_cast<uint32_t>(usedCores));
        context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
        return ge::GRAPH_SUCCESS;
    }

    // 7. Lossless axis compression
    uint64_t compIn[PADV3GRAD_MAX_DIMS] = {0ULL};
    uint64_t compOut[PADV3GRAD_MAX_DIMS] = {0ULL};
    int64_t compFront[PADV3GRAD_MAX_DIMS] = {0LL};
    int64_t compBack[PADV3GRAD_MAX_DIMS] = {0LL};
    int64_t compPadSum[PADV3GRAD_MAX_DIMS] = {0LL};
    uint8_t compRawDim[PADV3GRAD_MAX_DIMS] = {
        0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU};
    uint64_t compPadScale[PADV3GRAD_MAX_DIMS] = {1ULL, 1ULL, 1ULL, 1ULL, 1ULL, 1ULL, 1ULL, 1ULL};
    uint32_t compRank = 0U;

    for (size_t d = 0U; d < rawRank; ++d) {
        const bool curNoPad = (rawPadSum[d] == 0);
        // Drop degenerate unpadded dim of size 1
        if (curNoPad && rawOutShape[d] == 1ULL) {
            continue;
        }
        if (compRank > 0U && curNoPad && compPadSum[compRank - 1U] == 0 &&
            (rawInShape[d] == 0ULL || compIn[compRank - 1U] <= UINT32_MAX / rawInShape[d])) {
            compIn[compRank - 1U] *= rawInShape[d];
            compOut[compRank - 1U] *= rawOutShape[d];
        } else {
            compIn[compRank] = rawInShape[d];
            compOut[compRank] = rawOutShape[d];
            compFront[compRank] = rawPadFront[d];
            compBack[compRank] = rawPadBack[d];
            compPadSum[compRank] = rawPadSum[d];
            compRawDim[compRank] = curNoPad ? 0xFFU : static_cast<uint8_t>(d);
            compPadScale[compRank] = 1ULL;
            ++compRank;
        }
    }
    if (compRank == 0U) {
        compRank = 1U;
        compIn[0] = 1ULL;
        compOut[0] = 1ULL;
        compFront[0] = 0LL;
        compBack[0] = 0LL;
        compPadSum[0] = 0LL;
        compRawDim[0] = 0xFFU;
        compPadScale[0] = 1ULL;
    }

    // For constant mode, if last dim has no pad and compRank >= 2, fold last dim into dim[compRank - 2]
    // so that the last dimension always represents the maximal contiguous slice!
    if (padMode == PAD_MODE_CONSTANT && compRank >= 2U && compPadSum[compRank - 1U] == 0) {
        const uint64_t tail = compOut[compRank - 1U];
        const bool canFoldTail = (tail > 0ULL) &&
            (compIn[compRank - 2U] <= UINT32_MAX / tail) &&
            (compPadScale[compRank - 2U] <= UINT32_MAX / tail) &&
            (!hasHostPaddings ||
             (compFront[compRank - 2U] <= INT32_MAX / static_cast<int64_t>(tail) &&
              compBack[compRank - 2U] <= INT32_MAX / static_cast<int64_t>(tail)));
        if (canFoldTail) {
            compIn[compRank - 2U] *= tail;
            compOut[compRank - 2U] *= tail;
            compPadSum[compRank - 2U] *= static_cast<int64_t>(tail);
            compPadScale[compRank - 2U] *= tail;
            if (hasHostPaddings) {
                compFront[compRank - 2U] *= static_cast<int64_t>(tail);
                compBack[compRank - 2U] *= static_cast<int64_t>(tail);
            }
            --compRank;
        }
    }

    tiling->rank = static_cast<uint8_t>(compRank);
    tiling->constTailScale = static_cast<uint32_t>(compPadScale[compRank - 1U]);
    uint64_t sumCompIn = 0ULL;
    for (uint32_t d = 0U; d < compRank; ++d) {
        tiling->inShape[d] = static_cast<uint32_t>(compIn[d]);
        tiling->outShape[d] = static_cast<uint32_t>(compOut[d]);
        tiling->padFront[d] = static_cast<int32_t>(compFront[d]);
        tiling->padBack[d] = static_cast<int32_t>(compBack[d]);
        tiling->compRawDim[d] = compRawDim[d];
        sumCompIn += compIn[d];
    }

    // Route 6: ROUTE_SMALL_WHOLE (ultra-slim single-core concurrent whole-tensor UB path)
    // Cap scalar-accumulated last-dim-padded cases at 128 elements to prevent scalar regression (p23)
    const bool isSmallConst = (padMode == PAD_MODE_CONSTANT);
    const bool isSmallVecRow =
        (compRank >= 2U && compPadSum[compRank - 1U] == 0 && (compIn[compRank - 1U] * 4ULL) % 32ULL == 0ULL);
    const bool hitSmallWhole = (isSmallConst || isSmallVecRow)
        ? (totalIn <= 1024ULL && totalOut <= 1024ULL && totalIn * elemBytes <= 4096ULL && sumCompIn <= 512ULL)
        : (totalIn <= 128ULL && totalOut <= 128ULL && sumCompIn <= 128ULL);
    if (hitSmallWhole) {
        tiling->routeMode = ROUTE_SMALL_WHOLE;
        tiling->contigElems = compOut[compRank - 1U];
        tiling->outerOutCount = totalOut / tiling->contigElems;
        tiling->usedCores = 1U;
        tiling->rowsPerBatch = 1U;
        tiling->colTileElems = static_cast<uint32_t>(tiling->contigElems);
        tiling->tileBytes = static_cast<uint32_t>(AlignUpU64(totalIn * elemBytes, 32ULL));
        context->SetBlockDim(1U);
        context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
        return ge::GRAPH_SUCCESS;
    }

    // Route 2: ROUTE_CONST_SLICE (pure slice, zero add/cast)
    if (padMode == PAD_MODE_CONSTANT) {
        tiling->routeMode = ROUTE_CONST_SLICE;
        const uint64_t contigElems = compOut[compRank - 1U];
        const uint64_t outerOutCount = totalOut / contigElems;
        const uint64_t rowBytes = contigElems * elemBytes;
        const uint64_t halfUb = AlignDownU64(ubBudgetBytes / 2ULL, 32ULL);
        const uint64_t tileBytes = std::max<uint64_t>(32ULL, std::min<uint64_t>(MAX_COPY_TILE_BYTES, halfUb));
        const uint64_t alignElems = 32ULL / elemBytes;

        tiling->contigElems = contigElems;
        tiling->outerOutCount = outerOutCount;
        tiling->tileBytes = static_cast<uint32_t>(tileBytes);

        const uint64_t ogRows = CalcRowGroupSize(rowBytes);
        const bool groupRowsForAlign = (ogRows > 1ULL && outerOutCount > 1ULL);

        uint64_t colTileElems = contigElems;
        uint64_t rowsPerBatch = 1ULL;
        if (rowBytes <= tileBytes && (outerOutCount >= baseTargetCores || groupRowsForAlign)) {
            colTileElems = contigElems;
            const uint64_t alignedRowBytes = AlignUpU64(rowBytes, 32ULL);
            rowsPerBatch = std::min<uint64_t>(
                MAX_PAD_BLOCK_COUNT, std::max<uint64_t>(1ULL, tileBytes / alignedRowBytes));
        } else {
            // Split along columns (32B aligned) to either fit UB or saturate cores (only when safe)
            uint64_t maxCols = AlignDownU64(tileBytes / elemBytes, alignElems);
            if (maxCols < alignElems) {
                maxCols = alignElems;
            }
            if (rowBytes > tileBytes) {
                colTileElems = maxCols;
            } else if (!groupRowsForAlign && outerOutCount < baseTargetCores && rowBytes >= 64ULL) {
                const uint64_t colSplits = CeilDivU64(baseTargetCores, outerOutCount);
                uint64_t splitElems = AlignDownU64(contigElems / colSplits, alignElems);
                if (splitElems < alignElems) {
                    splitElems = alignElems;
                }
                colTileElems = std::min<uint64_t>(contigElems, std::min<uint64_t>(maxCols, splitElems));
            } else {
                colTileElems = contigElems;
            }
            rowsPerBatch = 1ULL;
        }

        const uint64_t numColBlocks = CeilDivU64(contigElems, colTileElems);
        const uint64_t partitionUnits = groupRowsForAlign ? CeilDivU64(outerOutCount, ogRows) : (outerOutCount * numColBlocks);
        const uint64_t usedCores = std::min<uint64_t>(baseTargetCores, std::max<uint64_t>(1ULL, partitionUnits));

        tiling->colTileElems = static_cast<uint32_t>(colTileElems);
        tiling->rowsPerBatch = static_cast<uint16_t>(rowsPerBatch);
        tiling->usedCores = static_cast<uint16_t>(usedCores);
        context->SetBlockDim(static_cast<uint32_t>(usedCores));
        context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
        return ge::GRAPH_SUCCESS;
    }

    // Route 7 & 8: Canonical 2D/3D/4D [NC, (D,) H, W] 5HD hardware-transpose routes (MiniHW & LargeHSmallW)
    const bool isMiniLarge2D = (compRank == 2U) || (compRank == 3U && compPadSum[0] == 0);
    const bool isMini3D = (compRank == 3U && compPadSum[0] > 0) ||
                          (compRank == 4U && compPadSum[0] == 0 && compPadSum[1] > 0);
    if (isMiniLarge2D || isMini3D) {
        const bool hasDPad = isMini3D;
        const uint64_t nc = hasDPad
            ? ((compRank == 4U) ? compIn[0] : 1ULL)
            : ((compRank == 3U) ? compIn[0] : 1ULL);
        const uint64_t inD = hasDPad ? compIn[compRank - 3U] : 1ULL;
        const uint64_t outD = hasDPad ? compOut[compRank - 3U] : 1ULL;
        const uint64_t inH = compIn[compRank - 2U];
        const uint64_t outH = compOut[compRank - 2U];
        const uint64_t inW = compIn[compRank - 1U];
        const uint64_t outW = compOut[compRank - 1U];
        const int64_t padSumH = compPadSum[compRank - 2U];
        const int64_t padSumW = compPadSum[compRank - 1U];

        bool singlePeriodOk = (padSumH > 0 && padSumW > 0 && inH > 1ULL && outH >= 1ULL && outW >= 1ULL);
        if (hasDPad) {
            singlePeriodOk = singlePeriodOk && (inD > 1ULL && outD >= 1ULL);
        }
        const uint32_t axisBegin = hasDPad ? (compRank - 3U) : (compRank - 2U);
        for (uint32_t d = axisBegin; singlePeriodOk && d < compRank; ++d) {
            const int64_t outDim = static_cast<int64_t>(compOut[d]);
            if (hasHostPaddings != 0U) {
                if (compFront[d] < 0 || compBack[d] < 0) {
                    singlePeriodOk = false;
                } else if (padMode == PAD_MODE_REFLECT) {
                    singlePeriodOk = (compFront[d] < outDim && compBack[d] < outDim);
                } else {
                    singlePeriodOk = (compFront[d] <= outDim && compBack[d] <= outDim);
                }
            } else {
                if (compPadSum[d] < 0) {
                    singlePeriodOk = false;
                } else if (padMode == PAD_MODE_REFLECT) {
                    singlePeriodOk = (static_cast<uint64_t>(compPadSum[d]) + 1ULL < 2ULL * outDim);
                } else {
                    singlePeriodOk = (static_cast<uint64_t>(compPadSum[d]) <= 2ULL * outDim);
                }
            }
        }

        if (singlePeriodOk) {
            const uint64_t R16 = AlignUpU64(inH, 16ULL);
            const uint64_t C16 = AlignUpU64(inW, 16ULL);
            const uint64_t outH16 = AlignUpU64(outH, 16ULL);
            const bool needF32 = (dtypeIdx == 2U) || (dtypeIdx == 0U && padMode == PAD_MODE_EDGE);
            const uint64_t padUbReserve = (hasHostPaddings == 0U) ? 128ULL : 0ULL;

            // Route 7: ROUTE_MINI_HW_5HD (entire HxW plane in UB, 0 workspace; supports 2D and 3D [NC, D, H, W])
            const uint64_t miniMaxC16 = (dtypeIdx == 0U) ? 256ULL : 144ULL;
            if (inH <= 128ULL && C16 <= miniMaxC16) {
                const uint64_t allocH = R16 + 16ULL;
                const uint64_t allocC = C16 + 16ULL;
                const uint64_t dBorderBytes = hasDPad
                    ? (needF32 ? (R16 * C16 * 6ULL) : (R16 * C16 * elemBytes))
                    : 0ULL;
                const uint64_t ubReq = (needF32
                    ? (R16 * C16 * 2ULL + allocH * C16 * 4ULL + outH16 * allocC * 4ULL)
                    : (allocH * C16 * elemBytes + outH16 * allocC * elemBytes)) +
                    dBorderBytes + padUbReserve + 2048ULL;
                if (ubReq <= ubBudgetBytes) {
                    const uint64_t totalPlanes = nc * outD;
                    const uint64_t usedCores = std::min<uint64_t>(coreNum, std::max<uint64_t>(1ULL, totalPlanes));
                    tiling->routeMode = hasDPad ? ROUTE_MINI_3D_5HD : ROUTE_MINI_HW_5HD;
                    tiling->reserved2 = hasDPad ? 1U : 0U;
                    tiling->usedCores = static_cast<uint16_t>(usedCores);
                    tiling->outerOutCount = nc;
                    tiling->rowsPerBatch = static_cast<uint16_t>(R16);
                    tiling->colTileElems = static_cast<uint32_t>(C16);
                    tiling->tileBytes = static_cast<uint32_t>(ubReq);
                    tiling->contigElems = outW;
                    context->SetBlockDim(static_cast<uint32_t>(usedCores));
                    context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
                    return ge::GRAPH_SUCCESS;
                }
            }

            // Route 8: ROUTE_LARGE_H_SMALL_W_5HD (multi-core H-strip + narrow W 5HD, 0 workspace)
            if (!hasDPad && C16 <= 128ULL) {
                const uint64_t allocC = C16 + 16ULL;
                const bool allowBurst1D = (inW * elemBytes < 64ULL);
                const uint64_t perRowBytes = (needF32
                    ? (C16 * 2ULL + C16 * 4ULL + allocC * 4ULL)
                    : (C16 * elemBytes + allocC * elemBytes)) +
                    (allowBurst1D ? (inW * elemBytes + C16 * 4ULL + outW * 4ULL) : 0ULL);
                const uint64_t fixedBytes = (needF32 ? (16ULL * C16 * 6ULL) : (16ULL * C16 * elemBytes)) +
                                            (allowBurst1D ? 128ULL : 0ULL) + padUbReserve + 2048ULL;
                if (ubBudgetBytes > fixedBytes) {
                    const uint64_t maxBatchH = AlignDownU64((ubBudgetBytes - fixedBytes) / perRowBytes, 16ULL);
                    const uint64_t ubFactorH = std::min<uint64_t>(256ULL, maxBatchH);
                    if (ubFactorH >= 16ULL) {
                        const uint64_t totalOutRows = nc * outH;
                        const uint64_t usedCores = std::min<uint64_t>(coreNum, std::max<uint64_t>(1ULL, totalOutRows));
                        const uint64_t ubTotalBytes = fixedBytes + ubFactorH * perRowBytes;
                        tiling->routeMode = ROUTE_LARGE_H_SMALL_W_5HD;
                        tiling->usedCores = static_cast<uint16_t>(usedCores);
                        tiling->outerOutCount = nc;
                        tiling->rowsPerBatch = static_cast<uint16_t>(ubFactorH);
                        tiling->colTileElems = static_cast<uint32_t>(C16);
                        tiling->tileBytes = static_cast<uint32_t>(ubTotalBytes);
                        tiling->contigElems = outW;
                        context->SetBlockDim(static_cast<uint32_t>(usedCores));
                        context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
                        return ge::GRAPH_SUCCESS;
                    }
                }
            }
        }
    }

    const bool lastDimNoPad = (compPadSum[compRank - 1U] == 0);

    // Route 3: ROUTE_LAST_DIM_CONTIG_ACCUM (non-constant, last dim unpadded)
    if (lastDimNoPad) {
        tiling->routeMode = ROUTE_LAST_DIM_CONTIG_ACCUM;
        const uint64_t contigElems = compOut[compRank - 1U];
        const uint64_t outerOutCount = totalOut / contigElems;

        // UB: inQueue(2) + outQueue(2) + accBuf(fp32) + [castBuf(fp32) if 2B]
        // Align tileElems to 16 elements (32B for 2B, 64B for 4B)
        const uint64_t perElemUb = (elemBytes == 2U) ? 16ULL : 20ULL;
        uint64_t maxCols = AlignDownU64((ubBudgetBytes - 256ULL) / perElemUb, 16ULL);
        if (maxCols < 16ULL) {
            maxCols = 16ULL;
        }

        const uint64_t rowBytes = contigElems * elemBytes;
        const uint64_t ogRows = CalcRowGroupSize(rowBytes);
        const bool groupRowsForAlign = (ogRows > 1ULL && outerOutCount > 1ULL);

        uint64_t colTileElems = contigElems;
        if (contigElems > maxCols) {
            colTileElems = maxCols;
        } else if (!groupRowsForAlign && outerOutCount < calcTargetCores && contigElems >= 32ULL) {
            const uint64_t colSplits = CeilDivU64(calcTargetCores, outerOutCount);
            uint64_t splitElems = AlignDownU64(contigElems / colSplits, 16ULL);
            if (splitElems < 16ULL) {
                splitElems = 16ULL;
            }
            colTileElems = std::min<uint64_t>(contigElems, std::min<uint64_t>(maxCols, splitElems));
        }

        bool hostCanNativeHalfContig = (dtypeIdx == 0U);
        if (hostCanNativeHalfContig) {
            for (uint32_t d = 0U; d + 1U < compRank; ++d) {
                if (hasHostPaddings) {
                    if (compFront[d] > static_cast<int64_t>(compOut[d]) ||
                        compBack[d] > static_cast<int64_t>(compOut[d])) {
                        hostCanNativeHalfContig = false;
                        break;
                    }
                } else {
                    if (compPadSum[d] > static_cast<int64_t>(compOut[d])) {
                        hostCanNativeHalfContig = false;
                        break;
                    }
                }
            }
        }

        // Check if whole d_inner (compRank - 2) slice batching fits UB without hurting core parallelism
        bool useWholeInnerSlice = false;
        uint64_t wholeUsedCores = 1ULL;
        if (compRank >= 2U && colTileElems == contigElems) {
            const uint64_t inInner = compIn[compRank - 2U];
            const uint64_t outInner = compOut[compRank - 2U];
            const uint64_t superOuter = outerOutCount / outInner;
            const uint64_t alignElems = 32ULL / elemBytes;
            const uint64_t contigStride = AlignUpU64(contigElems, alignElems);
            const uint64_t planeElemBytes = hostCanNativeHalfContig ? 2ULL : 4ULL;
            const uint64_t inSliceBytes = std::max<uint64_t>(256ULL, inInner * contigStride * elemBytes);
            const uint64_t inPlaneBytes = std::max<uint64_t>(256ULL, inInner * contigStride * planeElemBytes);
            const uint64_t castChunkRows = std::min<uint64_t>(inInner, 16ULL);
            const uint64_t workBytes = (elemBytes == 2U && !hostCanNativeHalfContig)
                                           ? (castChunkRows * contigStride * 4ULL)
                                           : 0ULL;
            const uint64_t totalSliceUb = inSliceBytes + inPlaneBytes + workBytes;

            if (inInner <= MAX_PAD_BLOCK_COUNT &&
                outInner <= MAX_PAD_BLOCK_COUNT &&
                totalSliceUb + 256ULL <= ubBudgetBytes &&
                superOuter >= calcTargetCores) {
                const uint64_t sliceBytes = outInner * rowBytes;
                const uint64_t sliceOg = CalcRowGroupSize(sliceBytes);
                if (sliceOg == 1ULL || superOuter == 1ULL || CeilDivU64(superOuter, sliceOg) >= calcTargetCores) {
                    useWholeInnerSlice = true;
                    const uint64_t partUnits = (sliceOg > 1ULL && superOuter > 1ULL)
                                                   ? CeilDivU64(superOuter, sliceOg)
                                                   : superOuter;
                    wholeUsedCores = std::min<uint64_t>(calcTargetCores, std::max<uint64_t>(1ULL, partUnits));
                }
            }
        }

        if (useWholeInnerSlice) {
            tiling->contigElems = contigElems;
            tiling->outerOutCount = outerOutCount;
            tiling->colTileElems = static_cast<uint32_t>(colTileElems);
            tiling->rowsPerBatch = 0U; // Flag: whole d_inner slice batching
            tiling->tileBytes = static_cast<uint32_t>(AlignUpU64(colTileElems * elemBytes, 32ULL));
            tiling->usedCores = static_cast<uint16_t>(wholeUsedCores);
            context->SetBlockDim(static_cast<uint32_t>(wholeUsedCores));
            context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
            return ge::GRAPH_SUCCESS;
        }

        const uint64_t numColBlocks = CeilDivU64(contigElems, colTileElems);
        const uint64_t partitionUnits = groupRowsForAlign ? CeilDivU64(outerOutCount, ogRows) : (outerOutCount * numColBlocks);
        const uint64_t usedCores = std::min<uint64_t>(calcTargetCores, std::max<uint64_t>(1ULL, partitionUnits));

        uint64_t rowsPerBatch = 1ULL;
        if (numColBlocks == 1ULL) {
            const uint64_t alignElems = 32ULL / elemBytes;
            const uint64_t strideAlign = std::max<uint64_t>(alignElems, 8ULL);
            const uint64_t rowStride = AlignUpU64(contigElems, strideAlign);
            const uint64_t perRowUb = hostCanNativeHalfContig
                ? (3ULL * rowStride * 2ULL)
                : (2ULL * rowStride * elemBytes + ((elemBytes == 2U) ? rowStride * elemBytes : 0ULL) + rowStride * 4ULL);
            const uint64_t fixedUb = (elemBytes == 2U && !hostCanNativeHalfContig) ? (rowStride * 4ULL + 256ULL) : 256ULL;
            if (perRowUb + fixedUb <= ubBudgetBytes) {
                const uint64_t maxRowsByUb = (ubBudgetBytes - fixedUb) / perRowUb;
                rowsPerBatch = std::max<uint64_t>(
                    1ULL, std::min<uint64_t>(MAX_PAD_BLOCK_COUNT, std::min<uint64_t>(outerOutCount, maxRowsByUb)));
            }
        }

        tiling->contigElems = contigElems;
        tiling->outerOutCount = outerOutCount;
        tiling->colTileElems = static_cast<uint32_t>(colTileElems);
        tiling->rowsPerBatch = static_cast<uint16_t>(rowsPerBatch);
        tiling->tileBytes = static_cast<uint32_t>(AlignUpU64(colTileElems * elemBytes, 32ULL));
        tiling->usedCores = static_cast<uint16_t>(usedCores);
        context->SetBlockDim(static_cast<uint32_t>(usedCores));
        context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
        return ge::GRAPH_SUCCESS;
    }

    // Route 4: ROUTE_LAST_DIM_PAD_ACCUM (last dim padded, whole row or ND Super-Plane fits in UB)
    const uint64_t inW = compIn[compRank - 1U];
    const uint64_t outW = compOut[compRank - 1U];
    const uint64_t outerOutCount = totalOut / outW;

    // 4a. High-dim narrow-tail ND Super-Plane path (p21)
    uint32_t spDim = 0U;
    uint64_t subInElems = 0ULL;
    uint64_t subOutElems = 0ULL;
    uint64_t superOuter = 0ULL;
    if (ComputeSuperPlaneSplit(compRank, elemBytes, ubBudgetBytes, calcTargetCores,
                               tiling->inShape, tiling->outShape, spDim, subInElems, subOutElems, superOuter)) {
        const uint64_t spOg = CalcRowGroupSize(subOutElems * elemBytes);
        const uint64_t spUnits = (spOg > 1ULL && superOuter > 1ULL)
                                     ? CeilDivU64(superOuter, spOg)
                                     : superOuter;
        if (spUnits >= calcTargetCores) {
            const uint64_t usedCores = std::min<uint64_t>(calcTargetCores, std::max<uint64_t>(1ULL, spUnits));
            tiling->routeMode = ROUTE_LAST_DIM_PAD_ACCUM;
            tiling->superSplitDim = static_cast<uint8_t>(spDim);
            tiling->contigElems = outW;
            tiling->outerOutCount = outerOutCount;
            tiling->rowsPerBatch = 1U;
            tiling->colTileElems = static_cast<uint32_t>(outW);
            tiling->tileBytes = static_cast<uint32_t>(AlignUpU64(subInElems * elemBytes, 32ULL));
            tiling->usedCores = static_cast<uint16_t>(usedCores);
            context->SetBlockDim(static_cast<uint32_t>(usedCores));
            context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
            return ge::GRAPH_SUCCESS;
        }
    }

    const uint64_t alignElems = 32ULL / elemBytes; // 16 for 2B, 8 for 4B
    const uint64_t strideAlign = std::max<uint64_t>(alignElems, 8ULL);
    const uint64_t padTotal = (inW >= outW) ? (inW - outW) : 0ULL;

    bool outerAllNoPadHost = true;
    for (uint32_t d = 0U; d + 1U < compRank; ++d) {
        if (compPadSum[d] != 0) {
            outerAllNoPadHost = false;
            break;
        }
    }
    const uint64_t outRowExactBytes = outW * elemBytes;
    const uint64_t outOgRows = CalcRowGroupSize(outRowExactBytes);
    const bool outGroupRowsForAlign = (outOgRows > 1ULL && outerOutCount > 1ULL);
    const uint64_t padPartitionUnits = outGroupRowsForAlign ? CeilDivU64(outerOutCount, outOgRows) : outerOutCount;
    const uint64_t padUsedCores = std::min<uint64_t>(calcTargetCores, std::max<uint64_t>(1ULL, padPartitionUnits));

    bool hostCanInPlace = (outW > 1ULL) && (dtypeIdx != 2U || outerAllNoPadHost);
    if (hostCanInPlace) {
        if (hasHostPaddings) {
            const int64_t fW = compFront[compRank - 1U];
            const int64_t bW = compBack[compRank - 1U];
            hostCanInPlace = (padMode == PAD_MODE_REFLECT)
                ? (fW < static_cast<int64_t>(outW) && bW < static_cast<int64_t>(outW))
                : (fW <= static_cast<int64_t>(outW) && bW <= static_cast<int64_t>(outW));
        } else {
            hostCanInPlace = (padMode == PAD_MODE_REFLECT)
                ? (padTotal < outW)
                : (padTotal <= outW);
        }
    }

    uint64_t inPlaceAlignedRowElems = 0ULL;
    uint64_t inPlacePerRowUb = 0ULL;
    uint64_t inPlaceFixedUb = 0ULL;
    if (hostCanInPlace) {
        if (hasHostPaddings) {
            const uint64_t fW = static_cast<uint64_t>(compFront[compRank - 1U]);
            const uint64_t leftPad = (alignElems - (fW % alignElems)) % alignElems;
            const uint64_t totalValid = leftPad + inW;
            inPlaceAlignedRowElems = AlignUpU64(totalValid, alignElems);
            if (leftPad == 0ULL && totalValid == inPlaceAlignedRowElems) {
                inPlaceAlignedRowElems += alignElems;
            }
        } else {
            inPlaceAlignedRowElems = AlignUpU64(inW + (alignElems - 1ULL), alignElems) + alignElems;
        }
        const uint64_t slotRowBytes = inPlaceAlignedRowElems * elemBytes;
        inPlacePerRowUb = 2ULL * slotRowBytes;
        const uint64_t inExactRowBytes = AlignUpU64(inW * elemBytes, 32ULL);
        const uint64_t maxBorderCap = (slotRowBytes <= 1024ULL) ? 32ULL : 8ULL;
        const uint64_t borderCap = outerAllNoPadHost
            ? 1ULL
            : std::max<uint64_t>(1ULL, std::min<uint64_t>(maxBorderCap, 32768ULL / std::max<uint64_t>(32ULL, slotRowBytes)));
        const uint64_t borderInBytes = outerAllNoPadHost
            ? 256ULL
            : std::max<uint64_t>(256ULL, borderCap * std::max<uint64_t>(slotRowBytes, inExactRowBytes));
        const uint64_t borderAccF32Bytes = (elemBytes == 2U && (!outerAllNoPadHost || padMode == PAD_MODE_EDGE || dtypeIdx == 2U))
            ? AlignUpU64((inPlaceAlignedRowElems + 16ULL) * 4ULL, 32ULL)
            : 256ULL;
        const uint64_t maxSide = std::min<uint64_t>(outW + alignElems, padTotal + 2ULL * alignElems);
        const uint64_t packWorkRows =
            (inPlaceAlignedRowElems <= 32ULL && outerOutCount >= 16ULL && padMode != PAD_MODE_EDGE && dtypeIdx != 2U)
                ? 32ULL
                : 1ULL;
        const uint64_t stageRowsTarget = std::min<uint64_t>(32ULL, outerOutCount);
        const uint64_t stageWorkCand = (dtypeIdx == 2U)
            ? std::min<uint64_t>(16384ULL, stageRowsTarget * (AlignUpU64(maxSide * 2ULL, 32ULL) + 2ULL * AlignUpU64(maxSide * 4ULL, 32ULL)))
            : std::min<uint64_t>(16384ULL, stageRowsTarget * AlignUpU64(maxSide * elemBytes, 32ULL));
        const uint64_t edgeWorkBytes = (padMode == PAD_MODE_EDGE)
            ? AlignUpU64((maxSide * 2ULL + 64ULL) * 4ULL, 32ULL)
            : 256ULL;
        const uint64_t packOutRows = (outRowExactBytes < 32ULL && outerOutCount >= 16ULL)
            ? std::min<uint64_t>(512ULL, CeilDivU64(outerOutCount, std::max<uint64_t>(1ULL, padUsedCores)))
            : 0ULL;
        const uint64_t packOutWorkBytes = (packOutRows > 0ULL) ? AlignUpU64(packOutRows * outRowExactBytes, 32ULL) : 0ULL;
        const uint64_t packOutIdxBytes = (packOutRows > 0ULL) ? AlignUpU64(packOutRows * outW * 4ULL, 32ULL) : 0ULL;
        const uint64_t workBytesInPlace = std::max<uint64_t>(
            1024ULL,
            std::max<uint64_t>(std::max<uint64_t>(packWorkRows * AlignUpU64(maxSide * elemBytes, 32ULL), stageWorkCand),
                               std::max<uint64_t>(borderAccF32Bytes * 2ULL, std::max<uint64_t>(edgeWorkBytes, packOutWorkBytes))));
        const uint64_t idxBytesEach = std::max<uint64_t>(256ULL, packWorkRows * AlignUpU64(maxSide * 4ULL, 32ULL));
        inPlaceFixedUb = borderInBytes + workBytesInPlace + 2ULL * idxBytesEach + packOutIdxBytes + 512ULL;
        if (inPlacePerRowUb + inPlaceFixedUb > ubBudgetBytes) {
            hostCanInPlace = false;
        }
    }

    const uint64_t inRowStrideElems = AlignUpU64(inW + 1ULL, strideAlign);
    const uint64_t outRowStrideElems = AlignUpU64(outW, strideAlign);
    const uint64_t inRowBytesT = inRowStrideElems * elemBytes;
    const uint64_t outQueueRowBytes = (elemBytes == 2U) ? (outRowStrideElems * elemBytes) : 0ULL;
    const uint64_t inRowBytesF32 = inRowStrideElems * 4ULL;
    const uint64_t outRowBytesF32 = outRowStrideElems * 4ULL;
    const uint64_t genPerRowUb = 2ULL * inRowBytesT + outQueueRowBytes + inRowBytesF32 + outRowBytesF32;

    const bool reservePackedStageB =
        (inRowStrideElems <= 32ULL && outRowStrideElems <= 32ULL && outerOutCount >= 16ULL &&
         padMode != PAD_MODE_EDGE && outW > 1ULL);
    const uint64_t foldIdxCapElems = reservePackedStageB
        ? MAX_FOLD_IDX_ELEMS
        : std::min<uint64_t>(MAX_FOLD_IDX_ELEMS, AlignUpU64(padTotal * 2ULL + 256ULL, 8ULL));
    const uint64_t centerIdxBytes = outRowBytesF32;
    const uint64_t foldIdxBytes = foldIdxCapElems * 4ULL;
    uint64_t workBytes = std::max<uint64_t>(256ULL, inRowBytesF32 * 2ULL + 256ULL);
    if (reservePackedStageB) {
        workBytes = std::max<uint64_t>(workBytes, 64ULL * outRowBytesF32 + 256ULL);
    }
    const uint64_t genFixedUb = workBytes + centerIdxBytes + foldIdxBytes;

    const uint64_t perRowUb = hostCanInPlace ? inPlacePerRowUb : genPerRowUb;
    const uint64_t fixedUb = hostCanInPlace ? inPlaceFixedUb : genFixedUb;

    const bool allowColSplit = !outGroupRowsForAlign && (outW >= 2048ULL || totalOutBytes >= 32768ULL);

    if (inW <= MAX_ROW_ACCUM_IN_W &&
        perRowUb + fixedUb <= ubBudgetBytes &&
        !(padUsedCores < calcTargetCores && allowColSplit)) {
        tiling->routeMode = (outerAllNoPadHost && hostCanInPlace)
            ? ROUTE_W_PAD_ONLY
            : ROUTE_LAST_DIM_PAD_ACCUM;
        tiling->useInPlacePad = hostCanInPlace ? 1U : 0U;
        const uint64_t maxRowsByUb = (ubBudgetBytes - fixedUb) / perRowUb;
        const uint64_t rowsPerBatch = std::max<uint64_t>(
            1ULL, std::min<uint64_t>(MAX_PAD_BLOCK_COUNT, std::min<uint64_t>(outerOutCount, maxRowsByUb)));

        tiling->contigElems = outW;
        tiling->outerOutCount = outerOutCount;
        tiling->rowsPerBatch = static_cast<uint16_t>(rowsPerBatch);
        tiling->colTileElems = static_cast<uint32_t>(outW);
        tiling->tileBytes = static_cast<uint32_t>(rowsPerBatch * (hostCanInPlace ? (inPlaceAlignedRowElems * elemBytes) : inRowBytesT));
        tiling->usedCores = static_cast<uint16_t>(padUsedCores);
        context->SetBlockDim(static_cast<uint32_t>(padUsedCores));
        context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
        return ge::GRAPH_SUCCESS;
    }

    // Route 5: ROUTE_GENERIC_ND_HUGE (huge last dim or wide row col-split)
    tiling->routeMode = ROUTE_GENERIC_ND_HUGE;
    // UB: inQueue(2) + [outQueue1(1) if 2B] + accBuf(fp32) + workBuf(2*fp32) + gatherIdx(u32)
    const uint64_t perElemUb = (elemBytes == 4U) ? 24ULL : 22ULL;
    uint64_t colTileElems = AlignDownU64((ubBudgetBytes - 1024ULL) / perElemUb, 16ULL);
    colTileElems = std::max<uint64_t>(16ULL, std::min<uint64_t>(colTileElems, 16384ULL));
    if (outW < colTileElems) {
        colTileElems = outW;
    }
    if (allowColSplit && outerOutCount < calcTargetCores) {
        const uint64_t colSplits = CeilDivU64(calcTargetCores, outerOutCount);
        uint64_t splitElems = AlignDownU64(outW / colSplits, 16ULL);
        if (splitElems < 2048ULL) {
            splitElems = 2048ULL;
        }
        colTileElems = std::min<uint64_t>(colTileElems, splitElems);
    }

    const uint64_t numColBlocks = CeilDivU64(outW, colTileElems);
    const uint64_t partitionUnits = outGroupRowsForAlign ? CeilDivU64(outerOutCount, outOgRows) : (outerOutCount * numColBlocks);
    const uint64_t usedCores = std::min<uint64_t>(calcTargetCores, std::max<uint64_t>(1ULL, partitionUnits));

    tiling->contigElems = outW;
    tiling->outerOutCount = outerOutCount;
    tiling->rowsPerBatch = 1U;
    tiling->colTileElems = static_cast<uint32_t>(colTileElems);
    tiling->tileBytes = static_cast<uint32_t>(AlignUpU64(colTileElems * elemBytes, 32ULL));
    tiling->usedCores = static_cast<uint16_t>(usedCores);
    context->SetBlockDim(static_cast<uint32_t>(usedCores));
    context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForPadV3Grad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct PadV3GradCompileInfo {};

IMPL_OP_OPTILING(PadV3Grad)
    .Tiling(PadV3GradTilingFunc)
    .TilingParse<PadV3GradCompileInfo>(TilingParseForPadV3Grad)
    .TilingInputsDataDependency({INDEX_PADDINGS});

} // namespace optiling
