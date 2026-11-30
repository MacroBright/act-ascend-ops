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

static void ComputeStrides(uint32_t rank, const uint64_t* shape, uint64_t* stride)
{
    uint64_t s = 1ULL;
    for (int32_t d = static_cast<int32_t>(rank) - 1; d >= 0; --d) {
        stride[d] = s;
        s *= shape[d];
    }
}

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
        default:
            routeGroup = 4U;
            break;
    }
    const uint32_t schMode = dtypeIdx * 5U + routeGroup;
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
        default:  return GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_14);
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
    tiling->padMode = padMode;
    tiling->elemBytes = elemBytes;
    tiling->paddingsElemBytes = paddingsElemBytes;
    tiling->paddingsContiguous = paddingsContiguous ? 1U : 0U;
    tiling->rawRank = static_cast<uint32_t>(rawRank);
    tiling->ubBudgetBytes = ubBudgetBytes;

    // 3. Extract rawInShape and totalIn
    uint64_t rawInShape[PADV3GRAD_MAX_DIMS] = {0ULL};
    uint64_t totalIn = 1ULL;
    for (size_t d = 0U; d < rawRank; ++d) {
        const int64_t dim = xShape.GetDim(d);
        if (dim < 0) {
            OP_LOGE(context, "input x dim[%zu] is negative (%ld).", d, dim);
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
    tiling->paddingsElemBytes = paddingsElemBytes;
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
                if (od < 0 || static_cast<uint64_t>(od) > rawInShape[d]) {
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
            tiling->rank = static_cast<uint32_t>(rawRank);
            for (size_t d = 0U; d < rawRank; ++d) {
                tiling->inShape[d] = rawInShape[d];
            }
            ComputeStrides(static_cast<uint32_t>(rawRank), tiling->inShape, tiling->inStride);

            uint64_t fallbackTotalOut = 0ULL;
            if (yStorageShape != nullptr && yStorageShape->GetStorageShape().GetDimNum() == rawRank) {
                fallbackTotalOut = 1ULL;
                for (size_t d = 0U; d < rawRank; ++d) {
                    const int64_t od = yStorageShape->GetStorageShape().GetDim(d);
                    tiling->outShape[d] = (od > 0) ? static_cast<uint64_t>(od) : 0ULL;
                    if (!SafeMulU64(fallbackTotalOut, tiling->outShape[d], fallbackTotalOut)) {
                        fallbackTotalOut = 0ULL;
                        break;
                    }
                }
                ComputeStrides(static_cast<uint32_t>(rawRank), tiling->outShape, tiling->outStride);
            }
            tiling->totalOut = fallbackTotalOut;
            tiling->routeMode = (totalIn == 0ULL) ? ROUTE_EMPTY : ROUTE_GENERIC_ND_HUGE;
            tiling->usedCores = 1U;
            const uint64_t perElem = 3ULL * elemBytes + 8ULL;
            const uint64_t maxTileElems = AlignDownU64(ubBudgetBytes / perElem, 16ULL);
            tiling->colTileElems = static_cast<uint32_t>(
                std::max<uint64_t>(16ULL, std::min<uint64_t>(maxTileElems, 4096ULL)));
            tiling->tileBytes = static_cast<uint64_t>(tiling->colTileElems) * elemBytes;
            tiling->rowsPerBatch = 1U;

            context->SetBlockDim(1U);
            context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
            return ge::GRAPH_SUCCESS;
        }
        tiling->hasHostOutShape = 1U;
    } else {
        // 6. Validate host paddings and compute rawOutShape / rawPadSum
        for (size_t d = 0U; d < rawRank; ++d) {
            if (rawPadFront[d] < 0 || rawPadBack[d] < 0) {
                OP_LOGE(context, "negative padding at dim %zu: front=%ld, back=%ld.",
                        d, rawPadFront[d], rawPadBack[d]);
                return ge::GRAPH_FAILED;
            }
            const int64_t outDim = static_cast<int64_t>(rawInShape[d]) - rawPadFront[d] - rawPadBack[d];
            if (outDim < 0) {
                OP_LOGE(context, "negative output dim at dim %zu: %ld.", d, outDim);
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
        tiling->rank = static_cast<uint32_t>(rawRank);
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
        tiling->inShape[0] = totalOut;
        tiling->outShape[0] = totalOut;
        tiling->inStride[0] = 1ULL;
        tiling->outStride[0] = 1ULL;
        tiling->padFront[0] = 0LL;
        tiling->padBack[0] = 0LL;
        tiling->contigElems = totalOut;
        tiling->outerOutCount = 1ULL;

        const uint64_t halfUb = AlignDownU64(ubBudgetBytes / 2ULL, 32ULL);
        tiling->tileBytes = std::max<uint64_t>(32ULL, std::min<uint64_t>(MAX_COPY_TILE_BYTES, halfUb));

        uint64_t usedCores = baseTargetCores;
        if (totalOutBytes < 32ULL) {
            usedCores = 1ULL;
        } else {
            const uint64_t maxAlignedCores = std::max<uint64_t>(1ULL, totalOutBytes / 32ULL);
            usedCores = std::min<uint64_t>(usedCores, maxAlignedCores);
        }
        tiling->usedCores = static_cast<uint32_t>(usedCores);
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
    uint32_t compRawDim[PADV3GRAD_MAX_DIMS] = {
        0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU,
        0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU};
    uint64_t compPadScale[PADV3GRAD_MAX_DIMS] = {1ULL, 1ULL, 1ULL, 1ULL, 1ULL, 1ULL, 1ULL, 1ULL};
    uint32_t compRank = 0U;

    for (size_t d = 0U; d < rawRank; ++d) {
        const bool curNoPad = (rawPadSum[d] == 0);
        // Drop degenerate unpadded dim of size 1
        if (curNoPad && rawOutShape[d] == 1ULL) {
            continue;
        }
        if (compRank > 0U && curNoPad && compPadSum[compRank - 1U] == 0) {
            compIn[compRank - 1U] *= rawInShape[d];
            compOut[compRank - 1U] *= rawOutShape[d];
        } else {
            compIn[compRank] = rawInShape[d];
            compOut[compRank] = rawOutShape[d];
            compFront[compRank] = rawPadFront[d];
            compBack[compRank] = rawPadBack[d];
            compPadSum[compRank] = rawPadSum[d];
            compRawDim[compRank] = curNoPad ? 0xFFFFFFFFU : static_cast<uint32_t>(d);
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
        compRawDim[0] = 0xFFFFFFFFU;
        compPadScale[0] = 1ULL;
    }

    // For constant mode, if last dim has no pad and compRank >= 2, fold last dim into dim[compRank - 2]
    // so that the last dimension always represents the maximal contiguous slice!
    if (padMode == PAD_MODE_CONSTANT && compRank >= 2U && compPadSum[compRank - 1U] == 0) {
        const uint64_t tail = compOut[compRank - 1U];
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

    tiling->rank = compRank;
    for (uint32_t d = 0U; d < compRank; ++d) {
        tiling->inShape[d] = compIn[d];
        tiling->outShape[d] = compOut[d];
        tiling->padFront[d] = compFront[d];
        tiling->padBack[d] = compBack[d];
        tiling->compRawDim[d] = compRawDim[d];
        tiling->compPadScale[d] = compPadScale[d];
    }
    ComputeStrides(compRank, tiling->inShape, tiling->inStride);
    ComputeStrides(compRank, tiling->outShape, tiling->outStride);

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
        tiling->tileBytes = tileBytes;

        const uint64_t ogRows = CalcRowAlign32(rowBytes);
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
        tiling->rowsPerBatch = static_cast<uint32_t>(rowsPerBatch);
        tiling->usedCores = static_cast<uint32_t>(usedCores);
        context->SetBlockDim(static_cast<uint32_t>(usedCores));
        context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
        return ge::GRAPH_SUCCESS;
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
        const uint64_t ogRows = CalcRowAlign32(rowBytes);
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

        // Check if whole d_inner (compRank - 2) slice batching fits UB without hurting core parallelism
        bool useWholeInnerSlice = false;
        uint64_t wholeUsedCores = 1ULL;
        if (compRank >= 2U && colTileElems == contigElems) {
            const uint64_t inInner = compIn[compRank - 2U];
            const uint64_t outInner = compOut[compRank - 2U];
            const uint64_t superOuter = outerOutCount / outInner;
            const uint64_t alignElems = 32ULL / elemBytes;
            const uint64_t contigStride = AlignUpU64(contigElems, alignElems);
            const uint64_t inSliceBytes = std::max<uint64_t>(256ULL, inInner * contigStride * elemBytes);
            const uint64_t inPlaneF32Bytes = std::max<uint64_t>(256ULL, inInner * contigStride * 4ULL);
            const uint64_t outPlaneF32Bytes = std::max<uint64_t>(256ULL, outInner * contigStride * 4ULL);
            const uint64_t castChunkRows = std::min<uint64_t>(inInner, 16ULL);
            const uint64_t workBytes = (elemBytes == 2U) ? (castChunkRows * contigStride * 4ULL) : 0ULL;
            const uint64_t totalSliceUb = inSliceBytes + inPlaneF32Bytes + outPlaneF32Bytes + workBytes;

            if (inInner <= MAX_PAD_BLOCK_COUNT &&
                outInner <= MAX_PAD_BLOCK_COUNT &&
                totalSliceUb + 256ULL <= ubBudgetBytes &&
                superOuter >= calcTargetCores) {
                const uint64_t sliceBytes = outInner * rowBytes;
                const uint64_t sliceOg = CalcRowAlign32(sliceBytes);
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
            tiling->rowsPerBatch = 2U; // Flag: whole d_inner slice batching
            tiling->tileBytes = AlignUpU64(colTileElems * elemBytes, 32ULL);
            tiling->usedCores = static_cast<uint32_t>(wholeUsedCores);
            context->SetBlockDim(static_cast<uint32_t>(wholeUsedCores));
            context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
            return ge::GRAPH_SUCCESS;
        }

        const uint64_t numColBlocks = CeilDivU64(contigElems, colTileElems);
        const uint64_t partitionUnits = groupRowsForAlign ? CeilDivU64(outerOutCount, ogRows) : (outerOutCount * numColBlocks);
        const uint64_t usedCores = std::min<uint64_t>(calcTargetCores, std::max<uint64_t>(1ULL, partitionUnits));

        tiling->contigElems = contigElems;
        tiling->outerOutCount = outerOutCount;
        tiling->colTileElems = static_cast<uint32_t>(colTileElems);
        tiling->rowsPerBatch = 1U;
        tiling->tileBytes = AlignUpU64(colTileElems * elemBytes, 32ULL);
        tiling->usedCores = static_cast<uint32_t>(usedCores);
        context->SetBlockDim(static_cast<uint32_t>(usedCores));
        context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
        return ge::GRAPH_SUCCESS;
    }

    // Route 4: ROUTE_LAST_DIM_PAD_ACCUM (last dim padded, whole row fits in UB)
    const uint64_t inW = compIn[compRank - 1U];
    const uint64_t outW = compOut[compRank - 1U];
    const uint64_t outerOutCount = totalOut / outW;
    const uint64_t alignElems = 32ULL / elemBytes; // 16 for 2B, 8 for 4B
    const uint64_t strideAlign = std::max<uint64_t>(alignElems, 8ULL);
    const uint64_t inRowStrideElems = AlignUpU64(inW + 1ULL, strideAlign);
    const uint64_t outRowStrideElems = AlignUpU64(outW, strideAlign);
    const uint64_t inRowBytesT = inRowStrideElems * elemBytes;
    const uint64_t outQueueRowBytes = (elemBytes == 2U) ? (outRowStrideElems * elemBytes) : 0ULL;
    const uint64_t inRowBytesF32 = inRowStrideElems * 4ULL;
    const uint64_t outRowBytesF32 = outRowStrideElems * 4ULL;
    const uint64_t perRowUb = 2ULL * inRowBytesT + outQueueRowBytes + inRowBytesF32 + outRowBytesF32;

    const uint64_t padTotal = (inW >= outW) ? (inW - outW) : 0ULL;
    const uint64_t foldIdxCapElems = std::min<uint64_t>(
        MAX_FOLD_IDX_ELEMS, AlignUpU64(padTotal * 2ULL + 256ULL, 8ULL));
    const uint64_t centerIdxBytes = outRowBytesF32;
    const uint64_t foldIdxBytes = foldIdxCapElems * 4ULL;
    const uint64_t workBytes = std::max<uint64_t>(256ULL, inRowBytesF32 * 2ULL + 256ULL);
    const uint64_t fixedUb = workBytes + centerIdxBytes + foldIdxBytes;

    const uint64_t outRowExactBytes = outW * elemBytes;
    const uint64_t outOgRows = CalcRowAlign32(outRowExactBytes);
    const bool outGroupRowsForAlign = (outOgRows > 1ULL && outerOutCount > 1ULL);

    if (inW <= MAX_ROW_ACCUM_IN_W && perRowUb + fixedUb <= ubBudgetBytes) {
        tiling->routeMode = ROUTE_LAST_DIM_PAD_ACCUM;
        const uint64_t maxRowsByUb = (ubBudgetBytes - fixedUb) / perRowUb;
        const uint64_t rowsPerBatch = std::max<uint64_t>(
            1ULL, std::min<uint64_t>(MAX_PAD_BLOCK_COUNT, std::min<uint64_t>(outerOutCount, maxRowsByUb)));
        const uint64_t partitionUnits = outGroupRowsForAlign ? CeilDivU64(outerOutCount, outOgRows) : outerOutCount;
        const uint64_t usedCores = std::min<uint64_t>(calcTargetCores, std::max<uint64_t>(1ULL, partitionUnits));

        tiling->contigElems = outW;
        tiling->outerOutCount = outerOutCount;
        tiling->rowsPerBatch = static_cast<uint32_t>(rowsPerBatch);
        tiling->colTileElems = static_cast<uint32_t>(outW);
        tiling->tileBytes = rowsPerBatch * inRowBytesT;
        tiling->usedCores = static_cast<uint32_t>(usedCores);
        context->SetBlockDim(static_cast<uint32_t>(usedCores));
        context->SetTilingKey(MakePadV3GradTilingKey(dtypeIdx, tiling->routeMode));
        return ge::GRAPH_SUCCESS;
    }

    // Route 5: ROUTE_GENERIC_ND_HUGE (huge last dim exceeding UB)
    tiling->routeMode = ROUTE_GENERIC_ND_HUGE;
    // UB: inQueue(2) + [outQueue1(1) if 2B] + accBuf(fp32) + workBuf(2*fp32) + gatherIdx(u32)
    const uint64_t perElemUb = (elemBytes == 4U) ? 24ULL : 22ULL;
    uint64_t colTileElems = AlignDownU64((ubBudgetBytes - 1024ULL) / perElemUb, 16ULL);
    colTileElems = std::max<uint64_t>(16ULL, std::min<uint64_t>(colTileElems, 16384ULL));
    if (outW < colTileElems) {
        colTileElems = outW;
    }

    const uint64_t numColBlocks = CeilDivU64(outW, colTileElems);
    const uint64_t partitionUnits = outGroupRowsForAlign ? CeilDivU64(outerOutCount, outOgRows) : (outerOutCount * numColBlocks);
    const uint64_t usedCores = std::min<uint64_t>(calcTargetCores, std::max<uint64_t>(1ULL, partitionUnits));

    tiling->contigElems = outW;
    tiling->outerOutCount = outerOutCount;
    tiling->rowsPerBatch = 1U;
    tiling->colTileElems = static_cast<uint32_t>(colTileElems);
    tiling->tileBytes = AlignUpU64(colTileElems * elemBytes, 32ULL);
    tiling->usedCores = static_cast<uint32_t>(usedCores);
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
