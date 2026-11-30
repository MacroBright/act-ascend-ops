/*!
 * \file strided_slice_grad_tiling.cpp
 * \brief StridedSliceGrad 算子 Tiling 实现（Host-Const 可选直通 + Device-GM 兜底，5 路分层路由）
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/op_def_registry.h"
#include "../op_kernel/strided_slice_grad_tiling_data.h"
#include "../op_kernel/strided_slice_grad_tiling_key.h"

namespace optiling {

namespace {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr size_t IN_SHAPE_IDX = 0;
constexpr size_t IN_BEGIN_IDX = 1;
constexpr size_t IN_END_IDX = 2;
constexpr size_t IN_STRIDES_IDX = 3;
constexpr size_t IN_DY_IDX = 4;
constexpr size_t OUT_Y_IDX = 0;

constexpr size_t ATTR_BEGIN_MASK_IDX = 0;
constexpr size_t ATTR_END_MASK_IDX = 1;
constexpr size_t ATTR_ELLIPSIS_MASK_IDX = 2;
constexpr size_t ATTR_NEW_AXIS_MASK_IDX = 3;
constexpr size_t ATTR_SHRINK_AXIS_MASK_IDX = 4;

constexpr uint64_t RESERVED_UB_BYTES = 16384ULL;    // 16 KB 安全余量
constexpr uint64_t MIN_BYTES_PER_CORE = 16384ULL;   // 16 KB 最小单核粒度
constexpr uint64_t MAX_TILE_BYTES = 65536ULL;       // 64 KB 单槽上限
constexpr uint64_t ALIGN_32B = 32ULL;
constexpr uint64_t SPARSE_MAX_DY_ELEMS = 16384ULL;

inline uint64_t AlignDown32(uint64_t val)
{
    return val & ~static_cast<uint64_t>(31ULL);
}

inline uint64_t CeilDivU64(uint64_t a, uint64_t b)
{
    return (b == 0ULL) ? 0ULL : ((a + b - 1ULL) / b);
}

inline bool SafeMulU64(uint64_t lhs, uint64_t rhs, uint64_t& out)
{
    if (lhs == 0ULL || rhs == 0ULL) {
        out = 0ULL;
        return true;
    }
    if (lhs > std::numeric_limits<uint64_t>::max() / rhs) {
        return false;
    }
    out = lhs * rhs;
    return true;
}

inline uint64_t CalcRowAlign32(uint64_t rowBytes)
{
    uint64_t a = rowBytes & 31ULL;
    if (a == 0ULL) {
        return 1ULL;
    }
    uint64_t b = 32ULL;
    while (a != 0ULL) {
        uint64_t t = b % a;
        b = a;
        a = t;
    }
    return 32ULL / b;
}

inline bool ResolveElemBytesAndKey(ge::DataType dtype, uint32_t& elemBytes, uint64_t& tilingKey)
{
    tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_SCH_MODE_0);
    switch (dtype) {
        case ge::DT_INT8:
        case ge::DT_UINT8:
        case ge::DT_BOOL:
            elemBytes = 1U;
            return true;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            elemBytes = 2U;
            return true;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
        case ge::DT_COMPLEX32:
            elemBytes = 4U;
            return true;
        case ge::DT_INT64:
        case ge::DT_UINT64:
        case ge::DT_DOUBLE:
        case ge::DT_COMPLEX64:
            elemBytes = 8U;
            return true;
        default:
            return false;
    }
}

inline bool ResolveIndexBytes(ge::DataType dtype, uint32_t& indexBytes)
{
    if (dtype == ge::DT_INT32) {
        indexBytes = 4U;
        return true;
    }
    if (dtype == ge::DT_INT64) {
        indexBytes = 8U;
        return true;
    }
    return false;
}

inline bool ReadConstIntArray(
    const gert::Tensor* tensor, uint32_t expectedLen, uint32_t maxLen, int64_t* outBuf)
{
    if (expectedLen == 0U) {
        return true;
    }
    if (tensor == nullptr || expectedLen > maxLen) {
        return false;
    }
    const gert::TensorPlacement placement = tensor->GetPlacement();
    if (placement != gert::kOnHost && placement != gert::kFollowing) {
        return false;
    }
    if (tensor->GetShapeSize() != static_cast<int64_t>(expectedLen)) {
        return false;
    }
    const ge::DataType dtype = tensor->GetDataType();
    if (dtype == ge::DT_INT32) {
        const int32_t* data = tensor->GetData<int32_t>();
        if (data == nullptr) {
            return false;
        }
        for (uint32_t i = 0U; i < expectedLen; ++i) {
            outBuf[i] = static_cast<int64_t>(data[i]);
        }
        return true;
    }
    if (dtype == ge::DT_INT64) {
        const int64_t* data = tensor->GetData<int64_t>();
        if (data == nullptr) {
            return false;
        }
        for (uint32_t i = 0U; i < expectedLen; ++i) {
            outBuf[i] = data[i];
        }
        return true;
    }
    return false;
}

inline int64_t ClampI64(int64_t val, int64_t lo, int64_t hi)
{
    if (val < lo) {
        return lo;
    }
    if (val > hi) {
        return hi;
    }
    return val;
}

// Host 侧 5-Mask 规范化 + 轴折叠 + 路由决策（与 Kernel 侧逻辑完全同构）
bool NormalizeAndFoldHost(
    uint32_t origRank, const int64_t* rawShape,
    uint32_t specLen, const int64_t* rawBegin, const int64_t* rawEnd, const int64_t* rawStrides,
    uint64_t beginMask, uint64_t endMask, uint64_t ellipsisMask, uint64_t newAxisMask, uint64_t shrinkAxisMask,
    uint64_t totalOutElems, uint64_t totalDyElems,
    uint32_t& outEffRank, uint32_t& outRouteMode,
    int64_t* outYShape, int64_t* outDyShape, int64_t* outBegin, int64_t* outEnd, int64_t* outStrides)
{
    if (totalOutElems == 0ULL) {
        outEffRank = 0U;
        outRouteMode = ROUTE_EMPTY_CLEAR;
        return true;
    }
    if (totalDyElems == 0ULL) {
        outEffRank = 0U;
        outRouteMode = ROUTE_EMPTY_CLEAR;
        return true;
    }
    if (origRank == 0U) {
        outEffRank = 1U;
        outYShape[0] = 1;
        outDyShape[0] = 1;
        outBegin[0] = 0;
        outEnd[0] = 1;
        outStrides[0] = 1;
        outRouteMode = ROUTE_CONTIGUOUS_COPY;
        return true;
    }

    int64_t yDim[MAX_SSG_DIMS] = {0};
    int64_t pDim[MAX_SSG_DIMS] = {0};
    int64_t nBegin[MAX_SSG_DIMS] = {0};
    int64_t nEnd[MAX_SSG_DIMS] = {0};
    int64_t nStride[MAX_SSG_DIMS] = {0};
    bool isEmptySlice = false;

    for (uint32_t attempt = 0U; attempt < 2U; ++attempt) {
        const uint64_t curNewAxisMask = (attempt == 0U) ? newAxisMask : 0ULL;
        isEmptySlice = false;

        // Step 1: BuildSparseSpec
        int32_t ellipsisIdx = -1;
        for (uint32_t i = 0U; i < specLen; ++i) {
            if (((ellipsisMask >> i) & 1ULL) != 0ULL) {
                if (ellipsisIdx >= 0) {
                    return false; // 多个 ellipsis 非法
                }
                ellipsisIdx = static_cast<int32_t>(i);
            }
        }

        uint32_t effSpecLen = specLen;
        uint64_t effEllipsisMask = ellipsisMask;
        uint32_t numAddAxisAfterEllipsis = 0U;
        if (ellipsisIdx < 0) {
            effEllipsisMask |= (1ULL << specLen);
            effSpecLen = specLen + 1U;
        } else {
            for (uint32_t i = static_cast<uint32_t>(ellipsisIdx) + 1U; i < specLen; ++i) {
                if (((curNewAxisMask >> i) & 1ULL) != 0ULL) {
                    ++numAddAxisAfterEllipsis;
                }
            }
        }

        // Step 2: BuildDenseSpec
        int64_t denseBegin[MAX_SSG_DIMS] = {0};
        int64_t denseEnd[MAX_SSG_DIMS] = {0};
        int64_t denseStrides[MAX_SSG_DIMS] = {0};
        uint64_t denseBeginMask = 0ULL;
        uint64_t denseEndMask = 0ULL;
        uint64_t denseShrinkMask = 0ULL;

        uint32_t fullIndex = 0U;
        for (uint32_t i = 0U; i < effSpecLen; ++i) {
            if (((effEllipsisMask >> i) & 1ULL) != 0ULL) {
                int64_t nextIndex = static_cast<int64_t>(origRank) -
                                    static_cast<int64_t>(effSpecLen - i) + 1 +
                                    static_cast<int64_t>(numAddAxisAfterEllipsis);
                if (nextIndex < static_cast<int64_t>(fullIndex)) {
                    nextIndex = static_cast<int64_t>(fullIndex);
                }
                if (nextIndex > static_cast<int64_t>(origRank)) {
                    nextIndex = static_cast<int64_t>(origRank);
                }
                for (; fullIndex < static_cast<uint32_t>(nextIndex); ++fullIndex) {
                    denseBegin[fullIndex] = 0;
                    denseEnd[fullIndex] = 0;
                    denseStrides[fullIndex] = 1;
                    denseBeginMask |= (1ULL << fullIndex);
                    denseEndMask |= (1ULL << fullIndex);
                }
            } else if (((curNewAxisMask >> i) & 1ULL) != 0ULL) {
                continue;
            } else if (fullIndex < origRank) {
                denseBegin[fullIndex] = rawBegin[i];
                denseEnd[fullIndex] = rawEnd[i];
                denseStrides[fullIndex] = rawStrides[i];
                if (((beginMask >> i) & 1ULL) != 0ULL) {
                    denseBeginMask |= (1ULL << fullIndex);
                }
                if (((endMask >> i) & 1ULL) != 0ULL) {
                    denseEndMask |= (1ULL << fullIndex);
                }
                if (((shrinkAxisMask >> i) & 1ULL) != 0ULL) {
                    denseShrinkMask |= (1ULL << fullIndex);
                }
                ++fullIndex;
            }
        }
        for (; fullIndex < origRank; ++fullIndex) {
            denseBegin[fullIndex] = 0;
            denseEnd[fullIndex] = 0;
            denseStrides[fullIndex] = 1;
            denseBeginMask |= (1ULL << fullIndex);
            denseEndMask |= (1ULL << fullIndex);
        }

        // Step 3: BuildProcessingData
        uint64_t expectedDyElems = 1ULL;
        for (uint32_t d = 0U; d < origRank; ++d) {
            const int64_t dim = rawShape[d];
            const int64_t stride = denseStrides[d];
            yDim[d] = dim;

            if (((denseShrinkMask >> d) & 1ULL) != 0ULL) {
                int64_t b = denseBegin[d];
                if (b < 0) {
                    b += dim;
                }
                if (b < 0 || b >= dim) {
                    pDim[d] = 0;
                    isEmptySlice = true;
                } else {
                    nBegin[d] = b;
                    nEnd[d] = b + 1;
                    nStride[d] = 1;
                    pDim[d] = 1;
                }
            } else if (stride == 0) {
                pDim[d] = 0;
                isEmptySlice = true;
            } else if (stride > 0) {
                int64_t b = 0;
                if (((denseBeginMask >> d) & 1ULL) == 0ULL) {
                    b = denseBegin[d];
                    if (b < 0) {
                        b += dim;
                    }
                    b = ClampI64(b, 0, dim);
                }
                int64_t e = dim;
                if (((denseEndMask >> d) & 1ULL) == 0ULL) {
                    e = denseEnd[d];
                    if (e < 0) {
                        e += dim;
                    }
                    e = ClampI64(e, 0, dim);
                }
                nBegin[d] = b;
                nEnd[d] = e;
                nStride[d] = stride;
                if (e <= b) {
                    pDim[d] = 0;
                    isEmptySlice = true;
                } else {
                    pDim[d] = (e - b - 1) / stride + 1;
                }
            } else {
                const int64_t step = -stride;
                int64_t b = dim - 1;
                if (((denseBeginMask >> d) & 1ULL) == 0ULL) {
                    b = denseBegin[d];
                    if (b < 0) {
                        b += dim;
                    }
                    b = ClampI64(b, -1, dim - 1);
                }
                int64_t e = -1;
                if (((denseEndMask >> d) & 1ULL) == 0ULL) {
                    e = denseEnd[d];
                    if (e < 0) {
                        e += dim;
                    }
                    e = ClampI64(e, -1, dim - 1);
                }
                nBegin[d] = b;
                nEnd[d] = e;
                nStride[d] = stride;
                if (e >= b) {
                    pDim[d] = 0;
                    isEmptySlice = true;
                } else {
                    pDim[d] = (b - e - 1) / step + 1;
                }
            }
            if (pDim[d] == 1) {
                nEnd[d] = nBegin[d] + 1;
                nStride[d] = 1;
            }
            if (isEmptySlice) {
                expectedDyElems = 0ULL;
            } else if (!SafeMulU64(expectedDyElems, static_cast<uint64_t>(pDim[d]), expectedDyElems)) {
                expectedDyElems = std::numeric_limits<uint64_t>::max();
            }
        }

        if (expectedDyElems == totalDyElems || curNewAxisMask == 0ULL) {
            break;
        }
    }

    if (isEmptySlice) {
        outEffRank = 0U;
        outRouteMode = ROUTE_EMPTY_CLEAR;
        return true;
    }

    // Step 4: 剔除退化全 1 轴 + 无损合并相邻连续轴
    uint32_t rank = 0U;
    for (uint32_t d = 0U; d < origRank; ++d) {
        if (yDim[d] == 1 && pDim[d] == 1 && nBegin[d] == 0) {
            continue;
        }
        outYShape[rank] = yDim[d];
        outDyShape[rank] = pDim[d];
        outBegin[rank] = nBegin[d];
        outEnd[rank] = nEnd[d];
        outStrides[rank] = nStride[d];
        ++rank;
    }
    if (rank == 0U) {
        rank = 1U;
        outYShape[0] = 1;
        outDyShape[0] = 1;
        outBegin[0] = 0;
        outEnd[0] = 1;
        outStrides[0] = 1;
    }

    // 合并 (stride==1 轴) + (紧邻全切片轴)
    uint32_t writeIdx = 0U;
    for (uint32_t readIdx = 1U; readIdx < rank; ++readIdx) {
        const bool curFullSlice =
            (outBegin[readIdx] == 0 && outEnd[readIdx] == outYShape[readIdx] && outStrides[readIdx] == 1);
        const bool prevContiguous = (outStrides[writeIdx] == 1);
        if (prevContiguous && curFullSlice) {
            const int64_t nextDim = outYShape[readIdx];
            outYShape[writeIdx] *= nextDim;
            outDyShape[writeIdx] *= nextDim;
            outBegin[writeIdx] *= nextDim;
            outEnd[writeIdx] *= nextDim;
        } else {
            ++writeIdx;
            if (writeIdx != readIdx) {
                outYShape[writeIdx] = outYShape[readIdx];
                outDyShape[writeIdx] = outDyShape[readIdx];
                outBegin[writeIdx] = outBegin[readIdx];
                outEnd[writeIdx] = outEnd[readIdx];
                outStrides[writeIdx] = outStrides[readIdx];
            }
        }
    }
    outEffRank = writeIdx + 1U;

    // 路由判定
    if (outEffRank == 1U && outStrides[0] == 1 && outBegin[0] == 0 && outEnd[0] == outYShape[0]) {
        outRouteMode = ROUTE_CONTIGUOUS_COPY;
    } else if (outStrides[outEffRank - 1U] == 1) {
        outRouteMode = ROUTE_LAST_DIM_CONTIGUOUS;
    } else if (totalOutElems > 8ULL * totalDyElems && totalDyElems <= SPARSE_MAX_DY_ELEMS) {
        outRouteMode = ROUTE_SPARSE_CLEAR_SCATTER;
    } else {
        outRouteMode = ROUTE_STRIDED_UB_SCATTER;
    }
    return true;
}

} // namespace

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is %ld, must be > 0", coreNum), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0ULL, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus StridedSliceGradTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0ULL;
    int64_t coreNumSigned = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNumSigned) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    if (ubSize <= RESERVED_UB_BYTES + 1024ULL) {
        OP_LOGE(context, "ubSize %lu is too small.", ubSize);
        return ge::GRAPH_FAILED;
    }
    const uint64_t ubBudget = ubSize - RESERVED_UB_BYTES;
    const uint64_t coreNum = static_cast<uint64_t>(coreNumSigned);

    // 1. 校验输入输出 dtype 与位宽 TilingKey
    auto shapeDesc = context->GetInputDesc(IN_SHAPE_IDX);
    auto beginDesc = context->GetInputDesc(IN_BEGIN_IDX);
    auto endDesc = context->GetInputDesc(IN_END_IDX);
    auto stridesDesc = context->GetInputDesc(IN_STRIDES_IDX);
    auto dyDesc = context->GetInputDesc(IN_DY_IDX);
    auto yDesc = context->GetOutputDesc(OUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, beginDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, endDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, stridesDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyDesc);

    uint32_t elemBytes = 0U;
    uint64_t tilingKey = 0ULL;
    if (!ResolveElemBytesAndKey(dyDesc->GetDataType(), elemBytes, tilingKey)) {
        OP_LOGE(context, "unsupported dy dtype %d.", static_cast<int>(dyDesc->GetDataType()));
        return ge::GRAPH_FAILED;
    }
    if (yDesc != nullptr && yDesc->GetDataType() != dyDesc->GetDataType()) {
        OP_LOGE(context, "output y dtype differs from dy dtype.");
        return ge::GRAPH_FAILED;
    }

    uint32_t shapeIndexBytes = 0U;
    uint32_t beginIndexBytes = 0U;
    uint32_t endIndexBytes = 0U;
    uint32_t stridesIndexBytes = 0U;
    if (!ResolveIndexBytes(shapeDesc->GetDataType(), shapeIndexBytes) ||
        !ResolveIndexBytes(beginDesc->GetDataType(), beginIndexBytes) ||
        !ResolveIndexBytes(endDesc->GetDataType(), endIndexBytes) ||
        !ResolveIndexBytes(stridesDesc->GetDataType(), stridesIndexBytes)) {
        OP_LOGE(context, "unsupported shape/begin/end/strides dtype.");
        return ge::GRAPH_FAILED;
    }
    uint32_t indexTypeMask = 0U;
    if (shapeIndexBytes == 8U) {
        indexTypeMask |= INDEX_MASK_SHAPE_I64;
    }
    if (beginIndexBytes == 8U) {
        indexTypeMask |= INDEX_MASK_BEGIN_I64;
    }
    if (endIndexBytes == 8U) {
        indexTypeMask |= INDEX_MASK_END_I64;
    }
    if (stridesIndexBytes == 8U) {
        indexTypeMask |= INDEX_MASK_STRIDES_I64;
    }

    // 2. 读取 shape / dy / y / begin / end / strides 维度与 5 个 mask 属性
    const gert::StorageShape* shapeStorage = context->GetInputShape(IN_SHAPE_IDX);
    const gert::StorageShape* beginStorage = context->GetInputShape(IN_BEGIN_IDX);
    const gert::StorageShape* endStorage = context->GetInputShape(IN_END_IDX);
    const gert::StorageShape* stridesStorage = context->GetInputShape(IN_STRIDES_IDX);
    const gert::StorageShape* dyStorage = context->GetInputShape(IN_DY_IDX);
    const gert::StorageShape* yStorage = context->GetOutputShape(OUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, beginStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, endStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, stridesStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, yStorage);

    const gert::Shape& yShapeObj = yStorage->GetStorageShape();
    const gert::Shape& dyShapeObj = dyStorage->GetStorageShape();
    const gert::Shape& beginShapeObj = beginStorage->GetStorageShape();
    const gert::Shape& endShapeObj = endStorage->GetStorageShape();
    const gert::Shape& stridesShapeObj = stridesStorage->GetStorageShape();

    const uint32_t origRank = static_cast<uint32_t>(yShapeObj.GetDimNum());
    if (origRank > MAX_SSG_DIMS) {
        OP_LOGE(context, "output rank %u exceeds MAX_SSG_DIMS %u.", origRank, MAX_SSG_DIMS);
        return ge::GRAPH_FAILED;
    }

    const int64_t beginLen = beginShapeObj.IsScalar() ? 1 : beginShapeObj.GetDim(0);
    const int64_t endLen = endShapeObj.IsScalar() ? 1 : endShapeObj.GetDim(0);
    const int64_t stridesLen = stridesShapeObj.IsScalar() ? 1 : stridesShapeObj.GetDim(0);
    if (beginLen < 0 || beginLen != endLen || beginLen != stridesLen ||
        beginLen > static_cast<int64_t>(MAX_SSG_SPEC_LEN)) {
        OP_LOGE(context, "invalid begin/end/strides lengths: %ld, %ld, %ld.", beginLen, endLen, stridesLen);
        return ge::GRAPH_FAILED;
    }
    const uint32_t specLen = static_cast<uint32_t>(beginLen);

    uint64_t totalOutElems = 1ULL;
    int64_t rawYShape[MAX_SSG_DIMS] = {0};
    for (uint32_t i = 0U; i < origRank; ++i) {
        const int64_t d = yShapeObj.GetDim(i);
        if (d < 0) {
            OP_LOGE(context, "dynamic output dim[%u]=%ld not supported in tiling.", i, d);
            return ge::GRAPH_FAILED;
        }
        rawYShape[i] = d;
        if (!SafeMulU64(totalOutElems, static_cast<uint64_t>(d), totalOutElems)) {
            OP_LOGE(context, "totalOutElems overflow.");
            return ge::GRAPH_FAILED;
        }
    }

    const uint32_t dyRank = static_cast<uint32_t>(dyShapeObj.GetDimNum());
    uint64_t totalDyElems = 1ULL;
    int64_t rawDyShape[MAX_SSG_DIMS] = {0};
    for (uint32_t i = 0U; i < dyRank; ++i) {
        const int64_t d = dyShapeObj.GetDim(i);
        if (d < 0) {
            OP_LOGE(context, "dynamic dy dim[%u]=%ld not supported in tiling.", i, d);
            return ge::GRAPH_FAILED;
        }
        if (i < MAX_SSG_DIMS) {
            rawDyShape[i] = d;
        }
        if (!SafeMulU64(totalDyElems, static_cast<uint64_t>(d), totalDyElems)) {
            OP_LOGE(context, "totalDyElems overflow.");
            return ge::GRAPH_FAILED;
        }
    }

    uint64_t beginMask = 0ULL;
    uint64_t endMask = 0ULL;
    uint64_t ellipsisMask = 0ULL;
    uint64_t newAxisMask = 0ULL;
    uint64_t shrinkAxisMask = 0ULL;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* p0 = attrs->GetAttrPointer<int64_t>(ATTR_BEGIN_MASK_IDX);
        const int64_t* p1 = attrs->GetAttrPointer<int64_t>(ATTR_END_MASK_IDX);
        const int64_t* p2 = attrs->GetAttrPointer<int64_t>(ATTR_ELLIPSIS_MASK_IDX);
        const int64_t* p3 = attrs->GetAttrPointer<int64_t>(ATTR_NEW_AXIS_MASK_IDX);
        const int64_t* p4 = attrs->GetAttrPointer<int64_t>(ATTR_SHRINK_AXIS_MASK_IDX);
        if (p0 != nullptr) {
            beginMask = static_cast<uint64_t>(*p0);
        }
        if (p1 != nullptr) {
            endMask = static_cast<uint64_t>(*p1);
        }
        if (p2 != nullptr) {
            ellipsisMask = static_cast<uint64_t>(*p2);
        }
        if (p3 != nullptr) {
            newAxisMask = static_cast<uint64_t>(*p3);
        }
        if (p4 != nullptr) {
            shrinkAxisMask = static_cast<uint64_t>(*p4);
        }
    }
    const uint64_t specBitMask = (specLen >= 64U) ? ~0ULL : ((1ULL << specLen) - 1ULL);
    const uint64_t activeEllipsisMask = ellipsisMask & specBitMask;
    if ((activeEllipsisMask & (activeEllipsisMask - 1ULL)) != 0ULL) {
        OP_LOGE(context, "ellipsis_mask 0x%lx has multiple bits set.", ellipsisMask);
        return ge::GRAPH_FAILED;
    }

    StridedSliceGradTilingData* tiling = context->GetTilingData<StridedSliceGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    *tiling = StridedSliceGradTilingData{};

    uint64_t tileBytes = AlignDown32(ubBudget / 2ULL);
    if (tileBytes > MAX_TILE_BYTES) {
        tileBytes = MAX_TILE_BYTES;
    }
    if (tileBytes < ALIGN_32B) {
        tileBytes = ALIGN_32B;
    }

    tiling->elemBytes = elemBytes;
    tiling->indexTypeMask = indexTypeMask;
    tiling->origRank = origRank;
    tiling->specLen = specLen;
    tiling->totalOutElems = totalOutElems;
    tiling->totalDyElems = totalDyElems;
    tiling->ubBudgetBytes = ubBudget;
    tiling->tileBytes = tileBytes;
    tiling->beginMask = beginMask;
    tiling->endMask = endMask;
    tiling->ellipsisMask = activeEllipsisMask;
    tiling->newAxisMask = newAxisMask;
    tiling->shrinkAxisMask = shrinkAxisMask;

    // 3. 空输出张量快速安全短路
    if (totalOutElems == 0ULL) {
        tiling->routeMode = ROUTE_EMPTY_CLEAR;
        tiling->hasHostParams = 1U;
        tiling->usedCores = 1U;
        context->SetBlockDim(1U);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    uint64_t totalOutBytes = 0ULL;
    if (!SafeMulU64(totalOutElems, elemBytes, totalOutBytes)) {
        OP_LOGE(context, "totalOutBytes overflow.");
        return ge::GRAPH_FAILED;
    }

    const uint64_t totalBlocks32 = CeilDivU64(totalOutBytes, ALIGN_32B);
    uint64_t defaultUsedCores = std::min<uint64_t>(
        coreNum, std::max<uint64_t>(1ULL, totalOutBytes / MIN_BYTES_PER_CORE));
    defaultUsedCores = std::min<uint64_t>(defaultUsedCores, std::max<uint64_t>(1ULL, totalBlocks32));

    // 4. 空切片 (N_dy == 0, N_out > 0)：Host 直接裁决为 ROUTE_EMPTY_CLEAR
    if (totalDyElems == 0ULL) {
        tiling->routeMode = ROUTE_EMPTY_CLEAR;
        tiling->hasHostParams = 1U;
        tiling->usedCores = static_cast<uint32_t>(defaultUsedCores);
        context->SetBlockDim(tiling->usedCores);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    // 5. 尝试读取 Host Const shape/begin/end/strides
    int64_t hostShape[MAX_SSG_DIMS] = {0};
    int64_t hostBegin[MAX_SSG_SPEC_LEN] = {0};
    int64_t hostEnd[MAX_SSG_SPEC_LEN] = {0};
    int64_t hostStrides[MAX_SSG_SPEC_LEN] = {0};

    const bool hasConstShape = ReadConstIntArray(
        context->GetInputTensor(IN_SHAPE_IDX), origRank, MAX_SSG_DIMS, hostShape);
    const bool hasConstBegin = ReadConstIntArray(
        context->GetInputTensor(IN_BEGIN_IDX), specLen, MAX_SSG_SPEC_LEN, hostBegin);
    const bool hasConstEnd = ReadConstIntArray(
        context->GetInputTensor(IN_END_IDX), specLen, MAX_SSG_SPEC_LEN, hostEnd);
    const bool hasConstStrides = ReadConstIntArray(
        context->GetInputTensor(IN_STRIDES_IDX), specLen, MAX_SSG_SPEC_LEN, hostStrides);

    if (hasConstShape && hasConstBegin && hasConstEnd && hasConstStrides) {
        uint32_t effRank = 0U;
        uint32_t routeMode = ROUTE_EMPTY_CLEAR;
        if (!NormalizeAndFoldHost(
                origRank, rawYShape, specLen, hostBegin, hostEnd, hostStrides,
                beginMask, endMask, activeEllipsisMask, newAxisMask, shrinkAxisMask,
                totalOutElems, totalDyElems,
                effRank, routeMode,
                tiling->yShape, tiling->dyShape,
                tiling->normBegin, tiling->normEnd, tiling->normStrides)) {
            OP_LOGE(context, "NormalizeAndFoldHost failed: invalid slice spec.");
            return ge::GRAPH_FAILED;
        }
        tiling->hasHostParams = 1U;
        tiling->effRank = effRank;
        tiling->routeMode = routeMode;

        uint64_t usedCores = defaultUsedCores;
        if (routeMode == ROUTE_LAST_DIM_CONTIGUOUS && effRank >= 2U) {
            const uint64_t yLastDim = static_cast<uint64_t>(tiling->yShape[effRank - 1U]);
            const uint64_t yRowBytes = yLastDim * elemBytes;
            const uint64_t yOuterRows = totalOutElems / yLastDim;
            const uint64_t ogRows = CalcRowAlign32(yRowBytes);
            const uint64_t totalGroups = CeilDivU64(yOuterRows, ogRows);
            if (!((yRowBytes & 31ULL) == 0ULL && yRowBytes >= 65536ULL)) {
                usedCores = std::min<uint64_t>(usedCores, std::max<uint64_t>(1ULL, totalGroups));
            }
        }
        tiling->usedCores = static_cast<uint32_t>(std::max<uint64_t>(1ULL, usedCores));
    } else {
        // Device-GM 参数兜底模式：Kernel Init() 从 GM 读取并执行同构归一化与路由
        tiling->hasHostParams = 0U;
        tiling->effRank = 0U;
        tiling->routeMode = ROUTE_EMPTY_CLEAR;
        for (uint32_t i = 0U; i < origRank; ++i) {
            tiling->yShape[i] = rawYShape[i];
        }
        for (uint32_t i = 0U; i < MAX_SSG_DIMS; ++i) {
            tiling->dyShape[i] = rawDyShape[i];
        }
        tiling->usedCores = static_cast<uint32_t>(std::max<uint64_t>(1ULL, defaultUsedCores));
    }

    context->SetBlockDim(tiling->usedCores);
    context->SetTilingKey(tilingKey);

    OP_LOGD(context,
            "StridedSliceGrad tiling: hasHost=%u route=%u elemBytes=%u indexTypeMask=0x%x "
            "origRank=%u effRank=%u totalOut=%lu totalDy=%lu usedCores=%u ubBudget=%lu",
            tiling->hasHostParams, tiling->routeMode, tiling->elemBytes, tiling->indexTypeMask,
            tiling->origRank, tiling->effRank, tiling->totalOutElems, tiling->totalDyElems,
            tiling->usedCores, tiling->ubBudgetBytes);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForStridedSliceGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct StridedSliceGradCompileInfo {};

IMPL_OP_OPTILING(StridedSliceGrad)
    .Tiling(StridedSliceGradTilingFunc)
    .TilingParse<StridedSliceGradCompileInfo>(TilingParseForStridedSliceGrad);

} // namespace optiling
