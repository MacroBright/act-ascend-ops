/*!
 * \file layer_norm_v3_tiling.cpp
 * \brief LayerNormV3 算子 Tiling 实现（Ascend 910B3 四路分层路由）
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/op_def_registry.h"
#include "../op_kernel/layer_norm_v3_tiling_data.h"
#include "../op_kernel/layer_norm_v3_tiling_key.h"

namespace optiling {

namespace {

constexpr size_t INPUT_IDX_X = 0U;
constexpr size_t INPUT_IDX_GAMMA = 1U;
constexpr size_t INPUT_IDX_BETA = 2U;

constexpr size_t OUTPUT_IDX_Y = 0U;
constexpr size_t OUTPUT_IDX_MEAN = 1U;
constexpr size_t OUTPUT_IDX_RSTD = 2U;

constexpr size_t ATTR_IDX_BEGIN_NORM_AXIS = 0U;
constexpr size_t ATTR_IDX_BEGIN_PARAMS_AXIS = 1U;
constexpr size_t ATTR_IDX_EPSILON = 2U;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint64_t RESERVED_UB_BYTES = 16384ULL;    // 16 KB 编译器与栈安全余量
constexpr uint64_t FIXED_AUX_BYTES = 8704ULL;       // reduceTmp(4096)+reduceOut(64)+mean/rstdFp32(2048)+mean/rstdQue(2048)+余量
constexpr uint64_t MIN_BYTES_PER_CORE = 16384ULL;   // 16 KB 小 Shape 防空转粒度
constexpr uint64_t MULTI_ROW_MAX_H_ALIGN = 512ULL;  // Route 1 最大对齐内维
constexpr uint64_t SINGLE_ROW_MAX_H = 8192ULL;      // Route 0 最大内维上限（兼顾 ReduceSum 累加精度）
constexpr uint32_t MAX_ROWS_PER_BATCH = 255U;       // 满足 <= 255 (WholeReduce/meanOutQue) 且 <= 4095 (DataCopyPad)
constexpr uint32_t DEFAULT_MEAN_BATCH = 128U;       // Route 0 mean/rstd 攒批大小
constexpr uint32_t REDUCE_TMP_BYTES = 4096U;        // ReduceSum workspace 字节数
constexpr uint64_t MAX_CHUNK_COLS = 4096ULL;        // Route 2/3 单块最大列数（16 元素对齐）
constexpr uint64_t MAX_GROUP_CORES = 128ULL;        // Route 3 单行最大协作核数（wsInQue <= 4096B）
constexpr uint64_t CROSS_CORE_WS_SLOT_BYTES = 32ULL;// Route 3 每 (row, core) 32B 隔离槽位

static const gert::Shape g_vec_1_shape = {1};

inline const gert::Shape EnsureNotScalar(const gert::Shape& inShape)
{
    if (inShape.GetDimNum() == 0U) {
        return g_vec_1_shape;
    }
    return inShape;
}

inline uint64_t AlignUpU64(uint64_t val, uint64_t align)
{
    if (align == 0ULL) {
        return val;
    }
    return ((val + align - 1ULL) / align) * align;
}

inline uint64_t AlignDownU64(uint64_t val, uint64_t align)
{
    if (align == 0ULL) {
        return val;
    }
    return (val / align) * align;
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

inline bool ResolveDtypeCombo(
    ge::DataType xDtype,
    ge::DataType paramDtype,
    uint64_t& inElemBytes,
    uint64_t& paramElemBytes,
    uint64_t& tilingKey)
{
    if (xDtype == ge::DT_FLOAT && paramDtype == ge::DT_FLOAT) {
        inElemBytes = 4ULL;
        paramElemBytes = 4ULL;
        tilingKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_1);
        return true;
    }
    if (xDtype == ge::DT_FLOAT16 && paramDtype == ge::DT_FLOAT16) {
        inElemBytes = 2ULL;
        paramElemBytes = 2ULL;
        tilingKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_0);
        return true;
    }
    if (xDtype == ge::DT_BF16 && paramDtype == ge::DT_BF16) {
        inElemBytes = 2ULL;
        paramElemBytes = 2ULL;
        tilingKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_2);
        return true;
    }
    if (xDtype == ge::DT_FLOAT16 && paramDtype == ge::DT_FLOAT) {
        inElemBytes = 2ULL;
        paramElemBytes = 4ULL;
        tilingKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_3);
        return true;
    }
    if (xDtype == ge::DT_BF16 && paramDtype == ge::DT_FLOAT) {
        inElemBytes = 2ULL;
        paramElemBytes = 4ULL;
        tilingKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_4);
        return true;
    }
    return false;
}

inline bool EncodeStatDtype(ge::DataType dt, uint16_t& code, uint64_t& elemBytes)
{
    if (dt == ge::DT_FLOAT) {
        code = 0U;
        elemBytes = 4ULL;
        return true;
    }
    if (dt == ge::DT_FLOAT16) {
        code = 1U;
        elemBytes = 2ULL;
        return true;
    }
    if (dt == ge::DT_BF16) {
        code = 2U;
        elemBytes = 2ULL;
        return true;
    }
    return false;
}

inline uint64_t GcdU64(uint64_t a, uint64_t b)
{
    while (b != 0ULL) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline bool BuildParamBroadcastStrides(
    const gert::Shape& xShape,
    const gert::Shape& pShape,
    int64_t dNorm,
    uint64_t outStrides[LAYERNORMV3_MAX_BCAST_RANK],
    uint64_t& outEffAxis,
    bool& outIsContiguousSuffix)
{
    const int64_t rank = static_cast<int64_t>(xShape.GetDimNum());
    const int64_t pRank = static_cast<int64_t>(pShape.GetDimNum());
    if (rank <= 0 || rank > static_cast<int64_t>(LAYERNORMV3_MAX_BCAST_RANK) || pRank > rank) {
        return false;
    }

    uint64_t xDims[LAYERNORMV3_MAX_BCAST_RANK] = {};
    uint64_t pDims[LAYERNORMV3_MAX_BCAST_RANK] = {};
    for (int64_t d = 0; d < rank; ++d) {
        const int64_t xd = xShape.GetDim(static_cast<size_t>(d));
        if (xd < 0) {
            return false;
        }
        xDims[d] = static_cast<uint64_t>(xd);
        pDims[d] = 1ULL;
    }

    // 1. 尝试标准右对齐 NumPy 广播
    bool matched = true;
    const int64_t off = rank - pRank;
    for (int64_t i = 0; i < pRank; ++i) {
        const int64_t pd = pShape.GetDim(static_cast<size_t>(i));
        if (pd < 0) {
            return false;
        }
        const uint64_t pdu = static_cast<uint64_t>(pd);
        if (pdu != 1ULL && pdu != xDims[off + i]) {
            matched = false;
            break;
        }
        pDims[off + i] = pdu;
    }

    // 2. 回退兼容 reference.py 在 gamma.ndim < len(norm_axes) 时的尾部补 1 广播
    if (!matched && pRank < (rank - dNorm)) {
        for (int64_t d = 0; d < rank; ++d) {
            pDims[d] = 1ULL;
        }
        matched = true;
        for (int64_t i = 0; i < pRank; ++i) {
            const int64_t pd = pShape.GetDim(static_cast<size_t>(i));
            if (pd < 0) {
                return false;
            }
            const uint64_t pdu = static_cast<uint64_t>(pd);
            if (pdu != 1ULL && pdu != xDims[dNorm + i]) {
                matched = false;
                break;
            }
            pDims[dNorm + i] = pdu;
        }
    }
    if (!matched) {
        return false;
    }

    // 计算广播步长（pDim == 1 时步长为 0）
    uint64_t stride = 1ULL;
    for (int64_t d = rank - 1; d >= 0; --d) {
        if (pDims[d] == 1ULL) {
            outStrides[d] = 0ULL;
        } else {
            outStrides[d] = stride;
            stride *= pDims[d];
        }
    }

    // 判断是否为连续后缀（形如 [1, ..., 1, x[effAxis], ..., x[rank-1]]）
    int64_t firstNonOne = rank;
    for (int64_t d = 0; d < rank; ++d) {
        if (pDims[d] != 1ULL) {
            firstNonOne = d;
            break;
        }
    }
    bool suffixOk = true;
    for (int64_t d = firstNonOne; d < rank; ++d) {
        if (pDims[d] != xDims[d]) {
            suffixOk = false;
            break;
        }
    }
    outIsContiguousSuffix = suffixOk;
    outEffAxis = static_cast<uint64_t>(firstNonOne);
    return true;
}

inline void ComputeRowPartition(
    uint64_t outerSize,
    uint64_t innerSize,
    uint64_t inElemBytes,
    uint64_t paramElemBytes,
    uint64_t coreNum,
    uint32_t& usedCores,
    uint64_t& formerCores,
    uint64_t& formerRows,
    uint64_t& tailRows)
{
    // 严格保证所有核间边界对 y、mean、rstd 同时 32B 对齐，杜绝跨核缓存行写冲突
    const uint64_t meanRowAlign = (paramElemBytes > 0ULL && (32ULL % paramElemBytes) == 0ULL)
                                      ? (32ULL / paramElemBytes)
                                      : 16ULL;
    const uint64_t yRowBytesMod32 = ((innerSize % 32ULL) * (inElemBytes % 32ULL)) % 32ULL;
    const uint64_t yRowAlign = (yRowBytesMod32 == 0ULL) ? 1ULL : (32ULL / GcdU64(yRowBytesMod32, 32ULL));
    const uint64_t rowAlign = (meanRowAlign / GcdU64(meanRowAlign, yRowAlign)) * yRowAlign;

    const uint64_t numGroups = CeilDivU64(outerSize, rowAlign);
    uint64_t totalBytes = 0ULL;
    uint64_t maxUsefulCores = coreNum;
    if (SafeMulU64(outerSize, innerSize, totalBytes) && SafeMulU64(totalBytes, inElemBytes, totalBytes)) {
        maxUsefulCores = std::max<uint64_t>(1ULL, totalBytes / MIN_BYTES_PER_CORE);
    }
    const uint64_t cores = std::max<uint64_t>(
        1ULL, std::min<uint64_t>(coreNum, std::min<uint64_t>(numGroups, maxUsefulCores)));
    usedCores = static_cast<uint32_t>(cores);
    formerCores = numGroups % cores;
    const uint64_t baseGroups = numGroups / cores;
    tailRows = baseGroups * rowAlign;
    formerRows = (baseGroups + 1ULL) * rowAlign;
}

} // namespace

static ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum, size_t& sysWsSize)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum <= 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize <= RESERVED_UB_BYTES + FIXED_AUX_BYTES,
                OP_LOGE(context, "ubSize=%lu too small", ubSize), return ge::GRAPH_FAILED);
    sysWsSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetWorkspaceSize(gert::TilingContext* context, size_t userWsBytes, size_t sysWsSize)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = (userWsBytes > 0U) ? (userWsBytes + sysWsSize) : static_cast<size_t>(WS_SYS_SIZE);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LayerNormV3TilingFunc(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);

    uint64_t ubSize = 0ULL;
    int64_t coreNumSigned = 0;
    size_t sysWsSize = 0U;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNumSigned, sysWsSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    const uint64_t coreNum = static_cast<uint64_t>(coreNumSigned);

    const gert::StorageShape* xStorageShape = context->GetInputShape(INPUT_IDX_X);
    const gert::CompileTimeTensorDesc* xDesc = context->GetInputDesc(INPUT_IDX_X);
    const gert::CompileTimeTensorDesc* gammaDesc = context->GetInputDesc(INPUT_IDX_GAMMA);
    const gert::CompileTimeTensorDesc* betaDesc = context->GetInputDesc(INPUT_IDX_BETA);
    const gert::CompileTimeTensorDesc* yDesc = context->GetOutputDesc(OUTPUT_IDX_Y);
    const gert::CompileTimeTensorDesc* meanDesc = context->GetOutputDesc(OUTPUT_IDX_MEAN);
    const gert::CompileTimeTensorDesc* rstdDesc = context->GetOutputDesc(OUTPUT_IDX_RSTD);
    const gert::StorageShape* meanStorageShape = context->GetOutputShape(OUTPUT_IDX_MEAN);
    const gert::StorageShape* rstdStorageShape = context->GetOutputShape(OUTPUT_IDX_RSTD);
    const gert::RuntimeAttrs* attrs = context->GetAttrs();

    OP_CHECK_NULL_WITH_CONTEXT(context, xStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const int64_t* beginNormAxisPtr = attrs->GetInt(ATTR_IDX_BEGIN_NORM_AXIS);
    const int64_t* beginParamsAxisPtr = attrs->GetInt(ATTR_IDX_BEGIN_PARAMS_AXIS);
    OP_CHECK_NULL_WITH_CONTEXT(context, beginNormAxisPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, beginParamsAxisPtr);

    const float* epsilonPtr = attrs->GetFloat(ATTR_IDX_EPSILON);
    const float epsilon = (epsilonPtr != nullptr) ? *epsilonPtr : 1e-5f;

    // 确定 dtype 组合与 TilingKey
    const ge::DataType xDtype = xDesc->GetDataType();
    const ge::DataType paramDtype = (gammaDesc != nullptr) ? gammaDesc->GetDataType()
                                  : ((betaDesc != nullptr) ? betaDesc->GetDataType() : xDtype);
    if (yDesc->GetDataType() != xDtype) {
        OP_LOGE(context, "y dtype mismatch with x dtype.");
        return ge::GRAPH_FAILED;
    }
    if (betaDesc != nullptr && betaDesc->GetDataType() != paramDtype) {
        OP_LOGE(context, "beta dtype mismatch with gamma dtype.");
        return ge::GRAPH_FAILED;
    }

    uint64_t inElemBytes = 0ULL;
    uint64_t paramElemBytes = 0ULL;
    uint64_t tilingKey = 0ULL;
    OP_CHECK_IF(
        !ResolveDtypeCombo(xDtype, paramDtype, inElemBytes, paramElemBytes, tilingKey),
        OP_LOGE(context, "Unsupported dtype combination: x=%d, param=%d",
                static_cast<int>(xDtype), static_cast<int>(paramDtype)),
        return ge::GRAPH_FAILED);

    // 可选输出 mean / rstd 判空与独立 dtype 解析（省略时 GetOutputShape 为空，不拦截）
    const bool hasMean = (meanStorageShape != nullptr) && (meanDesc != nullptr) &&
                         (meanDesc->GetDataType() != ge::DT_UNDEFINED);
    const bool hasRstd = (rstdStorageShape != nullptr) && (rstdDesc != nullptr) &&
                         (rstdDesc->GetDataType() != ge::DT_UNDEFINED);
    uint16_t meanDtypeCode = 0U;
    uint16_t rstdDtypeCode = 0U;
    uint64_t meanElemBytes = paramElemBytes;
    uint64_t rstdElemBytes = paramElemBytes;
    if (hasMean) {
        OP_CHECK_IF(
            !EncodeStatDtype(meanDesc->GetDataType(), meanDtypeCode, meanElemBytes),
            OP_LOGE(context, "Unsupported mean dtype=%d", static_cast<int>(meanDesc->GetDataType())),
            return ge::GRAPH_FAILED);
    }
    if (hasRstd) {
        OP_CHECK_IF(
            !EncodeStatDtype(rstdDesc->GetDataType(), rstdDtypeCode, rstdElemBytes),
            OP_LOGE(context, "Unsupported rstd dtype=%d", static_cast<int>(rstdDesc->GetDataType())),
            return ge::GRAPH_FAILED);
    }
    const uint64_t statAlignElemBytes = std::min<uint64_t>(meanElemBytes, rstdElemBytes);

    // 解析并正规化轴索引
    const gert::Shape xShape = EnsureNotScalar(xStorageShape->GetStorageShape());
    const int64_t rank = static_cast<int64_t>(xShape.GetDimNum());
    int64_t dNorm = *beginNormAxisPtr;
    int64_t dParam = *beginParamsAxisPtr;
    OP_CHECK_IF(dNorm < -rank || dNorm >= rank,
                OP_LOGE(context, "begin_norm_axis=%ld out of range [-%ld, %ld)", dNorm, rank, rank),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dParam < -rank || dParam > rank,
                OP_LOGE(context, "begin_params_axis=%ld out of range [-%ld, %ld]", dParam, rank, rank),
                return ge::GRAPH_FAILED);
    if (dNorm < 0) {
        dNorm += rank;
    }
    if (dParam < 0) {
        dParam += rank;
    }

    // 计算外层维度 O 与归约内维 H
    uint64_t outerSize = 1ULL;
    for (int64_t i = 0; i < dNorm; ++i) {
        const int64_t dim = xShape.GetDim(static_cast<size_t>(i));
        OP_CHECK_IF(dim < 0, OP_LOGE(context, "negative dim at %ld", i), return ge::GRAPH_FAILED);
        OP_CHECK_IF(!SafeMulU64(outerSize, static_cast<uint64_t>(dim), outerSize),
                    OP_LOGE(context, "outerSize overflow"), return ge::GRAPH_FAILED);
    }

    uint64_t innerSize = 1ULL;
    for (int64_t i = dNorm; i < rank; ++i) {
        const int64_t dim = xShape.GetDim(static_cast<size_t>(i));
        OP_CHECK_IF(dim < 0, OP_LOGE(context, "negative dim at %ld", i), return ge::GRAPH_FAILED);
        OP_CHECK_IF(!SafeMulU64(innerSize, static_cast<uint64_t>(dim), innerSize),
                    OP_LOGE(context, "innerSize overflow"), return ge::GRAPH_FAILED);
    }

    // 空外层或空归约维安全处理（兼容内置 LayerNormV3 对空张量返回成功）
    if (outerSize == 0ULL || innerSize == 0ULL) {
        LayerNormV3TilingData* tiling = context->GetTilingData<LayerNormV3TilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        tiling->routeMode = ROUTE_SINGLE_ROW_FULL;
        tiling->paramsMode = PARAMS_EQUAL;
        tiling->usedCores = 1U;
        tiling->bufferNum = 1U;
        tiling->hasMean = hasMean ? 1U : 0U;
        tiling->hasRstd = hasRstd ? 1U : 0U;
        tiling->hasGamma = (gammaDesc != nullptr) ? 1U : 0U;
        tiling->hasBeta = (betaDesc != nullptr) ? 1U : 0U;
        tiling->meanDtype = meanDtypeCode;
        tiling->rstdDtype = rstdDtypeCode;
        tiling->outerSize = outerSize;
        tiling->innerSize = innerSize;
        tiling->formerCores = 0ULL;
        tiling->formerRows = 0ULL;
        tiling->tailRows = 0ULL;
        tiling->reduceTmpBytes = REDUCE_TMP_BYTES;
        OP_CHECK_IF(SetWorkspaceSize(context, 0U, sysWsSize) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "SetWorkspaceSize failed"), return ge::GRAPH_FAILED);
        context->SetBlockDim(1U);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    LayerNormV3TilingData* tiling = context->GetTilingData<LayerNormV3TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 填充基础公共字段
    tiling->hasMean = hasMean ? 1U : 0U;
    tiling->hasRstd = hasRstd ? 1U : 0U;
    tiling->hasGamma = (gammaDesc != nullptr) ? 1U : 0U;
    tiling->hasBeta = (betaDesc != nullptr) ? 1U : 0U;
    tiling->meanDtype = meanDtypeCode;
    tiling->rstdDtype = rstdDtypeCode;
    tiling->outerSize = outerSize;
    tiling->innerSize = innerSize;
    tiling->epsilon = epsilon;
    tiling->invInnerSize = 1.0f / static_cast<float>(innerSize);
    tiling->reduceTmpBytes = REDUCE_TMP_BYTES;
    tiling->meanBatchSize = DEFAULT_MEAN_BATCH;
    tiling->useWholeReduce = 0U;
    tiling->groupCores = 1U;
    tiling->rowsPerBatch = 1U;
    tiling->chunkCols = 0U;

    const uint64_t elemAlign = (inElemBytes == 2ULL) ? 16ULL : 8ULL;
    const uint64_t innerAlign = AlignUpU64(innerSize, elemAlign);
    tiling->innerAlign = innerAlign;

    // 轴拓扑归约: PARAMS_EQUAL / PARAMS_SUBSET / PARAMS_SUPERSET / PARAMS_GENERAL_BCAST
    const gert::StorageShape* gammaStorageShape = context->GetInputShape(INPUT_IDX_GAMMA);
    const gert::StorageShape* betaStorageShape = context->GetInputShape(INPUT_IDX_BETA);

    uint64_t gammaStrides[LAYERNORMV3_MAX_BCAST_RANK] = {};
    uint64_t betaStrides[LAYERNORMV3_MAX_BCAST_RANK] = {};
    uint64_t gEffAxis = static_cast<uint64_t>(dParam);
    uint64_t bEffAxis = static_cast<uint64_t>(dParam);
    bool gIsSuffix = true;
    bool bIsSuffix = true;

    if (gammaStorageShape != nullptr) {
        const gert::Shape gShape = EnsureNotScalar(gammaStorageShape->GetStorageShape());
        OP_CHECK_IF(
            !BuildParamBroadcastStrides(xShape, gShape, dNorm, gammaStrides, gEffAxis, gIsSuffix),
            OP_LOGE(context, "gamma shape is not broadcast-compatible with x"),
            return ge::GRAPH_FAILED);
    }
    if (betaStorageShape != nullptr) {
        const gert::Shape bShape = EnsureNotScalar(betaStorageShape->GetStorageShape());
        OP_CHECK_IF(
            !BuildParamBroadcastStrides(xShape, bShape, dNorm, betaStrides, bEffAxis, bIsSuffix),
            OP_LOGE(context, "beta shape is not broadcast-compatible with x"),
            return ge::GRAPH_FAILED);
    }

    const bool bothSuffixSameAxis =
        gIsSuffix && bIsSuffix &&
        (gammaStorageShape == nullptr || betaStorageShape == nullptr || gEffAxis == bEffAxis);

    if (bothSuffixSameAxis) {
        const int64_t effAxis = static_cast<int64_t>(
            (gammaStorageShape != nullptr) ? gEffAxis : ((betaStorageShape != nullptr) ? bEffAxis : static_cast<uint64_t>(dNorm)));
        if (effAxis == dNorm) {
            tiling->paramsMode = PARAMS_EQUAL;
            tiling->paramsB = 1ULL;
            tiling->paramsR1 = 1ULL;
            tiling->paramsR2 = innerSize;
        } else if (effAxis > dNorm) {
            tiling->paramsMode = PARAMS_SUBSET;
            tiling->paramsB = 1ULL;
            uint64_t r1 = 1ULL;
            for (int64_t i = dNorm; i < effAxis; ++i) {
                r1 *= static_cast<uint64_t>(xShape.GetDim(static_cast<size_t>(i)));
            }
            uint64_t r2 = 1ULL;
            for (int64_t i = effAxis; i < rank; ++i) {
                r2 *= static_cast<uint64_t>(xShape.GetDim(static_cast<size_t>(i)));
            }
            tiling->paramsR1 = r1;
            tiling->paramsR2 = r2;
        } else {
            tiling->paramsMode = PARAMS_SUPERSET;
            uint64_t bDim = 1ULL;
            for (int64_t i = effAxis; i < dNorm; ++i) {
                bDim *= static_cast<uint64_t>(xShape.GetDim(static_cast<size_t>(i)));
            }
            tiling->paramsB = bDim;
            tiling->paramsR1 = 1ULL;
            tiling->paramsR2 = innerSize;
        }
        tiling->bcastRank = 0U;
    } else {
        tiling->paramsMode = PARAMS_GENERAL_BCAST;
        tiling->paramsB = 1ULL;
        tiling->paramsR1 = 1ULL;
        tiling->paramsR2 = innerSize;
        tiling->bcastRank = static_cast<uint32_t>(rank);
        for (int64_t d = 0; d < rank; ++d) {
            tiling->bcastDims[d] = static_cast<uint64_t>(xShape.GetDim(static_cast<size_t>(d)));
            tiling->bcastGammaStrides[d] = gammaStrides[d];
            tiling->bcastBetaStrides[d] = betaStrides[d];
        }
    }

    // 运行时 UB 净向量预算
    const uint64_t ubBudget = ubSize - RESERVED_UB_BYTES;
    const uint64_t vecBudget = ubBudget - FIXED_AUX_BYTES;
    const uint64_t xFp32PerElem = (inElemBytes == 2ULL) ? 4ULL : 0ULL;

    // -------------------------------------------------------------------------
    // 四路分层路由决策
    // -------------------------------------------------------------------------
    // Route 1: ROUTE_MULTI_ROW_BATCH (小 H 多行打包)
    bool selected = false;
    if (innerAlign <= MULTI_ROW_MAX_H_ALIGN &&
        tiling->paramsMode != PARAMS_SUPERSET &&
        tiling->paramsMode != PARAMS_GENERAL_BCAST &&
        outerSize >= 2ULL) {
        const uint64_t paramStaticBytes = innerAlign * (8ULL + paramElemBytes);
        if (vecBudget > paramStaticBytes) {
            const uint64_t remBudget = vecBudget - paramStaticBytes;
            const uint64_t rowBytesBuf2 = innerAlign * (4ULL * inElemBytes + xFp32PerElem + 4ULL);
            const uint64_t rowBytesBuf1 = innerAlign * (2ULL * inElemBytes + xFp32PerElem + 4ULL);

            uint32_t chosenBufNum = 0U;
            uint64_t maxRows = 0ULL;
            if (remBudget / rowBytesBuf2 >= 2ULL) {
                chosenBufNum = 2U;
                maxRows = remBudget / rowBytesBuf2;
            } else if (remBudget / rowBytesBuf1 >= 2ULL) {
                chosenBufNum = 1U;
                maxRows = remBudget / rowBytesBuf1;
            }

            if (chosenBufNum > 0U) {
                ComputeRowPartition(outerSize, innerSize, inElemBytes, statAlignElemBytes, coreNum,
                                    tiling->usedCores, tiling->formerCores,
                                    tiling->formerRows, tiling->tailRows);
                const uint64_t maxRowsThisCore = (tiling->formerCores > 0ULL) ? tiling->formerRows : tiling->tailRows;
                const uint64_t clampedRows = std::max<uint64_t>(
                    1ULL, std::min<uint64_t>(maxRows, std::min<uint64_t>(MAX_ROWS_PER_BATCH, maxRowsThisCore)));
                tiling->routeMode = ROUTE_MULTI_ROW_BATCH;
                tiling->bufferNum = chosenBufNum;
                tiling->rowsPerBatch = static_cast<uint32_t>(clampedRows);
                OP_CHECK_IF(SetWorkspaceSize(context, 0U, sysWsSize) != ge::GRAPH_SUCCESS,
                            OP_LOGE(context, "SetWorkspaceSize failed"), return ge::GRAPH_FAILED);
                selected = true;
            }
        }
    }

    // Route 0: ROUTE_SINGLE_ROW_FULL (单行整行驻留 UB)
    if (!selected && innerSize <= SINGLE_ROW_MAX_H) {
        const uint64_t bytesPerElemBuf2 = 4ULL * inElemBytes + xFp32PerElem + 12ULL + paramElemBytes;
        const uint64_t bytesPerElemBuf1 = 2ULL * inElemBytes + xFp32PerElem + 12ULL + paramElemBytes;
        uint32_t chosenBufNum = 0U;
        if (innerAlign * bytesPerElemBuf2 <= vecBudget) {
            chosenBufNum = 2U;
        } else if (innerAlign * bytesPerElemBuf1 <= vecBudget) {
            chosenBufNum = 1U;
        }
        if (chosenBufNum > 0U) {
            ComputeRowPartition(outerSize, innerSize, inElemBytes, statAlignElemBytes, coreNum,
                                tiling->usedCores, tiling->formerCores,
                                tiling->formerRows, tiling->tailRows);
            tiling->routeMode = ROUTE_SINGLE_ROW_FULL;
            tiling->bufferNum = chosenBufNum;
            tiling->rowsPerBatch = 1U;
            OP_CHECK_IF(SetWorkspaceSize(context, 0U, sysWsSize) != ge::GRAPH_SUCCESS,
                        OP_LOGE(context, "SetWorkspaceSize failed"), return ge::GRAPH_FAILED);
            selected = true;
        }
    }

    // Route 3 (跨核 Group Reduce) vs Route 2 (单核分段 Chan-Welford)
    if (!selected) {
        // 预留 4096B 给 Route 3 wsInQue
        const uint64_t chunkBudget = (vecBudget > 4096ULL) ? (vecBudget - 4096ULL) : vecBudget;
        const uint64_t bytesPerChunkElem = 4ULL * inElemBytes + paramElemBytes + xFp32PerElem + 8ULL;
        uint64_t chunkCols = AlignDownU64(chunkBudget / bytesPerChunkElem, 16ULL);
        chunkCols = std::min<uint64_t>(chunkCols, MAX_CHUNK_COLS);
        OP_CHECK_IF(chunkCols < 16ULL, OP_LOGE(context, "chunkCols < 16"), return ge::GRAPH_FAILED);

        tiling->chunkCols = static_cast<uint32_t>(chunkCols);
        tiling->bufferNum = 2U;

        const uint64_t totalChunks = CeilDivU64(innerSize, chunkCols);
        uint64_t totalBytes = 0ULL;
        const bool bytesValid = SafeMulU64(outerSize, innerSize, totalBytes) &&
                                SafeMulU64(totalBytes, inElemBytes, totalBytes);
        const bool largeEnoughForCrossCore = !bytesValid || (totalBytes >= coreNum * 32768ULL);
        const bool yRow32Aligned = ((innerSize % 32ULL) * (inElemBytes % 32ULL)) % 32ULL == 0ULL;

        if (xDtype != ge::DT_BF16 &&
            outerSize < coreNum && outerSize <= 255ULL && totalChunks >= 2ULL &&
            largeEnoughForCrossCore && (outerSize == 1ULL || yRow32Aligned)) {
            uint64_t groupCores = std::min<uint64_t>(coreNum / outerSize, totalChunks);
            groupCores = std::min<uint64_t>(groupCores, MAX_GROUP_CORES);
            if (groupCores >= 2ULL) {
                tiling->routeMode = ROUTE_CROSS_CORE_REDUCE;
                tiling->groupCores = static_cast<uint32_t>(groupCores);
                tiling->usedCores = static_cast<uint32_t>(outerSize * groupCores);
                tiling->formerCores = 0ULL;
                tiling->formerRows = 0ULL;
                tiling->tailRows = 0ULL;

                const size_t userWsBytes = static_cast<size_t>(outerSize * groupCores * CROSS_CORE_WS_SLOT_BYTES);
                OP_CHECK_IF(SetWorkspaceSize(context, userWsBytes, sysWsSize) != ge::GRAPH_SUCCESS,
                            OP_LOGE(context, "SetWorkspaceSize failed"), return ge::GRAPH_FAILED);
                context->SetScheduleMode(1U);
                selected = true;
            }
        }

        if (!selected) {
            ComputeRowPartition(outerSize, innerSize, inElemBytes, statAlignElemBytes, coreNum,
                                tiling->usedCores, tiling->formerCores,
                                tiling->formerRows, tiling->tailRows);
            tiling->routeMode = ROUTE_LARGE_INNER_CHUNK;
            tiling->groupCores = 1U;
            OP_CHECK_IF(SetWorkspaceSize(context, 0U, sysWsSize) != ge::GRAPH_SUCCESS,
                        OP_LOGE(context, "SetWorkspaceSize failed"), return ge::GRAPH_FAILED);
        }
    }

    // Specialize the chunk kernel when at least two aligned prefixes fit.
    const uint64_t period = tiling->paramsR2;
    const bool extendToEven = xDtype == ge::DT_FLOAT;
    const uint64_t periodsPerPrefix = !extendToEven || (period & 1ULL) != 0ULL ? 8ULL :
                                      (period & 2ULL) != 0ULL ? 4ULL : (period & 4ULL) != 0ULL ? 2ULL : 1ULL;
    const bool usesChunkRoute = tiling->routeMode == ROUTE_LARGE_INNER_CHUNK ||
                                tiling->routeMode == ROUTE_CROSS_CORE_REDUCE;
    if (usesChunkRoute && tiling->paramsMode == PARAMS_SUBSET && paramDtype == ge::DT_FLOAT &&
        period >= 3ULL && period <= 63ULL &&
        (extendToEven ? (period & (period - 1ULL)) != 0ULL : (period & 1ULL) != 0ULL) &&
        std::min<uint64_t>(innerSize, tiling->chunkCols) >= period * periodsPerPrefix * 2ULL) {
        if (xDtype == ge::DT_FLOAT) {
            // The DMA route requires both the period and each chunk edge to be 32B aligned.
            const bool alignedDma = tiling->routeMode == ROUTE_LARGE_INNER_CHUNK &&
                ((period | innerSize | tiling->chunkCols) & 7ULL) == 0ULL;
            tilingKey = GET_TPL_TILING_KEY(alignedDma
                ? LAYERNORMV3_TPL_ALIGNED_REPEAT_DMA_F32 : LAYERNORMV3_TPL_REPEAT_F32);
        } else if (xDtype == ge::DT_FLOAT16) {
            tilingKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_REPEAT_F16);
        } else {
            tilingKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_REPEAT_BF16);
        }
    }
    // The row partition can round capacity up to align the statistics outputs.
    const uint64_t maxActualBatchRows = std::min<uint64_t>(outerSize, tiling->rowsPerBatch);
    // WholeReduceSum takes up to 64 FP32 elements per repeat.
    if (xDtype == ge::DT_FLOAT && paramDtype == ge::DT_FLOAT &&
        tiling->routeMode == ROUTE_MULTI_ROW_BATCH && maxActualBatchRows >= 8ULL &&
        innerSize == innerAlign && innerSize <= 64ULL) {
        tilingKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_BATCH_STATS_F32);
    }
    context->SetBlockDim(tiling->usedCores);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLayerNormV3([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LayerNormV3CompileInfo {};

IMPL_OP_OPTILING(LayerNormV3)
    .Tiling(LayerNormV3TilingFunc)
    .TilingParse<LayerNormV3CompileInfo>(TilingParseForLayerNormV3);

} // namespace optiling
