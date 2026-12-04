/*!
 * \file confusion_transpose_d_tiling.cpp
 * \brief ConfusionTransposeD 算子 Tiling 实现
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/op_def_registry.h"
#include "../op_kernel/confusion_transpose_d_tiling_data.h"
#include "../op_kernel/confusion_transpose_d_tiling_key.h"

namespace optiling {

namespace {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr size_t ATTR_IDX_PERM = 0;
constexpr size_t ATTR_IDX_SHAPE = 1;
constexpr size_t ATTR_IDX_TRANSPOSE_FIRST = 2;

constexpr uint64_t RESERVED_UB_BYTES = 16384ULL;    // 16 KB 安全余量
constexpr uint64_t MIN_BYTES_PER_CORE = 16384ULL;   // 16 KB 最小单核粒度
constexpr uint64_t MAX_LINEAR_TILE_BYTES = 65536ULL; // 64 KB 单次搬运上限
constexpr uint32_t MAX_DATACOPYPAD_BLOCKS = 4095U;  // DataCopyPad blockCount 上限
constexpr uint32_t MAX_TRANSDATA_REPEATS = 255U;    // TransDataTo5HD repeatTimes 上限
constexpr uint32_t ALIGN_32B = 32U;

inline uint64_t AlignDown32(uint64_t val)
{
    return val & ~static_cast<uint64_t>(31ULL);
}

inline uint64_t AlignUp(uint64_t val, uint64_t align)
{
    if (align == 0) {
        return val;
    }
    return ((val + align - 1ULL) / align) * align;
}

inline uint64_t CeilDivU64(uint64_t a, uint64_t b)
{
    return (b == 0) ? 0ULL : ((a + b - 1ULL) / b);
}

inline bool SafeMulU64(uint64_t lhs, uint64_t rhs, uint64_t& out)
{
    if (lhs == 0 || rhs == 0) {
        out = 0;
        return true;
    }
    if (lhs > std::numeric_limits<uint64_t>::max() / rhs) {
        return false;
    }
    out = lhs * rhs;
    return true;
}

inline bool ResolveElemBytesAndKey(ge::DataType dtype, uint32_t& elemBytes, uint64_t& tilingKey)
{
    switch (dtype) {
        case ge::DT_INT8:
        case ge::DT_UINT8:
            elemBytes = 1U;
            tilingKey = GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_0);
            return true;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            elemBytes = 2U;
            tilingKey = GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_1);
            return true;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            elemBytes = 4U;
            tilingKey = GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_2);
            return true;
        case ge::DT_INT64:
        case ge::DT_UINT64:
            elemBytes = 8U;
            tilingKey = GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_3);
            return true;
        default:
            return false;
    }
}

void CompressShapeAndPerm(std::vector<uint64_t>& dims, std::vector<uint32_t>& perm)
{
    // Step 1: 剔除长度为 1 的退化轴
    const size_t r0 = dims.size();
    std::vector<int32_t> oldToNew(r0, -1);
    std::vector<uint64_t> s1Dims;
    s1Dims.reserve(r0);
    for (size_t i = 0; i < r0; ++i) {
        if (dims[i] > 1ULL) {
            oldToNew[i] = static_cast<int32_t>(s1Dims.size());
            s1Dims.push_back(dims[i]);
        }
    }

    if (s1Dims.empty()) {
        dims.assign(1, 1ULL);
        perm.assign(1, 0U);
        return;
    }

    std::vector<uint32_t> s1Perm;
    s1Perm.reserve(s1Dims.size());
    for (uint32_t p : perm) {
        if (oldToNew[p] >= 0) {
            s1Perm.push_back(static_cast<uint32_t>(oldToNew[p]));
        }
    }

    dims = std::move(s1Dims);
    perm = std::move(s1Perm);

    // Step 2: 合并连续递增轴 (perm[i+1] == perm[i] + 1)
    bool merged = true;
    while (merged && perm.size() > 1) {
        merged = false;
        for (size_t i = 0; i + 1 < perm.size(); ++i) {
            if (perm[i + 1] == perm[i] + 1U) {
                const uint32_t a = perm[i];
                const uint32_t b = a + 1U;
                dims[a] *= dims[b];
                dims.erase(dims.begin() + static_cast<std::ptrdiff_t>(b));
                perm.erase(perm.begin() + static_cast<std::ptrdiff_t>(i + 1));
                for (uint32_t& p : perm) {
                    if (p > a) {
                        --p;
                    }
                }
                merged = true;
                break;
            }
        }
    }
}

void ChooseTranspose2DTile(
    uint64_t transOuter, uint64_t transM, uint64_t transK,
    uint32_t elemBytes, uint64_t ubBudget, uint64_t coreNum, uint64_t totalBytes,
    uint32_t& outTileM, uint32_t& outTileK, uint32_t& outUsedCores)
{
    // 保证 tileM * elemBytes 与 tileK * elemBytes 均为 32B 倍数，且为 16 的倍数
    const uint32_t alignUnit = (elemBytes == 1U) ? 32U : 16U;
    // 预留 4 份空间（兼顾 双缓冲 in/out 或 1B 解包到 2B 的 tmpBuf）
    const uint64_t maxTileBytes = std::max<uint64_t>(
        static_cast<uint64_t>(alignUnit) * alignUnit * elemBytes,
        AlignDown32(ubBudget / 4ULL));
    const uint32_t maxAlignedDim = (MAX_DATACOPYPAD_BLOCKS / alignUnit) * alignUnit;

    const uint32_t capM = static_cast<uint32_t>(
        std::min<uint64_t>(AlignUp(transM, alignUnit), static_cast<uint64_t>(maxAlignedDim)));
    const uint32_t capK = static_cast<uint32_t>(
        std::min<uint64_t>(AlignUp(transK, alignUnit), static_cast<uint64_t>(maxAlignedDim)));

    auto fits = [&](uint32_t tm, uint32_t tk) -> bool {
        if (tm > capM || tk > capK || tm == 0 || tk == 0) {
            return false;
        }
        const uint64_t bytes = static_cast<uint64_t>(tm) * static_cast<uint64_t>(tk) * elemBytes;
        if (bytes > maxTileBytes) {
            return false;
        }
        const uint64_t repeats = static_cast<uint64_t>(tm / 16U) * static_cast<uint64_t>(tk / 16U);
        return repeats <= MAX_TRANSDATA_REPEATS;
    };

    uint32_t tileM = alignUnit;
    uint32_t tileK = alignUnit;

    // 先交替翻倍，优先扩大 tileK 以提升连续 GM 读突发长度
    bool progressed = true;
    while (progressed) {
        progressed = false;
        if (tileK < capK && fits(tileM, std::min(capK, tileK * 2U))) {
            tileK = std::min(capK, tileK * 2U);
            progressed = true;
        }
        if (tileM < capM && fits(std::min(capM, tileM * 2U), tileK)) {
            tileM = std::min(capM, tileM * 2U);
            progressed = true;
        }
    }

    // 若多核并行度不足且单块较大，适当收缩分块以填满目标有效核数
    const uint64_t targetCores = std::min<uint64_t>(
        coreNum, std::max<uint64_t>(1ULL, totalBytes / MIN_BYTES_PER_CORE));

    auto calcTasks = [&](uint32_t tm, uint32_t tk) -> uint64_t {
        const uint64_t mTiles = CeilDivU64(transM, tm);
        const uint64_t kTiles = CeilDivU64(transK, tk);
        uint64_t prod = 0;
        if (!SafeMulU64(mTiles, kTiles, prod) || !SafeMulU64(transOuter, prod, prod)) {
            return std::numeric_limits<uint64_t>::max();
        }
        return prod;
    };

    while (calcTasks(tileM, tileK) < targetCores) {
        const uint64_t curBytes = static_cast<uint64_t>(tileM) * tileK * elemBytes;
        if (curBytes <= 4096ULL) {
            break;
        }
        bool shrunk = false;
        if (tileM >= tileK && tileM >= alignUnit * 2U) {
            tileM = static_cast<uint32_t>(AlignUp(tileM / 2U, alignUnit));
            shrunk = true;
        } else if (tileK >= alignUnit * 2U) {
            tileK = static_cast<uint32_t>(AlignUp(tileK / 2U, alignUnit));
            shrunk = true;
        } else if (tileM >= alignUnit * 2U) {
            tileM = static_cast<uint32_t>(AlignUp(tileM / 2U, alignUnit));
            shrunk = true;
        }
        if (!shrunk) {
            break;
        }
    }

    const uint64_t totalTasks = calcTasks(tileM, tileK);
    uint64_t usedCores = std::min<uint64_t>(targetCores, totalTasks);
    if (usedCores < 1ULL) {
        usedCores = 1ULL;
    }

    outTileM = tileM;
    outTileK = tileK;
    outUsedCores = static_cast<uint32_t>(usedCores);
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
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ConfusionTransposeDTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0;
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

    // 1. 校验输入输出 dtype，确定字节宽度与 TilingKey
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    uint32_t elemBytes = 0;
    uint64_t tilingKey = 0;
    if (!ResolveElemBytesAndKey(inputDesc->GetDataType(), elemBytes, tilingKey)) {
        OP_LOGE(context, "unsupported input dtype %d.", static_cast<int>(inputDesc->GetDataType()));
        return ge::GRAPH_FAILED;
    }
    auto outputDesc = context->GetOutputDesc(0);
    if (outputDesc != nullptr && outputDesc->GetDataType() != inputDesc->GetDataType()) {
        OP_LOGE(context, "output dtype differs from input dtype.");
        return ge::GRAPH_FAILED;
    }

    // 2. 读取输入 shape 与属性
    const gert::StorageShape* inputStorageShape = context->GetInputShape(0);
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, inputStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    auto permAttr = attrs->GetListInt(ATTR_IDX_PERM);
    auto shapeAttr = attrs->GetListInt(ATTR_IDX_SHAPE);
    auto transposeFirstPtr = attrs->GetBool(ATTR_IDX_TRANSPOSE_FIRST);
    if (permAttr == nullptr || shapeAttr == nullptr || transposeFirstPtr == nullptr) {
        OP_LOGE(context, "perm, shape, or transpose_first attr is null.");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& inShape = inputStorageShape->GetStorageShape();
    const size_t inRank = inShape.GetDimNum();
    const size_t permRank = permAttr->GetSize();
    const size_t shapeRank = shapeAttr->GetSize();
    const int64_t* permData = permAttr->GetData();
    const int64_t* shapeData = shapeAttr->GetData();
    const bool transposeFirst = *transposeFirstPtr;

    if ((permRank > 0 && permData == nullptr) || (shapeRank > 0 && shapeData == nullptr)) {
        OP_LOGE(context, "permData or shapeData is null.");
        return ge::GRAPH_FAILED;
    }

    uint64_t totalNum = 1ULL;
    std::vector<uint64_t> inDims(inRank, 0ULL);
    for (size_t i = 0; i < inRank; ++i) {
        const int64_t d = inShape.GetDim(i);
        if (d < 0) {
            OP_LOGE(context, "dynamic input dim[%zu]=%ld is not supported in tiling.", i, d);
            return ge::GRAPH_FAILED;
        }
        inDims[i] = static_cast<uint64_t>(d);
        if (!SafeMulU64(totalNum, inDims[i], totalNum)) {
            OP_LOGE(context, "totalNum overflow.");
            return ge::GRAPH_FAILED;
        }
    }

    // 解析 shape 属性（支持至多一个 -1）
    std::vector<uint64_t> resolvedShape(shapeRank, 0ULL);
    int64_t inferIdx = -1;
    uint64_t knownProd = 1ULL;
    for (size_t i = 0; i < shapeRank; ++i) {
        const int64_t s = shapeData[i];
        if (s < -1) {
            OP_LOGE(context, "invalid shape dim[%zu]=%ld.", i, s);
            return ge::GRAPH_FAILED;
        }
        if (s == -1) {
            if (inferIdx >= 0) {
                OP_LOGE(context, "shape contains multiple -1.");
                return ge::GRAPH_FAILED;
            }
            inferIdx = static_cast<int64_t>(i);
        } else {
            resolvedShape[i] = static_cast<uint64_t>(s);
            if (!SafeMulU64(knownProd, resolvedShape[i], knownProd)) {
                OP_LOGE(context, "shape product overflow.");
                return ge::GRAPH_FAILED;
            }
        }
    }

    if (inferIdx >= 0) {
        if (knownProd == 0ULL) {
            if (totalNum != 0ULL) {
                OP_LOGE(context, "cannot infer -1 when knownProd=0 and totalNum=%lu.", totalNum);
                return ge::GRAPH_FAILED;
            }
            resolvedShape[static_cast<size_t>(inferIdx)] = 0ULL;
        } else {
            if (totalNum % knownProd != 0ULL) {
                OP_LOGE(context, "totalNum=%lu not divisible by knownProd=%lu.", totalNum, knownProd);
                return ge::GRAPH_FAILED;
            }
            resolvedShape[static_cast<size_t>(inferIdx)] = totalNum / knownProd;
        }
    } else if (knownProd != totalNum) {
        OP_LOGE(context, "shape product %lu != totalNum %lu.", knownProd, totalNum);
        return ge::GRAPH_FAILED;
    }

    // 等价归约：Transpose(S_eff, perm)
    std::vector<uint64_t> effDims = transposeFirst ? inDims : resolvedShape;
    const size_t effRank = effDims.size();
    if (permRank != effRank) {
        OP_LOGE(context, "perm rank %zu != effRank %zu.", permRank, effRank);
        return ge::GRAPH_FAILED;
    }

    std::vector<uint32_t> effPerm(effRank, 0U);
    std::vector<bool> seen(effRank, false);
    for (size_t i = 0; i < effRank; ++i) {
        int64_t p = permData[i];
        if (p < 0) {
            p += static_cast<int64_t>(effRank);
        }
        if (p < 0 || static_cast<size_t>(p) >= effRank) {
            OP_LOGE(context, "perm[%zu]=%ld out of range for rank %zu.", i, permData[i], effRank);
            return ge::GRAPH_FAILED;
        }
        const size_t pu = static_cast<size_t>(p);
        if (seen[pu]) {
            OP_LOGE(context, "duplicate axis %zu in perm.", pu);
            return ge::GRAPH_FAILED;
        }
        seen[pu] = true;
        effPerm[i] = static_cast<uint32_t>(pu);
    }

    ConfusionTransposeDTilingData* tiling = context->GetTilingData<ConfusionTransposeDTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    *tiling = ConfusionTransposeDTilingData{};

    // 3. 空张量安全短路
    if (totalNum == 0ULL) {
        tiling->routeMode = ROUTE_LINEAR_COPY;
        tiling->elemBytes = elemBytes;
        tiling->usedCores = 1U;
        tiling->rank = 0U;
        tiling->totalNum = 0ULL;
        tiling->ubBudgetBytes = ubBudget;
        tiling->tileBytes = ALIGN_32B;
        context->SetBlockDim(1U);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    uint64_t totalBytes = 0ULL;
    if (!SafeMulU64(totalNum, elemBytes, totalBytes)) {
        OP_LOGE(context, "totalBytes overflow.");
        return ge::GRAPH_FAILED;
    }

    // 4. 两步无损 Shape 约简（剔 1 维 + 合并连续递增轴）
    CompressShapeAndPerm(effDims, effPerm);
    const uint32_t reducedRank = static_cast<uint32_t>(effDims.size());
    if (reducedRank > MAX_TRANSPOSE_DIMS) {
        OP_LOGE(context, "reduced rank %u exceeds MAX_TRANSPOSE_DIMS %u.", reducedRank, MAX_TRANSPOSE_DIMS);
        return ge::GRAPH_FAILED;
    }

    // 计算约简后的输入/输出 stride 与 permInStride
    std::vector<uint64_t> inStride(reducedRank, 1ULL);
    for (int32_t i = static_cast<int32_t>(reducedRank) - 2; i >= 0; --i) {
        inStride[static_cast<size_t>(i)] =
            inStride[static_cast<size_t>(i + 1)] * effDims[static_cast<size_t>(i + 1)];
    }

    std::vector<uint64_t> outShapeVec(reducedRank, 1ULL);
    std::vector<uint64_t> permInStrideVec(reducedRank, 1ULL);
    for (uint32_t i = 0; i < reducedRank; ++i) {
        outShapeVec[i] = effDims[effPerm[i]];
        permInStrideVec[i] = inStride[effPerm[i]];
    }

    std::vector<uint64_t> outStrideVec(reducedRank, 1ULL);
    for (int32_t i = static_cast<int32_t>(reducedRank) - 2; i >= 0; --i) {
        outStrideVec[static_cast<size_t>(i)] =
            outStrideVec[static_cast<size_t>(i + 1)] * outShapeVec[static_cast<size_t>(i + 1)];
    }

    // 填充公共字段
    uint64_t defaultTileBytes = AlignDown32(ubBudget / 4ULL);
    if (defaultTileBytes > MAX_LINEAR_TILE_BYTES) {
        defaultTileBytes = MAX_LINEAR_TILE_BYTES;
    }
    if (defaultTileBytes < ALIGN_32B) {
        defaultTileBytes = ALIGN_32B;
    }

    tiling->elemBytes = elemBytes;
    tiling->rank = reducedRank;
    tiling->totalNum = totalNum;
    tiling->ubBudgetBytes = ubBudget;
    tiling->tileBytes = defaultTileBytes;
    for (uint32_t i = 0; i < reducedRank; ++i) {
        tiling->outShape[i] = outShapeVec[i];
        tiling->outStride[i] = outStrideVec[i];
        tiling->permInStride[i] = permInStrideVec[i];
    }

    // 5. 4 路路由判定与参数计算
    bool isIdentityPerm = true;
    for (uint32_t i = 0; i < reducedRank; ++i) {
        if (effPerm[i] != i) {
            isIdentityPerm = false;
            break;
        }
    }

    const uint64_t maxUsefulCores = std::max<uint64_t>(1ULL, totalBytes / MIN_BYTES_PER_CORE);

    if (reducedRank <= 1U || isIdentityPerm) {
        // ROUTE_LINEAR_COPY (0)
        tiling->routeMode = ROUTE_LINEAR_COPY;
        uint64_t usedCores = std::min<uint64_t>(coreNum, maxUsefulCores);
        if (totalBytes < ALIGN_32B) {
            usedCores = 1ULL;
        } else {
            usedCores = std::min<uint64_t>(usedCores, totalBytes / ALIGN_32B);
            if (usedCores < 1ULL) {
                usedCores = 1ULL;
            }
        }
        tiling->usedCores = static_cast<uint32_t>(usedCores);
    } else if (effPerm[reducedRank - 1U] == reducedRank - 1U) {
        // ROUTE_LAST_DIM_CONTIGUOUS (1)
        tiling->routeMode = ROUTE_LAST_DIM_CONTIGUOUS;
        const uint64_t innerElems = effDims[reducedRank - 1U];
        const uint64_t outerCount = totalNum / innerElems;
        const uint64_t innerBytes = innerElems * elemBytes;
        const uint64_t ubPitchBytes = AlignUp(innerBytes, ALIGN_32B);

        uint32_t rowsPerBatch = 1U;
        if (ubPitchBytes <= defaultTileBytes) {
            uint64_t fitRows = defaultTileBytes / ubPitchBytes;
            fitRows = std::min<uint64_t>(fitRows, static_cast<uint64_t>(MAX_DATACOPYPAD_BLOCKS));
            fitRows = std::min<uint64_t>(fitRows, outerCount);
            rowsPerBatch = static_cast<uint32_t>(std::max<uint64_t>(1ULL, fitRows));
        }

        uint64_t usedCores = std::min<uint64_t>(coreNum, maxUsefulCores);
        // 若按外层行切分核数，避免核数超过 outerCount 造成空转
        usedCores = std::min<uint64_t>(usedCores, outerCount);
        if (usedCores < 1ULL) {
            usedCores = 1ULL;
        }

        tiling->innerElems = innerElems;
        tiling->outerCount = outerCount;
        tiling->rowsPerBatch = rowsPerBatch;
        tiling->usedCores = static_cast<uint32_t>(usedCores);
    } else if ((reducedRank == 2U && effPerm[0] == 1U && effPerm[1] == 0U) ||
               (reducedRank == 3U && effPerm[0] == 0U && effPerm[1] == 2U && effPerm[2] == 1U)) {
        // ROUTE_TRANSPOSE_2D_VEC (2)
        tiling->routeMode = ROUTE_TRANSPOSE_2D_VEC;
        const uint64_t transOuter = (reducedRank == 2U) ? 1ULL : effDims[0];
        const uint64_t transM = (reducedRank == 2U) ? effDims[0] : effDims[1];
        const uint64_t transK = (reducedRank == 2U) ? effDims[1] : effDims[2];

        uint32_t tileM = 16U;
        uint32_t tileK = 16U;
        uint32_t usedCores = 1U;
        ChooseTranspose2DTile(
            transOuter, transM, transK, elemBytes, ubBudget, coreNum, totalBytes,
            tileM, tileK, usedCores);

        tiling->transOuter = transOuter;
        tiling->transM = transM;
        tiling->transK = transK;
        tiling->tileM = tileM;
        tiling->tileK = tileK;
        tiling->usedCores = usedCores;
        // The vector path handles full 16-by-8 blocks and preserves scalar edge handling.
        if (elemBytes == 4U && totalBytes >= MIN_BYTES_PER_CORE &&
            transM >= 16ULL && transK >= 8ULL) {
            tilingKey = GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_TRANSPOSE_B32);
        }
    } else {
        // ROUTE_GENERIC_ND (3)
        tiling->routeMode = ROUTE_GENERIC_ND;
        uint64_t usedCores = std::min<uint64_t>(coreNum, maxUsefulCores);
        usedCores = std::min<uint64_t>(usedCores, totalNum);
        if (usedCores < 1ULL) {
            usedCores = 1ULL;
        }
        tiling->usedCores = static_cast<uint32_t>(usedCores);
    }

    context->SetBlockDim(tiling->usedCores);
    context->SetTilingKey(tilingKey);

    OP_LOGD(context,
            "ConfusionTransposeD tiling: route=%u elemBytes=%u rank=%u totalNum=%lu usedCores=%u "
            "tileBytes=%lu innerElems=%lu outerCount=%lu rowsPerBatch=%u trans=[%lu,%lu,%lu] tileMK=[%u,%u]",
            tiling->routeMode, tiling->elemBytes, tiling->rank, tiling->totalNum, tiling->usedCores,
            tiling->tileBytes, tiling->innerElems, tiling->outerCount, tiling->rowsPerBatch,
            tiling->transOuter, tiling->transM, tiling->transK, tiling->tileM, tiling->tileK);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConfusionTransposeD([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ConfusionTransposeDCompileInfo {};

IMPL_OP_OPTILING(ConfusionTransposeD)
    .Tiling(ConfusionTransposeDTilingFunc)
    .TilingParse<ConfusionTransposeDCompileInfo>(TilingParseForConfusionTransposeD);

} // namespace optiling
