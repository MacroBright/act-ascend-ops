# LayerNormV3 算子前置深度解构与架构设计思考 (DESIGN_THOUGHTS.md)

> **算子名称**：`LayerNormV3`  
> **目标硬件**：Ascend 910B3 (`DAV_2201` / `dav-c220`, SIMD-Membase, UB 192 KB, CANN 9.0.0)  
> **设计阶段**：`[Stage: Design]`（Gate 1 待确认基线，**严禁在本阶段修改 `LayerNormV3/code/` 下的任何源码或配置文件**）  
> **架构师**：`des-layernormv3`

---

## 一、算子规格与接口契约 (Spec & Interface Contract)

对照当前工程骨架 [`layer_norm_v3_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/LayerNormV3/code/op_host/layer_norm_v3_def.cpp)、[`samples/case.json`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/LayerNormV3/code/samples/case.json)、[`samples/reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/LayerNormV3/code/samples/reference.py) 及 CANN `ops-nn` 官方规格 [`ops-nn/norm/layer_norm_v3`](file:///home/bright/win_office/Ascend%20workspace/ascend%E7%AE%97%E5%AD%90%E5%BA%93/ops-nn-master/norm/layer_norm_v3/README.md)：

### 1.1 输入 / 输出 / 属性契约

| 类别 | 名称 | 当前骨架 `ParamType` | `Format` & 内存布局 | 当前骨架支持 `DataType` | 官方 `ops-nn` 差异与兼容说明 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Input 0** | `x` | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | `DT_FLOAT`, `DT_FLOAT16`, `DT_BF16` | 一致 |
| **Input 1** | `gamma` | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | `DT_FLOAT`, `DT_FLOAT16`, `DT_BF16` | 官方还允许 `x` 为 FP16/BF16 时 `gamma` 为 FP32；Kernel 需防御性兼容空指针 |
| **Input 2** | `beta` | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | `DT_FLOAT`, `DT_FLOAT16`, `DT_BF16` | 官方还允许 `x` 为 FP16/BF16 时 `beta` 为 FP32；Kernel 需防御性兼容空指针 |
| **Output 0** | `y` | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | `DT_FLOAT`, `DT_FLOAT16`, `DT_BF16` | 必须与 `x` 同 `DataType`、同 `Shape` |
| **Output 1** | `mean` | **`OPTIONAL`** | `FORMAT_ND`, `AutoContiguous()` | `DT_FLOAT`, `DT_FLOAT16`, `DT_BF16` | **`OPTIONAL` 可为空（`nullptr`）**；官方要求与 `gamma`/`beta` 同 `DataType` |
| **Output 2** | `rstd` | **`OPTIONAL`** | `FORMAT_ND`, `AutoContiguous()` | `DT_FLOAT`, `DT_FLOAT16`, `DT_BF16` | **`OPTIONAL` 可为空（`nullptr`）**；官方要求与 `gamma`/`beta` 同 `DataType` |
| **Attr 0** | `begin_norm_axis` | `Int()` (必填) | 标量整型 | `int64_t` | 合法范围 $[-R, R-1]$；`case.json` 为 `1` |
| **Attr 1** | `begin_params_axis` | `Int()` (必填) | 标量整型 | `int64_t` | 合法范围 $[-R, R-1]$；`case.json` 为 `1` |
| **Attr 2** | `epsilon` | `OPTIONAL`, `Float(1e-05)` | 标量浮点 | `float` | 防除零常数，默认 `1e-5f` |
| **Config** | `AICore` | — | `AddConfig("ascend910b")` | — | 面向 Ascend 910B3 (`DAV_2201`) |

> **关键对齐发现（待 Gate 1 拍板）**：
> 1. 工程骨架 `layer_norm_v3_def.cpp` 中 6 个 Tensor 各自声明了 3 元组 `{DT_FLOAT, DT_FLOAT16, DT_BF16}`（即仅允许 `x/gamma/beta/y/mean/rstd` 同类型），与 `samples/reference.py:58`（返回 `mean.astype(x_np.dtype), rstd.astype(x_np.dtype)`）一致；但官方 `ops-nn` 额外支持混合精度组合（`x/y` 为 FP16/BF16，`gamma/beta/mean/rstd` 为 FP32）。
> 2. 当前骨架生成的 `aclnnLayerNormV3GetWorkspaceSize` 签名（见 [`test_aclnn_layer_norm_v3.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/LayerNormV3/code/examples/test_aclnn_layer_norm_v3.cpp#L24-L35)）顺序为 `(x, gamma, beta, begin_norm_axis, begin_params_axis, epsilon, y, mean, rstd, &workspaceSize, &executor)`。在 `def.cpp` 中追加第 4、5 列混合精度组合**不改变** `aclnn` C API 签名，且向后兼容前 3 列同 dtype 组合。

### 1.2 现存骨架 `InferShape` 缺陷分析与修正方案

当前 [`layer_norm_v3_infershape.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/LayerNormV3/code/op_host/layer_norm_v3_infershape.cpp#L13-L33) 存在 **3 处严重模板占位 Bug**：
1. **Bug 1（`mean`/`rstd` 形状推导完全错误）**：骨架循环 `for (i = 0..2)` 把输入 `i` 的形状直接赋给输出 `i`，导致 `mean` 和 `rstd` 被错误推导出 `gamma`、`beta` 的形状（如 `[6, 8]`），而非 `[4, 1, 1]`！
2. **Bug 2（`OPTIONAL` 输出空指针误判失败）**：`mean`（Output 1）和 `rstd`（Output 2）在 `def.cpp` 中为 `OPTIONAL`，调用方未传入时 `context->GetOutputShape(1/2)` 可能为 `nullptr`，骨架直接返回 `GRAPH_FAILED`。
3. **Bug 3（缺少属性与形状兼容性校验）**：未读取并校验 `begin_norm_axis`（含负轴正规化），也未校验 `gamma`/`beta` 与 `x` 从 `begin_params_axis` 起后缀维的一致性。

**修正后 `InferShape` 契约**：
1. 读取 `x_shape = context->GetInputShape(0)`（非空）；若 `x_shape` 为未知秩（`UNKNOWN_RANK` / `-2`），将非空的 `y`/`mean`/`rstd` 均置为未知秩并返回 `GRAPH_SUCCESS`。
2. 读取属性 `begin_norm_axis`（索引 `0`），校验 $d_{norm} \in [-R, R-1]$（标量 $R=0$ 时特殊规则见 §2.4），正规化 $d_{norm} = (d_{norm} < 0) \ ? \ d_{norm} + R : d_{norm}$。
3. 校验可选 `gamma_shape`、`beta_shape`、`begin_params_axis`：若在 InferShape 阶段可用，校验 `gamma_shape == beta_shape`、$d_{param} \in [-R, R-1]$ 且 `gamma_shape` 匹配 `x_shape[d_param:]`。
4. **推导输出形状**：
   - `y_shape`（REQUIRED，非空）：`*y_shape = *x_shape`。
   - `mean_shape`（若非空）：秩为 $R$，对 $i \in [0, R-1]$，若 $i < d_{norm}$ 则取 $S_i$，否则置 `1`。
   - `rstd_shape`（若非空）：与 `mean_shape` 完全一致。

---

## 二、数学语义、轴归约与数值边界 (Mathematical Semantics & Boundaries)

### 2.1 `begin_norm_axis` 与 `begin_params_axis` 的物理归约

设输入张量 $X$ 形状为 $S = (S_0, S_1, \dots, S_{R-1})$（$R \ge 1$）。正规化后：
$$d_{norm} \in [0, R-1], \qquad d_{param} \in [0, R-1]$$

由于 `AutoContiguous()` 保证了输入输出在 GM 上均为连续 Row-Major 排布，归约轴 $[d_{norm}, R-1]$ 始终构成连续的内层维度，因此 $X$ 可**无损折叠为二维矩阵 $(O, H)$**：
- **外层独立行数（Outer）**：
  $$O = \prod_{i=0}^{d_{norm}-1} S_i \quad (\text{若 } d_{norm} = 0, \text{ 则 } O = 1)$$
- **内层归约长度（Inner / Hidden）**：
  $$H = \prod_{i=d_{norm}}^{R-1} S_i$$

而权重 `gamma`、`beta` 的形状 $S[d_{param}:]$ 与 $(O, H)$ 存在 **三种拓扑关系**（`paramsMode`）：

| `paramsMode` | 判定条件 | `gamma/beta` 物理视图 | 第 $o \in [0, O)$ 行的仿射参数映射 |
| :--- | :--- | :--- | :--- |
| **`PARAMS_EQUAL` (0)** | $d_{norm} == d_{param}$ | 一维向量 `[H]` | 直接使用 `gamma[0..H-1]`, `beta[0..H-1]` |
| **`PARAMS_SUBSET` (1)** | $d_{norm} < d_{param}$ | 一维向量 `[R2]`，其中 $R_1 = \prod_{i=d_{norm}}^{d_{param}-1} S_i$, $R_2 = H / R_1$ | 在单行 $H = R_1 \times R_2$ 内，`gamma/beta[R2]` 沿 $R_1$ 重复广播 $R_1$ 次（即索引 $j \bmod R_2$） |
| **`PARAMS_SUPERSET` (2)** | $d_{norm} > d_{param}$ | 二维矩阵 `[B, H]`，其中 $B = \prod_{i=d_{param}}^{d_{norm}-1} S_i$, $A = O / B$ | 沿最外层 $A$ 广播；第 $o$ 行取 `gamma[(o % B) * H + 0..H-1]`（即每 $B$ 行循环复用） |

> **⚠️ 工程预警（`samples/reference.py` 边界缺陷）**：  
> 检查 [`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/LayerNormV3/code/samples/reference.py#L51-L56) 发现：当传入 `gamma` 维度少于 `len(norm_axes)` 时，其使用 `np.expand_dims(gamma_np, axis=-1)` 补尾维。在标准 `d_param > d_norm` 且 `gamma.shape == x.shape[d_param:]`（例如 `x=[4,6,8], d_norm=1, d_param=2, gamma=[8]`）的场景下，`gamma_np.ndim (1) < len(norm_axes) (2)` 会把 `[8]` 错误扩成 `[8, 1]` 导致 NumPy broadcast 报错！而在 `d_param <= d_norm` 时，`gamma` 秩始终 $\ge \text{len}(norm\_axes)$，不会进入该分支。因此在 Phase 2 编写泛化测试标杆时，对 `d_param > d_norm` 必须按标准 NumPy/PyTorch 右对齐广播（`gamma.shape == x.shape[d_param:]`），不要触发该缺陷分支。

### 2.2 归一化公式与方差算法数值稳定性对比

对每一行 $x^{(o)} \in \mathbb{R}^H$（在 **FP32 精度域** 下执行）：
$$\mu_o = \frac{1}{H} \sum_{j=0}^{H-1} x^{(o)}_j, \qquad \sigma_o^2 = \frac{1}{H} \sum_{j=0}^{H-1} \left(x^{(o)}_j - \mu_o\right)^2, \qquad \text{rstd}_o = \frac{1}{\sqrt{\sigma_o^2 + \epsilon}}$$
$$y^{(o)}_j = \gamma_j \cdot \left( (x^{(o)}_j - \mu_o) \cdot \text{rstd}_o \right) + \beta_j$$

对比三种硬件实现算法在数值稳定性与 GM 访存上的权衡：

| 算法路径 | 适用条件 | GM 读 `x` 次数 | 数值稳定性分析 |
| :--- | :--- | :---: | :--- |
| **A. Two-Pass Centered (UB 驻留)** | 整行 $H$ 可完整驻留 UB（`ROUTE_SINGLE_ROW_FULL` / `ROUTE_MULTI_ROW_BATCH`） | **1 次** | **最优**：先求 $\mu$，再直接在 UB 上算 $(x-\mu)^2$ 并求和，绝无大均值灾难性抵消，且 $\sigma^2 \ge 0$ 恒成立 |
| **B. 2-Pass $E[X^2] - E[X]^2$ (分块)** | 跨 UB 分段 | 2 次 | **不推荐作为主方案**：当 $|\mu| \gg \sigma$（如 $x = 10^4 + \mathcal{N}(0, 10^{-2})$）时，$E[X^2] - E[X]^2$ 会发生严重有效数字抵消甚至算出负数方差 |
| **C. 分块向量化 Chan-Welford (分块)** | 整行 $H$ 超出 UB 容量（`ROUTE_LARGE_INNER_CHUNK` / `ROUTE_CROSS_CORE_REDUCE`） | **2 次**（第 1 遍统计，第 2 遍归一化） | **高稳定性 + 低访存兼得**：每个 chunk $c$（长度 $n_c$）在 UB 内用 `ReduceSum` 求块内均值 $\mu_c$ 与**居中平方和** $M_{2,c} = \sum (x_i - \mu_c)^2$（全向量化 SIMD），再用 Chan 并行 Welford 公式合并为全局 $(\mu, M_2)$，彻底避免 $E[X^2]-E[X]^2$ 抵消且无需第 3 次读 `x` |

**Chan 并行 Welford 块间合并公式**（标量级 $O(1)$ / chunk，零向量额外开销）：
初始 `countAcc = 0, meanAcc = 0.0f, m2Acc = 0.0f`。对每块 $(n_c, \mu_c, M_{2,c})$：
```cpp
if (countAcc == 0) {
    countAcc = n_c; meanAcc = mu_c; m2Acc = m2_c;
} else {
    float nNew = static_cast<float>(countAcc + n_c);
    float delta = mu_c - meanAcc;
    float factor = (static_cast<float>(countAcc) * static_cast<float>(n_c)) / nNew;
    meanAcc += delta * (static_cast<float>(n_c) / nNew);
    m2Acc += m2_c + delta * delta * factor;
    countAcc += n_c;
}
```
全部 chunk 遍历结束后：$\mu = \text{meanAcc}$，$\sigma^2 = \max(0.0f,\ M_{2,\text{acc}} / H)$，$\text{rstd} = 1.0f / \sqrt{\sigma^2 + \epsilon}$。

### 2.3 FP16 / BF16 混合精度强制升精策略

1. **输入升精**：当 `x`（或 `gamma`/`beta`）为 `half` / `bfloat16_t` 时，搬入 UB 后**必须调用 `Cast(dstFp32, srcT, RoundMode::CAST_NONE, ...)` 转换为 `float`** 再执行 `ReduceSum`、减均值、求平方、`Sqrt`/`Rsqrt` 及仿射变换（依据 Ascend 910B `Cast` 规范：`half -> float` 与 `bfloat16_t -> float` 均支持 `CAST_NONE`）。
2. **输出回转舍入陷阱（910B 实证约束）**：
   依据 [`cast.md`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/type_conversion/cast.md#L212-L240) Atlas A2 支持矩阵：
   - `float -> half` 支持 `CAST_RINT / CAST_ROUND / CAST_NONE` 等；
   - **`float -> bfloat16_t` 在 Atlas A2 (910B) 上仅支持 `CAST_RINT / CAST_FLOOR / CAST_CEIL / CAST_ROUND / CAST_TRUNC`，不支持 `CAST_NONE`！**
   因此统一使用 **`RoundMode::CAST_RINT`**（IEEE-754 最近偶数舍入）将 FP32 结果写回 `half` 或 `bfloat16_t`（包括 `y`、`mean`、`rstd`）。

### 2.4 边界条件清单

| 边界场景 | 处理策略 |
| :--- | :--- |
| **空外层维度**（$O = 0$，如 `x=[0, 6, 8], axis=1`） | Host Tiling 设 `outerSize = 0, usedCores = 1`，正常返回 `GRAPH_SUCCESS`；Kernel 入口 `if (outerSize == 0) return;` 安全退出。 |
| **空归约维度**（$H = 0$，如 `x=[4, 0, 8], axis=1`） | 数学上归约集合为空（均值/方差无定义），Host 校验 `rowSize == 0` 返回 `ge::GRAPH_FAILED`（对齐 `ops-nn` `layer_norm_v3_tiling_base.cpp:352`）。 |
| **0 维标量输入**（`x.GetDimNum() == 0`） | 按 `EnsureNotScalar` 视作 `[1]` 或拒绝？需在 Gate 1 确认：若按 `[1]` 且 `axis ∈ {0, -1}` 则 `O=1, H=1`；若按 `begin_norm_axis` 越界则 `GRAPH_FAILED`。 |
| **单元素归约**（$H = 1$） | $\mu = x, \sigma^2 = 0, \text{rstd} = 1/\sqrt{\epsilon}, y = \beta$；常规流水线直接精确输出（注意 `epsilon = 0` 时防止除零，见下条）。 |
| **极小或零 `epsilon`** | 正常 `epsilon = 1e-5` 或 `1e-12` 均在 FP32 正常数范围（$> 1.175 \times 10^{-38}$）；若某行全常数且 `epsilon == 0`，`var + eps == 0` 时需避免 UB 内 NaN 传播，可按标杆语义输出（`1/sqrt(0) = inf`, `0 * inf = NaN` 或保护，以 `np.var + eps` 为准）。 |
| **`OPTIONAL` 输出 `mean` / `rstd` 为空** | Host 通过 `context->GetOutputDesc(1/2) != nullptr` 判断，写入 `hasMean`/`hasRstd` 标志到 `TilingData`；Kernel 在 `Init`/`CopyOut` 中双重检查 `hasMean && mean != nullptr`（及 `rstd`），空指针时跳过写回。 |
| **防御性 `gamma` / `beta` 为空指针** | 虽 `def.cpp` 设为 `REQUIRED`，Kernel 仍通过 `hasGamma` / `hasBeta`（或指针非空判定）防御：若 `gamma == nullptr` 视作全 `1.0f`（跳过 `Mul`），若 `beta == nullptr` 视作全 `0.0f`（跳过 `Add`）。 |
| **大归约长度溢出防呆** | `H` 若超过单次 `ReduceSum` 的精度舒适区（如 $H > 4096$）或超过 128 KB，自动进入 `ROUTE_LARGE_INNER_CHUNK` 分块归约，防止 `ReduceSum` 长链累加误差及 UB 溢出。 |

---

## 三、Ascend 910B3 (`DAV_2201`, CANN 9.0.0) 架构适配约束

1. **硬件形态与运行时查询**：
   - 目标架构为 `DAV_2201`（Atlas A2 / Ascend 910B3），AIV 核数与 UB 容量（典型 192 KB = `196,608` B）**禁止硬编码**，Host 侧必须调用：
     - `ascendcPlatform.GetCoreNumAiv()`
     - `ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize)`
2. **严禁引入 Ascend 950 (`arch35`) 专属特性**：
   - 禁止使用 SIMT (`__simt_vf__`)、NDDMA、RegBase (`AscendC::Reg::*`, `__VEC_SCOPE__`)。
   - 禁止使用 `DataCopyPad` 的 `PaddingMode::Compact` 模板参数、`LoopModeParams` 或负 `srcStride`（以上均为 950 专属，910B3 编译即报错）。
3. **CANN 9.0.0 API 兼容性约束**：
   - `DataCopyPad` 在 910B 上 `DataCopyExtParams::blockCount` 上限为 **`4095`**（非 950 的 `65535`），Host 与 Kernel 必须双重钳制。
   - `ReduceRepeat` 为 CANN 9.1.0 改名接口；CANN 9.0.0 下采用 **`ReduceSum`**（Level-2 前 $n$ 元素接口或高维切分接口）与 **`WholeReduceSum`**（若使用高维多行归约，需在 Phase 2 探针验证签名与 `repeatTime <= 255` 约束）。
   - 不使用高阶 `AscendC::LayerNorm` 库 API 的原因：官方高阶 `LayerNorm` 对 `A2` 平台 **不支持 `bfloat16_t`**（见 [`layer_norm.md`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/adv_api/normalization/layer_norm.md#L213-L225)），且不支持 `begin_norm_axis != begin_params_axis` 及跨 UB 分块大 $H$！因此必须基于 Basic SIMD API 自研全场景 Kernel。

---

## 四、四路分层路由策略与多核 / UB Tiling 架构

Host 侧根据 `(O, H, paramsMode, elemBytes, ubBudget, coreNum)` 唯一决策 `routeMode`，Kernel 侧通过 `switch (tilingData.routeMode)` 精确分发执行：

```text
输入 (O, H, paramsMode)
  ├─ O == 0                                          ──▶ 快速返回 (blockDim = 1)
  ├─ H 极小/中等且适合多行打包 (H_ub <= MULTI_ROW_MAX_H && paramsMode != PARAMS_SUPERSET && O >= 2)
  │                                                  ──▶ ROUTE_MULTI_ROW_BATCH (1)
  ├─ 单行可整行驻留 UB (H_ub <= singleRowMaxH)        ──▶ ROUTE_SINGLE_ROW_FULL (0)
  ├─ H 超出 UB 且 O < coreNum 且总数据量足够跨核       ──▶ ROUTE_CROSS_CORE_REDUCE (3) [Chan-Welford 跨核]
  └─ H 超出 UB (其余大 H 场景)                        ──▶ ROUTE_LARGE_INNER_CHUNK (2) [Chan-Welford 分段]
```

### 4.1 多核负载均衡与小 Shape 防空转

1. **`MIN_BYTES_PER_CORE` 防空转保护**：
   - 定义 `MIN_BYTES_PER_CORE = 16384` (16 KB)。
   - 对按行切分的路由（Route 0 / 1 / 2）：
     $$\text{totalBytes} = O \times H \times \text{inElemBytes}$$
     $$\text{maxUsefulCores} = \max\left(1,\ \lfloor \text{totalBytes} / \text{MIN\_BYTES\_PER\_CORE} \rfloor\right)$$
     $$\text{usedCores} = \min(\text{coreNum},\ \min(O,\ \text{maxUsefulCores}))$$
   - 以 `case.json`（`[4, 6, 8]` FP32，`totalBytes = 768 B`）为例：`usedCores = 1`，避免 40 核启动与空转开销。
2. **`former / tail` 完美行均衡切分**：
   - `formerCores = O % usedCores`
   - `formerRows = O / usedCores + 1`（核 `0 .. formerCores - 1`）
   - `tailRows = O / usedCores`（核 `formerCores .. usedCores - 1`）
   - 相比粗粒度 `CeilDiv`，任两核行数差 $\le 1$，无长尾空核。

### 4.2 四路路由执行细节

#### Route 0: `ROUTE_SINGLE_ROW_FULL`（单行整行驻留 UB，Two-Pass Centered）
- **适用**：`H` 可整行装入 UB（含 `PARAMS_SUPERSET` 逐行变参数场景），且无需或不适合作多行合并搬运。
- **参数预加载优化**：
  - 若 `PARAMS_EQUAL`：在核循环开始前一次性将 `gamma[H]`、`beta[H]` 搬入 UB 并升精为 FP32 常驻。
  - 若 `PARAMS_SUBSET`（`gamma/beta` 长 $R_2$，$H = R_1 \times R_2$）：若 $R_2$ 可整块驻留，搬入后直接在 UB 内展开为 `gammaFp32[H]`、`betaFp32[H]` 常驻（仅一次循环外拷贝！）。
  - 若 `PARAMS_SUPERSET`（`gamma/beta` 形状 `[B, H]`）：若 `B * H * 4` 可装入剩余 UB，则整块常驻；否则每行按 `(rowIdx % B) * H` 动态搬入（可双缓冲预取）。
- **单行流水**：
  - `x` 行搬入（`H_bytes % 32 == 0` 用 `DataCopy`，否则 `DataCopyPad`）$\rightarrow$ Cast FP32 $\rightarrow$ `ReduceSum(..., H)` 求均值 $\rightarrow$ `Adds(-mean, H)` $\rightarrow$ `Mul` 求平方 $\rightarrow$ `ReduceSum(..., H)` 求方差 $\rightarrow$ 计算 `rstd` $\rightarrow$ `Muls(rstd, H)` $\rightarrow$ `Mul(gamma, H)` $\rightarrow$ `Add(beta, H)` $\rightarrow$ Cast(`CAST_RINT`) $\rightarrow$ 写回 `y`；同时将 `mean`/`rstd` 标量攒入 UB 批缓冲，每 `meanBatchSize`（如 128）行统一写回一次 GM，消除 4B 小包 DMA 瓶颈。

#### Route 1: `ROUTE_MULTI_ROW_BATCH`（小 $H$ 多行批量向量化）
- **适用**：`H_ub <= 512`（如 `H <= 512`，覆盖 `[*, 8]`, `[*, 48]`, `[*, 64]`, `[*, 128]`, `[*, 256]`, `[*, 512]` 等高频 Transformer/小 Shape 场景）、`O >= 2` 且 `paramsMode != PARAMS_SUPERSET`。
- **核心优化**：
  1. **2D 突发搬运**：单批处理 `rowsThis = min(remRows, rowsPerBatch)`（`rowsPerBatch <= 4095`，且当使用 `WholeReduceSum` 时 `<= 255`）。
     - 若 `H * inElemBytes % 32 == 0`：单次 `DataCopy` 连续搬入 `rowsThis * H` 元素。
     - 若非 32B 对齐（如 `H = 48`、`H = 13`）：单次 `DataCopyPad` 设置 `blockCount = rowsThis, blockLen = H * inElemBytes, srcStride = 0, dstStride = 0`（注意：`dstStride = 0` 时硬件在 UB 内自动将每行右填充至 32B 对齐的 `H_align_in` 步距，**无需核内逐行循环搬运**！）。
  2. **批量升精**：对 `rowsThis * H_align_in` 元素一次性调用 `Cast(..., RoundMode::CAST_NONE, rowsThis * H_align_in)`（要求 FP32 UB 行步距同步取 `H_ub = CeilAlign(H, (inElemBytes==2)?16:8)`，确保行首严格 32B 对齐）。
  3. **多行归约与尾块 Mask 隔离**：
     - **关键防坑**：若 `H` 非 8 的倍数（FP32），每行 `[H, H_ub)` 存在填充区。在计算 `mean` 后算 `(x - mean)^2` 时，**禁止让填充元素 `(0 - mean)^2 = mean^2` 混入方差求和！**
     - **方案**：
       - **当 $H \le 64$**：在向量化计算前，先计算单 Repeat 连续/逐位 Mask（`mask = H`）或使用 `SetVectorMask<float, MaskMode::NORMAL>(H)` + `isSetMask=false`，使 `WholeReduceSum`（或 `ReduceSum(..., H, rowsThis, H_ub / 8)`）、`Adds`、`Mul` **仅对每行前 $H$ 个有效元素生效**，所有 `rowsThis` 行仅需 **1 次硬件向量指令**完成！
       - **当 $64 < H \le 512$**：对 `rowsThis` 逐行在 UB 内调用 `ReduceSum(..., xFp32[r * H_ub], tmpBuf, H)`（纯 UB 矢量计算，无任何 MTE 阻塞），并按精确 `count = H` 执行 `Adds`/`Mul`/`Add`（或复用 `gammaFp32`/`betaFp32` 行内连续循环，因为 `H` 对齐步距为 `H_ub`，逐行精确传入 `count = H` 可 100% 隔离填充尾块）。
  4. **批量写回**：`y` 一次 `DataCopy`/`DataCopyPad`（`blockCount = rowsThis`）写回；`mean`、`rstd`（若非空）各一次 `DataCopyPad` 写回 `rowsThis` 个标量！

#### Route 2: `ROUTE_LARGE_INNER_CHUNK`（大 $H$ 跨 UB 分段 + Chan-Welford 两遍规约）
- **适用**：单行 $H$ 超出 UB 单行容量（如 $H > \sim 7\text{K}$），逐行沿 $H$ 按 `chunkCols`（32B 对齐，如 2048~4096）分块。
- **Pass 1（只读 `x` 一遍，计算 $\mu$ 与 $\text{rstd}$）**：
  - 按 `chunkCols` 遍历 `[0, H)`，每块实际长度 `curLen = min(chunkCols, H - off)`。
  - `DataCopy` / `DataCopyPad` 搬入 `x` 块并升精 FP32 $\rightarrow$ `ReduceSum(..., curLen)` 得 $\mu_c$ $\rightarrow$ `Adds(-mu_c, curLen)` $\rightarrow$ `Mul` $\rightarrow$ `ReduceSum(..., curLen)` 得 $M_{2,c}$ $\rightarrow$ Scalar 执行 Chan-Welford 合并（§2.2）。
  - 循环结束计算最终 `mean` 与 `rstd`，写回 `meanGm` / `rstdGm`。
- **Pass 2（重读 `x` + 读 `gamma`/`beta` 一遍，计算并写回 `y`）**：
  - 按 `chunkCols` 遍历 `[0, H)`，搬入 `x`、`gamma`、`beta` 对应片段（注意 `PARAMS_SUBSET` 时对 `gamma/beta` 跨 `R2` 取模片段或预先将小 $R_2$ 驻留 UB）。
  - 执行 `(x - mean) * rstd * gamma + beta`，`Cast(..., CAST_RINT)` 后写回 `y`。

#### Route 3: `ROUTE_CROSS_CORE_REDUCE`（小 $O$ 超大 $H$ 跨核 Group Reduce）
- **触发条件**：`O < coreNum` 且 `H > chunkCols * 2` 且 `totalBytes >= coreNum * 32768`（例如 `[1, 1048576]` 或 `[4, 131072]`）。
- **Workspace 预算**：
  - 每 `(row, core)` 槽位分配 `32 B`（8 个 `float`，实际使用前 3 个：`count_f, mean_p, m2_p`，32B 隔离防止多核写同一 cacheline/block 踩踏），总 Workspace 字节数：
    $$\text{wsBytes} = O \times \text{usedCores} \times 32$$
- **两阶段执行**：
  1. **Phase 1（核内局部 Chan-Welford）**：将 `totalChunks = CeilDiv(H, chunkCols)` 均分给参与同一行的核（按 `groupCores` 划分）。每核完成自身分配的 chunk 后，将局部 `(count_p, mean_p, m2_p)` 写入 `workspace[(o * groupCores + localRank) * 8]`（`DataCopyPad` 12B 写回），随后调用 `AscendC::SyncAll()`。
  2. **Phase 2（确定性全核合并 + 并行归一化写回）**：`SyncAll()` 后，每个核从 `workspace` 读回本行的 `groupCores` 组 `(count_p, mean_p, m2_p)`，按相同顺序执行 Chan 合并得到一致的全局 `(mean, rstd)`（由 `localRank == 0` 的核写回 `meanGm`/`rstdGm`），随后各核各自归一化并写回自己负责的 `y` chunk 区间，全程零第二次全局同步！

---

## 五、UB Buffer 规划与安全同步机制 (UB Budgeting & Sync)

### 5.1 运行时 UB 预算公式（基于 `GetCoreMemSize(UB)`）

设运行时读取到的 UB 容量为 `ubSize`（910B3 为 `196,608 B`），扣除编译器与栈安全保留区 `RESERVED_UB = 16,384 B`（16 KB）：
$$\text{ubBudget} = \text{ubSize} - 16384 \quad (\text{910B3 上为 } 180,224\text{ B})$$

各固定辅区预留（`FIXED_AUX_BYTES = 6144 B`）：
- `reduceTmpBuf` (`TBuf<TPosition::VECCALC>`)：`4096 B`（覆盖最大 `H_ub <= 65536` 时 `ReduceSum` 内部二叉树 workspace：`CeilAlign(CeilDiv(H_ub, 64), 8) * 4`）。
- `reduceOutBuf` (`TBuf`)：`64 B`（接收 `ReduceSum` 标量结果）。
- `meanOutQueue` + `rstdOutQueue` (`TQue<QuePosition::VECOUT, 1>`)：各 `1024 B`（共 `2048 B`，支持单次攒批写回至多 256 个 FP32 标量）。
- 净向量计算预算：$\text{vecBudget} = \text{ubBudget} - 6144 = 174,080\text{ B}$。

#### 各路由精确 UB 占用与 `ubFactor` 计算

1. **`ROUTE_SINGLE_ROW_FULL (0)`**：
   - `xInQueue` (`BUFFER_NUM`)：`BUFFER_NUM * H_ub * inElemBytes`
   - `yOutQueue` (`BUFFER_NUM`)：`BUFFER_NUM * H_ub * inElemBytes`
   - `xFp32Buf` (`TBuf`, 仅 `inElemBytes == 2` 时需要；`T=float` 时直接原地复用 `xIn` / `yOut`!)：`inElemBytes == 2 ? H_ub * 4 : 0`
   - `sqFp32Buf` (`TBuf`)：`H_ub * 4`
   - `gammaFp32Buf`, `betaFp32Buf` (`TBuf`)：各 `H_ub * 4`（共 `H_ub * 8`，若 `PARAMS_SUPERSET` 需要双缓冲加载参数，预留 `paramInQueue` `2 * H_ub * paramElemBytes`）
   - 于是每元素 UB 字节数 `bytesPerElem`：
     - `T=float, U=float`（`BUFFER_NUM=2`）：`2*4 + 2*4 + 0 + 4 + 8 = 28 B` $\implies H_{\max} \approx 6217$；若退化 `BUFFER_NUM=1`：`4 + 4 + 0 + 4 + 8 = 20 B` $\implies H_{\max} \approx 8704$。
     - `T=half/bf16, U=half/bf16`（`BUFFER_NUM=2`）：`2*2 + 2*2 + 4 + 4 + 8 = 24 B` $\implies H_{\max} \approx 7253$；`BUFFER_NUM=1`：`2 + 2 + 4 + 4 + 8 = 20 B` $\implies H_{\max} \approx 8704$。
   - **Buffer 复用技巧**：`xFp32Buf` 在求完 `mean` 后直接原地 `Adds(xFp32, xFp32, -mean, H)` 变为 `centered`，再经 `Muls(rstd) -> Mul(gamma) -> Add(beta)` 原地变为 `yFp32`，节省 2 份整行 UB！

2. **`ROUTE_MULTI_ROW_BATCH (1)`**：
   - 先扣除常驻 `gammaFp32Buf` + `betaFp32Buf` = `2 * H_ub * 4` 字节。
   - 剩余 `remBudget = vecBudget - 8 * H_ub`。
   - 每行占用 `rowBytes = BUFFER_NUM * 2 * H_ub * inElemBytes + (inElemBytes == 2 ? 4 * H_ub : 0) + 4 * H_ub`（以 `BUFFER_NUM = 2` 优先，若连 2 行都放不下则降为 `BUFFER_NUM = 1`）。
   - `rowsPerBatch = clamp(remBudget / rowBytes, 1, min(4095, maxRowsLimit))`。

3. **`ROUTE_LARGE_INNER_CHUNK (2)` & `ROUTE_CROSS_CORE_REDUCE (3)`**：
   - `chunkCols` 统一按 `32B`（且为 `16` 元素）对齐向下取整：
     - `xInQueue(2)` + `yOutQueue(2)` + `gammaInQueue(1)` + `betaInQueue(1)` + `xFp32Buf` + `sqFp32Buf`(Pass 2 复用作 `gammaFp32Buf`) + `betaFp32Buf`
     - `bytesPerElem = 4 * inElemBytes + 2 * paramElemBytes + 12`（FP32 全精度为 `28 B`，FP16 全精度为 `24 B`）。
     - `chunkCols = FloorAlign(vecBudget / bytesPerElem, 16)`（910B3 上约 `6144`~`7168` 元素，可上限钳制在 `4096` 以平衡指令流水与对齐开销）。

### 5.2 同步与评测机安全红线

1. **严禁 `TQueBind`**：所有搬入搬出队列严格使用独立 `TQue<QuePosition::VECIN, ...>` 与 `TQue<QuePosition::VECOUT, ...>`，杜绝 CANNJudge 评测机死锁 / TLE。
2. **严禁 `PipeBarrier<PIPE_ALL>`**：绝不在流水线中使用全局 `PIPE_ALL`。
3. **精确同步规范**：
   - **DMA $\leftrightarrow$ Vector**：通过 `TQue` 的 `AllocTensor` $\rightarrow$ `DataCopy/DataCopyPad` $\rightarrow$ `EnQue` $\rightarrow$ `DeQue` $\rightarrow$ Vector $\rightarrow$ `FreeTensor` 自动由框架注入 `PIPE_MTE2 -> PIPE_V` 与 `PIPE_V -> PIPE_MTE3` 精确 `HardEvent`。
   - **Vector $\leftrightarrow$ Vector**：矢量指令链之间使用轻量级 `PipeBarrier<PIPE_V>()` 保证写后读数据依赖。
   - **Scalar 读取 UB 结果（关键陷阱！）**：调用 `ReduceSum` 后通过 `reduceOut.GetValue(0)` 从 UB 读标量到 Scalar 单元前，框架或显式同步必须确保 `PIPE_V -> PIPE_S` 完成（即 `SetFlag<HardEvent::V_S>(eventId); WaitFlag<HardEvent::V_S>(eventId);`）；随后用 `Adds(..., -mean)` 将标量广播给 Vector 时，确保 `PIPE_S -> PIPE_V`（或由 `Adds` 接口内部同步，必要时显式 `SetFlag<HardEvent::S_V>`）。
   - **跨核同步（仅 Route 3）**：使用 `AscendC::SyncAll()` 前确保所有核已完成 `workspace` 的 `MTE3` 写出（`TQue` `DeQue`/`DataCopyPad` + `FreeTensor` 或 `SetFlag<HardEvent::MTE3_S>`/`WaitFlag<HardEvent::MTE3_S>` 后再 `SyncAll()`）。

---

## 六、`TilingData`、`TilingKey` 设计与 CANNJudge 7 文件改造清单

### 6.1 `LayerNormV3TilingData` 结构体设计

文件：[`layer_norm_v3_tiling_data.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/LayerNormV3/code/op_kernel/layer_norm_v3_tiling_data.h)（纯 POD，4B/8B 自然对齐，无指针）：

```cpp
#ifndef _LAYERNORMV3_TILING_DATA_H_
#define _LAYERNORMV3_TILING_DATA_H_

#include <cstdint>

enum LayerNormV3RouteMode : uint32_t {
    ROUTE_SINGLE_ROW_FULL   = 0,
    ROUTE_MULTI_ROW_BATCH   = 1,
    ROUTE_LARGE_INNER_CHUNK = 2,
    ROUTE_CROSS_CORE_REDUCE = 3,
};

enum LayerNormV3ParamsMode : uint32_t {
    PARAMS_EQUAL    = 0,  // begin_norm_axis == begin_params_axis: gamma/beta [H]
    PARAMS_SUBSET   = 1,  // begin_norm_axis <  begin_params_axis: gamma/beta [R2], H = R1 * R2
    PARAMS_SUPERSET = 2,  // begin_norm_axis >  begin_params_axis: gamma/beta [B, H], O = A * B
};

struct LayerNormV3TilingData {
    // 调度与路由控制
    uint32_t routeMode = 0;        // LayerNormV3RouteMode
    uint32_t paramsMode = 0;       // LayerNormV3ParamsMode
    uint32_t usedCores = 1;        // 实际参与计算的 AIV 核数
    uint32_t bufferNum = 2;        // 1 或 2（双缓冲/单缓冲标记）

    // 可选输入输出开关
    uint32_t hasMean = 1;          // Output 1 (mean) 是否非空
    uint32_t hasRstd = 1;          // Output 2 (rstd) 是否非空
    uint32_t hasGamma = 1;         // Input 1 (gamma) 是否非空
    uint32_t hasBeta = 1;          // Input 2 (beta) 是否非空

    // 物理归约维度
    uint64_t outerSize = 0;        // O = prod(x.shape[0..begin_norm_axis-1])
    uint64_t innerSize = 0;        // H = prod(x.shape[begin_norm_axis..rank-1])
    uint64_t innerAlign = 0;       // H 按 UB 行步长对齐后的元素数 (32B 对齐)
    uint64_t paramsB = 1;          // PARAMS_SUPERSET 时的 B 维度
    uint64_t paramsR1 = 1;         // PARAMS_SUBSET 时的 R1 维度
    uint64_t paramsR2 = 0;         // PARAMS_SUBSET 时的 R2 维度 (等于 gamma 总元素数当 d_param >= d_norm)

    // 多核均衡切分
    uint64_t formerCores = 0;      // 前 formerCores 个核每核处理 formerRows 行
    uint64_t formerRows = 0;
    uint64_t tailRows = 0;         // 其余核每核处理 tailRows 行

    // UB 分块参数
    uint32_t rowsPerBatch = 1;     // ROUTE_MULTI_ROW_BATCH 每批行数 (<= 4095)
    uint32_t useWholeReduce = 0;   // MultiRow 下 H<=64 是否走单指令 WholeReduceSum
    uint32_t chunkCols = 0;        // ROUTE_LARGE_INNER_CHUNK / CROSS_CORE 每块列数 (16/8 对齐)
    uint32_t reduceTmpBytes = 4096;// ReduceSum 所需 tmpBuf 字节数
    uint32_t meanBatchSize = 128;  // ROUTE_SINGLE_ROW_FULL 写回 mean/rstd 的攒批大小

    // 数学超参
    float epsilon = 1e-5f;
    float invInnerSize = 0.0f;     // 1.0f / static_cast<float>(innerSize)
};

#endif
```

### 6.2 `TilingKey` 模板分发设计

文件：[`layer_norm_v3_tiling_key.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/LayerNormV3/code/op_kernel/layer_norm_v3_tiling_key.h)

采用 **dtype 组合分发到 `TilingKey`、`routeMode` 内联 `switch` 分发** 的策略，将编译实例化控制在 3~5 个模板内，避免模板组合爆炸：

| `schMode` | `x / y` (`T`) | `gamma / beta / mean / rstd` (`U`) | 说明 |
| :---: | :---: | :---: | :--- |
| `0` | `half` | `half` | 修复原骨架将 BF16 误并入 MODE_0 的 Bug |
| `1` | `float` | `float` | 全 FP32（与 `case.json` 一致） |
| `2` | `bfloat16_t` | `bfloat16_t` | 独立 BF16 实例（`Cast` 回写强制用 `CAST_RINT`） |
| `3` *(可选扩展)* | `half` | `float` | `ops-nn` 混合精度扩展（待 Gate 1 拍板） |
| `4` *(可选扩展)* | `bfloat16_t` | `float` | `ops-nn` 混合精度扩展（待 Gate 1 拍板） |

### 6.3 CANNJudge 7 核心文件精确改造清单

| # | 文件路径（相对 `LayerNormV3/code/`） | 改造内容摘要 |
| :---: | :--- | :--- |
| 1 | `op_host/layer_norm_v3_def.cpp` | 核验 `x/gamma/beta/y/mean/rstd` 定义及 `epsilon=1e-5`；按 Gate 1 决议决定是否追加 FP16/BF16+FP32 混合精度 dtype 组合。 |
| 2 | `op_host/layer_norm_v3_infershape.cpp` | 彻底重写：支持 `UNKNOWN_RANK`；读取并校验 `begin_norm_axis`（含负轴）；正确推导出 `y` 与 `mean`/`rstd`（norm 轴起全置 `1`）；兼容 `mean`/`rstd` 为 `nullptr`。 |
| 3 | `op_host/layer_norm_v3_tiling.cpp` | 完整实现：输入输出 dtype/shape/axis 校验；计算 `(O, H, B, R1, R2)`；`GetCoreNumAiv()` + `GetCoreMemSize(UB)` 运行时预算；4 路 `routeMode` 决策；`MIN_BYTES_PER_CORE = 16KB` + `former/tail` 均衡切分；设置 `WorkspaceSize`（Route 3）与 `TilingKey`。 |
| 4 | `op_kernel/layer_norm_v3_tiling_data.h` | 更新为 §6.1 `LayerNormV3TilingData` 结构体及 `RouteMode` / `ParamsMode` 枚举。 |
| 5 | `op_kernel/layer_norm_v3_tiling_key.h` | 扩展 `schMode` 为 `0 (FP16)`, `1 (FP32)`, `2 (BF16)`（及可选 `3, 4` 混合精度），更新 `ASCENDC_TPL_UINT_DECL` 位宽与列表。 |
| 6 | `op_kernel/layer_norm_v3.cpp` | 绑定各 `schMode` 到 `NsLayerNormV3::LayerNormV3<T, U>` 模板实例化。 |
| 7 | `op_kernel/layer_norm_v3.h` | 实现 `switch (routeMode)` 4 路分发（`ProcessSingleRowFull`, `ProcessMultiRowBatch`, `ProcessLargeInnerChunk`, `ProcessCrossCoreReduce`）；全路径 FP16/BF16 Cast FP32 计算 + `CAST_RINT` 回写；严格禁用 `TQueBind` 与 `PIPE_ALL`。 |

> **工程备注**：`tests/ut/op_host/test_layer_norm_v3_tiling.cpp` 与 `tests/ut/op_kernel/test_layer_norm_v3.cpp` 的预期 `TilingData` / `TilingKey` 需在 Phase 2 同步更新（该两文件不在 CANNJudge 7 文件提交边界内）。

---

## 七、泛化自测用例矩阵与 Gate 1 待拍板决策点

### 7.1 泛化自测用例矩阵（Phase 2 `VERIFY` 必测覆盖）

| # | 用例类别 | Shape (`x`) & 轴属性 | `dtype` (`x / param`) | 验证重点 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **官方 Sample** (`case.json`) | `[4, 6, 8]`, `norm=1, param=1` | FP32 / FP32 | 对齐 `case.json`、`MIN_BYTES_PER_CORE=1` 单核保护、`H=48` |
| 2 | **小 Shape 非 32B 对齐** | `[17, 13]`, `norm=1, param=1` | FP32 / FP32 | `H=13` 非 32B 对齐、`DataCopyPad`、`mean/rstd` 防方差尾块污染 |
| 3 | **Multi-Row 批量** | `[4096, 64]`, `norm=-1, param=-1` | FP16 / FP16 | 负轴正规化、`ROUTE_MULTI_ROW_BATCH`、40 核均衡、FP16->FP32->FP16 (`rtol/atol=1e-3`) |
| 4 | **BF16 精度与舍入** | `[128, 768]`, `norm=-1, param=-1` | BF16 / BF16 | 独立 BF16 `TilingKey`、`CAST_RINT`、大均值低方差防抵消 (`100.0 + 0.01*N`) |
| 5 | **`begin_norm < begin_param`** | `[4, 8, 64]`, `norm=1, param=2`, `gamma=[64]` | FP32 / FP32 | `PARAMS_SUBSET` ($R_1=8, R_2=64$) 广播校验与核内索引 |
| 6 | **`begin_norm > begin_param`** | `[4, 8, 64]`, `norm=2, param=1`, `gamma=[8, 64]` | FP16 / FP16 | `PARAMS_SUPERSET` ($A=4, B=8, H=64$) 多行偏移与跨批复用 |
| 7 | **Single-Row FullLoad** | `[32, 4096]`, `norm=1, param=1` | FP32 / FP32 | `ROUTE_SINGLE_ROW_FULL`、整行驻留 UB 双缓冲、非对齐边界 `[32, 4099]` |
| 8 | **Large-Inner Chunk** | `[8, 32768]`, `norm=1, param=1` | FP32 / FP32 | `ROUTE_LARGE_INNER_CHUNK`、Chan-Welford 分段两遍归约、大均值稳健性 |
| 9 | **Cross-Core Group Reduce** | `[1, 262144]`, `norm=1, param=1` | FP32 / FP32 | `ROUTE_CROSS_CORE_REDUCE`、`O=1` 激活多核 `SyncAll` + Workspace 合并 |
| 10 | **极值与可选空输出** | `[0, 16]` 空张量；`[8, 1]` ($H=1$)；`mean=nullptr, rstd=nullptr`；`norm=0, param=0` 全轴归约 | FP32 / BF16 | 空张量安全返回、$H=1$ 退化、`OPTIONAL` 输出空指针、`O=1` 全轴归约 |
| 11 | **大尺寸性能压测** | `[512, 4096]` (8MB) & `[64, 16384]` (4MB) | FP16 / FP32 | `msprof op` 带宽与 Vector/MTE2 流水占比基线建立 |

---

### 7.2 Gate 1 待人类主控拍板决策点

1. **决策点 1：是否扩展 `layer_norm_v3_def.cpp` 支持混合精度 (`x=FP16/BF16, gamma/beta/mean/rstd=FP32`)？**
   - **选项 A (推荐)**：在 `layer_norm_v3_def.cpp` 保留原 3 组同类型组合基础上，追加 `ops-nn` 的 2 组混合精度组合（共 5 组，`TilingKey` 共 5 个 `schMode`）。不改变 `aclnnLayerNormV3` 函数签名，严格扩展 CANNJudge 泛化通过率。
   - **选项 B**：严格维持骨架 `def.cpp` 的 3 组同类型定义（`schMode` 仅 3 个），若线上存在 FP16 输入 + FP32 权重用例则会校验报错。
2. **决策点 2：`ROUTE_CROSS_CORE_REDUCE (Route 3)` 是在 Phase 2 首版同步落地，还是作为 Phase 3 性能调优项？**
   - **选项 A (推荐)**：Phase 2 首版先将 Route 0/1/2（涵盖小行、多行、大 $H$ 跨 UB 分块）全绿打通并提交首版 AC；`TilingData` 与 `GetWorkspaceSize` 预留好 Route 3 字段，在 Phase 3 根据 `O < coreNum` 的性能评测或压测需求再启用 Route 3，降低 Phase 2 首次编译与 `SyncAll` 调试风险。
   - **选项 B**：Phase 2 一次性实现全部 4 路路由并在 910B3 上联调 `SyncAll` 与 `mssanitizer`。
3. **决策点 3：0 维标量输入（`x.GetDimNum() == 0`）的处理策略？**
   - **选项 A (推荐)**：在 `InferShape` 与 `Tiling` 中校验标量输入（无轴可归约，且与 `ops-nn` 的 `EnsureNotScalar` 将标量视为 `[1]` 存在差异）——若按 `ops-nn` `EnsureNotScalar` 视为 `[1]`（要求 `begin_norm_axis ∈ {0, -1}`）可兼容标量用例；若直接返回 `GRAPH_FAILED` 则遵循严格 rank 校验。建议在 `InferShape` 与 `Tiling` 统一采用 `EnsureNotScalar` 视为 `[1]`（与骨架 `layer_norm_v3_tiling.cpp:27` 已有 `EnsureNotScalar` 辅助函数保持一致！）。
