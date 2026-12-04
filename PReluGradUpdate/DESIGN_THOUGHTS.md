# PReluGradUpdate 算子前置深度解构与架构设计思考 (DESIGN_THOUGHTS.md)

> **算子名称**：`PReluGradUpdate`  
> **目标硬件**：Ascend 910B3 (`DAV_2201` / Atlas A2, `SIMD-Membase`, UB 192KB, CANN 9.0.0)  
> **设计阶段**：`[Stage: Design]`（Gate 1 待确认基线，**严禁在本阶段修改 `PReluGradUpdate/code/` 下任何源码或配置文件**）  
> **架构师**：`des-prelugrad`

---

## 一、算子规格与接口契约 (Spec Analysis)

依据工程骨架 [`p_relu_grad_update_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/op_host/p_relu_grad_update_def.cpp)、[`case.json`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/samples/case.json)、[`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/samples/reference.py) 及 [`ops-nn` 融合规范](file:///home/bright/win_office/Ascend%20workspace/ascend%E7%AE%97%E5%AD%90%E5%BA%93/ops-nn-master/activation/p_relu_grad_update/docs/PReluGradFusionPass.md)：

### 1.1 核心契约澄清：`PReluGradUpdate` vs `PReluGrad`

> [!IMPORTANT]
> **关键事实纠正**：`PReluGradUpdate` **不是**带通道求和的完整 `PReluGrad`（`aclnnPreluBackward`）。  
> 根据 `ops-nn` 的 `PReluGradFusionPass` 拆分规范以及本工程 [`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/samples/reference.py#L28-L30) 的明确说明：
> - 完整的 `PReluGrad` 被拆分为两个算子：**`PReluGradUpdate`**（逐元素计算 `dx` 与未归约中间张量 `update`）和 **`PReluGradReduce`**（将 `update` 沿非通道维规约为 `da`）。
> - 本算子 `PReluGradUpdate` 的第二输出 **`update` 与 `features`（或 `BroadcastShape(grads, features)`）同形**，**不做通道维求和，不存在 `da` 归约**！

### 1.2 输入 / 输出 / 属性定义

| 方向 | 名称 | 参数类型 | 支持 Dtype | Format | 内存排布 | 形状与语义说明 |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| Input 0 | `grads` | `REQUIRED` | `DT_FLOAT16`, `DT_FLOAT`, `DT_BF16` | `FORMAT_ND` | `AutoContiguous()` | 上游回传梯度 $g$，0~8D，与 `features` 满足广播关系 |
| Input 1 | `features` | `REQUIRED` | `DT_FLOAT16`, `DT_FLOAT`, `DT_BF16` | `FORMAT_ND` | `AutoContiguous()` | PReLU 前向输入 $f$，0~8D |
| Input 2 | `weights` | `REQUIRED` | `DT_FLOAT16`, `DT_FLOAT`, `DT_BF16` | `FORMAT_ND` | `AutoContiguous()` | PReLU 斜率权重 $w$：标量 `[]`/`[1]` 或按通道 `[C]` / `[1, C, 1, ...]` / `[C, 1, ...]` |
| Output 0 | `dx` | `REQUIRED` | `DT_FLOAT16`, `DT_FLOAT`, `DT_BF16` | `FORMAT_ND` | `AutoContiguous()` | 对 `features` 的梯度，shape = `BroadcastShape(grads, features)` |
| Output 1 | `update` | `REQUIRED` | `DT_FLOAT16`, `DT_FLOAT`, `DT_BF16` | `FORMAT_ND` | `AutoContiguous()` | **未归约**的权重梯度中间结果，shape = `BroadcastShape(grads, features)` |
| Attrs | 无 | — | — | — | — | `case.json` 中 `attributes: {}`，无任何算子属性 |

- **精度阈值要求**（来自 `case.json` 与赛题标准）：`float`：`rtol=1e-4, atol=1e-4`；`half` / `bfloat16`：`rtol=1e-3, atol=1e-3`。
- **硬件配置**：`this->AICore().AddConfig("ascend910b");`。

### 1.3 骨架 `InferShape` 缺陷定位与修正方案

当前骨架 [`p_relu_grad_update_infershape.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/op_host/p_relu_grad_update_infershape.cpp#L13-L33) 存在明显错误：
- 循环 `i = 0, 1` 中将 `dx`（输出 0）直接设为 `GetInputShape(0)`（`grads`），将 `update`（输出 1）设为 `GetInputShape(1)`（`features`）。当 `grads` 与 `features` 为可广播但形状不完全相同的张量时，`dx` 推导结果错误且未校验广播兼容性。

**修正方案**（对齐 [`prelu_grad_infershape.cpp`](file:///home/bright/win_office/Ascend%20workspace/ascend%E7%AE%97%E5%AD%90%E5%BA%93/ops-nn-master/activation/p_relu_grad_update/op_host/prelu_grad_infershape.cpp#L59-L95)）：
1. **输出形状推导**：对 `grads`（index 0）与 `features`（index 1）调用 `Ops::Base::BroadcastShape(gradsShape, featuresShape, outShape)`，同时写入 `dxShape`（Output 0）与 `updateShape`（Output 1）；若无法广播则返回 `ge::GRAPH_FAILED`。
2. **`weights` 形状校验**（在 `InferShape` 或 `Tiling` 中执行）：
   - 设 `outShape` 秩为 $R$（0-D 标量按 `[1]` 处理，$R_{eff} = \max(R, 1)$），通道数 $C = (R \ge 2)\ ?\ \text{outShape}[1] : 1$；
   - `weightNumel` 必须满足 `weightNumel == 1` 或（`R >= 2 && weightNumel == C`）；若 `weights` 为多维（非 0D/1D），其非通道维必须全为 `1`，且通道维对齐 `outShape[1]`（`weights.ndim == R` 时 `weights[1] == C`，或 `weights.ndim == R - 1` 时 `weights[0] == C`）；否则返回 `ge::GRAPH_FAILED`。
3. **数据类型推导与一致性校验**：补充 `InferDataType`（`dx`、`update` dtype 均等于 `grads` dtype），并在 `Tiling` 校验 `grads`、`features`、`weights`、`dx`、`update` 的 dtype 同属于 `{DT_FLOAT16, DT_FLOAT, DT_BF16}` 且五者完全一致。

---

## 二、严格数学语义与边界条件 (Mathematical Derivation & Edge Cases)

### 2.1 分段数学公式（逐行核对 `reference.py`）

根据 [`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/samples/reference.py#L62-L64)：
```python
pos = f > 0
dx = np.where(pos, g, g * wb)
update = np.where(pos, np.zeros_like(f), f * g)
```
对输出张量的每个元素位置 $p$，设上层梯度为 $g_p$、前向输入为 $f_p$、广播后的斜率权重为 $w_p$，精确分段定义为：

$$
dx_p = \begin{cases}
g_p, & \text{if } f_p > 0 \\
g_p \cdot w_p, & \text{if } f_p \le 0 \quad (\text{含 } f_p = 0 \text{ 与 } f_p < 0)
\end{cases}
$$

$$
update_p = \begin{cases}
0, & \text{if } f_p > 0 \\
f_p \cdot g_p, & \text{if } f_p \le 0 \quad (\text{含 } f_p = 0 \text{ 与 } f_p < 0)
\end{cases}
$$

**边界点精准核对**：
1. **$f_p == 0$ 边界**：`f > 0` 为 `False`，因此：
   - $dx_p$ 走 $\le 0$ 分支，取值为 $g_p \cdot w_p$（**绝不能**误用 `>= 0` 而取 $g_p$！）；
   - $update_p$ 走 $\le 0$ 分支，取值为 $0 \cdot g_p$（常规有限数下为 `0`；若 $g_p = \pm\infty$ 或 $\text{NaN}$，IEEE 754 下 $0 \cdot g_p = \text{NaN}$，与 `np.where(f > 0, 0, f * g)` 完全一致）。
2. **`NaN` 语义一致性（重要工程坑点）**：
   - 当 $f_p = \text{NaN}$ 时，IEEE 754 中 `f > 0` 为 `False`，`f <= 0` 也为 `False`！
   - 若 Kernel 使用 `Compares(..., CMPMODE::GT)`（判断 $f > 0$），则 $f_p = \text{NaN}$ 时掩码 bit 为 `0`，进入 `g * w` 与 `f * g` 分支（结果保留 `NaN`），与 `reference.py` 的 `np.where(f > 0, ...)` **100% 等价**；
   - **禁止**改用 `CMPMODE::LE` 再反转 `Select` 分支，否则 `NaN` 会错落入 $f > 0$ 分支导致 `update` 误输出 `0`！

### 2.2 `weights` 通道对齐广播规则（非 NumPy 右对齐）

PReLU 的 `weights` 广播规则为**通道维对齐（第 1 轴对齐）**，而非通用 NumPy 右对齐：
- 设广播后计算形状 `outShape` 维度为 $(D_0, D_1, \dots, D_{R-1})$（其中 $D_0 = N$，$D_1 = C$，$S = \prod_{i=2}^{R-1} D_i$，当 $R \le 2$ 时 $S = 1$）。
- **`weights` 归一化为 `weightsAligned`（秩为 $R$）**：
  1. **标量权重**（`weights` 为 `[]`、`[1]` 或全 `1` 多维如 `[1, 1, 1, 1]`，即 `weightNumel == 1`）：等价于 $[1, 1, \dots, 1]$，广播至所有输出元素；
  2. **1-D 按通道权重**（`weights` 为 `[C]`，$R \ge 2$）：映射为 $[1, C, 1, \dots, 1]$（对应 [`reference.py:59`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/samples/reference.py#L59) 的 `w_shape = [1, w.shape[0]] + [1] * (f.ndim - 2)`）；
  3. **$(R-1)$-D 权重**（`weights` 为 `[C, 1, ..., 1]`，$R \ge 3$）：前置补 `1` 映射为 $[1, C, 1, \dots, 1]$；
  4. **$R$-D 权重**（`weights` 为 `[1, C, 1, ..., 1]`）：保持不变。

### 2.3 FP16 / BF16 升精度至 FP32 保护

- **规范要求**：[`reference.py:48-51`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/samples/reference.py#L48-L51) 将 `grads`、`features`、`weights` 统一 `astype(np.float32)` 后执行乘法与条件选择，最后再转回 `out_dtype`。
- **硬件强制约束**：经查本地 `cannbot-knowledge` 文档（[`compares.md`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/compare_and_select/compares.md#L143-L145)、[`select.md`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/compare_and_select/select.md#L187-L188)、[`mul.md`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/basic_arithmetic/mul.md#L97-L98)、[`muls.md`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/basic_arithmetic/muls.md#L117-L118)），在 **Ascend 910B (Atlas A2, `DAV_2201`)** 上：
  - `Compares`、`Select`、`Mul`、`Muls` **均不支持 `bfloat16_t`**；
  - [`cast.md`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/type_conversion/cast.md#L212-L241) 明确支持 `bfloat16_t -> float` (`CAST_NONE`)、`half -> float` (`CAST_NONE`) 及 `float -> half/bfloat16_t` (`CAST_RINT`)。
- **结论**：
  - `DT_BF16` **必须**在 Kernel 内 `Cast` 至 FP32 计算后再 `Cast` 回 `bfloat16_t`（`RoundMode::CAST_RINT`）；
  - `DT_FLOAT16` **统一升 FP32 计算**再 `Cast` 回 `half`（避免半精度乘积 `f * g` 溢出 `65504.0` 或大数舍入误差，与 `reference.py` 语义完全对齐）；
  - `DT_FLOAT` 原生 FP32 直算，零额外 `Cast` 缓冲。
  - *(注：对于下游 `PReluGradReduce` 的通道规约累加 `da`，同样需 FP32 累加防大数吃小数，但本算子 `PReluGradUpdate` 本身不含规约。)*

### 2.4 空张量、0-D 标量与 1-D 边界

- **空张量（含 0 维）**：若 `outShape` 任意维度为 `0`（`totalOut == 0`），Host 设置 `totalOut = 0, blockDim = 1` 并返回 `GRAPH_SUCCESS`；Kernel 首行 `if (tilingData.totalOut == 0) return;` 安全退出。
- **0-D 标量 / 1-D `features`**：若 `grads`/`features` 为 0-D `[]` 或 1-D `[N]` 且 `weights` 为 `[]`/`[1]`，Host 侧经 `EnsureNotScalar` 视作 `[1]` 或 `[1, N]`（`weightNumel == 1`），正常走标量权重 1D 路径。（需注意当前 `reference.py:53-54` 校验 `f.ndim < 2` 会报错，泛化测试脚本构造 0D/1D 用例前需确认是否放开或与内置 TBE 对齐，详见第七节 Gate 1 决策点。）

---

## 三、Ascend 910B3 (`DAV_2201`) 架构适配与红线约束

### 3.1 硬件规格与严格禁令

| 架构项 | Ascend 910B3 (`DAV_2201` / Atlas A2) 约束 |
| :--- | :--- |
| **执行模型** | `SIMD-Membase`（Vector + MTE2/MTE3，非 950 RegBase/SIMT） |
| **AIV 核数 & UB 容量** | 运行时查询 `GetCoreNumAiv()`（典型 40~48 核）与 `GetCoreMemSize(CoreMemType::UB, ubSize)`（192 KB = 196,608 B），**严禁硬编码** |
| **严禁使用的 950 特性** | 严禁 `atvoss` DAG、`Reg::RegTensor`、`__VEC_SCOPE__`、SIMT、NDDMA (`DataCopy<T, 5, config>`)、动态 rank 1~9 `Broadcast`、`DataCopyPad<PaddingMode::...>` |

### 3.2 已核实的 910B3 API 关键约束（本地知识库实证）

1. **`Compares` count 256B 对齐硬约束**（[`compares.md:182, 225`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/compare_and_select/compares.md#L182)）：
   - `Compares(dst, src0, 0.0f, CMPMODE::GT, calcCount)` 要求 `calcCount * sizeof(float)` **必须 256 字节对齐**（即 **`calcCount` 为 64 的整数倍**）；未对齐尾部不会参与计算。
   - **对策**：UB Buffer 容量按 `CeilAlign(elemCap, 64)` 分配，计算阶段使用 `calcCount = CeilAlign(curElems, 64)`，确保所有有效元素全覆盖；`CopyOut` 阶段严格按实际字节 `curElems * sizeof(T)` 写回 GM，不越界污染相邻核数据。
2. **`Select` 模式与 8KB 隐式 UB 占用**（[`select.md:228-236`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/compare_and_select/select.md#L228-L236)）：
   - 910B3 上使用 `SELMODE::VSEL_TENSOR_TENSOR_MODE`（模式 2）或 `VSEL_TENSOR_SCALAR_MODE`（模式 1）时，**接口内部需额外占用 8 KB UB 临时空间**！
   - `VSEL_CMPMASK_SPR`（模式 0）每次 repeat 仅消费 `selMask` 的前 64 bit，不可直接用于多 repeat 的 `Compares` 连续 bitmask 结果；因此统一使用 **`VSEL_TENSOR_TENSOR_MODE`**（`dx` 与 `update` 均可用 `Select` 模式 2：`update` 需常驻一个全 0 向量 `zeroBuf`；或 `update` 经测试后对比模式 1 `VSEL_TENSOR_SCALAR_MODE`，注意若用模式 2 + `zeroBuf` 可统一用 `GT` 掩码，避免 `NaN` 误判），并在 Host `ubBudget` 中**硬扣除 8 KB + 16 KB = 24 KB**。
3. **`SetAtomicAdd` 与 `Workspace` 边界说明**：
   - 在 910B3 上，`SetAtomicAdd` 不支持 `half` / `bfloat16_t` 跨核原子累加（仅 FP32/INT32 稳定支持，见 [`set_atomic_add.md`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/basic_api/atomic_operations/set_atomic_add.md#L59-L60) 与 [`atomic_operations_interface_boundary_value_summary.md`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/appendix/atomic_operations_interface_boundary_value_summary.md)）。
   - **但对 `PReluGradUpdate` 而言**：由于 `dx` 与 `update` 均为逐元素输出、各核写区间严格不相交，**完全不需要 `SetAtomicAdd`，也不需要任何 FP32 Workspace（`WS_SYS_SIZE = 0`）**！这彻底消除了半精度原子写兼容问题与两阶段归约开销。
4. **`DataCopy` vs `DataCopyPad` 对齐守则**（[`api-datacopy.md:166-229, 407-430`](file:///home/bright/.gemini/config/skills/ascendc-api-best-practices/references/api-datacopy.md#L166-L229)）：
   - `DataCopy`：GM 与 UB 首地址、长度均须 32B 对齐；
   - `DataCopyPad`：`blockCount <= 4095`（Host 与 Kernel 双重钳制）；GM 侧 stride 单位为**字节**，UB 侧 stride 单位为 **32B Block**；UB 起始地址必须 32B 对齐。

---

## 四、分层路由策略与多核 / UB Tiling (Routing & Tiling)

### 4.1 4 路路由决策树（Host 决策，Kernel `switch (routeMode)` 分发）

Host 侧先计算 `outShape = BroadcastShape(gradsShape, featuresShape)` 与 `weightsAligned`。判定逻辑如下：

```text
输入: gradsShape, featuresShape, weightsShape
  ├─ totalOut == 0 ──────────────────────────────────────────────▶ 快速退出 (totalOut=0, blockDim=1)
  ├─ gradsShape == featuresShape 且 weightNumel == 1 ────────────▶ ROUTE_SCALAR_WEIGHT_1D (0)
  ├─ gradsShape == featuresShape 且 weightNumel == C > 1:
  │    ├─ S * elemBytes >= 256B（或 S >= 64 元素） ──────────────▶ ROUTE_CHANNEL_SLICE_SCALAR (1)
  │    └─ S 小（S == 1 如 [N,C]，或 S * elemBytes < 256B） ─────▶ ROUTE_CHANNEL_PACKED_2D (2)
  └─ gradsShape != featuresShape（存在 grads/features 广播） ───▶ ROUTE_GENERIC_ND_BROADCAST (3)
```

> **核心设计原则**：绝大多数实际场景中 `gradsShape == featuresShape`，可被路由 `0 / 1 / 2` 无损坍缩为 1D 或 3D `[N, C, S]`（其中 $N = \text{outShape}[0]$，$C = \text{outShape}[1]$，$S = \prod_{i=2}^{R-1} \text{outShape}[i]$），彻底避免高维坐标除法与步长译码开销！

### 4.2 各路由算法与多核切分细节

#### Route 0：`ROUTE_SCALAR_WEIGHT_1D (0)`（标量权重纯 1D 流水）
- **适用场景**：`weights` 为 `[]`、`[1]`、全 1 张量，或 `C == 1` 且 `grads == features`。
- **多核切分与防空转**：
  - `MIN_BYTES_PER_CORE = 16384`（16 KB）；`usedCores = min(coreNum, max<int64_t>(1, totalBytes / MIN_BYTES_PER_CORE))`。
  - 每核基准元素数 `blockFormer = CeilAlign(CeilDiv(totalOut, usedCores), 64)`（保证 64 元素 / 256B 对齐，使除尾核外所有核起址均 32B/256B 对齐！）。
  - 虚拟 `blockNum = CeilDiv(totalOut, blockFormer)`，`Context->SetBlockDim(blockNum)`。
- **Kernel 计算流**：
  - 循环前读取标量权重 `wScalar = static_cast<float>(weightsGm.GetValue(0))`（**零权重向量搬运、零权重 UB Buffer**）。
  - `CopyIn`：`grads`、`features` 整块（若起址与字节长均 32B 对齐则走 `DataCopy` 快路径，否则走 `DataCopyPad`）。
  - `Compute`（FP32 口径，`calcCount = CeilAlign(curElems, 64)`）：
    1. （FP16/BF16 时）`Cast` `grads`、`features` 至 FP32；
    2. `Muls(wMulGrad, gradsFp32, wScalar, calcCount)`；
    3. `Mul(fMulGrad, featuresFp32, gradsFp32, calcCount)`；
    4. `Compares(gtMask, featuresFp32, 0.0f, CMPMODE::GT, calcCount)`；
    5. `Select(dxFp32, gtMask, gradsFp32, wMulGrad, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcCount)`；
    6. `Select(updateFp32, gtMask, zeroFp32, fMulGrad, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcCount)`；
    7. （FP16/BF16 时）`Cast` `dxFp32`、`updateFp32` 回原 dtype（`RoundMode::CAST_RINT`）。
  - `CopyOut`：32B 对齐走 `DataCopy`，尾块走 `DataCopyPad({1, curElems * sizeof(T), 0, 0, 0})`。

#### Route 1：`ROUTE_CHANNEL_SLICE_SCALAR (1)`（大空间维 $S$ 按 `(n, c, sChunk)` 标量权重切分）
- **适用场景**：`grads == features`，$C > 1$，且空间内层长度 $S$ 较大（$S \cdot \text{sizeof}(T) \ge 256\text{ B}$ 或 $S \ge 64$ 元素，如 CNN 常见 `[N, C, H, W]` 特征图）。
- **核心优势**：每个 `(n, c)` 切片的 $S$ 个元素共享同一个标量 $w_c$！无需 `Broadcast` 或 `Duplicate` 展开权重向量，直接复用 Route 0 的高速 `Muls` 内核！
- **多核任务网格**：
  - 将单通道空间维按 `ubTileElems` 切分：`sChunks = CeilDiv(S, ubTileElems)`。
  - 总任务单元数 `taskCount = N * C * sChunks`，`usedCores = min(coreNum, taskCount)`（若 `S` 很大而 `N*C` 很小如 `[1, 8, 512, 512]`，`sChunks` 自动撑满全部 AIV 核；同时受 `MIN_BYTES_PER_CORE = 16KB` 保护：若 `totalBytes < 16KB` 则 `usedCores = 1`）。
  - 为减少 `weightsGm.GetValue(c)` 的反复 GM 标量访存：当 $C \le 4096$ 时，Init 阶段一次性 `DataCopyPad` 将 `weights[0..C-1]` 读入常驻 `TBuf`（若为 FP16/BF16 可一次 `Cast` 为 FP32），循环内直接从 UB 寄存器读 `w_c = wUbLocal.GetValue(c)`；若 $C > 4096$ 则按需从 `weightsGm.GetValue(c)` 读取。
  - `DataCopy` 快路径判定：当 `(offset * sizeof(T)) % 32 == 0` 且 `(curElems * sizeof(T)) % 32 == 0` 时走 `DataCopy`，否则走 `DataCopyPad`。

#### Route 2：`ROUTE_CHANNEL_PACKED_2D (2)`（小内层 $S$ 打包批处理：覆盖 $S=1$ `[N, C]` 与短 $S$ `[N, C, S]`）
- **痛点分析**：对于 `[4, 6, 8]`（`case.json`, $S=8$）或 `[1024, 256]`（2D, $S=1$）或 `[7, 256, 1]`（$S=1$），若按 `(n, c)` 逐个处理，每次 MTE 仅搬运 4B~32B，DMA 与 Vector 发射开销极大。
- **打包策略**：
  - **情况 2A（$S == 1$，2D `[N, C]` 布局）**：
    - `weights[C]` 与 `features` 的最内轴完全对齐。
    - 多核优先切分 `N`（若 `N < coreNum` 且 `C` 足够大，则按 `(nBatch, cChunk)` 2D 网格切分；确保每核至少 `MIN_BYTES_PER_CORE`）。
    - 将当前核负责的 `weights[cStart .. cStart + curC)` 预先加载进常驻 UB `wLocal`（仅搬运一次，不随 `n` 重复读）。
    - 若 `curC % alignElem == 0`（满足 256B 对齐）且连续：每次批量搬入 `rowsThis * curC` 个元素作为连续 1D 向量处理，对每行或通过 `Mul(..., src1RepStride=0)`？注意 `Mul` 的 `BinaryRepeatParams` 仅支持块内/repeat 间步长，无法跨行自动 wrap `curC`（除非 `curC == 64` 恰好 1 repeat）；因此对于 `curC` 较小的行（如 `curC <= ubTileElems`）：
      - **CopyIn**：单次 `DataCopyPad(blockCount = rowsThis, blockLen = curC * sizeof(T), srcStride = (C - curC) * sizeof(T), dstStride = ubRowStrideBlocks)` 搬入 `rowsThis` 行到 UB，UB 内每行对齐至 `ubPitchC = CeilAlign(curC, 64)`（64 元素 = 256B 对齐）；
      - **Compute**：在 UB 内若 `rowsThis` 较多而 `curC` 很短（如 `[4096, 16]`），或直接按行执行 `Mul`（复用常驻 `wLocal`）、`Compares`、`Select`（所有 `rowsThis` 行连续位于 `rowsThis * ubPitchC` 空间内，`Compares`/`Select`/`Cast`/`Mul(f*g)` 仍可**一次大向量调用扫过全部 `rowsThis * ubPitchC` 元素**，仅 `g * w` 需按行或先用 `Copy` 展开 `wLocal` 到 `rowsThis` 行后再一次 `Mul`！）；
      - **CopyOut**：单次 `DataCopyPad` 将 `rowsThis` 行按 `blockLen = curC * sizeof(T)` 写回 GM（自动截断 padding）。
  - **情况 2B（$1 < S$ 且 $S \cdot \text{sizeof}(T) < 256\text{ B}$，如 `case.json` `[4, 6, 8]`）**：
    - `CopyIn` 按 `[curC, S]` 块一次搬运：`DataCopyPad(blockCount = curC, blockLen = S * sizeof(T), srcStride = 0, dstStride = (ubPitchS_bytes - CeilAlign(S * sizeof(T), 32)) / 32)`（其中 `ubPitchS = CeilAlign(S, 8)` 保证每通道在 UB 中 32B 对齐）。
    - UB 内利用 `Duplicate(wExpanded[c * ubPitchS], w_c, ubPitchS)`（或 `Brcb` + `Copy`）将各通道权重 `w_c` 铺满对应行（`ubPitchS` 个元素），随后对整个 `[curC, ubPitchS]` 块（长度向上对齐 64）执行**单次向量化 `Mul` / `Compares` / `Select`**，最后单次 `DataCopyPad(blockCount = curC, blockLen = S * sizeof(T), ...)` 写回 GM！
    - 对于小张量如 `[4, 6, 8]`（共 192 元素 = 768B），单核在 1 次或 4 次批处理内即可全量完成。
  - **4095 钳制**：所有 `DataCopyPad` 的 `blockCount` 严格满足 `rowsThis <= 4095`。

#### Route 3：`ROUTE_GENERIC_ND_BROADCAST (3)`（`grads != features` 通用多维广播兜底）
- **适用场景**：`grads` 与 `features` 形状不相等但满足广播规则（例如 `grads=[1, C, 1]`, `features=[N, C, H, W]`，或 `features=[1, C, H, 1]`, `grads=[N, C, 1, W]`）。
- **策略**（严格参照 [`broadcast/patterns.md`](file:///home/bright/.gemini/config/skills/ascendc-tiling-design/references/broadcast/patterns.md) 与 [`ub-broadcast.md`](file:///home/bright/.gemini/config/skills/ascendc-tiling-design/references/broadcast/ub-broadcast.md)）：
  1. **Host 三输入合轴（DimensionCollapse）**：将 `grads`、`features`（左侧补 1 至秩 $R$）与 `weightsAligned` 统一计算 3-bit 广播标志 `flag[d]`（bit 0/1/2 分别表示 `grads`/`features`/`weights` 在轴 `d` 是否为 `1` 且输出 $>1$），合并相邻同 `flag` 轴（约简后秩 $R^* \le 8$），记录 `outDims[R*]` 与 `strides[3][R*]`（广播轴 stride 置 0）。
  2. **UB 切分与多核切分**：从最内轴向外累乘找 `ubSplitAxis`，`ubFormer` 按 256B 对齐（FP32 64 元素倍数），展平 `ubSplitAxis` 及外层轴均分到 `usedCores`。
  3. **Kernel 广播展开 + 计算**：
     - 对每个 `tile`（元素数 `curElems`），若某输入最内轴不广播（`stride == 1`）直接 `DataCopyPad` 搬入；若标量/块广播（`stride == 0`），按 `ub-broadcast.md` 在 UB 内用 `Duplicate`（单元素/整行）/ `Broadcast<float, 2, 1>` / `Copy` + `GatherMask` 展开成 `curElems` 向量；
     - 随后进入与 Route 0 完全一致的统一 FP32 向量计算核（`Mul` / `Compares` / `Select`）与 `CopyOut`。

---

## 五、UB Buffer 规划与安全同步机制 (UB Budgeting & Sync)

### 5.1 运行时 UB 容量预算（含 `Select` 8KB 强制扣减）

在 Host 侧读取运行时 `ubSize`（910B3 为 `196,608 B` = 192 KB）：
- **系统保留 + `Select` 隐式临时区**：`RESERVED_UB = 16384 + 8192 = 24576 B`（24 KB，其中 16 KB 为通用安全余量，**8 KB 为 910B3 上 `Select` Mode 1/2 官方要求的内部临时 UB**）。
- **可用 UB 预算**：
  $$\text{ubBudget} = \text{ubSize} - 24576 \quad (\text{910B3 上为 } 172,032\text{ B} = 168\text{ KB})$$

### 5.2 存活 Buffer 盘点与内存复用设计

通过缓冲区原地复用（In-place / Aliasing）压缩存活 Buffer 数量，最大化单次 `ubTileElems`：

1. **队列与临时 Buffer 布局（以每元素字节及复用关系统计）**：
   - `VECIN`（`BUFFER_NUM = 2`）：`inQueueGrads`、`inQueueFeatures`（Route 2/3 按需增设 `inQueueWeights`）；每个元素占 `sizeof(T)` 字节（FP32=4B，FP16/BF16=2B）。
   - `VECOUT`（`BUFFER_NUM = 2`）：`outQueueDx`、`outQueueUpdate`；每个元素占 `sizeof(T)` 字节。
   - `VECCALC`（`TBuf`，单份）：
     - **FP32 路径 (`T = float`)**：`inQueue` 数据直接为 FP32，计算只需：
       - `wMulGradBuf` (`calcCount * 4B`) —— 用于存 `g * w`，也可与 `fMulGrad` 并行后由 `Select` 输出到 `outQueueDx`；
       - `fMulGradBuf` (`calcCount * 4B`) —— 用于存 `f * g`；
       - `maskBuf` (`calcCount / 8` 字节，至少 32B，仅 `0.125 B/elem`）；
       - `zeroBuf` (`calcCount * 4B`，循环外 `Duplicate(..., 0.0f)` 一次生成，循环内只读复用！)。
       - 总计每元素：`4 * 2 (VECIN×2×DB) + 4 * 2 (VECOUT×2×DB) + 4 * 3 (3份FP32 TBuf) + 0.125 = 28.125 B/elem`!
       - **在 168 KB 预算下**：`ubTileElems = FloorAlign(172032 / 28.2, 64) ≈ 6080` 元素（64 的倍数，单 tile 24.3 KB）。若 `zeroBuf` 改用 `Select(..., SELMODE::VSEL_TENSOR_SCALAR_MODE, ...)`（需先核验 `GT` vs `0.0f` 方向或用 `zeroBuf` 仅占 `calcCount`），保留 3 份 `TBuf` 已可达到 5952~6080 元素，远超 MTE 饱和点！
     - **FP16 / BF16 路径 (`T = half / bfloat16_t`)**：
       - `VECIN`（2×2×2B = `8 B/elem`）+ `VECOUT`（2×2×2B = `8 B/elem`）；
       - `VECCALC`（`TBuf`）：`gradsFp32`（4B）、`featuresFp32`（4B）、`wMulGradBuf`（4B，可复用 `featuresFp32`？注意 `featuresFp32` 在 `Compares` 与 `f * g` 完成后即释放！所以：**先算 `f * g -> fMulGradBuf`（或直接覆写 `featuresFp32`！）、`Compares(mask, featuresFp32, 0)`，之后 `featuresFp32` 生命结束**，立即复用同一块 `TBuf` 作为 `wMulGradBuf` 存 `g * w`！`Select(dxFp32, mask, gradsFp32, wMulGradBuf)` 完成后，`gradsFp32` 与 `wMulGradBuf` 均可复用作为 `Cast` 输入输出！）；
       - 按安全无别名风险设计，FP16/BF16 预留 **4 份 FP32 `TBuf`**（`gradsFp32`、`featuresFp32`、`tmpMul1`、`zeroBuf`，`16 B/elem`）+ `maskBuf`（`0.125 B/elem`），总计 `8 + 8 + 16.125 = 32.125 B/elem` $\Rightarrow$ `ubTileElems ≈ 5312` 元素（256B 对齐）。
   - **Route 1 / Route 2 静态权重缓存**：额外预留固定大小 `wCacheBuf`（例如上限 `4096 * 4B = 16 KB`），从 `ubBudget` 中扣除后再计算 `ubTileElems`；若 `C > 4096`，Route 1 退回标量 `GetValue(c)`（不占 UB），Route 2 按 `cChunk <= 4096` 分块。

### 5.3 安全同步红线

1. **严禁 `TQueBind`**：全部队列严格使用独立的 `TQue<QuePosition::VECIN, BUFFER_NUM>` 与 `TQue<QuePosition::VECOUT, BUFFER_NUM>`，避免评测机双槽交织死锁/TLE。
2. **严禁 `PipeBarrier<PIPE_ALL>`**：
   - `TQue` 的 `EnQue` / `DeQue` 自动插入精确的 `MTE2 -> V` 与 `V -> MTE3` 同步；
   - 若在循环外向 `TBuf`（如 `wCacheBuf`）使用 `DataCopyPad` 搬入 `weights`，必须使用精确硬件事件配对：
     ```cpp
     DataCopyPad(wCacheRaw, weightsGm, ...);
     SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
     WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
     // 随后安全执行 Cast / GetValue
     ```
   - 同一 `TBuf` 内连续 Vector 指令之间如需保序，仅使用 `PipeBarrier<PIPE_V>()`（绝不使用 `PIPE_ALL`）。
3. **UB 地址 32B 对齐**：所有 `TBuf` 与 `TQue` 起始地址天然 32B 对齐；所有内部切片偏移量（如 `c * ubPitchS`、`row * ubPitchC`）必须满足 32B（计算需参与 `Compares`/`Select` 时为 256B）整数倍对齐。

---

## 六、`TilingData`、`TilingKey` 设计与 7 文件改造清单

### 6.1 `PReluGradUpdateTilingData` 结构体设计

文件：[`p_relu_grad_update_tiling_data.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/op_kernel/p_relu_grad_update_tiling_data.h)

```cpp
#ifndef _PRELUGRADUPDATE_TILING_DATA_H_
#define _PRELUGRADUPDATE_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t MAX_PRELU_DIMS = 8;

enum PReluGradRouteMode : uint32_t {
    ROUTE_SCALAR_WEIGHT_1D = 0,     // grads==features, weights 为标量 [1]/[]
    ROUTE_CHANNEL_SLICE_SCALAR = 1, // grads==features, 按通道 C, 大 S (Muls 标量权重)
    ROUTE_CHANNEL_PACKED_2D = 2,    // grads==features, 按通道 C, 小 S / S==1 (批量打包)
    ROUTE_GENERIC_ND_BROADCAST = 3, // grads!=features 通用合轴多维广播
};

struct PReluGradUpdateTilingData {
    uint32_t routeMode = 0;         // PReluGradRouteMode
    uint32_t elemBytes = 4;         // 2 (fp16/bf16) 或 4 (fp32)
    uint32_t usedCores = 1;         // 实际启动 AIV 核数
    uint32_t weightIsScalar = 0;    // 1 表示 weightNumel == 1

    uint64_t totalOut = 0;          // 总输出元素数 (0 表示空张量)
    uint64_t ubTileElems = 64;      // 单次 UB 计算元素上限 (64 元素对齐)
    uint64_t blockFormer = 0;       // Route 0: 每核基础元素数 (64 对齐); Route 1/2/3: 每核任务数

    // 3D 视图参数 [N, C, S] (Route 1 & Route 2)
    uint64_t dimN = 1;
    uint64_t dimC = 1;
    uint64_t dimS = 1;
    uint64_t sChunks = 1;           // Route 1: ceil(S / ubTileElems)
    uint64_t taskCount = 1;         // Route 1/2/3 总任务单元数
    uint32_t ubPitchElems = 64;     // Route 2: UB 内每行对齐元素数 (32B 或 64 元素对齐)
    uint32_t rowsPerBatch = 1;      // Route 2: 单批处理行数/通道数 (<= 4095)
    uint32_t cacheWeightsInUb = 0;  // Route 1/2: 是否将 weights[0..C-1] 常驻 UB

    // Route 3 通用合轴多维广播参数 (约简后 <= 8 维)
    uint32_t ndRank = 0;
    uint32_t ubSplitAxis = 0;
    uint64_t ubFormer = 1;
    uint64_t ubOuter = 1;
    uint64_t ubTail = 1;
    uint64_t ndOutDims[MAX_PRELU_DIMS] = {0};
    uint64_t ndGradsStrides[MAX_PRELU_DIMS] = {0};
    uint64_t ndFeaturesStrides[MAX_PRELU_DIMS] = {0};
    uint64_t ndWeightsStrides[MAX_PRELU_DIMS] = {0};
};

#endif
```

### 6.2 `TilingKey` 设计（修正骨架 `BF16` 混用缺陷）

当前骨架 [`p_relu_grad_update_tiling_key.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/op_kernel/p_relu_grad_update_tiling_key.h) 仅定义 2 个模式并把 `DT_BF16` 错误归入 `half` 模式。改造为 **3 个静态 dtype 模板键**（`routeMode` 走 `switch` 动态分发，避免 `3×4=12` 份 kernel 带来的编译与指令缓存膨胀）：

| `schMode` (`TilingKey`) | 输入/输出 Dtype | Kernel 模板实例化 | Compute 计算精度 |
| :---: | :--- | :--- | :--- |
| `0` (`PRELUGRADUPDATE_TPL_FP16`) | `DT_FLOAT16` | `PReluGradUpdate<half>` | 升 FP32 计算，输出 `Cast(..., CAST_RINT)` 回 `half` |
| `1` (`PRELUGRADUPDATE_TPL_FP32`) | `DT_FLOAT` | `PReluGradUpdate<float>` | 原生 FP32 直算 |
| `2` (`PRELUGRADUPDATE_TPL_BF16`) | `DT_BF16` | `PReluGradUpdate<bfloat16_t>` | **强制**升 FP32 计算，输出 `Cast(..., CAST_RINT)` 回 `bfloat16_t` |

### 6.3 CANNJudge 7 文件改造清单

| # | 文件路径（相对 `PReluGradUpdate/code/`） | 改造核心内容 |
| :---: | :--- | :--- |
| 1 | `op_host/p_relu_grad_update_def.cpp` | 核验保持不变：3 输入（`grads`, `features`, `weights`）+ 2 输出（`dx`, `update`），支持 `DT_FLOAT16`/`DT_FLOAT`/`DT_BF16`、`FORMAT_ND`、`AutoContiguous()`、`ascend910b`。 |
| 2 | `op_host/p_relu_grad_update_infershape.cpp` | 修复输出 shape 推导 bug：对 `grads` 与 `features` 调用 `Ops::Base::BroadcastShape` 同时设置 `dx` 和 `update`；补充 `weights` 形状与通道匹配校验；注册 `InferDataType`。 |
| 3 | `op_host/p_relu_grad_update_tiling.cpp` | 实现 dtype 一致性校验、空张量快退、Runtime `GetCoreNumAiv()`/`GetCoreMemSize(UB)`（扣除 24 KB）、4 路路由决策与 `TilingData` 计算（含 `MIN_BYTES_PER_CORE = 16KB`、`4095` 钳制、64 元素对齐、合轴折叠）、`WS_SYS_SIZE = 0`、3 路 `TilingKey` 选择与 `SetBlockDim`。 |
| 4 | `op_kernel/p_relu_grad_update_tiling_data.h` | 更新为 §6.1 的 `PReluGradUpdateTilingData` 结构体（同步提醒：Phase 2 需同步更新 `tests/ut/op_host/test_p_relu_grad_update_tiling.cpp` 与 `tests/ut/op_kernel/test_p_relu_grad_update.cpp` 的 fixture）。 |
| 5 | `op_kernel/p_relu_grad_update_tiling_key.h` | 扩展 `schMode` 为 `0, 1, 2`（FP16 / FP32 / BF16）。 |
| 6 | `op_kernel/p_relu_grad_update.cpp` | 修正 `TILING_KEY` 枚举并分别实例化 `PReluGradUpdate<half>`、`PReluGradUpdate<float>`、`PReluGradUpdate<bfloat16_t>`。 |
| 7 | `op_kernel/p_relu_grad_update.h` | 实现 `switch (routeMode)` 4 路核函数：`ProcessScalarWeight1D`、`ProcessChannelSliceScalar`、`ProcessChannelPacked2D`、`ProcessGenericNDBroadcast`；统一 FP32 `Compares(GT)` + `Select(VSEL_TENSOR_TENSOR_MODE)` 计算核；`DataCopy` / `DataCopyPad` 双路径与精确 `HardEvent` 同步（严禁 `TQueBind` 与 `PIPE_ALL`）。 |

---

## 七、泛化自测用例矩阵与 Gate 1 待拍板决策点

### 7.1 泛化自测用例矩阵（覆盖全路由、全 Dtype 与数值边界）

| # | 用例名 | `grads` Shape | `features` Shape | `weights` Shape | Dtype | 路由 | 重点覆盖点 |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `case0_base_3d_fp32` | `[4, 6, 8]` | `[4, 6, 8]` | `[6]` | `fp32` | R2 | 官方 `case.json` 基线、小 $S=8$ 打包 |
| 2 | `scalar_w_1d_fp16` | `[7]` | `[7]` | `[1]` | `fp16` | R0 | 1-D、标量权重、非 32B 尾块、FP16 升 FP32 |
| 3 | `scalar_w_4d_bf16` | `[4, 16, 14, 14]` | `[4, 16, 14, 14]` | `[1]` | `bf16` | R0 | 4-D 标量权重、BF16 强制升 FP32 |
| 4 | `zero_neg_pos_boundary` | `[2, 4, 16]` | `[2, 4, 16]` (含 `0.0, -0.0, ±eps`) | `[4]` | `fp32` | R2 | 验证 $f == 0$ 时 $dx = g \cdot w,\; update = 0$ |
| 5 | `nan_inf_boundary` | `[2, 4, 8]` (含 `±inf`) | `[2, 4, 8]` (含 `0, nan`) | `[4]` | `fp16` | R2 | 验证 `NaN` 走 `<=0` 分支与 `reference.py` 一致 |
| 6 | `2d_nc_unaligned_bf16` | `[129, 17]` | `[129, 17]` | `[17]` | `bf16` | R2 | 2-D `[N, C]`、$S=1$、非对齐 `C=17` 打包 |
| 7 | `2d_nc_large_fp32` | `[1, 4097]` | `[1, 4097]` | `[4097]` | `fp32` | R2 | `C > 4096` 溢出缓存上限分块、多核切分 `C` |
| 8 | `large_s_4d_fp16` | `[4, 32, 64, 64]` | `[4, 32, 64, 64]` | `[32]` | `fp16` | R1 | 大空间维 $S=4096$、`Muls` 标量权重高吞吐 |
| 9 | `small_nc_huge_s_fp32` | `[1, 4, 512, 512]` | `[1, 4, 512, 512]` | `[4]` | `fp32` | R1 | `N*C < coreNum` 时靠 `sChunks` 喂满 40+ 核 |
| 10 | `bcast_grads_4d_fp32` | `[1, 8, 1, 15]` | `[4, 8, 17, 15]` | `[1, 8, 1, 1]` | `fp32` | R3 | `grads != features` 广播 + 4D `weights` |
| 11 | `bcast_features_5d_bf16` | `[2, 5, 3, 7, 9]` | `[2, 1, 3, 1, 9]` | `[5, 1, 1, 1]` | `bf16` | R3 | `(R-1)`-D 权重 + `features` 广播 + 5D 合轴 |
| 12 | `empty_tensor_fp32` | `[4, 0, 8]` | `[4, 0, 8]` | `[1]` | `fp32` | — | 空张量 `totalOut == 0` 安全退出 |
| 13 | `large_8mb_perf_fp16` | `[8, 64, 128, 64]` | `[8, 64, 128, 64]` | `[64]` | `fp16` | R1 | ~64MB 级真机压测与带宽基准 |

### 7.2 Gate 1 待人类主控拍板决策点

1. **决策点 1：`reference.py` 对 `features.ndim < 2` 与 `weights` 维度的校验口径是否同步放宽？**
   - 现状：[`PReluGradUpdate/code/samples/reference.py:53-56`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/samples/reference.py#L53-L56) 限制 `f.ndim >= 2` 且 `w.ndim == 1`，而官方 `aclnnPreluBackward` / `PReluGradFusionPass` 支持 `features` 0D/1D（如 `[7]` + `weights=[1]`）、`weights` 0D/多维 `[1, C, 1, ...]`/`[C, 1, ...]` 及 `grads != features` 广播。
   - **建议（推荐）**：Kernel & Host 按完整泛化规格实现（支持 0~8D、`weights` 标量/通道多维、`grads` 广播）；`samples/reference.py` 仅作为 Phase 2 自测对比时按需扩展或另建泛化对比脚本（不破坏原 `case.json` 入口）。请确认。
2. **决策点 2：`DT_FLOAT16` 是否统一采用 FP32 升精度计算？**
   - 现状：`reference.py` 先将 `fp16`/`bf16` 转为 `float32` 计算再舍入；若直接在 910B3 上用 `half` 原生计算，UB 吞吐翻倍但存在 `f * g` 溢出 `65504` 与精度损失风险。
   - **建议（推荐）**：`DT_FLOAT16` 统一升 FP32 计算以确保与 `reference.py` 精确对齐且防溢出（`ubTileElems` 仍可达 ~5312 元素，完全足以打满 MTE 带宽）；后续 Stage: Tune 阶段如需极限提速再评估特定安全范围开关。请确认。
3. **决策点 3：`TilingKey` 仅按 Dtype 分 3 路，`routeMode` 在 Kernel 内 `switch` 分发**
   - **建议（推荐）**：`schMode ∈ {0: fp16, 1: fp32, 2: bf16}` 共 3 个 TilingKey，`routeMode ∈ {0..3}` 通过 `TilingData` 下发并在 Kernel 内 `switch` 分发，兼顾编译速度与指令清晰度。请确认。
