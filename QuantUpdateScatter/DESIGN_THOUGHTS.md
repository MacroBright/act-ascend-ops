# QuantUpdateScatter 算子前置深度解构与架构设计思考 (DESIGN_THOUGHTS.md)

> **算子名称**：`QuantUpdateScatter`（对应 CANN `aclnnInplaceQuantScatter`）  
> **目标硬件**：Ascend 910B3 (`DAV_2201` / `dav-c220`, SIMD-Membase, 40~48 AIV, UB 192KB, CANN 9.0.0)  
> **设计阶段**：`[Stage: Design]`（Gate 1 待拍板基线，**严禁在本阶段修改 `QuantUpdateScatter/code/` 下任何源码或配置**）  
> **架构师**：`des-quantscatter`

---

## 一、算子规格与接口契约 (Spec & Interface Contract)

对照赛题工程骨架 [`quant_update_scatter_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/op_host/quant_update_scatter_def.cpp)、[`test_aclnn_quant_update_scatter.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/examples/test_aclnn_quant_update_scatter.cpp)、[`case.json`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/samples/case.json)、[`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/samples/reference.py) 以及官方开源库 [`ops-nn/index/quant_update_scatter`](file:///home/bright/win_office/Ascend%20workspace/ascend算子库/ops-nn-master/index/quant_update_scatter/docs/aclnnInplaceQuantScatter.md)：

### 1.1 输入 / 输出与原地 vs 异地语义差异（关键发现）

| 参数序号 | 名称 | 方向 | ParamType | 格式与排布 | 说明 |
| :---: | :--- | :---: | :---: | :--- | :--- |
| Input 0 | `var` | 输入 | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | 基准目标张量（`DT_INT8`），未被 `indices` 覆盖的位置需原样保留 |
| Input 1 | `indices` | 输入 | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | 稀疏更新位置索引（`DT_INT32` / `DT_INT64`），1D `(U0,)` 或 2D `(U0, 2)` |
| Input 2 | `updates` | 输入 | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | 待量化并散射写入的浮点更新数据（`DT_FLOAT16` / `DT_BF16`） |
| Input 3 | `quant_scales` | 输入 | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | 量化缩放系数（`DT_FLOAT` / `DT_BF16`），元素数 $= \text{updates.shape}[\text{quant\_axis}]$ |
| Input 4 | `quant_zero_points` | 输入 | `OPTIONAL` | `FORMAT_ND`, `AutoContiguous()` | 量化零点偏移（`DT_INT32` / `DT_BF16`），可为 `nullptr`（视作全 0） |
| Output 0 | `var_out` | 输出 | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | 更新后的输出张量（`DT_INT8`），形状与 `var` 完全一致 |

> **关键差异（赛题骨架 vs 官方 `aclnnInplaceQuantScatter`）**：  
> 官方 `ops-nn` 中 `Output("var")` 为原地 `selfRef`；但赛题骨架 [`quant_update_scatter_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/op_host/quant_update_scatter_def.cpp#L42-L47) 与 [`test_aclnn_quant_update_scatter.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/examples/test_aclnn_quant_update_scatter.cpp#L13-L18) 显式将输出定义为独立张量 `var_out`（未从 `var` 预拷贝，`var_out` 初始为未初始化设备内存）。  
> **设计约束**：Kernel 入口同时兼容 `var != var_out`（异地输出）与 `var == var_out`（原地别名）：当 `var != var_out` 时，Kernel 必须在散射前完成 `var -> var_out` 全量拷贝（或按覆盖策略保证未命中区域从 `var` 写入 `var_out`），否则未更新行（如 `case.json` 中 `var=[1,2,32]`, `indices=[0]` 时的第 1 行）将残留脏数据！

### 1.2 属性契约与骨架缺陷修正

| 属性名 | 类型 | ParamType | 赛题骨架默认值 | 官方 `ops-nn` / `reference.py` 口径 | 修正动作与说明 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `reduce` | `String` | `REQUIRED`（骨架未显式写 `.AttrType(REQUIRED)`） | 无默认值 | `"update"` | 仅支持 `"update"`；Host 校验非 `"update"` 时报错（注：官方 `aclnnInplaceQuantScatter` 曾对非 1 值打 warning 仍执行 update，Kernel 侧按 `"update"` 实现） |
| `axis` | `Int` | `OPTIONAL` | `0`（⚠️ **骨架有误**） | `-2` | 必须支持负数轴正规化 `absAxis = axis < 0 ? axis + ndim : axis`；建议在 `def.cpp` 中将默认值修正为 `-2`（见 Gate 1 #1） |
| `quant_axis` | `Int` | `OPTIONAL` | `1`（⚠️ **骨架有误**） | `-1`（等价 `ndim - 1`） | 仅支持末轴 `-1` 或 `ndim - 1`；建议在 `def.cpp` 中将默认值修正为 `-1`（见 Gate 1 #1） |
| `reciprocal_scale` | `Bool` | `OPTIONAL` | `false` (`0`) | `false` | `false`: `updates / scales`；`true`: `updates * scales` |

> **ABI 保持红线**：官方 2026 版 `ops-nn` 多了一个可选属性 `round_mode`，但赛题骨架 [`quant_update_scatter_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/op_host/quant_update_scatter_def.cpp#L48-L58) 与 [`test_aclnn_quant_update_scatter.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/examples/test_aclnn_quant_update_scatter.cpp#L25-L37) 的 `aclnnQuantUpdateScatterGetWorkspaceSize` 仅传 **4 个属性**。**严禁**新增 `round_mode` 属性，以免破坏 `aclnn` C 接口签名 ABI！

### 1.3 支持的数据类型组合（骨架缺失交叉组合，必须补齐）

赛题骨架 `quant_update_scatter_def.cpp` 当前每个输入只列了 2 个元素：
- 第 0 组：`(var=INT8, indices=INT32, updates=FLOAT16, quant_scales=FLOAT, quant_zero_points=INT32, var_out=INT8)`
- 第 1 组：`(var=INT8, indices=INT64, updates=BF16, quant_scales=BF16, quant_zero_points=BF16, var_out=INT8)`

在 CANN `OpDef` 中 `.DataType({...})` 是**按位置一一配对**的！骨架写法会导致 `(INT8, INT64, FLOAT16, FLOAT, INT32)` 和 `(INT8, INT32, BF16, BF16, BF16)` 两种合法组合无法匹配（而官方 ST 用例 [`ttk_kernel_quant_update_scatter_st.csv`](file:///home/bright/win_office/Ascend%20workspace/ascend算子库/ops-nn-master/index/quant_update_scatter/tests/st/arch35/ttk_kernel_quant_update_scatter_st.csv) 首条即为 `(int8, int32, bfloat16, bfloat16, bfloat16)`）。

因此，在 910B3 (`Atlas A2`) 上，`quant_update_scatter_def.cpp` 必须扩展为完整的 **4 组**配对（注：FP8/HiFloat8 仅支持 Ascend 950 `arch35`，910B3 不支持）：

| 组合索引 | `var` | `indices` | `updates` | `quant_scales` | `quant_zero_points` (Optional) | `var_out` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `DT_INT8` | `DT_INT32` | `DT_FLOAT16` | `DT_FLOAT` | `DT_INT32` | `DT_INT8` |
| 1 | `DT_INT8` | `DT_INT64` | `DT_FLOAT16` | `DT_FLOAT` | `DT_INT32` | `DT_INT8` |
| 2 | `DT_INT8` | `DT_INT32` | `DT_BF16` | `DT_BF16` | `DT_BF16` | `DT_INT8` |
| 3 | `DT_INT8` | `DT_INT64` | `DT_BF16` | `DT_BF16` | `DT_BF16` | `DT_INT8` |

### 1.4 `InferShape` 校验与推导逻辑修正

骨架 [`quant_update_scatter_infershape.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/op_host/quant_update_scatter_infershape.cpp) 目前仅有占位逻辑。修正后的 `InferShapeQuantUpdateScatter` 必须完成：
1. **空指针与 `UnknownRank` 保护**：校验 `var_shape`、`indices_shape`、`updates_shape`、`quant_scales_shape` 与 `output_shape` 非空；若 `IsUnknownRank(*var_shape)`，调用 `Ops::Base::SetUnknownRank(*output_shape)` 并返回 `GRAPH_SUCCESS`。
2. **静态可知维数（Rank）校验**：
   - 若 `var` 已知秩 $R$，校验 $3 \le R \le 8$；
   - 若 `updates` 已知秩，校验 `updates.GetDimNum() == var.GetDimNum()`；
   - 若 `indices` 已知秩，校验 `indices.GetDimNum() == 1 || indices.GetDimNum() == 2`（若 2D 且第 1 维 $> 0$，校验等于 `2`）。
3. **输出形状赋值**：`*output_shape = *var_shape;`（`var_out` 形状严格等于 `var`）。
4. **InferDataType**：在框架注册或 `def.cpp` 静态配对下，`var_out` 类型恒等于 `var`（`DT_INT8`）。

---

## 二、数学语义与边界条件 (Mathematical Semantics & Edge Cases)

逐行核对 [`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/samples/reference.py) 与官方 [`golden.py`](file:///home/bright/win_office/Ascend%20workspace/ascend算子库/ops-nn-master/index/quant_update_scatter/tests/assets/golden.py) 的全部计算与索引逻辑：

### 2.1 量化数学公式与精度对齐链

对于 `updates` 末轴（`quant_axis == -1`）上长度为 $L = \text{updates.shape}[R-1]$ 的每一段向量，设对应位置的元素下标 $m \in [0, L-1]$：
1. **FP32 升维计算**（`reference.py:16` 明确要求「除法在 fp32 里做（内核先 cast 到 fp32）」）：
   $$u_m = \text{float32}(\text{updates}[\dots, m]), \quad s_m = \text{float32}(\text{quant\_scales}[m])$$
   $$z_m = \begin{cases} \text{float32}(\text{quant\_zero\_points}[m]), & \text{if } \text{quant\_zero\_points} \neq \text{nullptr} \\ 0.0\text{f}, & \text{otherwise} \end{cases}$$
2. **缩放与零点偏移**：
   $$v_m = \begin{cases} u_m \cdot s_m + z_m, & \text{if } \text{reciprocal\_scale} == \text{true} \\ u_m / s_m + z_m, & \text{if } \text{reciprocal\_scale} == \text{false} \end{cases}$$
   （注：`reference.py:39-40` 在 `reciprocal_scale=True` 时写为 `scales_np = 1.0 / scales_np` 再除，与 `golden.py:65-68` 直接做 `u * s` 在数学上一致，Kernel 侧直接用 `Mul` 避免两次舍入误差且性能更高。）
3. **舍入与饱和截断（910B3 关键硬件防坑！）**：
   $$q_m = \text{int8}\Big(\text{clip}\big(\text{rint}(v_m),\ -128,\ 127\big)\Big)$$
   - `rint` 为 **IEEE 就近取偶（Round-to-Nearest-Even）**，对应 AscendC `RoundMode::CAST_RINT`（对齐 `reference.py` 的 `np.rint`）。
   - **⚠️ 910B3 Cast 链溢出陷阱与修复（必遵）**：
     AscendC 在 `DAV_2201` 上**不存在** `float -> int8` 单条指令，标准转换链为 `fp32 -> int32 (CAST_RINT) -> fp16 (SetDeqScale(1.0f) + CAST_NONE) -> int8 (CAST_TRUNC)`（参见 [`p_p46`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/optimizations/p_p46_quantize_cast_chain_fp32_int8.md) 与 [`ascend_quant_v2_kernel.h`](file:///home/bright/win_office/Ascend%20workspace/ascend算子库/ops-nn-master/quant/ascend_quant_v2/op_kernel/ascend_quant_v2_kernel.h#L155-L181)）。
     但如果直接走该链，当 $v_m$ 超出 `fp16` 表示上限（$|\pm 65504|$，例如 `scale` 极小时）或超出 `[-128, 127]` 时，`int32 -> fp16` 会变为 `±inf` 或饱和误差，导致与 CPU `np.clip(..., -128, 127)` 不一致！
     **数学等价定理**：因 `-128` 与 `127` 均为精确整数且 $\text{rint}(\cdot)$ 单调不减，对任意有限实数 $x$ 恒有：
     $$\text{clip}(\text{rint}(x),\ -128,\ 127) \equiv \text{rint}(\text{clip}(x,\ -128.0\text{f},\ 127.0\text{f}))$$
     **工程方案**：在 `Cast(int32, fp32, CAST_RINT)` **之前**，在 `fp32` 域显式执行：
     `Maxs(fp32, fp32, -128.0f, count)` $\rightarrow$ `Mins(fp32, fp32, 127.0f, count)`！
     随后所有值严格落在 `[-128.0, 127.0]`，经 `CAST_RINT` 得精确整数 `[-128, 127]`，再转 `half`（`half` 对 `[-2048, 2048]` 内整数完全精确），最后 `Cast(int8, half, CAST_TRUNC)`，**零溢出、零回绕，与 CPU Golden 逐比特对齐**。

### 2.2 稀疏块散射语义（4D 无损合并视图）

设 `var` 与 `updates` 的秩为 $R \in [3, 8]$，正规化轴 $a = \text{axis} \bmod R \in [1, R-2]$，量化轴 $q = \text{quant\_axis} \bmod R = R - 1$。
参照官方 `MergeDims` 降维抽象，将任意 $R$ 维张量无损合并为 **4 维逻辑张量**：
- $\text{var} \rightarrow (V_0, V_1, V_2, V_3)$：
  $$V_0 = \text{var.dim}[0],\quad V_1 = \prod_{d=1}^{a-1} \text{var.dim}[d],\quad V_2 = \text{var.dim}[a],\quad V_3 = \prod_{d=a+1}^{R-1} \text{var.dim}[d]$$
- $\text{updates} \rightarrow (U_0, U_1, U_2, U_3)$：
  $$U_0 = \text{upd.dim}[0],\quad U_1 = V_1,\quad U_2 = \text{upd.dim}[a] \le V_2,\quad U_3 = V_3 = K \cdot L$$
  其中 $L = \text{upd.dim}[R-1] = \text{quant\_scales.numel()}$，$K = V_3 / L$（当最常见的 `axis == -2` 时，$K = 1, U_3 = V_3 = L$；当 `axis < -2` 如 4D `axis=-3` 时，$K = \text{var.dim}[R-2] > 1$，每片 `U2` 步长内连续包含 $K$ 行长度 $L$ 的量化向量）。

散射写语义（统一覆盖 `reference.py` 1D 与官方 `golden.py` 2D）：
- **当 `indices` 为 1D `(U0,)`**（如 `case.json` 与 `reference.py`）：
  $$\forall i \in [0, U_0),\ j \in [0, U_1),\ k \in [0, U_2),\ m \in [0, U_3):$$
  $$\text{var\_out}[i,\ j,\ \text{indices}[i] + k,\ m] = Q(\text{updates}[i,\ j,\ k,\ m])$$
- **当 `indices` 为 2D `(U0, 2)`**（官方 ST 用例）：
  $$\text{var\_out}[\text{indices}[i, 0],\ j,\ \text{indices}[i, 1] + k,\ m] = Q(\text{updates}[i,\ j,\ k,\ m])$$

**核心物理推论**：对任意固定的 $(i, j)$，切片 $\text{updates}[i, j, 0 \dots U_2-1, 0 \dots U_3-1]$ 在源 GM 中是**一段完全连续的 $U_2 \cdot U_3$ 元素**，且写入目标 $\text{var\_out}[\text{target\_i}, j, \text{idx} \dots \text{idx}+U_2-1, 0 \dots U_3-1]$ 在目的 GM 中**同样是一段完全连续的 $U_2 \cdot U_3$ 字节**！因此**无需标量逐点散写 GM**，可直接整批向量化量化后通过 `DataCopy` / `DataCopyPad` 连续写出！

### 2.3 边界条件与校验矩阵

| 边界场景 | 语义与处理策略 | 依据 |
| :--- | :--- | :--- |
| **`var` 为空张量**（`var.numel() == 0`） | Host 设置 `routeMode = ROUTE_COPY_ONLY`, `totalVarBytes = 0`, `blockDim = 1`；Kernel 直接返回 | 零元素安全退出 |
| **`updates` 或 `indices` 为空张量**（`var.numel() > 0`） | Host 设置 `routeMode = ROUTE_COPY_ONLY`；若 `var != var_out`，Kernel 多核拷贝 `var -> var_out` 后返回 | `var_out` 必须保留 `var` 原值 |
| **`indices` 长度大于 `updates.dim[0]`** | 仅读取前 `U0` 个索引（`reference.py:50`：`if p >= q.shape[0]: break`），或在 Host 校验 `indices.dim[0] == U0` | 见 Gate 1 #2（推荐 Host 允许 1D `indices.numel() >= U0` 还是严格 `== U0`） |
| **重复索引 / 区间重叠** | 官方 [`aclnnInplaceQuantScatter.md`](file:///home/bright/win_office/Ascend%20workspace/ascend算子库/ops-nn-master/index/quant_update_scatter/docs/aclnnInplaceQuantScatter.md#L253) 明确定义「映射区间不能重合，否则多核并发结果不确定」；但若 `usedCores == 1`（小 Shape 或非 32B 对齐），按 `i` 升序自然满足 **last-wins** 确定性 | 对齐 `scatter.md` 与 `p_p67` |
| **越界 / 负索引** | 合法范围 $0 \le \text{idx}_a \le V_2 - U_2$（2D 时另需 $0 \le \text{idx}_0 < V_0$）。**严禁在 Host 端做 `indices.to(CPU)` 范围校验**（会触发 NPU$\rightarrow$CPU 同步导致 Host 耗时从 20us 飙升至 9000+us，见 [`scatter.md`](file:///home/bright/.gemini/config/skills/ascendc-tiling-design/references/index/scatter.md#L246-L265)）；Kernel 端可加轻量越界防踩内存保护（如 `if (idx0 < 0 || idx0 >= V0 || idxA < 0 || idxA + U2 > V2) continue;`） | 性能与内存安全双保障 |
| **`quant_scales` / `quant_zero_points` 形状** | 支持 1D `(L,)` 或 $R$ 维广播形 `(1, ..., 1, L)`，Host 仅校验其总元素数 `== L`（`quant_zero_points` 缺失时走 `NO_ZP` 模板分支） | 同时兼容 `case.json` 与官方 ST |
| **`quant_scales == 0` 或非有限值** | 仅校验形状与 dtype，遵循 IEEE/NPU FP32 除法行为 | 与硬件一致性 |

---

## 三、Ascend 910B3 (`DAV_2201`, `SIMD-Membase`) 架构适配

### 3.1 严格平台隔离红线（严禁引入 Ascend 950 `arch35` 特性）

官方开源仓 `ops-nn/index/quant_update_scatter` 的实现全部位于 `arch35/` 下，高度依赖 Ascend 950 专属硬件特性。在 **Ascend 910B3 (`DAV_2201` / `dav-c220`, CANN 9.0.0)** 上，**严禁使用**以下特性：
1. **严禁 RegBase / VF 寄存器 API**：禁止 `AscendC::Reg::RegTensor`、`LoadAlign`、`StoreAlign`、`CastTrait`、`__VEC_SCOPE__`、`SetCtrlSpr`。
2. **严禁 SIMT / NDDMA / 950 硬件 Scatter**：禁止 `SIMT` 核内散射与 `NDDMA`；`DAV_2201` 无硬件 Scatter，所有散射通过连续段 `DataCopy`/`DataCopyPad` 实现。
3. **严禁 `PaddingMode` 与 `arch35` `SyncAllConfig`**：910B3 仅使用标准 `DataCopyPadExtParams<T>` 与无 Config 的 `SyncAll<true>()`。
4. **严禁 FP8 / HiFloat8**：910B3 无 FP8/HiFP8 Vector Cast 指令，输出仅 `int8_t`。

### 3.2 910B3 (`DAV_2201`) 核心原语映射表

| 计算/搬运阶段 | 910B3 (`DAV_2201`) 标准 SIMD-Membase 实现 | 关键约束 |
| :--- | :--- | :--- |
| **连续搬运（32B 对齐）** | `DataCopy(dst, src, count)` 或 `DataCopyParams` | 源/目的地址与搬运字节数均须 32B 对齐 |
| **非对齐 / 2D 跨步搬运** | `DataCopyPad(dst, src, DataCopyExtParams, DataCopyPadExtParams)` (CopyIn)<br>`DataCopyPad(dst, src, DataCopyExtParams)` (CopyOut) | `blockCount <= 4095`；UB 侧起址须 32B 对齐；GM stride 单位为 **Byte**，UB stride 单位为 **32B Block** |
| **类型升维（Upcast）** | `Cast(fp32Buf, inHalfOrBf16, RoundMode::CAST_NONE, count)`<br>`Cast(fp32Buf, inInt32, RoundMode::CAST_NONE, count)` | `bfloat16_t` 与 `int32_t` 不可直接参与 FP32 算术，必须先 `Cast` 为 `float` |
| **量化算术** | `Div(fp32Out, fp32Upd, scalesF32, count)` / `Mul(...)` + `Add(...)`<br>多行广播可用 `BinaryRepeatParams` (`src1RepStride = 0`) | 若 `L_align > 2040`（`dstRepStride > 255`），按行循环调用 `Div`/`Mul`/`Add` |
| **Clamp + 量化降维** | `Maxs(fp32, fp32, -128.0f, count)` $\rightarrow$ `Mins(fp32, fp32, 127.0f, count)` $\rightarrow$<br>`Cast(int32, fp32, CAST_RINT, count)` $\rightarrow$ `SetDeqScale((half)1.0f)` $\rightarrow$<br>`Cast(half, int32, CAST_NONE, count)` $\rightarrow$ `Cast(int8, half, CAST_TRUNC, count)` | 每条相邻 Vector 指令间插 `PipeBarrier<PIPE_V>()` 保证同流水读写序 |
| **多核预拷贝同步** | `SyncAll<true>()`（仅当 `var != var_out` 时执行） | **必须由全部 `blockDim` 个核统一调用**，不得置于按任务数提前 `return` 之后；`blockDim <= GetCoreNumAiv()` |

---

## 四、分层路由策略与多核 / UB Tiling 设计

### 4.1 Phase A：异地输出 `var -> var_out` 安全初始化

在进入散射前，Kernel 检查 `if (var != var_out && tilingData.totalVarBytes > 0)`：
- **多核线性拷贝**：将 `totalVarBytes`（`int8_t` 字节数）按 32B 对齐切分给全部 `blockDim` 个核（每核至少 32B 对齐段；仅最后一个活跃核用 `DataCopyPad` 处理末尾 `< 32B` 残差），每次搬运 `min(rem, varCopyTileBytes)`。
- **全核栅栏**：所有 `blockDim` 个核执行 `SyncAll<true>()`（注意：`SyncAll<true>()` 放在 `if (blockIdx_ >= activeCores) return;` **之前**，或保证 `blockDim` 即为 `var -> var_out` 参与核数且所有核同次数进入 `SyncAll<true>()`）。
- **原地调用零开销**：若上游（如未来接入 `aclnnInplaceQuantScatter`）传入 `var == var_out`，直接跳过 Phase A 与 `SyncAll<true>()`。

### 4.2 Phase B：4 路分层路由判定与 `switch (routeMode)`

Host 侧依据 `var`、`updates`、`quant_scales` 的几何尺寸与运行时 `ubBudget` 唯一决定 `routeMode`，Kernel 通过 `switch (tilingData.routeMode)` 精确分发，绝不退化为单一路径：

```text
输入校验 + MergeDims -> (V0, V1, V2, V3), (U0, U1, U2, U3), L, K = U3/L
  ├─ totalVarElems == 0 || totalUpdateElems == 0 || indexElements == 0
  │     ──▶ ROUTE_COPY_ONLY (0)          // 仅执行 Phase A (var -> var_out) 后退出
  ├─ L_align * 4 * 2 <= quantUbBudget    // LittleQuant: scalesF32 + zpF32 可常驻 UB (如 L <= 4096)
  │     ├─ totalBs >= min(coreNum, usefulCores) || L % 32 != 0 || totalWorkRows == totalBs
  │     │     ──▶ ROUTE_BS_LITTLE_QUANT (1)   // 按 (U0, U1) 批分核，UB 常驻量化参数，多行批量搬运计算
  │     └─ totalBs < usefulCores && L % 32 == 0 && totalWorkRows > totalBs
  │           ──▶ ROUTE_ROW_LITTLE_QUANT (2)  // 按扁平工作行 (U0*U1*U2*K) 切分多核，消除大 U2 小 bs 核饥饿
  └─ L_align * 4 * 2 > quantUbBudget     // LargeQuant: L 过大无法常驻 UB (如 L > 4096)
        ──▶ ROUTE_LARGE_QUANT_2D (3)          // 按 (row, colTile) 二维任务网格分核，沿 L 分块搬运计算
```

#### 各路由核心机制与 32B / 多核安全边界

1. **`ROUTE_COPY_ONLY (0)`**：
   - 处理所有空张量场景：`var` 空直接返回；`updates`/`indices` 空时仅执行 Phase A（`var != var_out` 拷贝 `var` 到 `var_out`）。

2. **`ROUTE_BS_LITTLE_QUANT (1)`（主力高频路径，如 LLM KV Cache 更新 / `case.json`）**：
   - **多核切分**：`totalBs = U0 * U1`。
     - **小 Shape 防空转**：计算 `totalWorkBytes = totalUpdateElems * 3`（读 `fp16/bf16` + 写 `int8`），`maxUsefulCores = max(1, totalWorkBytes / MIN_BYTES_PER_CORE)`（`MIN_BYTES_PER_CORE = 16384` B）。
     - **非 32B 对齐防跨核写冲突**：当 `L % 32 != 0` 且 `(V2 * V3) % 32 != 0` 时（例如小张量 `(2, 2, 3, 10)`），不同 `(i, j)` 在 `var_out` 中共享同一个 32B GM 块，强制令 `scatterCores = 1`；否则 `scatterCores = min(coreNum, totalBs, maxUsefulCores)`。
   - **Prologue（只搬一次）**：搬入 `quant_scales` 与 `quant_zero_points`（若存在）并转成 `float` 常驻 `scalesF32` / `zpF32`；若 `indexElements * idxElemBytes <= 8192` B，一次性搬入 `indicesBuf` 常驻 UB（否则按 `bs` 切分搬入）。
   - **核内循环**：对本核负责的每个 `bsIdx`（对应 `(u0, u1)`），根据 `indices` 计算 `dstSlabBase`；将 `rowsPerBs = U2 * K` 行按 UB 容量上限 `batchRows`（**且严格钳制 `batchRows <= 4095`**）分批：
     - **32B 对齐快路径（`L % 32 == 0`）**：`CopyIn` 使用 `DataCopy(updateLocal, updatesGm_[srcOff], batchRows * L)`；UB 内 `L_align == L`，所有 unary/clamp/cast vector 指令一条覆盖 `batchRows * L`；`CopyOut` 使用 `DataCopy(varOutGm_[dstOff], outLocal, batchRows * L)`，完全消除 `DataCopyPad` 开销！
     - **非对齐路径（`L % 32 != 0`）**：UB 行宽 `L_align = CeilAlign(L, 32)`；`CopyIn` 使用 `DataCopyPad`（`blockCount = batchRows`, `blockLen = L * 2`, `dstStride = (L_align * 2 - CeilAlign(L * 2, 32)) / 32`）；`CopyOut` 使用 `DataCopyPad`（`blockCount = batchRows`, `blockLen = L`, `srcStride = (L_align - CeilAlign(L, 32)) / 32`, `dstStride = 0`）。

3. **`ROUTE_ROW_LITTLE_QUANT (2)`（大 `U2` 小 `bs` 场景，如 `var=[1, 2, 4096, 128]`）**：
   - 仅当 `L % 32 == 0`（保证每行在 `var_out` 中严格 32B 对齐、核间零写冲突）且 `totalBs < usedCores` 时启用。
   - 将总工作行 `totalWorkRows = totalBs * U2 * K` 均分给 `scatterCores = min(coreNum, totalWorkRows, maxUsefulCores)` 个核。
   - 核内将本核负责的 `[rowStart, rowEnd)` 区间按当前 `(bsIdx, kIdx)` 边界及 `min(batchRows, 4095)` 切段（确保单次 `CopyOut` 连续且不跨 `bsIdx`），同样享受 `L % 32 == 0` 纯 `DataCopy` 零 Pad 快路径。

4. **`ROUTE_LARGE_QUANT_2D (3)`（超大尾轴场景，如 `L = 131072`）**：
   - 将输出/更新切分为 `(rowIdx, colTileIdx)` 二维任务网格，其中 `colTileSize = tileL`（对齐到 64 元素 = 64B `int8` / 128B `fp16` / 256B `fp32`）。
   - `colTiles = CeilDiv(L, tileL)`，`totalTasks = totalWorkRows * colTiles`，`scatterCores = min(coreNum, totalTasks, maxUsefulCores)`。
   - 每个任务单元在 `var_out` 占据互不相交的 `[colStart, colEnd)` 64B 对齐区间，彻底免除核间冲突；每次仅搬入 `curL = min(tileL, L - colStart)` 切片的 `updates`、`scales`、`zero_points` 完成量化并写回。

---

## 五、UB Buffer 规划与安全同步机制

### 5.1 运行时 UB 预算公式（禁止硬编码）

Host 侧通过 `ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize)` 获取单核物理 UB（910B3 为 `196,608` B = `192` KB），扣除系统保留区 `RESERVED_UB = 16,384` B（16 KB，含 Tiling/栈余量）：
$$\text{ubBudget} = \text{ubSize} - 16384 \quad (\text{910B3 上为 } 180,224\text{ B} \approx 176\text{ KB})$$

### 5.2 分路由 UB 缓冲区规划表

> **硬约束**：`BUFFER_NUM` 默认取 `2`（仅在 `updates` / `var_out` 队列上开启双缓冲；`scales`/`zp` 常驻 `TBuf` 及 `fp32` 中间 `TBuf` 不双倍膨胀，避免挤占 `batchRows` 导致同步轮数增加）。若单行 `L_align` 极大导致双缓冲无法容纳 1 行，自动降级为 `ROUTE_LARGE_QUANT_2D`。

#### 方案 A：`LittleQuant`（`ROUTE_BS_LITTLE_QUANT` / `ROUTE_ROW_LITTLE_QUANT`）
设定 `quantUbBudget = 40,960` B（40 KB，即 `L_align <= 4096` 时 `scalesF32(16KB) + zpF32(16KB)` 常驻且余量充裕）：

| 缓冲区 | 类型 | 大小（Bytes） | 生命周期与复用说明 |
| :--- | :---: | :--- | :--- |
| `inQueueUpdates` | `TQue<VECIN, 2>` | `2 * (batchElems * 2)` | 双缓冲搬入 `updates` (`fp16`/`bf16`) |
| `outQueueVar` | `TQue<VECOUT, 2>` | `2 * (batchElems * 1)` | 双缓冲写出 `var_out` (`int8`) |
| `fp32WorkBuf` | `TBuf<VECCALC>` | `batchElems * 4` | `updates` 转 `fp32`、Div/Mul/Add/Maxs/Mins 原地计算 |
| `fp32TmpBuf` | `TBuf<VECCALC>` | `batchElems * 4` | `Cast(int32)` $\rightarrow$ `Cast(half)` 中间缓冲；**并在 Prologue 复用接收 `scales`/`zp` 原始数据** |
| `scalesF32Buf` | `TBuf<VECCALC>` | `L_align * 4` | 常驻 `float` 量化尺度（`Duplicate(1.0f)` 保护尾部） |
| `zpF32Buf` | `TBuf<VECCALC>` | `L_align * 4`（有 ZP 时） | 常驻 `float` 零点偏移（`NO_ZP` 模板下置 0） |
| `indicesBuf` | `TBuf<VECCALC>` | `min(idxBytesAlign, 8192)` | `indices` 缓存（`<= 8KB` 全量常驻，否则每次搬 32B 单条） |

- **每批次元素上限 `maxBatchElems`**：
  $$\text{availWorkUb} = \text{ubBudget} - \text{scalesF32Bytes} - \text{zpF32Bytes} - \text{indicesBytes}$$
  $$\text{maxBatchElems} = \left\lfloor \frac{\text{availWorkUb}}{2 \times 2 + 2 \times 1 + 4 + 4} \right\rfloor_{L_{align}} = \left\lfloor \frac{\text{availWorkUb}}{14} \right\rfloor_{L_{align}}$$
  - 示例（`L = 128`, 有 ZP, `indices <= 4KB`）：`availWorkUb ≈ 175KB`，`maxBatchElems ≈ 12,500` 元素 $\rightarrow$ **`batchRows = 97` 行/批**！
  - `batchRows = clamp(maxBatchElems / L_align, 1, 4095)`。

#### 方案 B：`LargeQuant`（`ROUTE_LARGE_QUANT_2D`）
每轮处理 `tileL`（64 对齐）个元素：
- `inQueueUpdates`: `2 * tileL * 2` = `4 * tileL`
- `inQueueScales`: `2 * tileL * 4` = `8 * tileL`（兼容 `fp32` 与 `bf16`）
- `inQueueZp`（有 ZP 时）: `2 * tileL * 4` = `8 * tileL`
- `outQueueVar`: `2 * tileL * 1` = `2 * tileL`
- `fp32WorkBuf` + `fp32TmpBuf` + `scalesF32Tmp` + `zpF32Tmp`: 最多 `16 * tileL`（`bf16` 需 cast 到 `fp32` 时）
- 合计至多 `38 * tileL <= ubBudget - 256` $\rightarrow$ **`tileL = FloorAlign(4096, 64)`**（910B3 下稳定 `tileL = 4096`，每片 UB 占用约 `152 KB < 176 KB`）。

### 5.3 同步纪律（红线）

1. **严禁 `TQueBind`**：所有队列均使用独立 `TQue<QuePosition::VECIN, 2>` 与 `TQue<QuePosition::VECOUT, 2>`，规避评测机调度器下 `TQueBind` 双槽死锁 / TLE。
2. **严禁 `PipeBarrier<PIPE_ALL>`**：禁止使用全局全流水栅栏。
3. **方向精确事件同步**：
   - `TQue` 通路严格遵循 `AllocTensor -> DataCopy/DataCopyPad -> EnQue -> DeQue -> Compute -> EnQue -> FreeTensor`。
   - `TBuf` 常驻数据（`scalesF32Buf`、`zpF32Buf`、`indicesBuf`）搬入后与计算/标量读取之间使用精确硬件事件：
     - `SetFlag<HardEvent::MTE2_V>` / `WaitFlag<HardEvent::MTE2_V>`（搬入 `scales`/`zp` $\rightarrow$ 向量 `Cast`）；
     - `SetFlag<HardEvent::MTE2_S>` / `WaitFlag<HardEvent::MTE2_S>`（搬入 `indices` $\rightarrow$ 标量读取偏移；若按 batch 重用 `indicesBuf`，每次搬入前补 `S_MTE2` 防覆盖）；
     - `PipeBarrier<PIPE_V>()` 仅用于同条 `PIPE_V` 流水内相邻向量指令（如 `Div -> Add -> Maxs -> Mins -> Cast -> SetDeqScale -> Cast`）。
4. **Phase A 缓冲隔离**：Phase A（`var -> var_out`）直接复用 `inQueueUpdates`（或单独临时 `TBuf` 别名于同一片 `pipe` 内存前段），**注意 `TPipe::InitBuffer` 必须在 `Init()` 中一次性规划好最大需求**：可定义一个专用 `phaseABuf` 与 Phase B 共享 `TBuf`？在 AscendC `TPipe` 中所有 `InitBuffer` 地址静态切分不可重叠，因此 Phase A 可直接复用 `inQueueUpdates` + `outQueueVar`（用 `TQue` 搬入再搬出，或 `DataCopy` 进 `inQueueUpdates` 后从同一 `TQue` 直接 `DeQue` 用 `MTE3` 写出！注意 `MTE2 -> MTE3` 若走 `TBuf` 需显式 `HardEvent::MTE2_MTE3` 与 `HardEvent::MTE3_MTE2`，无额外 UB 占用！）。**采用 `TBuf` + `MTE2_MTE3` / `MTE3_MTE2` 或 `fp32WorkBuf` + `fp32TmpBuf`？** 直接从 `inQueueUpdates` 分配的 UB 缓冲做 `MTE2 -> MTE3` 不行（`TQue` 队列位置校验要求 `VECOUT` 才能 `CopyOut`），所以 Phase A 使用 `outQueueVar` 的 `AllocTensor<int8_t>()` + `TBuf` 中继或直接使用 `outQueueVar` 完成 `DataCopy(local, varGm)` $\rightarrow$ `SetFlag/WaitFlag<MTE2_MTE3>` $\rightarrow$ `DataCopy(varOutGm, local)` $\rightarrow$ `SetFlag/WaitFlag<MTE3_MTE2>`（零额外 UB 开销！）。

---

## 六、`TilingData`、`TilingKey` 与 CANNJudge 7 文件改造清单

### 6.1 `QuantUpdateScatterTilingData` 字段设计 (`quant_update_scatter_tiling_data.h`)

字段全部采用 8 字节对齐定长设计（避免填充空洞，总计 `192 B`）：

```cpp
#ifndef _QUANTUPDATESCATTER_TILING_DATA_H_
#define _QUANTUPDATESCATTER_TILING_DATA_H_

#include <cstdint>

enum QuantUpdateScatterRouteMode : uint32_t {
    ROUTE_COPY_ONLY = 0,
    ROUTE_BS_LITTLE_QUANT = 1,
    ROUTE_ROW_LITTLE_QUANT = 2,
    ROUTE_LARGE_QUANT_2D = 3,
};

struct QuantUpdateScatterTilingData {
    uint32_t routeMode = 0;          // 0..3 分发路由
    uint32_t indicesRank = 1;        // 1 或 2
    uint32_t hasZeroPoint = 0;       // 0 或 1 (冗余校验)
    uint32_t usedCores = 1;          // blockDim (== Phase A 参与核数)
    uint32_t scatterCores = 1;       // Phase B 实际参与散射的核数 (<= usedCores)
    uint32_t isLastDim32BAligned = 0;// L % 32 == 0 标志

    int64_t totalVarBytes = 0;       // var 总字节数 (= var.numel())
    int64_t totalUpdateElems = 0;    // updates 总元素数
    int64_t indexElements = 0;       // indices 总元素数
    int64_t indicesDim0 = 0;         // U0 (indices 首维)

    // MergeDims 后 4D 几何参数: var(V0, V1, V2, V3), updates(U0, U1, U2, U3)
    int64_t varDim0 = 0;
    int64_t varDim1 = 0;             // == updateDim1
    int64_t varDim2 = 0;             // var[absAxis]
    int64_t varDim3 = 0;             // == updateDim3 = K * L
    int64_t updateDim0 = 0;          // U0
    int64_t updateDim1 = 0;          // U1
    int64_t updateDim2 = 0;          // U2 (updates[absAxis])
    int64_t quantLastDim = 0;        // L = quant_scales.numel()
    int64_t quantLastDimAlign = 0;   // L_align = CeilAlign(L, 32) (LargeQuant 下为 tileL)
    int64_t repeatK = 1;             // K = varDim3 / L

    // UB 与任务切分参数
    int64_t ubBudgetBytes = 0;       // 运行时 UB - 16KB
    int64_t batchRows = 1;           // LittleQuant 单批行数 (<= 4095)
    int64_t tileL = 0;               // LargeQuant 尾轴分片长 (64 对齐)
    int64_t totalTasks = 0;          // Phase B 总任务数 (BS / Rows / 2D Tiles)
};
#endif
```

### 6.2 `TilingKey` 模板参数设计 (`quant_update_scatter_tiling_key.h` & `quant_update_scatter.cpp`)

为兼顾编译速度与内层循环零分支开销，采用 **3 维度、共 16 个模板实例**（`4 × 2 × 2 = 16`）：
- `dtypeMode` (2 bit / 列表 `0..3`)：
  - `0`: `FP16 + FP32_SCALE + INT32_ZP`
  - `1`: `FP16 + FP32_SCALE + NO_ZP`
  - `2`: `BF16 + BF16_SCALE + BF16_ZP`
  - `3`: `BF16 + BF16_SCALE + NO_ZP`
- `indicesMode` (1 bit / 列表 `0..1`)：
  - `0`: `int32_t`
  - `1`: `int64_t`
- `divMode` (1 bit / 列表 `0..1`)：
  - `0`: `Div` (`reciprocal_scale == false`)
  - `1`: `Mul` (`reciprocal_scale == true`)

> 相比官方 `arch35` 的 108 个模板实例，`16` 个实例在 910B3 上编译迅速，同时完全消除了内层向量计算循环中的分支判断；`routeMode (0..3)` 在 Kernel 内通过 `switch (tilingData_.routeMode)` 分发。

### 6.3 CANNJudge 7 文件改造清单

| # | 文件路径（相对 `QuantUpdateScatter/code/`） | 改造核心内容 |
| :---: | :--- | :--- |
| 1 | [`op_host/quant_update_scatter_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/op_host/quant_update_scatter_def.cpp) | 将 2 组 dtype 配对扩展为完整 **4 组**（覆盖 `{INT32, INT64}` × `{FP16+FP32+INT32, BF16+BF16+BF16}`）；确认 `axis` / `quant_axis` 默认值（`-2` / `-1`，待 Gate 1 确认）；保持 4 属性 ABI 不变。 |
| 2 | [`op_host/quant_update_scatter_infershape.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/op_host/quant_update_scatter_infershape.cpp) | 补全空指针、`UnknownRank`、秩范围（`3..8`）与 `indices` 秩校验，输出 `var_out` 形状继承 `var`。 |
| 3 | [`op_host/quant_update_scatter_tiling.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/op_host/quant_update_scatter_tiling.cpp) | 实现完整参数校验（dtype 组合、`reduce=="update"`、`1 <= absAxis <= ndim-2`、`absQuantAxis == ndim-1`、`quant_scales` 元素数 `== L`、shape 兼容性）；`MergeDims` 4D 合并；运行时 `GetCoreNumAiv()` & `GetCoreMemSize(UB)` 扣除 16KB；4 路路由决策与 `MIN_BYTES_PER_CORE = 16KB` / `4095` 钳制；生成 `TilingKey` 与 `SetBlockDim(usedCores)`。 |
| 4 | [`op_kernel/quant_update_scatter_tiling_data.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/op_kernel/quant_update_scatter_tiling_data.h) | 替换为 §6.1 定义的 `QuantUpdateScatterTilingData` 结构体。 |
| 5 | [`op_kernel/quant_update_scatter_tiling_key.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/op_kernel/quant_update_scatter_tiling_key.h) | 更新 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL` 为 `dtypeMode(0..3) × indicesMode(0..1) × divMode(0..1)`。 |
| 6 | [`op_kernel/quant_update_scatter.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/op_kernel/quant_update_scatter.cpp) | 解析 3 个模板参数（`dtypeMode, indicesMode, divMode`），映射到具体 `UpdatesType / ScalesType / ZpType / IndicesType / DivMode` 并实例化 `QuantUpdateScatter`。 |
| 7 | [`op_kernel/quant_update_scatter.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/op_kernel/quant_update_scatter.h) | 实现 Phase A (`CopyVarToOut` + `SyncAll<true>()` when `var != var_out`) 与 Phase B `switch (routeMode)`：`ProcessBsLittleQuant`、`ProcessRowLittleQuant`、`ProcessLargeQuant2D`；含 FP32 `[-128, 127]` Clamp + `CAST_RINT` + `SetDeqScale` 量化链、`DataCopy` 32B 快路径与 `DataCopyPad` 保护；严禁 `TQueBind` 与 `PIPE_ALL`。 |

> **工程联调注记**：Phase 2 修改 `TilingData` / `TilingKey` 时，需同步更新 `tests/ut/op_host/test_quant_update_scatter_tiling.cpp` 与 `tests/ut/op_kernel/test_quant_update_scatter.cpp` 中的 UT Fixture 期望值。

---

## 七、泛化自测用例矩阵与 Gate 1 待拍板决策点

### 7.1 泛化自测用例矩阵（Phase 2 必测）

| 用例编号 | 维度 / 形状 `(var, indices, updates)` | Dtype `(ind, upd, scale, zp)` | 属性 `(axis, recip)` | 覆盖验证目标 |
| :---: | :--- | :--- | :---: | :--- |
| T01 | `case.json` 基线：`(1,2,32), (1,), (1,1,32)` | `(i32, f16, f32, i32)` | `(-2, false)` | 骨架基准、`var != var_out` 第 1 行保留原值 |
| T02 | 4 组合全覆盖：`(4,2,8,64), (4,), (4,2,3,64)` | 全部 4 种合法组合 + `zp=None`（×8） | `(-2, false/true)` | 补齐 `def.cpp` 4 组合、Optional `zp` 空指针、`reciprocal_scale` |
| T03 | 非 32B 对齐尾轴：`(2,2,10,10), (2,), (2,2,8,10)` | `(i32, f16, f32, i32)` / `(i64, bf16, bf16, bf16)` | `(-2, false)` | `L < 32B`、`DataCopyPad`、`scatterCores=1` 跨核防冲突 |
| T04 | 非 `-2` 散射轴（4D）：`(3,4,5,32), (3,), (3,2,5,32)` | `(i32, f16, f32, i32)` | `(-3 / 1, false)` | `MergeDims` 下 `K = 5 > 1`、多行共享同一组 `scales` |
| T05 | 2D `indices` 稀疏批：`(16,3,64,64), (5,2), (5,3,12,64)` | `(i64, bf16, bf16, bf16)` | `(-2, false)` | 2D `(N, 2)` 索引映射到指定 `dim0` 槽位、其余 11 个 `dim0` 保留原值 |
| T06 | `ROUTE_ROW_LITTLE_QUANT`：`(1,2,8192,128), (1,), (1,2,4096,128)` | `(i32, f16, f32, i32)` | `(-2, false)` | 小 `bs` 大 `U2` 触发 40 核行切分 + `batchRows <= 4095` 截断 + 纯 `DataCopy` 快路径 |
| T07 | `ROUTE_LARGE_QUANT_2D`：`(2,1,4,131072), (2,), (2,1,2,131072)` | `(i32, f16, f32, None)` | `(-2, true)` | 超大尾轴 `L=131072` 无法常驻 UB，2D `(row, colTile)` 切分 |
| T08 | 量化数值边界与舍入：`(2,4,64)`，含 `±128.5, ±127.5, 0.5, 1.5, -0.5, 1e4` | `(i32, f16/bf16, ...)` | `(-2, false)` | 检验 `CAST_RINT` 奇进偶舍、FP32 Clamp 防 FP16 `65504` 溢出、`int8` 饱和 `[-128, 127]`（`atol=0`） |
| T09 | 空张量专项：`var=(0,4,32)` 与 `var=(2,4,32), updates=(0,4,32), indices=(0,)` | `(i32, f16, f32, i32)` | `(-2, false)` | `ROUTE_COPY_ONLY`：0 元素安全退出 & 空更新全量保留 `var` |
| T10 | 大 Shape 性能压测：`(64,8,2048,128), (64,), (64,8,512,128)` | `(i32, f16, f32, i32)` | `(-2, false)` | 910B3 `msprof op` 带宽基准采集 |

> **精度验收口径**：按 [`case.json`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/QuantUpdateScatter/code/samples/case.json#L204-L206) 与 `ops-nn` ST 标准，输出 `int8` 原则上按 `atol = 0, rtol = 0`（精确比对）；对于 `bf16`/`fp16` 在极近半整数 `.5` 处的浮点除法微差，先以 `reference.py`（注意 `reference.py:44` 用了 `float64` 而硬件及注释称 `fp32`）核验是否存在 1 ULP 差异。

---

### 7.2 Gate 1 待人类主控拍板决策点

1. **修正 `quant_update_scatter_def.cpp` 默认值与 dtype 组合**：
   - 骨架 `def.cpp` 仅注册了 2 组 dtype 配对且可选属性默认值为 `axis=0, quant_axis=1`；建议在 Phase 2 扩展为 **4 组完整 dtype 配对**，并将 `axis` / `quant_axis` 默认值修正为官方标准 `-2` / `-1`（`reduce` 补全 `REQUIRED`）。**是否同意？**
2. **2D `indices (N, 2)` 与非 `-2` 轴（`1 <= absAxis <= ndim - 2`）支持范围**：
   - `reference.py` 仅演示了 1D `indices` 与 `axis = -2`，而官方 `ops-nn` `golden.py` 同时支持 2D `indices (N, 2)` 与任意中间轴 `1 <= absAxis <= ndim - 2`。本方案以极低成本同时兼容 1D/2D `indices` 与一般中间轴 `MergeDims`。**是否同意按完整超集实现？**
3. **非对齐小尾轴（`L % 32 != 0` 且 `(V2 * V3) % 32 != 0`）的核数收敛策略**：
   - 为避免多核写同一 32B 块边界产生硬件竞争风险，该子集将 `scatterCores` 收敛为 `1`（或按 `(U0, U1)` 仅在 `32B` 边界对齐时多核），优先保障 100% 正确性与确定性。**是否同意？**
4. **TilingKey 维度取舍（16 模板 vs 8 模板）**：
   - 建议采用 `dtypeMode(4) × indicesMode(2) × divMode(2) = 16` 个模板实例，而 `routeMode(0..3)` 走 Kernel 内 `switch`。**是否同意此编译粒度？**
