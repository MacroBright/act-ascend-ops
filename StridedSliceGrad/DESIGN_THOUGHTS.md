# StridedSliceGrad 算子前置深度解构与架构设计思考 (DESIGN_THOUGHTS.md)

> **算子名称**：`StridedSliceGrad`  
> **所属题库**：华为 ACT 算子开发大赛第一轮（梯队 1：跨步切片反向类）  
> **目标硬件**：Ascend 910B3 (`DAV_2201` / `dav-c220`, SIMD-Membase, UB 192KB, CANN 9.0.0)  
> **设计阶段**：`[Stage: Design]`（Gate 1 待确认基线，**严禁在本阶段修改 `StridedSliceGrad/code/` 下的任何源码或配置文件**）  
> **架构师**：`des-stridedslicegrad`

---

## 一、算子规格与接口契约 (Spec Analysis)

依据工程骨架 [`strided_slice_grad_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/op_host/strided_slice_grad_def.cpp)、[`samples/case.json`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/samples/case.json)、[`samples/reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/samples/reference.py) 及调用样例 [`test_aclnn_strided_slice_grad.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/examples/test_aclnn_strided_slice_grad.cpp)：

### 1.1 输入、输出与属性契约

| 通道/属性 | 类型 | 数据类型 (`DataType`) | 格式与排布 | 语义说明 |
| :--- | :--- | :--- | :--- | :--- |
| `shape` (`Input 0`) | `REQUIRED` Tensor | `DT_INT32`, `DT_INT64` | `FORMAT_ND`, `AutoContiguous()` | 1D（或 0D）张量，值为正向 `StridedSlice` 原始输入张量的目标形状（即输出 `y` 的 shape） |
| `begin` (`Input 1`) | `REQUIRED` Tensor | `DT_INT32`, `DT_INT64` | `FORMAT_ND`, `AutoContiguous()` | 1D 张量，切片起始索引（支持负索引） |
| `end` (`Input 2`) | `REQUIRED` Tensor | `DT_INT32`, `DT_INT64` | `FORMAT_ND`, `AutoContiguous()` | 1D 张量，切片结束索引（半开区间，不含 `end`，支持负索引） |
| `strides` (`Input 3`) | `REQUIRED` Tensor | `DT_INT32`, `DT_INT64` | `FORMAT_ND`, `AutoContiguous()` | 1D 张量，切片步长（非零，支持负步长反向切片） |
| `dy` (`Input 4`) | `REQUIRED` Tensor | 骨架仅 3 种，需扩全（见 §1.2） | `FORMAT_ND`, `AutoContiguous()` | 正向 `StridedSlice` 输出梯度张量 |
| `y` (`Output 0`) | `REQUIRED` Tensor | 与 `dy` 一致 | `FORMAT_ND`, `AutoContiguous()` | 反向梯度输出张量，shape 等于 `shape` 指定的形状，未覆盖位置填 `0` |
| `begin_mask` | `OPTIONAL` Int (默认 `0`) | `int64_t` | — | 位掩码：第 `i` 位为 1 时忽略 `begin[i]`，取该维起点 |
| `end_mask` | `OPTIONAL` Int (默认 `0`) | `int64_t` | — | 位掩码：第 `i` 位为 1 时忽略 `end[i]`，延伸至该维终点 |
| `ellipsis_mask` | `OPTIONAL` Int (默认 `0`) | `int64_t` | — | 位掩码：至多 1 位为 1，展开为若干全量 `:` 维度 |
| `new_axis_mask` | `OPTIONAL` Int (默认 `0`) | `int64_t` | — | 位掩码：第 `i` 位为 1 时在正向输出 `dy` 插入长度为 1 的新轴 |
| `shrink_axis_mask` | `OPTIONAL` Int (默认 `0`) | `int64_t` | — | 位掩码：第 `i` 位为 1 时正向取单点并从 `dy` 删除该维 |

### 1.2 骨架缺陷审计与必须保留的 ABI 边界

1. **【关键 ABI 边界】严禁盲目添加 `.ValueDepend(...)`**：
   - `ops-math` 官方 `aclnnStridedSliceGrad` 将 `shape/begin/end/strides` 设为 `.ValueDepend(OPTIONAL)`，生成的 C API 前四参为 `const aclIntArray *`。
   - **但本赛题脚手架 [`strided_slice_grad_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/op_host/strided_slice_grad_def.cpp) 未配置 `ValueDepend`**，且本地调用样例 [`test_aclnn_strided_slice_grad.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/examples/test_aclnn_strided_slice_grad.cpp#L26-L39) 明确将前四个输入作为 **`const aclTensor*`**（Device 侧 GM 内存）传入 `aclnnStridedSliceGradGetWorkspaceSize`！
   - 若在 `def.cpp` 擅自添加 `.ValueDepend(...)`，会导致自动生成的 `aclnn_strided_slice_grad.h` 函数签名变为 `const aclIntArray*`，直接导致 `examples/` 与 CANNJudge 评测机编译失败。
   - **架构推论**：Host `TilingFunc` 在 ACLNN 运行期无法保证 `context->GetInputTensor(0..3)->GetData()` 可读（通常为 `nullptr`），但 Kernel 入口 [`strided_slice_grad.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/op_kernel/strided_slice_grad.cpp#L15) 已接收 `GM_ADDR shape, GM_ADDR begin, GM_ADDR end, GM_ADDR strides`。因此本设计采用 **“Host-Const 可选直通 + Device-GM 参数兜底”双模式契约**：Host 能拿到 Const 值时直接完成归一化与路由；拿不到时，Kernel 在 `Init()` 阶段从 GM 一次性 DMA 读入 `shape/begin/end/strides`（各 $\le 64\text{B}$）并执行同一套归一化逻辑！
2. **【骨架 Bug 1】`def.cpp` 数据类型组合残缺**：
   - 现有骨架仅注册了 3 组位置配对：`(INT32, FP16)`、`(INT64, FP32)`、`(INT64, BF16)`。甚至官方首测点 [`case.json`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/samples/case.json) 的 `(INT32, FP32)` 组合都不在注册列表中！
   - **修正方案**：参照 [`ConcatD`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/ConcatD/code/op_host/concat_d_def.cpp) 与 `ops-math` [`strided_slice_grad_def.cpp`](file:///home/bright/win_office/Ascend%20workspace/ascend算子库/ops-math-master/conversion/strided_slice_grad/op_host/strided_slice_grad_def.cpp)，将 `dy`/`y` 扩展至全量基础类型（`FP16, FP32, BF16, INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64` 及可选 `BOOL, DOUBLE, COMPLEX32, COMPLEX64`），并与 `shape/begin/end/strides` 的 `{DT_INT32, DT_INT64}` 做完整笛卡尔配对（$2 \times N$ 组，见 Gate 1 决策点 #1 是否支持 `shape/begin/end/strides` 异构混用）。
3. **【骨架 Bug 2】`InferShape` 逻辑错误**：
   - 现有 [`strided_slice_grad_infershape.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/op_host/strided_slice_grad_infershape.cpp#L28-L30) 错误地将 `InputShape(0)`（即 1D `shape` 张量自身的维度 `[4]`）直接赋给 `*output_shape`，而非 `shape` 张量的**值** `[2, 4, 5, 6]`！
   - **修正方案**：
     1. 在 `IMPL_OP_INFERSHAPE(StridedSliceGrad)` 注册 `.InputsDataDependency({0})`（仅作用于 GE 图编译态 Const 常量传播，**不改变 `OpDef` 与 `aclnn` C API 签名**）。
     2. 若 `context->GetInputTensor(0)` 非空且携带合法 Host 数据，逐元素读取 `shape[0..R-1]`（校验每一维 $\ge 0$，否则返回 `GRAPH_FAILED`），写入 `*output_shape`（`R == 0` 时输出标量 `DimNum = 0`）。
     3. 若 `GetInputTensor(0)` 为空（动态图未知 `shape` 值）：校验 `shape_shape` 秩 $\le 1$；若为 `IsUnknownRank` 或长度 $< 0$ 则输出 `-2`（UnknownRank）；若长度为 `0` 则输出标量；若长度 $R > 0$ 且全 mask 为 0 且 `beginLen < R` 且 `dy` 秩已知，保留 `dy` 尾部已知维并置前 `beginLen` 维为 `-1`（对齐 `ops-math`）；否则输出 $R$ 维 `[-1, ..., -1]`。

---

## 二、数学语义与边界条件 (Mathematical Derivation)

### 2.1 正向/反向映射与无重叠单射定理

设正向 `StridedSlice` 的原始输入形状为 $S_{out} = (D_0, D_1, \dots, D_{R-1})$，经 5 种 mask 规范化与展开后，得到长度为 $R$ 的等价切片参数 $(b_d, e_d, s_d)_{d=0}^{R-1}$（其中 $s_d \neq 0$），正向处理空间（Processing Shape）各维长度为：
$$P_d = \begin{cases}
0, & \text{if } (e_d - b_d) == 0 \text{ or } ((e_d - b_d) < 0) \neq (s_d < 0) \\
\left\lceil \frac{|e_d - b_d|}{|s_d|} \right\rceil = \frac{e_d - b_d}{s_d} + \mathbb{I}\big((e_d - b_d) \bmod s_d \neq 0\big), & \text{otherwise}
\end{cases}$$

**定理 1（物理单射性 / 无重叠写）**：由于各轴步长 $s_d \neq 0$，坐标映射 $\phi_d(j_d) = b_d + j_d \cdot s_d$（$0 \le j_d < P_d$）严格单调，因此多维映射 $\phi: \prod_d [0, P_d) \to \prod_d [0, D_d)$ 为严格**单射（One-to-One）**。
- **工程推论 A（零计算与位精确）**：`StridedSliceGrad` 不存在任何梯度累加冲突，无需 `atomic_add` 或浮点加法，可按元素字节宽度 $E \in \{1, 2, 4, 8\}$ 做**纯按位散射搬运**，对 `FP16`/`BF16`/`FP32`/`INT*` 均实现零舍入误差。
- **工程推论 B（输出背景清零铁律）**：输出 $Y$ 中未被 $\text{Im}(\phi)$ 覆盖的补集位置 $Y \setminus \text{Im}(\phi)$ **必须置为 `0`**（全零位模式）。不能假设输出 GM 已被调用方清零！

**定理 2（`new_axis` 与 `shrink_axis` 的物理等价消去）**：
- `new_axis_mask` 仅在正向输出 `dy` 插入长度为 `1` 的维度；
- `shrink_axis_mask` 在 `dy` 中消去长度为 `1` 的维度（等价于在输出 $Y$ 对应轴取单点切片 $[b_d, b_d+1)$，步长 `1`）；
- 由于行优先（Row-Major）一维物理内存对长度为 `1` 的维度完全不敏感，在执行完整 mask 规范化后，输入 `dy` 的物理内存流**无损等价于**形状为 $(P_0, P_1, \dots, P_{R-1})$、总元素数为 $N_{dy} = \prod_{d=0}^{R-1} P_d$ 的张量！

### 2.2 完整 5-Mask 规范化算法（对齐 TF / CANN 语义）

参考 `ops-math` [`strided_slice_util.h`](file:///home/bright/win_office/Ascend%20workspace/ascend算子库/ops-math-master/conversion/strided_slice/op_host/strided_slice_util.h#L252-L634) 与 [负步长开区间 Runbook](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/runbooks/compilation/strided_slice_negative_stride_end_open_interval_561103.md)，Host/Kernel 共用以下四步规范化流程（支持 $R \le 8$）：

1. **Step 1 — 合法性前置校验与隐式省略号补全 (`BuildSparseSpec`)**：
   - 校验 `(ellipsis_mask & (ellipsis_mask - 1)) == 0`（至多 1 位为 1）。
   - 令 $M = \text{len}(\text{strides})$（要求 `begin/end/strides` 等长，且 $\forall i, \text{strides}[i] \neq 0$）。
   - 统计 `ellipsis` 之后出现的 `new_axis_mask` 位数 `num_add_axis_after_ellipsis`。
   - 若 `[0, M)` 内未出现 `ellipsis_mask` 置位，则在尾部隐式补一个省略号（`ellipsis_mask |= (1ULL << M); M++`）。
2. **Step 2 — 稀疏规格展开 (`BuildDenseSpec`)**：
   - 维护输出原始轴游标 `full_index` $\in [0, R)$，遍历 $i = 0 \dots M-1$：
     - 若 `ellipsis_mask` 第 $i$ 位为 1：展开至 `next_index = min(R - (M - i) + 1 + num_add_axis_after_ellipsis, R)`；对 `full_index .. next_index - 1` 置 `dense.begin=0, dense.end=0, dense.strides=1, dense.begin_mask|=bit, dense.end_mask|=bit`。
     - 若 `new_axis_mask` 第 $i$ 位为 1：**跳过**（不推进 `full_index`，不映射到 $Y$ 的物理轴）。
     - 否则：校验 `full_index < R`，将 `begin[i], end[i], strides[i]` 及对应 `begin_mask / end_mask / shrink_axis_mask` 位写入 `full_index` 槽位，`full_index++`。
3. **Step 3 — 负索引、Mask 与半开区间钳制 (`BuildProcessingData`)**：
   - 对每一轴 $d \in [0, R)$，记 $D = S_{out}[d]$，$s = \text{dense.strides}[d]$：
   - **若 `shrink_axis_mask` 置位**：
     - 校验 $s > 0$（按 TF/CANN 契约 shrink 轴步长必须为正）。
     - `b = dense.begin[d]`; 若 `b < 0` 则 `b += D`；校验 $0 \le b < D$（若 $D == 0$ 则为空张量直接返回）。
     - 规范化为单点切片：`normBegin[d] = b`, `normEnd[d] = b + 1`, `normStrides[d] = 1`, `P_d = 1`。
   - **若非 shrink 轴**：
     - 合法索引钳制区间 `[low, high]` 随 $s$ 符号变化（**关键**：负步长时 `end` 为开区间，取到索引 0 需将下界设为 `-1`！）：
       - 当 $s > 0$：`low = 0, high = D`；`begin_mask` 置位 $\Rightarrow b = 0$，否则 $b = \text{clamp}(b < 0 ? D + b : b,\ 0,\ D)$；`end_mask` 置位 $\Rightarrow e = D$，否则 $e = \text{clamp}(e < 0 ? D + e : e,\ 0,\ D)$。
       - 当 $s < 0$：`low = -1, high = D - 1`；`begin_mask` 置位 $\Rightarrow b = D - 1$，否则 $b = \text{clamp}(b < 0 ? D + b : b,\ -1,\ D - 1)$；`end_mask` 置位 $\Rightarrow e = -1$（**含索引 0**），否则 $e = \text{clamp}(e < 0 ? D + e : e,\ -1,\ D - 1)$。
     - 按前式计算 $P_d$；若 $P_d == 0$，记 `isEmptySlice = true`。
4. **Step 4 — 连续全切片轴折叠（无损降维）**：
   - 先做空检查：保留原始 $\prod P_d == 0$ 或 $N_{dy} == 0$ 的判定（**严禁在剔除 `D == 1` 维后再判空**，防止 `dy` 的 `0` 维恰好落在 `D == 1` 位置被误删！）。
   - 若相邻轴 $d, d+1$ 均满足 `normBegin == 0 && normEnd == shape && normStrides == 1`（全切片连续），合并为单轴 $D' = D_d \cdot D_{d+1}$、`normEnd' = D'`、`normStrides' = 1`，降低循环维数 $R^*$。
   - 剔除满足 `shape[d] == 1 && P_d == 1 && normBegin[d] == 0` 的退化轴（全 1 张量保留 1D `[1]`）。

### 2.3 极端边界条件处理

| 边界场景 | 数学判定 | 预期行为 |
| :--- | :--- | :--- |
| **0D 标量 (`shape=[]`)** | `origRank == 0`, $N_{out} = 1$ | 若 $N_{dy} == 0$ 则输出 `y[0]=0`；否则恒等拷贝 `y[0] = dy[0]`（归一化为 1D `[1]` 处理） |
| **输出含零尺寸维** | $\exists d, S_{out}[d] == 0 \implies N_{out} = 0$ | 直接安全返回（`blockDim = 1` 立即退出，0 字节读写） |
| **空切片 (`dy` 为空但 `y` 非空)** | $N_{out} > 0 \land N_{dy} == 0$（如 `begin==end` 或 `begin<end && stride>0` 不成立） | **全量清零 `y`**（不访问 `dy` GM） |
| **全逆序切片 (`x[::-1]`)** | `strides=[-1], begin_mask=1, end_mask=1` | $b = D-1, e = -1, P = D$；`y` 100% 被覆盖，**无需背景清零** |
| **负步长非零末点 (`begin=D-1, end=0, stride=-1`)** | $e = 0$ 为开区间，仅取 $D-1 \dots 1$ | $P = D - 1$，`y[..., 0]` 必须为 `0`！ |

---

## 三、Ascend 910B3 (`DAV_2201`) 硬件适配与架构约束

1. **平台参数运行时获取**：
   - 核数：`coreNum = ascendcPlatform.GetCoreNumAiv()`（910B3 通常为 40/48 AIV 核，**严禁硬编码 40**）。
   - UB 容量：`ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize)`（910B3 为 192 KB = 196,608 B，**严禁写死**）。
2. **严禁引入 Ascend 950 (`arch35`) / Kirin (`arch31`) 专属特性**：
   - ❌ 禁止 **SIMT**（`asc_vf_call`、`Simt::UintDiv`、`StridedSliceSIMT`）；
   - ❌ 禁止 **NDDMA**（5D `MultiCopy`）；
   - ❌ 禁止 **RegBase / MicroAPI**（`__VEC_SCOPE__`、`MicroAPI::RegTensor`、`MicroAPI::DataCopyGather`）；
   - ❌ 禁止 **`PaddingMode::Compact`**（910B3 `DataCopyPad` UB 行步长恒按 `CeilAlign(blockLen, 32)` 补齐）；
   - ❌ 禁止 **`SetLoopModePara` / `LoopModeParams`** 与 **负 `srcStride`/`dstStride`**（910B3 为 `uint32_t` 非负 gap）。
3. **评测机并发与同步红线**：
   - ❌ **严禁 `TQueBind`**（已在 `ConcatD` P2 实测导致评测机 TLE）；
   - ❌ **严禁 `PipeBarrier<PIPE_ALL>`**（强行全局串行 MTE2/V/MTE3 流水）；
   - ✅ 统一使用独立 `TQue<VECIN/VECOUT, 2>` 或 `TBuf` + 精确 `SetFlag/WaitFlag<HardEvent>`；
   - ✅ 多核写所有权优先按 **`y` 的 32B 对齐区间划分，尽量完全消除核间 `SyncAll()`**（规避多流并发下 `SyncAll` 死锁风险）。

---

## 四、分层路由策略、背景清零权衡与多核 UB Tiling

### 4.1 输出背景清零策略的深度权衡

`StridedSliceGrad` 的核心性能矛盾在于：**如何既保证未切片区域为 0，又避免“全量清零写 1 遍 `y` + 散射写 1 遍 `y`”造成的双倍 HBM 写带宽浪费与核间 `SyncAll` 开销？**

| 方案 | 写流量 | 核间 `SyncAll` | 32B 所有权风险 | 适用条件与结论 |
| :--- | :---: | :---: | :---: | :--- |
| **A. 无条件全局 `InitOutput` + `SyncAll` + 散射** | $1\times N_{out} + 1\times N_{dy}$ | **强依赖**（存在多流死锁/栈溢出风险） | 低维大步长可能跨核共享 32B 块 | ❌ 不作默认主路径；仅作极稀疏 fallback 备选 |
| **B. 满覆盖跳过清零 (`needClear=false`)** | $1\times N_{dy}$ | **无** | 天然互斥 | ✅ **Route 1 (`CONTIGUOUS_COPY`)**：$N_{dy} == N_{out}$ 且连续全切片时零清零开销 |
| **C. 按 `y` 切片/32B 块分核 + 缺口补零 / UB 合成单次写回** | **$1\times N_{out}$（最优）** | **无！** | 核边界严格对齐 32B 块 | ✅ **Route 2 / Route 3 主路径**：每核独占互不相交的 `y` 32B 物理块区间，核内先清零缺口或 UB 零基底 Gather 后单次写出 |

> **关键设计**：当 `InitOutput` 用于纯 GM 清零时，它会在内部通过 `PopStackBuffer` 占用 UB 末端并按标量/Vector 写入；为了彻底避免隐藏栈占用以及 `bfloat16_t(0)` 模板兼容问题，本算子统一使用 **显式 `TBuf` + `Duplicate<uint32_t>(zeroBuf, 0, ...)`（一次清零 UB 模板块）+ `DataCopy`/`DataCopyPad` 写 GM**，带宽可控且与 `ConcatD` Round 4 一致（~1.7 TB/s 级别 MTE3 吞吐）。

### 4.2 5 路分层路由决策树 (Host 预判 + Device 归一化后精确分发)

```text
输入 (yShape, dyShape, masks, elemBytes) [+ 可选 Host Const begin/end/strides]
  │
  ├─ [Host 即可裁决]
  │    ├─ totalOutElems == 0                       ──▶ 快速返回 (blockDim = 1, 无操作)
  │    └─ totalDyElems == 0                        ──▶ ROUTE_EMPTY_CLEAR (0): 纯并行写零
  │
  └─ [Host Const 或 Device Init() 完成 Mask 规范化 & 连续轴折叠 → (R*, yShape*, dyShape*, b*, e*, s*)]
       ├─ R* == 1 && s*[0] == 1 && b*[0] == 0 && e*[0] == yShape*[0]
       │                                           ──▶ ROUTE_CONTIGUOUS_COPY (1): 满覆盖恒等拷贝（免清零）
       ├─ s*[R*-1] == 1                            ──▶ ROUTE_LAST_DIM_CONTIGUOUS (2): 末轴连续行搬运 + 缺口补零
       ├─ 末轴可 UB 合成写回（y 末轴 span/chunk 可控，含正/负步长与 -1 逆序）
       │                                           ──▶ ROUTE_STRIDED_UB_SCATTER (3): UB 零基底 + Gather/散射 + 单次 32B 写回
       └─ 极稀疏高维大步长兜底（N_out >> N_dy 且跨度超出单核 UB 分块收益）
                                                   ──▶ ROUTE_SPARSE_CLEAR_SCATTER (4): 分区清零 + 单核/32B 独占散射
```

### 4.3 各路由执行细节与 32B 对齐 / `4095` 保护

1. **`ROUTE_EMPTY_CLEAR (0)`**：
   - 将输出总字节 `totalOutBytes = totalOutElems * elemBytes` 按 **`MIN_BYTES_PER_CORE = 16384` (16 KB)** 计算有效核数：`usedCores = min(coreNum, max(1, totalOutBytes / 16384))`。
   - 核边界按 **32B 对齐**切分（仅尾核可含 `< 32B` 尾块）：主体用 `DataCopy` 按 `tileBytes` 循环写出预先 `Duplicate(0)` 的 `zeroBuf`；尾块用 `DataCopyPad(blockCount=1, blockLen=remBytes)` 写出，绝不越界。
2. **`ROUTE_CONTIGUOUS_COPY (1)`**：
   - 触发于全张量恒等切片（$N_{dy} == N_{out}$ 且 `s==1`）。**完全跳过清零阶段**。
   - 多核切分与 `ConcatD` / `ConfusionTransposeD` `ROUTE_LINEAR_COPY` 同构：`MIN_BYTES_PER_CORE = 16KB`，按 32B 对齐切核；双槽 `TBuf` Ping-Pong + `HardEvent::MTE2_MTE3` / `MTE3_MTE2`（主体 `DataCopy`，非对齐尾块 `DataCopyPad`）。
3. **`ROUTE_LAST_DIM_CONTIGUOUS (2)`（如官方首测点 `case.json`）**：
   - 物理视图：折叠后末轴切片连续（$s^*_{R^*-1} = 1$），设 `yRowBytes = yShape*[R*-1] * elemBytes`，`dyRowBytes = dyShape*[R*-1] * elemBytes`，外层总行数为 `yOuterRows`（对应 `dy` 的外层行数为 `dyOuterRows`）。
   - **多核切分（按 `y` 空间所有权切分，消除 `SyncAll`）**：
     - **情形 A（外层多行，`yOuterRows >= 2`）**：
       - 若 `yRowBytes % 32 == 0`：每行天然 32B 对齐，直接按 `yOuterRows` 均分给 `usedCores`（受 `MIN_BYTES_PER_CORE = 16KB` 约束）！
       - 若 `yRowBytes % 32 != 0`：计算写所有权组 `ogRows = 32 / gcd(yRowBytes, 32)`，核边界强制落在 `ogRows` 的整数倍上（同 [strided-slice.md](file:///home/bright/.gemini/config/skills/ascendc-tiling-design/references/conversion/strided-slice.md) §3 ownership group 不变量），保证相邻核绝不共享同一物理 32B 块！
       - 在每个核独占的 `y` 行区间内：对不在切片外层坐标集合内的 `y` 行，批量写零（满足 `yRowBytes % 32 == 0` 且行连续时合并为大块 `DataCopy` 清零，`blockCount <= 4095`）；对命中的 `y` 行，若存在首尾未覆盖列（`b > 0` 或 `e < yLastDim`），分别补零前段 `[0, b)` 与后段 `[e, yLastDim)`，并对中段 `[b, e)` 用 `DataCopy` / `DataCopyPad` 搬运 `dy` 行！（当外层全覆盖且跨多行时，如 `case.json` 的 `[2, 4, 5, 6]` 切 `[0:2, 1:4, 0:5, 0:6]`，折叠后 `y` 仅 3 维 `[2, 4, 30]`，Core 0 处理第 0 个 `[4, 30]`：先清 `[0, 0:1, :]` 120B，再直接 `DataCopyPad` 连续搬入 `[0, 1:4, :]` 360B——**总写流量严格等于 `1.0x` `y` 大小，且零 `SyncAll`**！）。
     - **情形 B（外层行数少、`yLastDim` 极大，如 `[1, 1000000]`）**：
       - 沿末维 `yLastDim` 按 32B 对齐列块 `[colStart, colEnd)` 分配给多核，每核对自己负责列段与 `[b, e)` 的交集做 `dy` 拷贝、差集做补零，同样 **1.0x 写流量 + 零 `SyncAll`**。
4. **`ROUTE_STRIDED_UB_SCATTER (3)`（覆盖负步长、`stride > 1` 常规步长）**：
   - **核心算法（UB 零基底 Gather 散射 + 单次 32B 写出）**：
     - 参考 [`Gather`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/scatter_gather/gather.md) 在 910B3 上的原语特性（2B/4B 原生支持，**注意 910B3 不支持 1B/8B 的 `Gather`**，见下表兼容策略）：
     - 将输出 `y` 按 32B 对齐（或 `yRowBytes` ownership group）划块分配给各核。对于每个 `y` 输出分块 `yTile`（字节数 `tileOutBytes` $\le 16\text{KB}$，`outElems` 个元素）：
       - **对 2B / 4B（及 8B 拆作 `2 × uint32_t`）且满足步长条件**：
         1. 在 `inBuf` 头部 `[0, 32B)` 预置全 0 哨兵（`Duplicate` 一次）；
         2. 用 `DataCopyPad` 将当前 `yTile` 命中的连续段 `dy` 元素搬入 `inBuf[32B]`（若 `strides[last] < 0`，直接正序搬入 `dy` 段即可，无需回退地址！）；
         3. 构造（或在循环外复用）`idxBuf` (`uint32_t` 字节偏移表)：未命中切片的输出槽填 `0`（指向 `inBuf[0]` 零哨兵），命中的输出槽 `b + j * s` 填 `(32 + j_local * elemBytes)`（若 `s < 0`，自动完成逆序映射！）；
         4. 单次调用 `AscendC::Gather(outBuf, inBuf, idxBuf, 0, outElems)`（8B 转为 `uint32_t` 成对搬运；`1B` 若 UB 分块内元素数较少可由标量按 32B 拼满 `uint32_t` 字后写入或用 `Duplicate(0)` + UB 离散写）；
         5. 通过 `DataCopy`（32B 对齐）或 `DataCopyPad` 将 `outBuf` 一次性写回 `y` GM！
     - **性能与安全收益**：消除逐元素写 GM 的 `DataCopyPad` 灾难与 32B 覆写风险，消除核间 `SyncAll`，完美兼容负步长与小步长！
5. **`ROUTE_SPARSE_CLEAR_SCATTER (4)`（极稀疏大步长安全兜底）**：
   - 触发条件：`N_out > 8 * N_dy` 且 `strides` 极大（例如 `[100, 100, 100]` 按 `strides=[50, 50, 50]` 仅取 8 个点），走 UB 散射会读取/重构大量全 0 块不划算。
   - **安全实现**：按 `y` 的 32B 对齐段分核清零；清零完成后，每核遍历落在本核 `[yStartByte, yEndByte)` 区间内的 `dy` 坐标（或对共享 32B 块归属同一 owner 核）：在 UB 的 32B 对齐临时槽按字节偏移补入对应 `dy` 值（若块内多个 `dy` 元素则一并填入），再写回该 32B 块。**仍无需 `SyncAll` 且严守 32B 单 owner 写不变量**！
   - （注：若遇到极端超大 `N_dy` 且全维度大跨步散射，在 Gate 1 确认是否需要保留基于 `BATCH_MODE` 的 `Clear + SyncAll + Scatter` 备选）。

### 4.4 `MIN_BYTES_PER_CORE` 与 `blockCount <= 4095` 防护

- **小 Shape 防空转**：`MIN_BYTES_PER_CORE = 16384`（16 KB）。当有效工作字节 `< 16 KB`（如 `case.json` 为 960B）时强制 `usedCores = 1`，避免 40 核启动与调度开销淹没计算时间。
- **4095 硬件限制双保险**：所有多 block `DataCopyPad` 的 `blockCount` 在 Host 批计算与 Kernel 内循环均显式 `min(remRows, 4095U)` 钳制。

---

## 五、UB 容量预算与安全同步机制 (UB Budgeting & Sync)

### 5.1 运行时 UB 预算

Host 侧通过 `GetCoreMemSize(CoreMemType::UB, ubSize)` 获取单核 UB 容量（910B3 为 `196,608 B`），预留安全余量 `RESERVED_UB = 16,384 B`（16 KB，覆盖堆栈、标量参数区与 `ParamRead` 256B 缓冲）：
$$\text{ubBudget} = \text{ubSize} - 16384 \quad (\text{910B3 上为 } 180,224\text{ B} \approx 176\text{ KB})$$

| 路由 | UB 缓冲区分配方案 | 单槽上限与总占用 | 同步原语 |
| :--- | :--- | :--- | :--- |
| **Route 0 (`EMPTY_CLEAR`)** | `TBuf<VECCALC> zeroBuf_` | `tileBytes <= 64 KB`（32B 对齐） | 循环前一次 `Duplicate(0)` + `SetFlag/WaitFlag<V_MTE3>`；循环内零同步 |
| **Route 1 (`CONTIGUOUS_COPY`)** | 双槽 `TBuf` Ping-Pong (`buf0`, `buf1`) | `slotBytes = FloorAlign(min(ubBudget/2, 65536), 32)` ($\le 64\text{KB} \times 2 = 128\text{KB}$) | 显式 `HardEvent::MTE2_MTE3` 与 `MTE3_MTE2`（每槽独立 `event_t`） |
| **Route 2 (`LAST_DIM_CONTIGUOUS`)** | 双槽 `TBuf` Ping-Pong + `zeroBuf_` (16KB) + `paramBuf_` (256B) | `2 * 64KB + 16KB + 256B = 144.25KB <= 176KB` | `zeroBuf_` 循环前 `V_MTE3` 一次；搬运槽 `MTE2_MTE3` / `MTE3_MTE2` |
| **Route 3 (`STRIDED_UB_SCATTER`)** | `inQue_(VECIN,2)` (`16KB×2`) + `outQue_(VECOUT,2)` (`16KB×2`) + `idxBuf_` (`32KB`) + `paramBuf_` (`256B`) | `32 + 32 + 32 + 0.25 \approx 96.25\text{KB} \le 176\text{KB}$（`inSlot <= 64KB` 保证 `Gather` 偏移安全） | `TQue` `EnQue/DeQue` 驱动 `MTE2→V→MTE3` 三级流水；1B 路径用 `TBuf`+`MTE2_V`/`V_MTE3` |
| **Route 4 (`SPARSE_CLEAR_SCATTER`)** | `zeroBuf_` (`64KB`) + `dyBuf_` (`16KB`) + `scratch32B_` (`1KB`) + `paramBuf_` (`256B`) | $\approx 81.25\text{KB} \le 176\text{KB}$ | `Duplicate` + `V_MTE3`；读 `dy` `MTE2_S`/`MTE2_MTE3`；`MTE3_MTE2` |

### 5.2 同步与安全红线复核

1. **严禁 `TQueBind`**：所有双缓冲路由要么采用独立 `TQue<VECIN, 2>` + `TQue<VECOUT, 2>`，要么采用 `TBuf` + 精确 `HardEvent`（参考 `ConcatD` Round 1/4 实证）。
2. **严禁 `PipeBarrier<PIPE_ALL>`**：禁止使用全局屏障阻断并行流水。
3. **UB 32B 地址对齐**：所有 `TBuf` 基址及偏移切片（如 `buf[slotOffset]`、`inBuf[32]`、`idxBuf`）均严格为 32 的倍数；`Gather` 的 `dst`/`src`/`srcOffset` 均从 32B 对齐地址传入。
4. **Device 读取 GM 切片参数安全**：`paramBuf_`（256B）通过 `DataCopyPad` 从 `shape/begin/end/strides` GM 搬入 UB，再经 `SetFlag/WaitFlag<MTE2_S>` 后由 Scalar 从 UB 读取，彻底规避 Scalar D-Cache 脏数据或对齐问题。

---

## 六、`TilingData` 字段、`TilingKey` 设计与 CANNJudge 7 文件改造清单

### 6.1 `StridedSliceGradTilingData` 结构体设计

文件：[`strided_slice_grad_tiling_data.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/op_kernel/strided_slice_grad_tiling_data.h)

```cpp
#ifndef _STRIDEDSLICEGRAD_TILING_DATA_H_
#define _STRIDEDSLICEGRAD_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t MAX_SSG_DIMS = 8;
constexpr uint32_t MAX_SSG_SPEC_LEN = 16;

enum StridedSliceGradRouteMode : uint32_t {
    ROUTE_EMPTY_CLEAR = 0,         // N_dy == 0 (输出全零) 或 N_out == 0 (空返回)
    ROUTE_CONTIGUOUS_COPY = 1,     // 满覆盖恒等拷贝 (免背景清零)
    ROUTE_LAST_DIM_CONTIGUOUS = 2, // 末维 stride==1 批量行搬运 + 缺口补零
    ROUTE_STRIDED_UB_SCATTER = 3,  // 末维 stride!=1 (含负步长/逆序) UB 零基底 Gather/散射
    ROUTE_SPARSE_CLEAR_SCATTER = 4 // 极稀疏高维大步长兜底
};

struct StridedSliceGradTilingData {
    uint32_t routeMode = 0;        // 仅当 hasHostParams==1 时生效；否则 Kernel Init() 自推导
    uint32_t elemBytes = 4;        // dy/y 元素字节数: 1, 2, 4, 8
    uint32_t indexBytes = 4;       // shape/begin/end/strides 元素字节数: 4 (int32) 或 8 (int64)
    uint32_t hasHostParams = 0;    // 1: Host 已获取 Const shape/begin/end/strides; 0: Device 从 GM 读取
    uint32_t origRank = 0;         // 原始 shape 长度 (0..8)
    uint32_t specLen = 0;          // begin/end/strides 长度 (0..16)
    uint32_t effRank = 0;          // 折叠后等价秩 R* (1..8, hasHostParams==1 时有效)
    uint32_t usedCores = 1;        // 实际调度 AIV 核数

    uint64_t totalOutElems = 0;    // 输出 y 总元素数 N_out
    uint64_t totalDyElems = 0;     // 输入 dy 总元素数 N_dy
    uint64_t ubBudgetBytes = 0;    // 运行时 UB - 16KB 保留区
    uint64_t tileBytes = 0;        // 单槽 UB 切分字节上限

    uint64_t beginMask = 0;
    uint64_t endMask = 0;
    uint64_t ellipsisMask = 0;
    uint64_t newAxisMask = 0;
    uint64_t shrinkAxisMask = 0;

    int64_t yShape[MAX_SSG_DIMS] = {0};     // TilingContext 输出 shape (始终已知)
    int64_t dyShape[MAX_SSG_DIMS] = {0};    // TilingContext 输入 dy shape (始终已知)
    int64_t normBegin[MAX_SSG_DIMS] = {0};  // hasHostParams==1 时为折叠后规范化 begin
    int64_t normEnd[MAX_SSG_DIMS] = {0};    // hasHostParams==1 时为折叠后规范化 end
    int64_t normStrides[MAX_SSG_DIMS] = {0};// hasHostParams==1 时为折叠后规范化 strides
};
#endif
```

### 6.2 `TilingKey` 位宽模板分发设计

文件：[`strided_slice_grad_tiling_key.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/op_kernel/strided_slice_grad_tiling_key.h)

| `schMode` (`TilingKey`) | 字节宽度 `elemBytes` | Kernel 模板参数 `T` | 覆盖 `dy` / `y` 数据类型 |
| :---: | :---: | :---: | :--- |
| `0` | `1 B` | `uint8_t` | `DT_INT8`, `DT_UINT8`（及 `DT_BOOL`） |
| `1` | `2 B` | `uint16_t` | `DT_FLOAT16`, `DT_BF16`, `DT_INT16`, `DT_UINT16` |
| `2` | `4 B` | `uint32_t` | `DT_FLOAT`, `DT_INT32`, `DT_UINT32`（及 `DT_COMPLEX32`） |
| `3` | `8 B` | `uint64_t` | `DT_INT64`, `DT_UINT64`（及 `DT_DOUBLE`, `DT_COMPLEX64`） |

> 注：`schMode` 扩展为 2-bit 列表 `0, 1, 2, 3`（使用 `ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3)`）；后续 Phase 3 性能调优如发现通用路挤占快路径 I-Cache，可再按 `(fastClearCopy, width)` 拆细。

### 6.3 CANNJudge 7 核心文件改造清单

| # | 文件路径（相对 `StridedSliceGrad/code/`） | 改造核心内容 |
| :---: | :--- | :--- |
| 1 | `op_host/strided_slice_grad_def.cpp` | 保持前 4 输入为 `REQUIRED` Tensor（**不加 `ValueDepend`**，保护 `aclTensor*` C API）；补全 `(INT32/INT64) × 全量 dy dtype` 组合；保留 `ascend910b` 配置。 |
| 2 | `op_host/strided_slice_grad_infershape.cpp` | 注册 `.InputsDataDependency({0})`；若 `shape` Tensor 可读则读取其元素值写入 `output_shape`（支持标量/0 维）；否则按 `shape_shape` 秩与 mask 执行动态推导，修复当前错误拷贝 `InputShape(0)` 的骨架缺陷。 |
| 3 | `op_host/strided_slice_grad_tiling.cpp` | 运行时读取 `GetCoreNumAiv()` 与 `GetCoreMemSize(UB)`；收集 `yShape`/`dyShape`/5 个 mask/dtype；若 `GetInputTensor(0..3)` 有 Host 常量则执行规范化+折轴并设定精确 `routeMode`，否则设 `hasHostParams=0` 并按 `N_out`/`N_dy`/`MIN_BYTES_PER_CORE=16KB` 计算 `usedCores` 与 `ubBudgetBytes`；设置 4 位宽 `TilingKey` (`0..3`)。 |
| 4 | `op_kernel/strided_slice_grad_tiling_data.h` | 更新为 §6.1 定义的 `StridedSliceGradTilingData` 与 `StridedSliceGradRouteMode`。 |
| 5 | `op_kernel/strided_slice_grad_tiling_key.h` | 将 `schMode` 从 `0, 1` 扩展为 `0, 1, 2, 3`（2-bit 模板参数）。 |
| 6 | `op_kernel/strided_slice_grad.cpp` | 绑定 4 个 `schMode` 到 `StridedSliceGrad<uint8_t/uint16_t/uint32_t/uint64_t>`；保持 8 参数入口 `(shape, begin, end, strides, dy, y, workspace, tiling)`。 |
| 7 | `op_kernel/strided_slice_grad.h` | 实现 Device 侧 GM 参数安全读取（`DataCopyPad` $\rightarrow$ `paramBuf_`）+ 5-Mask 规范化与轴折叠 + `switch(routeMode)` 5 路真实分发（`EmptyClear`、`ContiguousCopy`、`LastDimContiguous`、`StridedUbScatter`、`SparseClearScatter`），严守无 `TQueBind`、无 `PIPE_ALL`、32B 写所有权与 `blockCount <= 4095`。 |

---

## 七、泛化自测用例矩阵与 Gate 1 待拍板决策点

### 7.1 泛化自测用例矩阵（预计 20+ 用例，覆盖功能/边界/精度/性能）

| 类别 | 用例特征（示例） | 覆盖目的 | 期望路由 |
| :--- | :--- | :--- | :--- |
| **基准回归** | `shape=[2,4,5,6], begin=[0,1,0,0], end=[2,4,5,6], strides=[1,1,1,1]`, fp32+int32 | `samples/case.json` 首战对齐，校验缺口补零 | `ROUTE_LAST_DIM_CONTIGUOUS` |
| **满覆盖拷贝** | `[32,64,128]` 全切 (`begin_mask=7, end_mask=7, strides=[1,1,1]`), fp16 | 验证免清零直通优化 | `ROUTE_CONTIGUOUS_COPY` |
| **Mask 组合** | `ellipsis_mask=2` (`[2, ..., 3]`), `new_axis_mask=4`, `shrink_axis_mask=1` (含负下标) | 校验 5-Mask 规范化与秩变换等价性 | `ROUTE_LAST_DIM_CONTIGUOUS` |
| **负步长全逆序** | `[1024]` / `[16, 128]`, `strides=[-1]`, `bm=1, em=1`, fp16/bf16 | 校验负步长 `end=-1` 闭边界与全逆序 | `ROUTE_STRIDED_UB_SCATTER` |
| **负步长开区间** | `[16, 64]`, `begin=[15, 63], end=[0, 0], strides=[-1, -2]`, fp32 | 验证 `y[:, 0]` 留零及 `stride=-2` 散射 | `ROUTE_STRIDED_UB_SCATTER` |
| **正步长跨步** | `[64, 100]`, `strides=[2, 3]`, `begin=[1, 2], end=[60, 97]`, fp16/int32 | 非对齐 UB 零基底 Gather + 32B 写出 | `ROUTE_STRIDED_UB_SCATTER` |
| **非 32B 尾块** | `[17, 7]` / `[5, 3]`, `strides=[1, 1]`, int8 / uint8 / bf16 / int64 | 验证 1B/2B/8B 跨行写所有权分组 (`ogRows`) | `ROUTE_LAST_DIM_CONTIGUOUS` |
| **4095 钳制** | `[10000, 7]`, `begin=[0, 1], end=[10000, 6], strides=[1, 1]`, fp32 | 触发 `blockCount > 4095` 分批搬运保护 | `ROUTE_LAST_DIM_CONTIGUOUS` |
| **极稀疏兜底** | `shape=[128, 128, 128]`, `strides=[64, 64, 64]`, `dy=[2, 2, 2]`, fp32 | 验证大跨度稀疏散射与全零背景 | `ROUTE_SPARSE_CLEAR_SCATTER` |
| **空切片与零维** | `begin==end`; `shape=[0, 5]`; `shape=[3, 0, 4]`; 0D 标量 `shape=[]` | 验证空张量不越界、空切片全清零 | `ROUTE_EMPTY_CLEAR` / `CONTIGUOUS` |
| **全 dtype 矩阵** | 11 种（或 14 种）`dy` dtype × (`int32` / `int64` 索引) | 核验 `schMode = 0/1/2/3` 全部实例化正确性 | 全覆盖 |
| **性能压测点** | `8MB` 连续拷贝、`8MB` 末维切片、`4MB` `stride=-1`/`stride=2`、`16MB` 大张量 | `msprof op` 采集 HBM 带宽与多核均衡 | Routes 1 / 2 / 3 |

### 7.2 Gate 1 待人类主控拍板决策点

1. **决策点 1（`op_host/strided_slice_grad_def.cpp` 契约扩展范围）**：
   - 保持不加 `ValueDepend`（保护 `aclTensor*` 调用 ABI，已实证必须如此）；
   - 将 `dy`/`y` 数据类型扩展为 **11 种基础类型**（`FP16, FP32, BF16, INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64`）与 `shape/begin/end/strides` 的 `{INT32, INT64}` 组合；是否同步加入 `DT_BOOL`、`DT_DOUBLE`、`DT_COMPLEX32`、`DT_COMPLEX64`（共 14/15 种，8B/4B/1B 按位搬运均可无缝兼容），请拍板？
2. **决策点 2（极稀疏高维散射 Route 4 的实现策略）**：
   - 对于 `N_out >> N_dy` 且多维大跨步的极稀疏场景，**推荐 (首选)** 采用“按 `y` 32B 对齐区间分核清零 + 同核直接对落入本区间的 `dy` 元素写回”（**完全避免核间 `SyncAll()`**，彻底杜绝 CANNJudge 多流死锁风险）；若 `N_dy` 也较大则直接走 `ROUTE_STRIDED_UB_SCATTER`。是否同意全程采用 **无 `SyncAll` 的 32B 所有权分区架构**？
3. **决策点 3（`ROUTE_STRIDED_UB_SCATTER` 对 1B/8B 的 UB 散射策略）**：
   - 910B3 `AscendC::Gather` 原生仅支持 2B 与 4B；对于 `2B/4B` 走硬件 `Gather` 零基底合成，对于 `8B` 拆为两个 `uint32_t` 走 `Gather`（或 UB 标量填充），对于 `1B`（`int8`/`uint8`）在 UB 对齐缓冲内按 `uint32_t` 拼块或标量散射到已 `Duplicate(0)` 的 UB 块后再 `DataCopy`/`DataCopyPad` 写回 GM，是否同意？
4. **决策点 4（`MIN_BYTES_PER_CORE = 16KB` 初始阈值）**：
   - Phase 2 首版采用 `MIN_BYTES_PER_CORE = 16384`（16 KB，来自 `ConcatD` 910B3 实测最优基线），待 Phase 3 上 CANNLab 910B3 采集 `msprof op` 后再针对各路由微调，是否同意？
