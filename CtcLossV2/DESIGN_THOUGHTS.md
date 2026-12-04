# CtcLossV2 算子前置深度解构与架构设计思考 (DESIGN_THOUGHTS.md)

> **算子名称**：`CtcLossV2`  
> **目标硬件**：Ascend 910B3 (`DAV_2201` / `dav-c220`, SIMD-Membase, UB 192 KB, CANN 9.0.0)  
> **设计阶段**：`[Stage: Design]`（Gate 1 待确认基线，**严禁在本阶段修改 `CtcLossV2/code/` 下的任何源码或配置文件**）  
> **架构师**：`des-ctcloss2`

---

## 一、算子规格与接口契约 (Spec Analysis & InferShape Fix)

根据工程骨架 [`ctc_loss_v2_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/op_host/ctc_loss_v2_def.cpp)、[`case.json`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/samples/case.json)、[`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/samples/reference.py) 及 [`test_aclnn_ctc_loss_v2.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/examples/test_aclnn_ctc_loss_v2.cpp)：

### 1.1 输入 / 输出与属性契约

| 通道名 | 类型 | 必选性 | 格式与连续性 | 形状 (Shape) | 当前 `*_def.cpp` dtype | 语义说明 |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `log_probs` | Input 0 | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | `[T, N, C]`（可选兼容 2D `[T, C]` 视为 `N=1`） | `DT_FLOAT`（待 Gate 1 确认是否扩展 `DT_FLOAT16`/`DT_BF16`） | 对数概率矩阵，$T$ 为最大输入时间步，$N$ 为 batch，$C$ 为类别数（含 `blank`） |
| `targets` | Input 1 | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | 2D `[N, S]` 或 1D `[sum(target_lengths)]` | `DT_INT32`, `DT_INT64` | 目标标签序列；2D 时 $S \ge \max(\text{target\_lengths})$，1D 时按样本拼接无填充 |
| `input_lengths` | Input 2 | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | 1D `[N]` | `DT_INT32`, `DT_INT64` | 各样本有效输入步长 $T_n \in [0, T]$ |
| `target_lengths` | Input 3 | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | 1D `[N]` | `DT_INT32`, `DT_INT64` | 各样本目标序列长度 $L_n \ge 0$（2D `targets` 时 $L_n \le S$） |
| `neg_log_likelihood` | Output 0 | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | `[N]`（2D `log_probs` 时 `[]`） | 与 `log_probs` 一致 | 每样本负对数似然损失 $-\ln p(l_n \mid x_n)$ |
| `log_alpha` | Output 1 | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | **`[N, T, 2 * s_max + 1]`** | 与 `log_probs` 一致 | 前向 DP 状态对数概率，其中 $s_{\max} = \max_n(L_n)$ |

**属性定义（均为 `OPTIONAL`）**：
- `blank` (`Int`, 默认 `0`)：空白标签索引，合法范围 $0 \le \text{blank} < C$。
- `reduction` (`String`, 默认 `"mean"`)：**仅作接口对齐，Kernel 与 `InferShape` 均不执行批间归约**。`reference.py`（910B `ops_legacy/dynamic/ctc_loss_v2.py` 实测）及 `ops-nn` `CTCLossV2`/`CTCLossV3` 均固定输出逐样本 `[N]` 的 `neg_log_likelihood`（外层框架另行归约）。
- `zero_infinity` (`Bool`, 默认 `false`)：为 `true` 时，将 `+inf` 的损失值归零（不影响 `log_alpha` 与 `NaN`）。

### 1.2 骨架工程 4 处关键差异与缺陷诊断

1. **dtype 注册范围与模板骨架不一致**：
   - 现状：[`ctc_loss_v2_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/op_host/ctc_loss_v2_def.cpp#L12-L47) 仅注册了 2 组 dtype：`{DT_FLOAT, DT_FLOAT} × {DT_INT32, DT_INT64}`；而 [`ctc_loss_v2_tiling.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/op_host/ctc_loss_v2_tiling.cpp#L82) 与 [`ctc_loss_v2.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/op_kernel/ctc_loss_v2.cpp#L20) 骨架均包含 `DT_FLOAT16` / `DT_BF16`，且 `ops-nn` 权威定义（[`ctc_loss_v2_def.cpp`](file:///home/bright/win_office/Ascend%20workspace/ascend算子库/ops-nn-master/loss/ctc_loss_v2/op_host/ctc_loss_v2_def.cpp#L20-L29) 与 [`ctc_loss_v3_def.cpp`](file:///home/bright/win_office/Ascend%20workspace/ascend算子库/ops-nn-master/loss/ctc_loss_v3/op_host/ctc_loss_v3_def.cpp#L22-L57)）均为 `{DT_FLOAT, DT_FLOAT16, DT_BF16} × {DT_INT32, DT_INT64}` 共 **6 组**。
   - 对策：需在 Gate 1 拍板是否将 `*_def.cpp` 扩充至 6 组（建议扩充，并统一在 Kernel 侧执行 **FP16/BF16 $\rightarrow$ FP32 计算保护**）。
2. **`log_alpha` 末维对齐与否的关键核对**：
   - `ops-nn` 旧版 A2/A3 文档曾标注 `[N, T, align8(2*s_max + 1)]`，但赛题 [`case.json`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/samples/case.json#L126-L130)（$N=1, T=10, s_{\max}=8$）明确要求 `log_alpha` 形状为 **`[1, 10, 17]`**（`680` 字节 = $1 \times 10 \times (2\times 8 + 1) \times 4\text{B}$），[`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/samples/reference.py#L103-L109) 同样以 $U = 2 \cdot s_{\max} + 1$ 作为输出逻辑形状，**绝不能输出 `align8` 后的 `24`**。
3. **`ValueDepend` 与 `aclnn` 设备侧张量访问陷阱**：
   - 当前 [`ctc_loss_v2_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/op_host/ctc_loss_v2_def.cpp#L24-L35) 未给 `input_lengths` / `target_lengths` 声明 `.ValueDepend(OPTIONAL)`。
   - 在 `aclnn` 单算子调用（见 [`test_aclnn_ctc_loss_v2.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/examples/test_aclnn_ctc_loss_v2.cpp#L15-L16)）中，`input_lengths` 与 `target_lengths` 驻留在 Device HBM，Host Tiling 期间 `GetInputTensor(3)->GetData()` 可能为 `nullptr`！
   - **架构铁律**：Host Tiling 优先从输出张量 `log_alpha` 的已知第 2 维 $U = \text{logAlphaShape.GetDim}(2)$ 反推 $s_{\max\_upper} = (U - 1) / 2$；仅当 `target_lengths` 确认为 Host 可读 ConstTensor 时再读取并交叉校验；Kernel 侧则**永远从 Device GM 读取实际 `input_lengths[n]` 与 `target_lengths[n]`**，彻底杜绝空指针失败。
4. **`InferShape` 占位符完全错误**：
   - [`ctc_loss_v2_infershape.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/op_host/ctc_loss_v2_infershape.cpp#L13-L33) 当前仅把输入形状原样拷贝给输出，必须全面重写并补全 `InferDataType`。

### 1.3 `InferShape` 与 `InferDataType` 修正规范

1. **校验规则**（任一失败返回 `ge::GRAPH_FAILED`）：
   - `log_probs`：非 `UnknownRank` 时秩必须为 `3`（或可选支持 `2`），`C > 0`、`T > 0`、`N > 0`（静态维时）。
   - `targets`：秩必须为 `1` 或 `2`；为 `2` 时第 0 维等于 $N$。
   - `input_lengths` / `target_lengths`：秩必须为 `1`，长度等于 $N$。
   - `blank`：$\text{blank} \ge 0$，且当 $C > 0$ 时 $\text{blank} < C$。
   - 当 `target_lengths` 为 Host 可读 ConstTensor 且值非负时：
     - 若 `targets` 为 1D，且 `targets.GetShapeSize() >= 0`，校验 `targets.GetShapeSize() == sum(target_lengths)`；
     - 若 `targets` 为 2D `[N, S]` 且 `S >= 0`，校验 $\max_n(L_n) \le S$。
2. **输出形状推导**：
   - `neg_log_likelihood`：3D `log_probs` 时为 `[N]`（2D 时为 `[]` 标量）。
   - `log_alpha`：
     - `dim[0] = N`, `dim[1] = T`；
     - 若 `target_lengths` 为 ConstTensor（含 `.ValueDepend(OPTIONAL)` + `InputsDataDependency({3})`），计算 $s_{\max} = \max_n(L_n)$，置 **`dim[2] = 2 * s_max + 1`**；
     - 若 `target_lengths` 为运行时动态张量（非 Const），置 `dim[2] = -1`（待运行时由外层指定）。
3. **数据类型推导 (`InferDataType`)**：
   - `neg_log_likelihood` 与 `log_alpha` 的数据类型均继承 `log_probs` 的 `DataType`。

---

## 二、数学语义与边界条件 (Mathematical Semantics & Edge Cases)

### 2.1 扩展序列与状态转移方程

对第 $n$ 个样本（$0 \le n < N$），设有效输入步数 $T_n = \text{input\_lengths}[n]$，目标序列长度 $L_n = \text{target\_lengths}[n]$，记 $\text{lp}[t, c] = \text{log\_probs}[t, n, c]$。

构造长度为 $2 L_n + 1$ 的扩展序列 $l'$：
$$l'_s = \begin{cases} \text{blank}, & s \bmod 2 == 0 \\ \text{targets}_n[s / 2], & s \bmod 2 == 1 \end{cases}, \quad 0 \le s < 2 L_n + 1$$

> **负数标签边界（对齐 `reference.py`）**：当 $\text{targets}_n[k] < 0$ 时，$t=0$ 取 `lp[0, blank]`，$t \ge 1$ 取 `lp[t, 0]`（[`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/samples/reference.py#L127-L148)）。合法 CTC 标签均满足 $0 \le \text{target} < C$，此保护可避免非法负索引越界读 GM。注意 [`case.json`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/samples/case.json#L47-L50) 中 `targets` 取值范围 `[0, 4)` 已包含 `blank=0`（如 `[3, 0, 3, 0, 3, 3, 3, 2]`），因此**绝对禁止假设 `targets` 不含 `blank`**，必须直接比较相邻原始标签 `targets_n[s/2] != targets_n[s/2 - 1]` 判定跳步，而不可像 `CTCLossV3` 那样将偶数位硬编码比较！

**前向对数概率递推**：
- **初值 ($t = 0$, 当 $T_n > 0$)**：
  $$\alpha_0(0) = \text{lp}[0, \text{blank}], \quad \alpha_0(1) = \begin{cases} \text{lp}[0, l'_1], & L_n > 0 \\ -\infty, & L_n == 0 \end{cases}, \quad \alpha_0(s) = -\infty \ (s \ge 2)$$
- **递推 ($1 \le t < T_n$)**：
  $$\alpha_t(s) = \text{logadd3}\big(\alpha_{t-1}(s),\ \alpha_{t-1}(s - 1),\ \text{canSkip}(s) ? \alpha_{t-1}(s - 2) : -\infty\big) + \text{lp}[t, l'_s]$$
  其中边界 $\alpha_{t-1}(-1) = \alpha_{t-1}(-2) = -\infty$，且三路跳步条件为：
  $$\text{canSkip}(s) \iff \big(s \ge 2\big) \land \big(s \bmod 2 == 1\big) \land \big(\text{targets}_n[s/2] \neq \text{targets}_n[s/2 - 1]\big)$$

### 2.2 数值稳定性：`logadd` 与全 $-\infty$ 保护

三路对数求和 $\text{logadd3}(l_1, l_2, l_3)$ 采用最大值缩放：
$$m = \max(l_1, l_2, l_3)$$
- **关键保护**：若 $m == -\infty$，直接输出 $-\infty$（避免 $(-\infty) - (-\infty) = \text{NaN}$ 污染后续状态）。
- 否则：
  $$\text{logadd3}(l_1, l_2, l_3) = m + \ln\big(\exp(l_1 - m) + \exp(l_2 - m) + \exp(l_3 - m)\big)$$
（同理适用于尾部两状态归约 $\text{logadd2}(a, b)$。）

### 2.3 与 910B 内置 `ops_legacy` 的关键语义对齐：`[start(t), end(t))` 剪枝窗口

对比标准全窗口 DP（如 PyTorch / `CTCLossV3`）与赛题 [`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/samples/reference.py#L9-L61)（对 910B 预编译 TIK `ops_legacy/dynamic/ctc_loss_v2.py` 的逐位复刻）：

- **实证现象**：在 `case.json`（$T_n=10, L_n=8, \text{repeats}=2$）上，`reference.py` 在时间步 $t \in [1, 9]$ 仅更新可达状态窗口 $[start(t), end(t))$，**窗口外的状态保持 $-\infty$**（例如 $t=1$ 仅 $s=3$ 有限，$s=0,1,2$ 均为 $-\infty$）。若采用无窗口全状态 DP，$s < start(t)$ 会得到有限值，导致 `log_alpha` 与 `case.json` 黄金输出大面积不匹配！
- **窗口推进公式（$\text{count\_trace}$）**：
  1. 统计相邻重复数 $\text{repeats} = \sum_{i=1}^{L_n - 1} \mathbb{I}(\text{targets}_n[i-1] == \text{targets}_n[i])$，同步构造推进增量数组 `s_inc` 与 `e_inc`（长度上界 $2 L_n + 1$）：
     - 初始化 `s_inc[0] = 1`, `idx = 1`；
     - 对 $i = 1 \dots L_n - 1$：若 $\text{targets}_n[i-1] == \text{targets}_n[i]$，则 `s_inc[idx]=1, e_inc[idx-1]=1, s_inc[idx+1]=1, e_inc[idx]=1, idx += 2`；否则 `s_inc[idx]=2, e_inc[idx-1]=2, idx += 1`；
     - 末尾 `e_inc[idx - 1] = 1`（`L_n == 0` 时仅 `s_inc[0]=1, e_inc[0]=1`）。
  2. 初始化 $\text{start} = (\text{repeats} < T_n - L_n) ? 0 : 1$，$\text{end} = 2$。
  3. 对每个 $t \in [1, T_n)$：
     - `remain = L_n + repeats - T_n + t`；若 `remain >= 0` 则 `start += s_inc[remain]`；
     - 若 `t <= L_n + repeats` 则 `end += e_inc[t - 1]`；
     - 有效更新区间为 $[start, end) \cap [0, 2 L_n + 1)$，区间外强置 $-\infty$。
- **工程实现友好性**：向量流水线仍可按 64 对齐长度做无分支 `logadd3`，每步仅需一条 `Select` 配合窗口掩码 $[start(t), end(t))$ 将窗口外置为 $-\infty$，既保住 SIMD 向量吞吐，又与 910B `ops_legacy` 逐位对齐。
- **`N > 1` `log_alpha` 布局修正**：[`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/samples/reference.py#L15-L20) 指出 910B 旧版 TIK 实现在 `N > 1` 时误用 `n * T * align8(U)` 作批基址导致内存越界写飞。本设计**严格按声明形状 `[N, T, U]`（其中 $U = 2 \cdot s_{\max} + 1$）使用精确批步长 `T * U` 写入 `log_alpha`**，杜绝越界写入与 `mssanitizer` 报错。

### 2.4 `targets` 1D 前缀偏移与边界条件汇总

1. **`targets` 1D 变长前缀和**：
   - 当 `targets` 为 1D 时，第 $n$ 个样本偏移为 $\text{offset}_n = \sum_{k=0}^{n-1} L_k$。
   - **零 Workspace 分块扫描策略**：无论 $N$ 多大（即使 $N > 8180$），每个核在进入样本循环前分块（每次最多读 4096 个 `target_lengths`，即 $\le 32\text{ KB}$）扫描 $[0, \text{startBatch})$ 累加前缀偏移 `curTargetOffset`，随后在本地样本循环中增量推进 `curTargetOffset += L_n`。既无 `N <= 1500` 的 UB 硬限，也不占用任何 Workspace 与 `SyncAll`！
2. **`zero_infinity` 与不可达/空长度边界**：
   - 尾部损失计算：$a = \alpha_{T_n-1}(2 L_n)$，$b = (L_n > 0) ? \alpha_{T_n-1}(2 L_n - 1) : -\infty$，$\text{loss}_n = -\text{logadd2}(a, b)$。
   - 当 `zero_infinity == true` 且 $\text{loss}_n == +\infty$（包含 $T_n < L_n$、$L_n \le T_n < L_n + \text{repeats}$ 等不可达路径，或全路径为 $-\infty$）时，输出 `0.0f`（`NaN` 不归零）。
   - **边界表**：

| 边界场景 | `neg_log_likelihood[n]` | `log_alpha[n, :, :]` 行为 |
| :--- | :--- | :--- |
| $T_n == 0, L_n == 0$ | `0.0` | 全部填 $-\infty$（不访问 `log_probs` 与 `targets`） |
| $T_n == 0, L_n > 0$ | `zero_infinity ? 0.0 : +inf` | 全部填 $-\infty$ |
| $0 < T_n < L_n$ | `zero_infinity ? 0.0 : +inf` | 全部填 $-\infty$（不执行 DP 循环） |
| $L_n == 0, T_n > 0$ | $-\sum_{t=0}^{T_n-1} \text{lp}[t, n, \text{blank}]$（含 `zero_infinity` 检查） | 仅 $s=0$ 逐步累加 `lp[t, n, blank]`，$s \ge 1$ 与 $t \ge T_n$ 填 $-\infty$ |
| $L_n \le T_n < L_n + \text{repeats}$ | DP 末尾两状态自然为 $-\infty \implies$ `zero_infinity ? 0.0 : +inf` | 按窗口 DP 写入 $[0, T_n)$，不可达处自然为 $-\infty$ |
| $T_n < T$ 或 $L_n < s_{\max}$ | 正常按 $T_n, L_n$ 计算 | $t \in [T_n, T)$ 及 $s \in [2L_n+1, U)$ 均填 $-\infty$，不留未初始化脏值 |

3. **FP16 / BF16 $\rightarrow$ FP32 计算保护**：
   - 若开启 `DT_FLOAT16` / `DT_BF16`，所有 `log_probs` 在 UB 内先用 `Cast(..., CAST_NONE, count)` 升精到独立 `float` buffer（**禁止向更宽类型 in-place `Cast`**），全部 `Max`/`Sub`/`Exp`/`Add`/`Log` 均在 `FP32` 下完成，仅在写入 `neg_log_likelihood` 与 `log_alpha` 前按 `CAST_ROUND`（FP16）或 `CAST_RINT`（BF16）降精写回。

---

## 三、Ascend 910B3 (`DAV_2201`) 硬件架构适配与红线约束

### 3.1 目标芯片硬参数

| 参数 | Ascend 910B3 (`DAV_2201`, A2) | 运行时获取与适配策略 |
| :--- | :--- | :--- |
| 架构与指令集 | `DAV_2201` (`BUILD_MODE=c220`, `arch22`), **SIMD-Membase** | 严禁 `Simt::` / `threadIdx` / `asc_vf_call` / NDDMA / RegBase |
| AIV 物理核数 | 40（B2 为 48） | `ascendcPlatform.GetCoreNumAiv()` |
| 单核 UB 容量 | **192 KB** (`196,608 B`) | `ascendcPlatform.GetCoreMemSize(CoreMemType::UB, ubSize)`，预留 `16 KB` 系统保留区 $\implies$ `ubBudget = 180,224 B` |
| `DataCopy` 对齐 | GM/UB 地址与长度均需 **32B 对齐** | 32B = 8 个 `float` / 16 个 `half`/`bf16` |
| `DataCopyPad` | 支持任意字节 `blockLen`（`uint32_t`），`srcStride`/`dstStride` 在 `DAV_2201` 上均为 `uint32_t`（不同于 `DAV_3510` 的 `int64_t`！） | UB 端起始地址必须 32B 对齐；`blockCount <= 4095` Host 与 Kernel 双重钳制 |
| `Gather` (UB) | 910B3 原生支持 `float`/`int32_t`/`uint32_t`/`half`/`bfloat16_t`，`src` 与 `dst` 地址不可重叠且须 32B 对齐 | 用 UB 内 `Gather` 完成标签概率查表及 `alpha` 向量 `-1`/`-2` 位移，消除标量循环与 GM 往返 |

### 3.2 平台专属避坑清单（来自本地知识库与历史调优实证）

1. **禁止热路径标量 `GetValue`（`P146`）**：910B 上标量通道与向量流水线异步，在 `s` 循环内逐元素 `GetValue`/`SetValue` 会导致 Scalar Pipe 占比飙升（40%+）与流水线停顿；本设计仅在每样本准备阶段与 `t` 步边界（读 `input_lengths`/`target_lengths` 及窗口 `start/end`）使用极少量标量，状态维度 `s` 全部走向量指令（`Gather` / `Compare` / `Select` / `Sub` / `Exp` / `Add` / `Log`）。
2. **`Cast` 后跨流水线同步（`EC-81` / `OL-193`）**：V-pipe `Cast` 后写入 GM **必须使用 `PipeBarrier<PIPE_V>() + VToMTE3Sync()`**，严禁使用 `SToMTE3Sync()` 或仅用 `PipeBarrier<PIPE_V>()`（否则 FP16/BF16 输出在严苛流水分离下会读到 UB 旧数据）。
3. **跨核归约与 `SyncAll`**：因 Batch 间完全独立，各核独占互不相交的输出区间 `[n]`，**全程无需 `SyncAll`**，彻底避免跨核屏障开销。

---

## 四、分层路由策略、多核负载均衡与 Workspace 核算

### 4.1 两级分层路由 (`routeMode`)

Host 侧根据 $U_{\text{align}} = \text{CeilAlign}(2 \cdot s_{\max} + 1, 64)$ 与 UB 预算精确决策 `routeMode`，Kernel 入口通过 `switch (tilingData.routeMode)` 真实分发（不退化为单一路径）：

```text
输入维度 (T, N, C, s_max) 与运行时 ubBudget
  ├─ N == 0 或 T == 0                           ──▶ 快速退出 (usedCores = 1)
  ├─ U_align <= maxSmallSU (约 2048，可全驻 UB) ──▶ ROUTE_SMALL_S_UB_DP (0)
  │     ├─ C_align * sizeof(float) <= probCap   ──▶ 子模式：B_t 行批量 CopyIn + 单次 UB Gather
  │     └─ C_align * sizeof(float) >  probCap   ──▶ 子模式：C 维切片 Gather (L_n) + UB 交织 Gather
  └─ U_align >  maxSmallSU (超大序列长度)       ──▶ ROUTE_LARGE_S_GM_CHUNK (1)
```

#### 路由 0：`ROUTE_SMALL_S_UB_DP`（主力高吞吐路径，零 Workspace）
- **核心优势**：整个前向 DP 状态向量 `prevAlpha[0 .. U_align-1]` 与 `curAlpha[0 .. U_align-1]` **常驻 UB 乒乓切换**，彻底消除 `CTCLossV3` 每步 `t` 向 `tempAlphaGm` 写回再读回的 4 次 GM 往返！
- **无 GM 往返的 3 项 UB 向量原语**：
  1. **标签发射概率获取（1 次或 2 次 UB `Gather`）**：
     - 初始化样本时，预生成扩展状态字符字节偏移表 `stateCharByteOff[0 .. 2*L_n]`（`uint32_t`）：偶数位填 `blank * 4`，奇数位填 `tgt[s/2] * 4`。
     - 当 `C` 适配 UB（如 $C \le 8192$）：`CopyIn` 一次批量搬入 $B_t$ 个时间步的 `log_probs[t .. t+B_t-1, n, 0..C-1]` 到 `VECIN`（均摊 `MTE2` 启动延迟；如 `case.json` $T=10, C=5$ 共 200B 一次搬完全部 10 步！）。对每步 `t`，先按需升精该行到 `FP32`，再用 **1 条 `Gather(emitLogProb, logProbFp32Row, stateCharByteOff, 0, activeStates)`** 直接生成全部 $2L_n+1$ 个状态的发射对数概率，**无需 `evenMask` 拼接，无需 GM 中转**。
     - 当 $C$ 极大超出 UB 切片容量（如 $C = 200,000$）：按 `probSliceLen` 沿 `C` 切片读取 `log_probs[t, n, slice]`，仅对 $L_n$ 个奇数标签执行条件掩码 `Gather` 汇总至 `resProb[0 .. L_n]`（末槽放 `lp[t, blank]`），再用 1 条 UB `Gather` 展开为 `emitLogProb[0 .. 2*L_n]`。
  2. **无 GM 往返的状态右移 $\alpha_{t-1}(s-1)$ 与 $\alpha_{t-1}(s-2)$**：
     - 在 `prevAlpha` 缓冲末尾槽 `padIdx = U_align`（32B 对齐扩展 8 个 float）写入常数 `-INFINITY`（仅初始化 1 次）。
     - 初始化样本时预生成两条偏移表：`shift1Off[s] = (s==0 ? padIdx : s-1)*4`、`shift2Off[s] = (s<2 ? padIdx : s-2)*4`。
     - 每步 `t` 执行 `Gather(la2, prevAlpha, shift1Off, 0, activeAlign)` 与 `Gather(la3, prevAlpha, shift2Off, 0, activeAlign)`，确保 `la1`、`la2`、`la3` 起始地址均严格 32B 对齐且零 GM 访存。
  3. **窗口掩码与三路跳步合并**：
     - 样本初始化时生成静态向量掩码 `haveThreeMask[s]`（奇数且 `s >= 3` 且 `tgt[s/2] != tgt[s/2 - 1]`），每步将不符合的 `la3` 置 `-INFINITY`；
     - 用向量比较当前索引向量 `idxVec` 与标量 `start(t)`/`end(t)` 生成窗口掩码，经 `Select` 将 $[start(t), end(t))$ 之外的 `curAlpha` 置为 `-INFINITY`。
     - 将 `curAlpha[0 .. U-1]` 经 `VECOUT` 写回 `logAlphaGm[n, t, 0 .. U-1]`（`DataCopyPad` 或 32B 对齐时 `DataCopy`），同时指针/引用与 `prevAlpha` 在 UB 内原地互换进入 `t + 1`。

#### 路由 1：`ROUTE_LARGE_S_GM_CHUNK`（超长目标序列兜底路径）
- **触发条件**：$U_{\text{align}} > \text{maxSmallSU}$（例如 $s_{\max} > 1000 \sim 1500$，单个 UB 无法容纳完整两行状态及辅助掩码）。
- **分块算法**：
  - 将状态维 $[0, 2 L_n + 1)$ 按 `tileS`（64 的倍数，如 `1024`）分段；
  - Workspace 为每个工作核分配独立 Ping-Pong 行缓冲 `2 * CeilAlign(U, 8) * sizeof(float)`；
  - 对每个块 `[s0, s0 + curLen)`，利用 `DataCopyPad` 从 Workspace 读入含左侧 2-element halo 的 `prevAlpha[s0-2 .. s0+curLen-1]`（$s_0 == 0$ 时前 2 槽置 `-INFINITY`），完成向量 `logadd3` 与 `emitLogProb` 相加后写回 Workspace 下一行与 `logAlphaGm`。
  - 每次 `DataCopyPad` 严格遵守 `blockCount <= 4095` 与 UB 端 32B 对齐。

### 4.2 多核切分与变长负载均衡

1. **小张量核数遏制（参考 `ConcatD` `MIN_BYTES_PER_CORE = 16KB` 经验）**：
   - 每个样本独立计算，最大并行度受限于 `batchSize` ($N$)：
     - 当 $N == 1$（如 `case.json`）：强制 `usedCores = 1`，避免启动 39 个空核拉高调度开销。
     - 当 $N > 1$：估算总有效访问字节 $B_{\text{total}} = N \cdot T \cdot (C + U) \cdot \text{sizeof}(T_{\text{prob}})$，设定 `MIN_BYTES_PER_CORE = 16384` (16 KB)，取：
       $$\text{usedCores} = \min\Big(\text{coreNum},\ N,\ \max\big(1,\ \lfloor B_{\text{total}} / 16384 \rfloor\big)\Big)$$
2. **变长样本核间负载均衡**：
   - 不同样本的 $T_n$ 与 $L_n$ 可能差异巨大（若前一半样本短、后一半样本长，连续分块 `batch/coreNum` 会产生严重核间长尾倾斜）。
   - **策略**：Kernel 固定采用 **跨步轮询分发（Strided Round-Robin）**：
     ```cpp
     for (int64_t n = blockIdx; n < batchSize; n += usedCores) { ... }
     ```
     在零原子锁、零 `SyncAll` 与不依赖 Host 读取 `input_lengths` 的前提下，将相邻长短样本均匀打散到各核；若 `targets` 为 1D 变长，每个核在外部记录本地 `lastBatchId` 增量推进 `curTargetOffset`（跳过中间核的区间仅需累加 `target_lengths` 块，复杂度 $O(N)$ 极轻量）。

### 4.3 Workspace 大小精确核算

| 路由模式 | User Workspace 需求 | 推导公式（单位：Byte） | 典型值 ($N=8180, s_{\max}=1000$) |
| :--- | :---: | :--- | :--- |
| `ROUTE_SMALL_S_UB_DP` | **`0` B** | 无需 `tempAlphaGm`；1D `targets` 偏移由 UB 分块扫描 `target_lengths` 实时获得 | **`0` B** |
| `ROUTE_LARGE_S_GM_CHUNK` | `2 * usedCores * U_align8 * 4` B | 每核独占 2 行 `float` Ping-Pong 槽（$U_{\text{align8}} = \text{CeilAlign}(U, 8)$），与 $N$ 无关 | `2 * 40 * 2008 * 4 ≈ 642 KB`（远低于 `CTCLossV3` 按 `N` 分配的 `~197 MB`） |

（注：总 Workspace = `ascendcPlatform.GetLibApiWorkSpaceSize() + userWorkspaceSize`。）

---

## 五、UB Buffer 规划与安全同步机制

### 5.1 运行时 UB 容量预算（910B3: `192 KB - 16 KB = 180,224 B`）

在 `ROUTE_SMALL_S_UB_DP` 下，令 `U_pad = CeilAlign(U, 64)`，`L_pad = CeilAlign(s_max + 1, 64)`，`maskU = CeilAlign(U_pad / 8, 32)`。核内常驻与复用缓冲严格按 **静态总容量 $\le \text{ubBudget}$** 规划：

1. **状态 DP 核心工作区（`TBuf<TPosition::VECCALC>`）**：
   - `prevAlphaBuf` / `curAlphaBuf`：各 `(U_pad + 8) * 4B`（含尾部 `-inf` 填充槽）
   - `la2Buf` / `la3Buf` / `maxAlphaBuf` / `emitLogProbBuf`：各 `U_pad * 4B`
   - `shift1OffBuf` / `shift2OffBuf` / `stateCharOffBuf` / `idxVecBuf`：各 `U_pad * 4B`
   - 掩码类（`haveThreeMask`, `gtMask`, `neginfMask`, `winStartMask`, `winEndMask`）：共 `5 * maskU`
   - `targets` 与常量小槽（`inTargets`, `sInc`, `eInc`, `targetLengthsChunk`, `lossScalarVec`）：当 `s_max <= 1024` 时约 `4 * L_pad * 4B + 16 KB`（其中 `targetLengthsChunk` 复用 `16 KB` 分块读 `target_lengths`）。
   - **合计控制系数**：DP + 偏移/掩码区约 `10 * U_pad * 4B + 4 * L_pad * 4B + 20 KB`。
     - 当 `U_pad = 1024`（$s_{\max} \le 511$）：状态区仅 **`~69 KB`**，剩余 **`~111 KB`** 全部留给 `VECIN`（`log_probs` 多步批量 `B_t` 双缓冲）与 `VECOUT`（`log_alpha` 双缓冲）！
     - 当 `U_pad = 2048`（$s_{\max} \le 1023$）：状态区约 **`~118 KB`**，剩余 **`~62 KB`** 仍可容纳 `B_t >= 1` 行的 `log_probs` `VECIN` 与 `VECOUT`。
     - 超出该阈值（使剩余 `VECIN + VECOUT < 16 KB` 或 `U_pad > 2048`）时，Host 自动切换至 `ROUTE_LARGE_S_GM_CHUNK`（固定 `tileS = 1024`）。
2. **IO 队列与双缓冲**：
   - `TQue<QuePosition::VECIN, 2> probInQue;`（加载 `B_t * C_align * sizeof(TProb)`，大 $C$ 时按 `probSliceLen` 切片加载）
   - `TQue<QuePosition::VECOUT, 2> alphaOutQue;`（输出 `U_align8 * sizeof(TProb)`，支持按批/按步安全写回 GM）
   - 若启用 `FP16`/`BF16`，另配独立 `logProbFp32Buf`（容量 `C_slice_align * 4B`）供 `Cast(..., CAST_NONE)`，绝不原地覆盖。

### 5.2 同步与评测机安全红线

1. **严禁 `TQueBind`**：所有搬运使用独立 `TQue<VECIN, 2>` / `TQue<VECOUT, 2>` 与 `TBuf<VECCALC>`，杜绝评测机并发挂起 TLE。
2. **严禁 `PipeBarrier<PIPE_ALL>`**：彻底禁止全局核内停顿，使用精细 `HardEvent`（`MTE2_S`、`S_MTE2`、`S_V`、`V_S`、`MTE2_V`、`V_MTE2`、`V_MTE3`、`MTE3_V`）及同流水内 `PipeBarrier<PIPE_V>()`。
3. **V $\rightarrow$ MTE3 显式同步（防 `EC-81`/`OL-193`）**：`Cast` 或任意向量指令写入 `outAlpha` / `outLoss` 后，先 `PipeBarrier<PIPE_V>()` 再通过 `alphaOutQue.EnQue/DeQue` 或显式 `VToMTE3Sync()` 触发 `DataCopyPad`（禁止用 `SToMTE3Sync()`）。
4. **32B 对齐与 `4095` 钳制**：UB 侧行步长统一按 `CeilAlign(..., 32B)` 分配；所有 2D/批量 `DataCopyPad` 的 `blockCount` 在 Host 与 Kernel 双重钳制为 `<= 4095`。

---

## 六、`TilingData`、`TilingKey` 设计与 7 文件改造清单

### 6.1 `CtcLossV2TilingData` 结构设计（全 `int64_t` 8B 对齐，兼容 UT `to_string<int64_t>`）

文件：[`ctc_loss_v2_tiling_data.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/op_kernel/ctc_loss_v2_tiling_data.h)

```cpp
#ifndef _CTCLOSSV2_TILING_DATA_H_
#define _CTCLOSSV2_TILING_DATA_H_

#include <cstdint>

enum CtcLossV2RouteMode : int64_t {
    ROUTE_SMALL_S_UB_DP = 0,
    ROUTE_LARGE_S_GM_CHUNK = 1,
};

struct CtcLossV2TilingData {
    int64_t routeMode = 0;         // 0: SMALL_S_UB_DP, 1: LARGE_S_GM_CHUNK
    int64_t usedCores = 1;         // 实际启动 AIV 核数
    int64_t batchSize = 0;         // N
    int64_t timeStep = 0;          // T (log_probs dim 0)
    int64_t numClasses = 0;        // C (log_probs dim 2)
    int64_t maxTargetLength = 0;   // s_max_upper (来自 log_alpha dim2 或 target_lengths)
    int64_t alphaLen = 0;          // U = 2 * s_max + 1 (log_alpha 输出精确末维)
    int64_t targetsDimNum = 2;     // 1 (1D 拼接) 或 2 (2D [N, S])
    int64_t targetsDimLen = 0;     // 2D 时为 S，1D 时为 targets 总长度
    int64_t blank = 0;             // blank 标签 ID
    int64_t zeroInfinity = 0;      // 0 or 1
    int64_t is2DLogProbs = 0;      // 0: [T, N, C], 1: [T, C]
    int64_t ubBudgetBytes = 0;     // 运行时获取 UB 容量扣除保留区
    int64_t tileS = 0;             // DP 状态分块上限 (SMALL_S 时为 U_align，LARGE_S 时为 chunk 长度)
    int64_t probBatchT = 1;        // 每次 CopyIn 批量搬运的时间步数 B_t (<= 4095)
    int64_t probSliceLen = 0;      // C 维单次搬运元素数 (C_align 或分片长度)
    int64_t probSliceNum = 1;      // C 维切片数
    int64_t wsPerCoreFloats = 0;   // LARGE_S 模式下每核 ping-pong 区间元素跨步 (2 * U_align8)
};

#endif
```
（共 `18 × int64_t = 144 B`，天然 8B/16B 对齐，满足 UT `tiling_case_executor.cpp` 按 `int64_t` 序列化比对。）

### 6.2 `TilingKey` 模板参数设计

文件：[`ctc_loss_v2_tiling_key.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/op_kernel/ctc_loss_v2_tiling_key.h)

采用双维度模板组合（或扁平 `schMode` 0~5 编码 `probDtype × idxDtype`）：
- `probMode`：`0 = float` (`DT_FLOAT`)，`1 = half` (`DT_FLOAT16`)，`2 = bfloat16_t` (`DT_BF16`)；
- `idxMode`：`0 = int32_t` (`DT_INT32`)，`1 = int64_t` (`DT_INT64`)。
- 若 Gate 1 决定保持 `*_def.cpp` 仅支持 `DT_FLOAT`，则仅激活 `(probMode=0, idxMode=0/1)` 2 组实例化，其余模板可保留或裁剪以控制编译时长。

### 6.3 CANNJudge 7 文件精确改造清单

| # | 文件路径（相对 `CtcLossV2/code/`） | 改造核心内容 |
| :---: | :--- | :--- |
| 1 | `op_host/ctc_loss_v2_def.cpp` | （按 Gate 1 拍板）补全 6 组 dtype 组合；为 `input_lengths`/`target_lengths` 增加 `.ValueDepend(OPTIONAL)`，保留 `blank`/`reduction`/`zero_infinity` 属性与 `ascend910b` 配置。 |
| 2 | `op_host/ctc_loss_v2_infershape.cpp` | 重写 `InferShapeCtcLossV2`：校验维度与 `blank`、1D `targets` 长度和；推导 `neg_log_likelihood=[N]`、`log_alpha=[N, T, 2*s_max+1]`（非 Const 时 `[N, T, -1]`）；实现 `InferDataType` 与 `InputsDataDependency({2, 3})`。 |
| 3 | `op_host/ctc_loss_v2_tiling.cpp` | 绑定 `TilingInputsDataDependency({2, 3})`；优先从 `log_alpha` `dim[2]` 反推 $U$ 与 $s_{\max}$（ConstTensor 时交叉校验）；运行时读取 `GetCoreNumAiv()`/`GetCoreMemSize(UB)`；完成 `routeMode` 判定、`probBatchT`/`probSliceLen` 计算、`MIN_BYTES_PER_CORE=16KB` 核数遏制、`userWorkspace` 计算与 6 路 `TilingKey` 设置。 |
| 4 | `op_kernel/ctc_loss_v2_tiling_data.h` | 更新为 §6.1 的 18 字段 `int64_t` 结构体（144 B）。 |
| 5 | `op_kernel/ctc_loss_v2_tiling_key.h` | 使用 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL` 声明 `probMode (0,1,2)` 与 `idxMode (0,1)` 组合（或 `schMode 0..5`）。 |
| 6 | `op_kernel/ctc_loss_v2.cpp` | 解码 `probMode`/`idxMode` 分发实例化 `CtcLossV2<TProb, TIdx>`（`float`/`half`/`bfloat16_t × int32_t`/`int64_t`），传入 `workspace` 与 `TPipe`。 |
| 7 | `op_kernel/ctc_loss_v2.h` | 实现 `switch (routeMode)` 双路由：`ProcessSmallSUbDp`（UB 常驻 Ping-Pong + 批量 `B_t` `CopyIn` + `Gather` 查表与位移 + `[start(t), end(t))` 掩码 + 1D 分块前缀扫描）与 `ProcessLargeSGmChunk`（分片 Workspace DP）；全路径使用 `FP32` 计算、`TQue`/`TBuf` + 精确 `HardEvent`（含 `VToMTE3Sync`）、`4095` 钳制与 `-inf` 全量初始化。 |

---

## 七、泛化自测用例矩阵与 Gate 1 待拍板决策点

### 7.1 泛化自测用例矩阵（用于 Stage: Impl 阶段本地构造与 910B3 验证）

| # | 用例名 | Shape / 参数特征 | dtype (`probs`, `idx`) | 核心验证目标 |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `case0_baseline` | `T=10, N=1, C=5, targets=[1,8], len=[10]/[8], blank=0` | `fp32, int32` | 首测点 `case.json` 逐位/1e-4 对齐，`[start, end)` 窗口剪枝 |
| 2 | `batch_multi_uneven` | `T=32, N=8, C=16, targets=[8,12], T_n/L_n` 极不均衡 | `fp32, int32` | 多核跨步负载均衡、`N > 1` `log_alpha` 精确 `T*U` 步长无越界写飞 |
| 3 | `targets_1d_concat` | `T=20, N=4, C=10, targets=[sum(L_n)]` (1D), `L_n=[3,0,5,2]` | `fp32, int64` | 1D 变长前缀和、`int64` 索引、`L_n=0` 混合 batch |
| 4 | `large_batch_n2000` | `T=8, N=2000, C=8, targets=[sum]` (1D) | `fp32, int32` | 大 batch 分块 UB 前缀扫描（突破 `N<=1500` 限制，0 Workspace） |
| 5 | `blank_nonzero_in_tgt` | `T=15, N=2, C=7, blank=6`, `targets` 含重复标签与 `blank` | `fp32, int32` | 非零 `blank`、邻近重复禁跳与非重复 `s-2` 跳步正确性 |
| 6 | `zero_inf_unreachable` | $T_n < L_n$、$L_n \le T_n < L_n+\text{repeats}$、`zero_infinity=false/true` | `fp32, int32` | `+inf` 与归 `0.0` 语义、`log_alpha` 全 `-inf` 不含未初始化脏值 |
| 7 | `empty_T0_L0` | 含 `T_n=0, L_n=0` 与 `T_n=0, L_n=3` 与 `T_n=5, L_n=0` | `fp32, int32` | 零长度防除零/防越界读 `log_probs[0]`/`targets[0]` |
| 8 | `large_C_slice` | `T=16, N=2, C=32000, targets=[2, 20]` | `fp32, int32` | `probSliceNum > 1` 大词表 `C` 分片 `Gather` 路径 |
| 9 | `large_S_gm_chunk` | `T=3000, N=2, C=32, L_n=2500` ($U=5001$) | `fp32, int32` | 触发 `ROUTE_LARGE_S_GM_CHUNK`、分块 Workspace 与 `4095` 钳制 |
| 10 | `fp16_long_seq` | `T=128, N=4, C=64, L_n=40` | `fp16, int32` | FP16 $\rightarrow$ FP32 升精、`CAST_ROUND` + `VToMTE3Sync`（阈值 `1e-3`） |
| 11 | `bf16_long_seq` | `T=128, N=4, C=64, L_n=40` | `bf16, int64` | BF16 $\rightarrow$ FP32 升精、`CAST_RINT` + `VToMTE3Sync`（阈值 `1e-3`） |
| 12 | `perf_asr_typical` | `T=500, N=64, C=5000, L_n=80`（典型语音 ASR 规模） | `fp32, int32` | `msprof op` 基准压测，验证 UB 常驻 DP 与 `B_t` 批量 `CopyIn` 吞吐 |

（另需针对代表性用例执行 `mssanitizer` `memcheck` 与 `synccheck`，确保 0 越界、0 竞争。）

### 7.2 Gate 1 待人类主控确认的决策点

1. **决策点 1（`*_def.cpp` dtype 范围是否扩充至 FP16 / BF16）**：
   - 现状 [`ctc_loss_v2_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/op_host/ctc_loss_v2_def.cpp#L12-L47) 仅注册 `DT_FLOAT × {DT_INT32, DT_INT64}`，而骨架 `tiling`/`kernel` 与 `ops-nn` 均包含 `DT_FLOAT16` 与 `DT_BF16`。
   - **建议（推荐）**：扩充 `*_def.cpp` 至 6 组 `{DT_FLOAT, DT_FLOAT16, DT_BF16} × {DT_INT32, DT_INT64}` 并全部走 FP32 内部计算保护；或者保守起见仅保留 2 组 `DT_FLOAT`。请拍板。
2. **决策点 2（`[start(t), end(t))` 剪枝窗口 vs 全状态 DP，及 `N > 1` `log_alpha` 步长）**：
   - 910B 内置 `ops_legacy`（[`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/samples/reference.py)）对 `[start(t), end(t))` 之外写 `-inf`，这是通过 `case.json` 验收的**必要条件**；但 `ops_legacy` 在 `N > 1` 时存在 `align8(U)` 写飞 bug。
   - **建议（推荐）**：Kernel 严格复刻 `[start(t), end(t))` 窗口剪枝（保证 `case.json` 与 `N=1` 用例 100% 匹配），同时在 `N > 1` 时修正为安全无越界的精确步长 `T * (2*s_max + 1)`。请确认。
3. **决策点 3（`ValueDepend(OPTIONAL)` 与 2D `log_probs [T, C]` 兼容）**：
   - **建议（推荐）**：在 `*_def.cpp` 为 `input_lengths`/`target_lengths` 增加 `.ValueDepend(OPTIONAL)` 以使能 GE 静态 `InferShape`，同时 `Tiling` 以 `log_alpha` `dim[2]` 为主数据源确保 `aclnn` 设备端张量输入下零失败；并顺带兼容 2D `[T, C]` 输入（视为 `N=1`）。是否同意？
