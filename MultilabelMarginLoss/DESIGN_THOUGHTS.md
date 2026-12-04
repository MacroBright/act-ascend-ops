# MultilabelMarginLoss 算子前置深度解构与架构设计思考 (DESIGN_THOUGHTS.md)

> **算子名称**：`MultilabelMarginLoss`  
> **目标硬件**：Ascend 910B3 (`DAV_2201` / `dav-c220`, SIMD-Membase, UB 192 KB, CANN 9.0.0)  
> **设计阶段**：`[Stage: Design]`（Gate 1 待确认基线，**严禁在本阶段修改 `MultilabelMarginLoss/code/` 下的任何源码或配置文件**）  
> **架构师**：`des-multilabel`

---

## 一、算子规格与接口契约 (Spec & Interface Contract)

对照工程骨架 [`multilabel_margin_loss_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/MultilabelMarginLoss/code/op_host/multilabel_margin_loss_def.cpp)、[`multilabel_margin_loss_infershape.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/MultilabelMarginLoss/code/op_host/multilabel_margin_loss_infershape.cpp)、[`case.json`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/MultilabelMarginLoss/code/samples/case.json)、[`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/MultilabelMarginLoss/code/samples/reference.py)、[`test_aclnn_multilabel_margin_loss.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/MultilabelMarginLoss/code/examples/test_aclnn_multilabel_margin_loss.cpp) 以及 `ops-nn` 官方规格 [`aclnnMultilabelMarginLoss.md`](file:///home/bright/win_office/Ascend%20workspace/ascend%E7%AE%97%E5%AD%90%E5%BA%93/ops-nn-master/loss/multilabel_margin_loss/docs/aclnnMultilabelMarginLoss.md)：

### 1.1 输入 / 输出 / 属性契约

| 类别 | 名称 | `ParamType` | `Format` & 内存布局 | 当前骨架 `DataType` | 规格对齐与扩展说明 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Input 0** | `x` | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | `DT_FLOAT`, `DT_FLOAT16`, `DT_BF16` | 预测分数张量，支持 1D `(C,)` 或 2D `(N, C)`，内部 1D 视作 `(1, C)` |
| **Input 1** | `target` | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | `DT_INT32`（3 元组重复） | 真实标签索引，shape `(C,)` 或 `(N, C)`（`reference.py` 注释兼容 `(N, K)`）；官方 `aclnn` 额外支持 `DT_INT64`（见 Gate 1 决策点 #2） |
| **Output 0** | `y` | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | `DT_FLOAT`, `DT_FLOAT16`, `DT_BF16` | 输出损失，必须与 `x` 保持同一浮点 `DataType` |
| **Output 1** | `is_target` | `REQUIRED` | `FORMAT_ND`, `AutoContiguous()` | `DT_INT32`（3 元组重复） | 每类出现次数（**非 0/1 掩码**，见 §2.1），`dtype` 恒为 `DT_INT32`，shape 同 `x` |
| **Attr 0** | `reduction` | `OPTIONAL` | `String("mean")` | `std::string` | 支持 `"none"`、`"mean"`、`"sum"`；默认 `"mean"`；`reference.py` 同时兼容 `0/1/2` 整数映射 |
| **Config** | `AICore` | — | `AddConfig("ascend910b")` | — | 面向 Ascend 910B3 (`DAV_2201`)；`case.json` 精度阈值 `fp32: 1e-4`, `is_target: 0` |

> **关键接口细节核查**：
> - `test_aclnn_multilabel_margin_loss.cpp:20-27` 中生成的 `aclnn` 调用签名为：
>   `aclnnMultilabelMarginLossGetWorkspaceSize(x, target, reduction_str, y, is_target, &workspaceSize, &executor)`，其中 `reduction` 为 `char*` 字符串（`"mean"` / `"sum"` / `"none"`）。
> - `case.json`、`sample.py`、`test_aclnn_multilabel_margin_loss.cpp` 及 `test_multilabel_margin_loss_tiling.cpp` 中，`reduction = "mean"` 时 `y` 的形状声明为 **`{1}`**（1 元素 1D 张量），而非 PyTorch / `ops-nn` 中的 `0D` 标量 `{}`。`reference.py:84-89` 明确注记：`0 维标量在判题机 "Expect np.ndarray of dtype[shape]" 校验下形状对不上`，故必须返回 1 元素 `ndarray`（即 `{1}`）。

### 1.2 现存骨架缺陷分析与 `InferShape` 修正方案

核查 [`multilabel_margin_loss_infershape.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/MultilabelMarginLoss/code/op_host/multilabel_margin_loss_infershape.cpp#L13-L33)、[`multilabel_margin_loss_tiling.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/MultilabelMarginLoss/code/op_host/multilabel_margin_loss_tiling.cpp#L80-L87) 与 [`multilabel_margin_loss.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/MultilabelMarginLoss/code/op_kernel/multilabel_margin_loss.cpp#L19-L28)，当前骨架存在 **4 处严重阻塞性缺陷**：

1. **Defect 1（`y` 形状推导完全错误）**：骨架 `InferShape` 把 `input_shape[0]`（如 `[4, 6]`）直接赋给 `output_shape[0]` (`y`)，导致 `y` 形状与实际输出（`[1]` 或 `[N]`）完全不符。
2. **Defect 2（缺乏 `InferDataType` 与入参校验）**：未注册 `InferDataType`；未校验 `x` 的秩必须为 `1` 或 `2`、未校验 `x` 与 `target` 形状兼容性、未读取并校验 `reduction` 属性合法性。
3. **Defect 3（`BF16` 错误路由至 `half` Kernel 模板）**：`multilabel_margin_loss_tiling.cpp:82` 将 `DT_FLOAT16` 与 `DT_BF16` 合并路由至 `SCH_MODE_0`，而 `multilabel_margin_loss.cpp:20` 对 `MODE_0` 写死实例化 `MultilabelMarginLoss<half>`，会导致 `BF16` 输入被当作 `FP16` 比特解释，**数值完全错误**。
4. **Defect 4（`Tiling` 为空壳占位）**：`totalNum = 0, blockFactor = 1, ubFactor = 0, blockDim = 1, workspace = 0`，且未解析 `reduction` 与 `(N, C)`。

**修正后 `InferShape` & `InferDataType` 契约**：
1. **输入空指针与未知秩保护**：检查 `x_shape`、`target_shape`、`y_shape`、`is_target_shape` 非空。若 `x_shape` 为未知秩（`dimNum == 1 && dim(0) == -2`），输出 `y` 与 `is_target` 设为未知秩 `{-2}` 并返回 `GRAPH_SUCCESS`（或根据需要按动态 rank 处理）。
2. **维度与形状校验**：
   - `x` 的维度数 `dimNum` 必须满足 `dimNum == 1 || dimNum == 2`，否则返回 `ge::GRAPH_FAILED`；
   - 类别维 `C`（1D 取 `dim(0)`，2D 取 `dim(1)`）：若已确定（`>= 0`）且 `C == 0`，数学上 $1/C$ 未定义，返回 `ge::GRAPH_FAILED`；
   - `target` 维度数必须与 `x` 一致；2D 时 `target.dim(0) == x.dim(0)` 且（在严格对齐模式下）`target.dim(1) == x.dim(1)`（若任一方含动态维 `-1` 则放行至 Tiling 阶段复核）。
3. **属性 `reduction` 读取与校验**：
   - 读取 `attrs->GetAttrPointer<char>(0)`；若返回 `nullptr`（属性未显式下发），因 `def.cpp` 声明为 `OPTIONAL` 默认 `"mean"`，可缺省回退为 `"mean"`（或按严格模式拒收，见 Gate 1 决策点）；若非空，必须属于 `{"none", "mean", "sum"}`，否则返回 `ge::GRAPH_FAILED`。
4. **输出形状推导**：
   - `is_target_shape`：`*is_target_shape = *x_shape`（与 `x` 同为 `(C,)` 或 `(N, C)`）；
   - `y_shape`：
     - 当 `strcmp(reductionStr, "none") == 0 && x_shape->GetDimNum() == 2`：`y_shape` 设为 1D `{N}`（`x_shape->GetDim(0)`，支持动态维 `-1` 透传）；
     - 当 `strcmp(reductionStr, "none") == 0 && x_shape->GetDimNum() == 1`：按 `{1}`（与 `case.json`/`reference.py` 一致，或按 Gate 1 确认是否 `{}`）；
     - 当 `reduction` 为 `"mean"` 或 `"sum"`：按 **`{1}`**（对齐 `case.json`、`reference.py` 与 `test_aclnn_multilabel_margin_loss.cpp`，待 Gate 1 拍板）。
5. **`InferDataType`**：
   - `Output 0 (y)` 数据类型跟随 `Input 0 (x)`；
   - `Output 1 (is_target)` 数据类型恒设为 `ge::DT_INT32`。

---

## 二、数学语义与边界条件 (Mathematical Semantics & Boundaries)

### 2.1 与 PyTorch / `aclnn` 文档的实质差异核对（以 `reference.py` 为准）

逐行核对 [`samples/reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/MultilabelMarginLoss/code/samples/reference.py#L3-L93)，910B 内置 `ops_legacy` 判题标杆与 PyTorch/`ops-nn` 文档存在 **两处决定性语义差异**，工程实现必须严格对齐 `reference.py`：

1. **`is_target` 输出为“出现次数计数”而非 0/1 掩码**：
   - 对每个样本 $n \in [0, N)$，从 $k = 0$ 起顺序扫描 `target[n, k]`（$0 \le k < K$）：
   - **首个 `< 0` 即截断**：一旦遇到 `target[n, k] < 0`（如 `-1` padding，包括任何负整数），立即停止该行扫描（其后的所有元素全部忽略）；
   - **合法范围计数**：对于截断前缀内的元素 $t = \text{target}[n, k]$，若 $0 \le t < C$，执行 **`is_target[n, t] += 1`**（若 $t \ge C$ 则跳过不计数）；
   - 实证例（来自 `reference.py:12-13`）：行 `[3, 2, 0, 3, 0, 0]` $\rightarrow$ `is_target = [3, 0, 1, 2, 0, 0]`；行 `[3, 3, 3, 3, -1, 0]` $\rightarrow$ `is_target[3] = 4`。若按 `ops-nn` 写入 `= 1`，`is_target` 在 `atol=0, rtol=0` 下必判 WA！

2. **Loss 按正标签前缀展开求和（等价于按 `cnt[l]` 加权，无负样本重复）**：
   - 记第 $n$ 个样本的计数向量为 $c_n = \text{is\_target}[n, :]$。
   - **负样本集合**：所有满足 $c_n[j] == 0$ 的类 $j \in [0, C)$（每个非目标类仅计入 1 次，**不含负样本重复**）。
   - **正样本集合**：等价的两种数学表达：
     - **展开形式**：遍历前缀中每一个满足 $0 \le y_{n,k} < C$ 的标签位置：
       $$\ell_n = \frac{1}{C} \sum_{k=0}^{\text{end}_n - 1} \mathbb{I}[0 \le y_{n,k} < C] \sum_{j:\, c_n[j] == 0} \max\big(0,\, 1 - (x_{n, y_{n,k}} - x_{n,j})\big)$$
     - **频次合并形式（`reference.py:16, 82`）**：按唯一正类 $l$（$c_n[l] > 0$）及其出现次数 $c_n[l]$ 加权：
       $$\ell_n = \frac{1}{C} \sum_{l:\, c_n[l] > 0} c_n[l] \sum_{j:\, c_n[j] == 0} \max\big(0,\, 1 + x_{n,j} - x_{n,l}\big)$$
   - **等价性与工程收益**：两者在实数域严格等价；当 `target` 存在重复正标签时，频次合并形式将内层 $O(C)$ 向量扫描次数从前缀长度 $L_{\text{prefix}}$ 降至唯一正类数 $L_{\text{unique}} \le C$，既提速又消除重复累加舍入误差！

3. **Reduction 归约与 $1/C$ 归一化时机**：
   - `reduction == "none"`：输出长度 $N$（1D 输入 `(C,)` 时 $N=1$ 输出 `{1}`），$y[n] = \ell_n$；
   - `reduction == "sum"`：输出 `{1}`，$y[0] = \sum_{n=0}^{N-1} \ell_n$；
   - `reduction == "mean"`：输出 `{1}`，$y[0] = \frac{1}{N} \sum_{n=0}^{N-1} \ell_n$。

### 2.2 FP16/BF16 强制升精与 FP32 累加数值稳定策略

依据 [`fp32_promotion_operator_state_and_incomplete_reductions.md`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/guides/precision/fp32_promotion_operator_state_and_incomplete_reductions.md) 与 `ops-nn` 实证经验：
1. **输入强制升 FP32**：`half` / `bfloat16_t` 搬入 UB 后立即调用 `Cast(dstFp32, srcT, RoundMode::CAST_NONE, count)` 转换为 `float`（Atlas A2 支持 `half -> float` 和 `bfloat16_t -> float` 的 `CAST_NONE`），**全部 margin 计算、累加与归约均在 FP32 域执行**，彻底规避 FP16 极易发生的多标签求和溢出（FP16 最大值仅 65504）和多次舍入精度崩塌。
2. **输出回转舍入约束（910B 实证陷阱）**：
   依据 [`cast.md`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/type_conversion/cast.md#L226-L240) Atlas A2 支持矩阵：
   - `float -> half` 支持 `CAST_RINT / CAST_ROUND / CAST_NONE`；
   - **`float -> bfloat16_t` 在 Atlas A2 (910B) 上仅支持 `CAST_RINT / CAST_FLOOR / CAST_CEIL / CAST_ROUND / CAST_TRUNC`，不支持 `CAST_NONE`！**
   因此统一使用 **`RoundMode::CAST_RINT`**（IEEE-754 最近偶数舍入）将 FP32 结果写回 `half` 或 `bfloat16_t`。
3. **$1/C$ 与 $1/N$ 除数施加时机（防止大数吃小数与双重舍入）**：
   - `reference.py` 使用 FP64 累加所有样本后再除；910B Vector 仅支持 FP32，若不先除以 $C$ 而直接把 $\sum_{n} (C \cdot \ell_n)$ 跨样本跨核累加，总和量级放大 $C$ 倍，越过 $2^{24}$ 后 FP32 尾数丧失小数精度。
   - **设计方案**：
     - `reduction == none`：每行累加完毕后立即执行 `/ static_cast<float>(C)`；
     - `reduction == sum`：单核先做行间 **Kahan 补偿累加**（或逐行 `/ C` 后 Kahan 累加），核尾输出 `coreSum / C`，Core 0 跨核 Kahan 合并；
     - `reduction == mean`：若 $C \cdot N \le 2^{24}$（FP32 精确整数上限 `16,777,216`），各核完成行间 Kahan 累加后**单次除以 `static_cast<float>(C * N)`**（避免先 `/ C` 再 `/ N` 的双重舍入），再由 Core 0 跨核 Kahan 合并；若 $C \cdot N > 2^{24}$，则先 `/ C` 再 `/ N` 防止除数整数本身在 FP32 中失真。
4. **单行多标签累加误差控制**：
   - 内层对每个唯一正类 $l$ 将 `cnt[l] * max(0, 1 + x_j - x_l)` 向量化累加进 `accVec[0..C-1]`（$O(C)$ 长度并行），每累计 `labelBlock`（如 `8 ~ 32`）个正类触发一次 `ReduceSum` 树形归约并用标量 **Kahan 补偿累加** 合并块和，防止极端 $L \gg 100$ 时单条 `accVec` 顺序累加长链退化。

### 2.3 边界条件矩阵

| 边界场景 | 语义与处理策略 |
| :--- | :--- |
| **空 `target`（首元素 `< 0`，如全 `-1`）** | 立即 `break`，`is_target` 该行全 `0`，不进入正标签循环，该行损失输出精确 `0.0` |
| **全正标签（$0 \dots C-1$ 均在前缀中）** | 所有类 $c_n[i] > 0$，无负类（`other` 为空），屏蔽目标位后全为 `0.0`，行损失精确 `0.0` |
| **含越界正值标签（$t \ge C$）** | 不触发 `break`（仅 `< 0` 触发截断），跳过该越界值继续扫描后续元素（与 `reference.py:66` 一致） |
| **含 `< -1` 负值（如 `-2`）** | `reference.py:59` 使用 `target < 0` 截断，首个 `< 0` 即停止该行扫描，严禁当作越界后继续 |
| **1D 输入 `(C,)`** | 等价于 2D `(1, C)`（`N = 1`），`is_target` 形状 `(C,)`；`y` 为 `{1}`（均/和/none 均按 1 元素写出） |
| **空 batch `N == 0`（`[0, C], C >= 1`）** | `is_target` 为 0 元素空张量；`reduction == none` 时 `y` 为空张量 `[0]`；`sum` 输出 `0.0`；`mean` 输出 `NaN`（`0.0f / 0.0f`，对齐 `np.mean([])`） |
| **类别数 `C == 0`（`[N, 0]` / `[0]`）** | $1/C$ 数学无定义，Host 侧校验 `C == 0` 返回 `ge::GRAPH_FAILED` |
| **`target` 末维 $K \ne C$** | 若允许（`reference.py` 注释兼容 `[N, K]`）：`TilingData` 独立记录 `K`，扫描 `target` 遍历 $0 \dots K-1$，输出 `is_target` 仍为 `[N, C]`；若按 `ops-nn` 要求 `K == C` 则在 Host 校验拒收（见 Gate 1 决策点 #3） |
| **目标位置含 `±inf` / `NaN`** | 严禁通过乘 `nonTgtMask (0.0f)` 来清零目标类（`0.0f * inf = NaN` 会污染正常损失）！必须使用 `Compares + Select` 将目标位无算术替换为 `0.0f`（见 §4.2 代数优化） |

---

## 三、Ascend 910B3 (`DAV_2201`, CANN 9.0.0) 架构适配约束

1. **硬件参数与运行时获取**：
   - 目标架构 `DAV_2201`（Atlas A2 / Ascend 910B3），AIV 核数（典型 40~48 核）与 UB 容量（典型 192 KB = `196,608` B）**禁止硬编码**，Host 必须调用：
     - `ascendcPlatform.GetCoreNumAiv()`
     - `ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize)`
2. **平台隔离禁令（严禁 Ascend 950 `arch35` 专属特性）**：
   - `ops-nn-master/loss/multilabel_margin_loss` 仅提供了 `arch35` 实现（重度使用 `AscendC::Reg::*`、`__VEC_SCOPE__`、`RegTensor`、`UpdateMask` 等 RegBase 寄存器编程接口及 `PaddingMode::Compact`），在 Ascend 910B3 上**完全无法编译**。
   - 本算子**严禁使用** SIMT (`__simt_vf__`)、NDDMA、RegBase (`AscendC::Reg::*`)、`PaddingMode` 模板参数、负 `srcStride` 及 CANN 9.1.0 专属 API。
   - 全部向量计算基于 910B3 `SIMD-Membase` 的 `LocalTensor` 接口：`Duplicate`、`Cast`、`Adds`、`Maxs`、`Muls`、`Add`、`Compares`、`Select`、`ReduceSum`。
3. **910B3 `SIMD-Membase` 关键 API 实证约束**：
   - **`Compares` 256B 对齐约束**（[`compares.md:182`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/compare_and_select/compares.md#L182)）：使用 `Compares` 前 $n$ 个元素接口时，`count` 所占空间**必须 256 字节对齐**（即 FP32 下 `cntAlign64 = CeilAlign(cnt, 64)`，输出 bit-mask 为 `uint8_t` 且起始地址 32B 对齐）。
   - **`Select` 8KB UB 隐式占用**（[`select.md:228-235`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/compare_and_select/select.md#L228-L235)）：在 Atlas A2 (`910B`) 上调用 `Select` 模式 1 (`VSEL_TENSOR_SCALAR_MODE`) 或模式 2 (`VSEL_TENSOR_TENSOR_MODE`) 时，接口内部会**隐式占用 8 KB UB 临时空间**！UB 预算的保留区必须覆盖此 8 KB 开销。
   - **`Adds` / `Maxs` 数据类型约束**：在 Atlas A2 上 `Adds`、`Maxs` 仅支持 `int16_t / half / int32_t / float`（不支持 `bfloat16_t`），这也进一步决定了输入必须在升精为 `float` 后才做向量计算。
   - **`DataCopyPad` 限制**：GM 侧 `stride` 单位为**字节**，UB 侧 `stride` 单位为**32B 块**，UB 起始地址必须 32B 对齐，`blockCount <= 4095`。
   - **`SyncAll` 调度模式要求**：多核归约使用 `SyncAll()` 时，Host 必须设置 `context->SetScheduleMode(1)`（`BATCH_MODE`），确保 `usedCoreNum` 个物理核同时驻留并发，防止概率性互锁死锁。

---

## 四、分层路由策略与多核 / UB Tiling 架构

Host 侧根据 `(N, C, K, elemBytes, ubBudget, coreNum, reduction)` 唯一决策 `routeMode`，写入 `TilingData`；Kernel 侧通过 `switch (tilingData.routeMode)` 精确分发执行，绝不将全部场景退化为慢速路径。

```text
输入形状与属性 (N, C, K, reduction)
  ├─ N == 0                                          ──▶ ROUTE_EMPTY_BATCH (0)
  ├─ PerRowUbBytes(C, K) + fixedReserve <= ubBudget  ──▶ ROUTE_ROW_FULL_UB (1)  [主高速路径]
  └─ 整行超出 UB 预算（超大 C，如 C > ~6000）         ──▶ ROUTE_LARGE_C_TILED (2) [分段流式路径]
```

### 4.1 多核切分与小 Shape 防空转 (`MIN_WORK_PER_CORE`)

1. **防小 Shape 空转**：
   - `MultilabelMarginLoss` 单核在多核归约路径下存在 `SyncAll()` 同步及 Core 0 汇总开销。对于极小 Shape（如 `case.json` `[4, 6]` 仅 24 个元素），若开启多核不仅无并行收益，反而引入不必要的多核通信延迟。
   - 估算每行有效计算与访存工作量 `workPerRow = CeilAlign(C, 64) * 16`（折算等效字节工作单位，覆盖向量指令与访存成本），设定最小核粒度阈值 `MIN_WORK_PER_CORE = 16384`：
     - `maxUsefulCores = max(1, (N * workPerRow) / MIN_WORK_PER_CORE)`；
     - 当 `N == 0`：`usedCoreNum = 1`；
     - 当 `N > 0`：`usedCoreNum = min(coreNum, min(N, maxUsefulCores))`。
2. **行间均匀分配**：
   - `basePerCore = N / usedCoreNum`，`pivot = N % usedCoreNum`。
   - 第 `blockIdx` 号核独占互不相交的行区间：
     - `myRows = basePerCore + (blockIdx < pivot ? 1 : 0)`；
     - `myStartRow = blockIdx * basePerCore + min(blockIdx, pivot)`。
   - 各核写入的 `is_target[myStartRow .. myStartRow + myRows - 1, 0..C-1]` 严格行隔离。若 `C * 4` 非 32B 对齐（即 `C % 8 != 0`），各核使用 `DataCopyPad` 精确写 `C * 4` 字节，或为规避极端相邻行跨核 32B RMW 风险，可在 `N` 较小时按 `MIN_WORK_PER_CORE` 合并为单核，或在 `myRows` 对齐时确保切分边界跨 32B。
   - **单核零同步快路径（`usedCoreNum == 1`）**：当 `usedCoreNum == 1`（包含所有小 Shape 与 1D 输入）时，Kernel **完全跳过 Workspace 清零、`SyncAll()` 与跨核汇总**，Core 0 直接将 `y` Cast 后通过 `DataCopyPad` 写回 `outputGm`！

### 4.2 `ROUTE_ROW_FULL_UB (1)`：整行驻留 UB 向量加速（核心主路径）

适用于 `PerRowUbBytes(C, K) + fixedReserve <= ubBudget`（在 910B3 176 KB 可用 UB 下，可覆盖至 $C \approx 6000$，囊括绝大多数多标签基准用例）。

#### 核心代数分配律优化（大幅削减内循环指令数）
传统实现在每个正标签 $l$ 的内循环中都要对 `tmp[0..C-1]` 执行 `ReLU` + `目标类屏蔽`（5 条指令）。观察到**非目标类集合 $\{i \mid c_n[i] == 0\}$ 与当前正标签 $l$ 无关**，利用分配律：
$$\sum_{l:\, c_n[l] > 0} c_n[l] \sum_{i:\, c_n[i]=0} \max(0,\, 1 + x_i - x_l) = \sum_{i:\, c_n[i]=0} \underbrace{\left(\sum_{l:\, c_n[l] > 0} c_n[l] \cdot \max(0,\, 1 + x_i - x_l)\right)}_{\text{accVec}[i]}$$

**单样本 `n` 执行四步流水**：
1. **CopyIn + 升精**：`DataCopyPad` 一次性搬入 `x[n, 0..C-1]` 与 `target[n, 0..K-1]`；若 `T != float`，`Cast(..., CAST_NONE, C)` 将 `x` 转为 FP32 驻留 `xRowBuf`（后续全程复用，零二次读 GM）。
2. **首次扫描 `target` + 构造 `is_target` + 收集去重正标签列表**：
   - 将 `isTargetOut`（`int32_t`, `C` 元素）与 `isTgtFBuf`（`float`, `cntAlign64`）清零，`PipeBarrier<HardEvent::V_S>()` + `PipeBarrier<HardEvent::MTE2_S>()`；
   - 标量遍历 `k = 0 .. K-1`：
     - 读 `tt = tgtIn.GetValue(k)`；若 `tt < 0` 立即 **`break`**；若 `tt >= C` 则 `continue`；
     - `isTargetOut` 计数加一：`int32_t prev = isTargetOut.GetValue(tt); isTargetOut.SetValue(tt, prev + 1);`
     - 若 `prev == 0`：记录首次出现的唯一正类 `posIdx[uCnt++] = tt`，并置 `isTgtFBuf.SetValue(tt, 1.0f)`（供循环外 1 次性屏蔽目标位）。
   - 插入 `S_MTE3` 后将 `isTargetOut`（`C * 4` 字节）通过 `DataCopyPad` 写出 `is_targetGm[n * C]`（**仅此 1 次写出**）。
   - 若 `uCnt == 0`（全 `-1` 空 target），直接返回 `0.0f`。
3. **极简向量内循环（仅 3 条向量指令 / 唯一正类）**：
   - `Duplicate(accVec, 0.0f, cntAlign64)`；
   - 遍历去重正类 `u = 0 .. uCnt - 1`：
     - 取标量 `l = posIdx[u]`、`cntL = isTargetOut.GetValue(l)`（或缓存于 `posCnt[u]`）、`bias = 1.0f - xRow.GetValue(l)`；
     - `Adds(tmpVec, xRow, bias, cntAlign64);` （$1 + x_i - x_l$）
     - `Maxs(tmpVec, tmpVec, 0.0f, cntAlign64);` （$\max(0, \cdot)$）
     - 若 `cntL > 1`：`Muls(tmpVec, tmpVec, static_cast<float>(cntL), cntAlign64);`
     - `Add(accVec, accVec, tmpVec, cntAlign64);`
     - 每累计 `labelBlock` 个正类，先做一次目标位清零 + `ReduceSum` 并用标量 Kahan 合并，清零 `accVec` 开启下一块（限制长序列累加误差）。
4. **循环外 1 次性 NaN/Inf-Safe 目标位清零 + `ReduceSum`**：
   - 使用 `Compares(cmpMaskBuf, isTgtFBuf, 0.5f, CMPMODE::GT, cntAlign64)` 生成 bit-mask；
   - 使用 `Select(accVec, cmpMaskBuf, accVec, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, cntAlign64)` 将 `isTgtFBuf > 0.5f`（即目标类）位置无算术替换为精确 `0.0f`（彻底规避 `0 * inf = NaN`，且每块仅 1 次 `Select` 不进内循环！）；
   - 调用 `ReduceSum<float>(workScalar, accVec, reduceTmpBuf, C)`（注意传入有效长度 **`C`** 而非 `cntAlign64`！）得到本块硬件树规约之和。

> **关于 `Select` 在 `isTgtFBuf > 0.5f` 时取 `src0` 还是 `src1`**：依据 [`select.md:34`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/compare_and_select/select.md#L34)，`selMask` 比特位为 `1` 时从 `src0` 选，为 `0` 时从 `src1` 选。故应 `Compares(..., isTgtFBuf, 0.5f, CMPMODE::LE, ...)`（非目标类为 `1`）后 `Select(accVec, cmpMaskBuf, accVec, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, cntAlign64)`，非目标类保留 `accVec`，目标类精确置 `0.0f`！

### 4.3 `ROUTE_LARGE_C_TILED (2)`：超大 `C` 分段流式路径

当 `C` 超过整行 UB 上限（如 $C = 16384$ 或 $65536$）时，绝不报错拒收，而是沿 $C$ 维分块（每段长度 `cFactor`，按 64 元素 / 256B 对齐）：
1. **外层按 `xoff = 0, cFactor, ... < C` 分段处理 `x` 与 `is_target`**：
   - **首次扫描构建本段 `is_target`**：对当前段 `[xoff, xoff + xcnt)`，在 UB 分配 `isTargetOut(xcnt)`（清零），分批流式读入整行 `target[n, 0..K-1]`（每次 `cFactor` 长度，遇 `< 0` 立即终止，仅在最后一段或首遍时扫描），统计落入 `[xoff, xoff + xcnt)` 内的标签出现次数并累加至 `isTargetOut`；随后将 `isTargetOut` 写回 GM `is_target[n, xoff:xoff+xcnt]`（**每段只写出一次，绝不重复写回**），同时转成 `isTgtFBuf` 驻留 UB 供掩码使用。
   - **加载本段 `x`**：`DataCopyPad` 搬入 `x[n, xoff:xoff+xcnt]` 并 `Cast` 为 FP32。
   - **按标签分批计算本段贡献**：分批流式扫 `target[n, 0..K-1]`，每批收集至多 `cFactor` 个有效正类索引（遇 `< 0` 停止），通过 `xGm.GetValue(n * C + tt)`（或批量缓存）取出对应的 `x[n, tt]` 标量转 FP32，在 UB 内对当前 `x` 段执行 `Adds + Maxs + Add`，批末使用 `Compares(LE) + Select` 屏蔽目标位并调用 `ReduceSum(..., xcnt)` 累加至 `rowSum`（配合 Kahan 补偿）。

### 4.4 跨核出力与 Workspace 规约协议

| 场景 | `usedCoreNum` | Workspace 分配 | 同步与写回机制 |
| :--- | :---: | :--- | :--- |
| **`N == 0`** | `1` | `0`（或 `GetLibApiWorkSpaceSize()`） | 无 `SyncAll`，Core 0 直接按 `reduction` 写 `0.0` (`sum`) / `NaN` (`mean`) 或跳过 (`none`) |
| **小 Shape 单核** | `1` | `0`（仅系统库所需） | **零 Workspace、零 `SyncAll`**，Core 0 直接 Cast 后 `DataCopyPad` 写 `outputGm` |
| **`mean / sum` 多核** | `> 1` | `usedCoreNum * 8 * sizeof(float)` + LibApi | 各核将 `coreOut`（已施加 `/C` 或 `/(C*N)` 缩放）写入独占 32B 槽 `ws[blockIdx * 8]`（**无原子加，结果位级确定**）$\rightarrow$ `SyncAll()` $\rightarrow$ Core 0 读回所有槽位按 `blockIdx` 顺序 Kahan 合并，Cast(`CAST_RINT`) 写 `outputGm[0]` |
| **`none` 多核** | `> 1` | `N * sizeof(float)` + LibApi | Core 0 `InitGlobalMemory(ws, N, 0.0f)` $\rightarrow$ `SyncAll()` $\rightarrow$ 各核按 `ubFactor` 分块用 `SetAtomicAdd<float>()` 写入所属行区间 `ws[myStartRow..]`（避开跨核 32B RMW 踩踏，且支持非 8 对齐 `basePerCore`）$\rightarrow$ `SyncAll()` $\rightarrow$ Core 0 按 `ubFactor` 分块回读 Cast(`CAST_RINT`) 写回 `outputGm[0..N-1]` |

> **可优化备选（Phase 3 调优预留）**：当 `reduction == none` 且 `N` 极大且 `basePerCore` 能对 `16`（32B 元素对齐）整除时，各核写入 `outputGm` 本身即天然跨 32B 边界，可省去 `workspace` 与两次 `SyncAll()`。但当前阶段优先以“绝对无跨核 32B 写竞争”为第一正确性铁律。

---

## 五、UB Buffer 规划与安全同步机制

### 5.1 运行时 UB 预算公式（严禁写死 192KB）

Host 侧读取 `ubSize = ascendcPlatform.GetCoreMemSize(CoreMemType::UB, ubSize)`（910B3 为 `196,608` B）：
$$\text{RESERVED\_UB} = 16384\text{ B} \quad (8\text{ KB 供 Select 内部临时区} + 8\text{ KB 帧/对齐安全余量})$$
$$\text{ubBudget} = \text{ubSize} - \text{RESERVED\_UB} \quad (\text{910B3 上为 } 180,224\text{ B} \approx 176\text{ KB})$$

#### 各 Buffer UB 占用清单（以分块元素数 $M = C$ 或 `cFactor` 计，$M_{64} = \text{CeilAlign}(M, 64)$，$K_{32B} = \text{CeilAlign}(K \cdot 4, 32)$）
在 `ROUTE_ROW_FULL_UB` 下（单缓冲 `BUFFER_NUM = 1`，因为单行计算远大于搬运耗时，省出双倍 UB 给更大 $C$ 驻留）：
1. `inputQueue` (`VECIN`, 1): `CeilAlign(M * sizeof(T), 32)` B
2. `targetQueue` (`VECIN`, 1): `K_32B`（分块路径下为 `CeilAlign(cFactor * 4, 32)`）B
3. `isTargetOutQueue` (`VECOUT`, 1): `CeilAlign(M * 4, 32)` B
4. `xRowBuf` (`VECCALC`): `M_64 * 4` B（FP32 输入行）
5. `isTgtFBuf` (`VECCALC`): `M_64 * 4` B（FP32 目标标志位掩码）
6. `accBuf` (`VECCALC`): `M_64 * 4` B（FP32 累加向量）
7. `tmpBuf` (`VECCALC`): `M_64 * 4` B（`Adds`/`Maxs` 临时向量）
8. `cmpMaskBuf` (`VECCALC`): `CeilAlign(M_64 / 8, 32)` B（`Compares` 1-bit 掩码输出）
9. `reduceTmpBuf` (`VECCALC`): `max(4096, CeilAlign(CeilDiv(M, 64) * 4, 32))` B（`ReduceSum` 工作区）
10. `posIdxBuf` (`VECCALC`, 仅全行路径): `CeilAlign(M * 4, 32)` B（缓存去重正类索引，若超出可改为直接二次读 `isTargetOut` 或重用 `targetQueue` 缓冲！）
11. `lossBuf` (`VECCALC`, `ubFactor` 分块): `2 * CeilAlign(ubFactor * 4, 32) + CeilAlign(ubFactor * sizeof(T), 32)` B（含 `rowLossBuf`、`gatherBuf`、`gatherOutBuf`）
12. `partialsBuf` (`VECIN`, 跨核合并): `CeilAlign(usedCoreNum * 8 * 4, 32)` B（最多 $64 \times 32 = 2048$ B）

**容量核算（910B3 176 KB 预算）**：
- `xRowBuf + isTgtFBuf + accBuf + tmpBuf` = $4 \times 4M = 16M$ B；
- `inputQueue + targetQueue + isTargetOutQueue + posIdxBuf` $\le (4 + 4 + 4 + 4)M = 16M$ B；
- 合计每元素约 `32 B`（若 `posIdx` 直接复用 `targetQueue` 在扫完后不再使用的空间，或直接遍历 `isTargetOut`，更可降至 `28 B/elem`！）；
- 扣除固定开销（`reduceTmpBuf` 4 KB + `lossBuf` + `partialsBuf` $\approx 8$ KB），单行全载上限 $C_{\max} \approx \lfloor 168\text{ KB} / 28\text{ B} \rfloor \approx 6144$（保守取 64 对齐），完全覆盖 `[512, 4096]` 等常见大类数场景！超过该阈值自动切换 `ROUTE_LARGE_C_TILED`（`cFactor` 默认取 `4096` 或由预算反解）。

### 5.2 安全同步红线（`TQueBind` 与 `PIPE_ALL` 零容忍）

1. **严禁 `TQueBind`**：所有输入输出队列全部采用独立的 `TQue<QuePosition::VECIN, 1>` 与 `TQue<QuePosition::VECOUT, 1>`（及 `TBuf<TPosition::VECCALC>`），防止评测机下 `TQueBind` 流水线交织死锁（TLE）。
2. **严禁 `PipeBarrier<PIPE_ALL>`**：所有跨单元依赖均使用精确的 `HardEvent` 事件对：
   - **标量读 `DeQue` 的 `target` 前**：必须显式插入 **`SetFlag<HardEvent::MTE2_S>` / `WaitFlag<HardEvent::MTE2_S>`**（因为 `DeQue` 仅保 `MTE2 -> V`，不保 `MTE2 -> S`！缺失会导致 `is_target` 出现随机丢数）。
   - **标量读向量指令产出（`Duplicate`/`Cast`/`ReduceSum`）前**：必须显式插入 **`HardEvent::V_S`**。
   - **向量指令读标量 `SetValue` 写入前**：必须显式插入 **`HardEvent::S_V`**。
   - **`DataCopyPad` (`EnQue`) 搬出标量填充的 `is_target` 前**：必须显式插入 **`HardEvent::S_MTE3`**（因为 `EnQue` 仅保 `V -> MTE3`，最后写者是 Scalar 单元！）。
   - **向量复用标量写过的 buffer / 下轮标量复写搬出完的 buffer**：使用 **`HardEvent::V_MTE3`** 与 **`HardEvent::MTE3_S`**。
   - **独立 Event ID 管理**：不同嵌套或交叉阶段的 `SetFlag/WaitFlag` 使用独立 `EVENT_ID`（如 `EVENT_ID0`~`EVENT_ID4` 或 `GetTPipePtr()->FetchEventID(...)`），严禁复用同一 ID 造成信号丢失。

---

## 六、`TilingData`、`TilingKey` 设计与 CANNJudge 7 文件改造清单

### 6.1 `TilingKey` 设计（[`multilabel_margin_loss_tiling_key.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/MultilabelMarginLoss/code/op_kernel/multilabel_margin_loss_tiling_key.h)）

修复当前骨架将 `BF16` 错派至 `half` 的 Bug，按 `x` 的真实浮点类型划分为 **3 路模板实例**（若 Gate 1 拍板扩展 `target` 支持 `int64_t`，则扩展为 `3 x 2 = 6` 路）：

| `schMode` (`TilingKey`) | `x`/`y` 模板类型 `T` | `target` 类型 | 对应 `DataType` |
| :---: | :---: | :---: | :--- |
| **`MULTILABEL_MARGIN_LOSS_TPL_FP32 = 0`** | `float` | `int32_t` | `ge::DT_FLOAT` + `ge::DT_INT32` |
| **`MULTILABEL_MARGIN_LOSS_TPL_FP16 = 1`** | `half` | `int32_t` | `ge::DT_FLOAT16` + `ge::DT_INT32` |
| **`MULTILABEL_MARGIN_LOSS_TPL_BF16 = 2`** | `bfloat16_t` | `int32_t` | `ge::DT_BF16` + `ge::DT_INT32` |

### 6.2 `MultilabelMarginLossTilingData` 字段设计（[`multilabel_margin_loss_tiling_data.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/MultilabelMarginLoss/code/op_kernel/multilabel_margin_loss_tiling_data.h)）

全部字段采用 `uint32_t` / `int32_t` 4 字节对齐无隐式空洞布局（共 `14 * 4 = 56` 字节）：

```cpp
#ifndef _MULTILABELMARGINLOSS_TILING_DATA_H_
#define _MULTILABELMARGINLOSS_TILING_DATA_H_

#include <cstdint>

enum MultilabelMarginLossRouteMode : uint32_t {
    ROUTE_EMPTY_BATCH = 0,
    ROUTE_ROW_FULL_UB = 1,
    ROUTE_LARGE_C_TILED = 2,
};

enum MultilabelMarginLossReduction : int32_t {
    RED_NONE = 0,
    RED_MEAN = 1,
    RED_SUM = 2,
};

struct MultilabelMarginLossTilingData {
    uint32_t routeMode = 0;       // 0: EmptyBatch, 1: RowFullUb, 2: LargeCTiled
    uint32_t N = 0;               // batch 行数 (1D 输入时为 1; 空 batch 时为 0)
    uint32_t C = 0;               // 类别数 (x 末维, >= 1)
    uint32_t K = 0;               // target 末维长度 (默认等于 C)
    int32_t  reduction = 1;       // 0=none, 1=mean, 2=sum
    uint32_t usedCoreNum = 1;     // 实际启用物理核数 (== blockDim)
    uint32_t basePerCore = 0;     // 每核基础处理行数
    uint32_t pivot = 0;           // 前 pivot 个核各多处理 1 行
    uint32_t cFactor = 0;         // C 方向每段元素数 (FullUB 时 == C; Tiled 时为 64 对齐分段长)
    uint32_t ubFactor = 16;       // 逐行损失暂存/汇总分块大小 (16 对齐)
    uint32_t wsCoreStride = 8;    // mean/sum 每核独占槽位跨步 (8 floats = 32B)
    uint32_t reduceTmpBytes = 4096; // ReduceSum 所需临时空间字节数 (Host 计算)
    uint32_t labelBlock = 16;     // 标签分块重归约粒度 (抑制超长序列累加误差)
    uint32_t reserved = 0;        // 8B 结构体对齐填充
};
#endif
```

### 6.3 CANNJudge 7 文件改造清单

| # | 文件路径（均位于 `MultilabelMarginLoss/code/`） | 核心改造内容 |
| :-: | :--- | :--- |
| 1 | `op_host/multilabel_margin_loss_def.cpp` | 补全 `OpAICoreConfig`（`DynamicCompileStaticFlag`、`DynamicShapeSupportFlag`、`PrecisionReduceFlag` 等）；按 Gate 1 决策确认是否扩展 `target` 支持 `DT_INT64` |
| 2 | `op_host/multilabel_margin_loss_infershape.cpp` | 修复 `y` 形状推导（`none`+2D $\rightarrow$ `{N}`；其余 $\rightarrow$ `{1}` 或 `{}`）；校验 rank $\in \{1, 2\}$、`C > 0`、`target` 形状及 `reduction`；补充 `IMPL_OP_INFERSHAPE(...).InferDataType(...)` |
| 3 | `op_host/multilabel_margin_loss_tiling.cpp` | 解析 `(N, C, K, reduction)` 与 `dtype`；运行时查询 `CoreNumAiv` 与 `UB` 容量；计算 `routeMode`、`cFactor`、`ubFactor`、`reduceTmpBytes`、`usedCoreNum`（含 `MIN_WORK_PER_CORE`）；多核时 `SetScheduleMode(1)` 与 Workspace 计算；精确分发 `FP32/FP16/BF16` `TilingKey` |
| 4 | `op_kernel/multilabel_margin_loss_tiling_data.h` | 替换为 §6.2 定义的 14 字段结构体及路由/归约枚举 |
| 5 | `op_kernel/multilabel_margin_loss_tiling_key.h` | 声明 `FP32(0)`、`FP16(1)`、`BF16(2)` 3 路 `schMode` |
| 6 | `op_kernel/multilabel_margin_loss.cpp` | 按 `schMode` 分别实例化 `float`、`half`、`bfloat16_t` 模板类并传入 `workspace` |
| 7 | `op_kernel/multilabel_margin_loss.h` | 实现 `switch (routeMode)` 分发：`ROUTE_EMPTY_BATCH`、`ROUTE_ROW_FULL_UB`、`ROUTE_LARGE_C_TILED`；实现单核零同步快路径与多核独占槽 Kahan 归约 / `none` 原子汇总路径；严格 `HardEvent` 同步 |

> **本地 UT 同步清单（非提交包文件，Phase 2 需同步更新以保证 `-u` 通过）**：  
> `tests/ut/op_host/test_multilabel_margin_loss_tiling.cpp`、`tests/ut/op_kernel/multilabel_margin_loss_tiling.h`、`tests/ut/op_kernel/test_multilabel_margin_loss.cpp`。

---

## 七、泛化自测用例矩阵与 Gate 1 待拍板决策点

### 7.1 泛化自测用例矩阵（Phase 2 `verifier` 执行基线）

| 用例 ID | 维度 & Shape | `x` / `target` dtype | `reduction` | 目标构造特征 | 重点验证目标 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **T01** | `[4, 6]`（官方样例） | `fp32` / `int32` | `mean` | 随机 `[-1, 5)` | 单核全载、重复计数 `is_target`、对齐 `case.json` |
| **T02** | `[8, 12]` | `fp16` / `int32` | `mean` | 含重复正标签 `[3,2,0,3,0,0]` | FP16 升 FP32 累加精度（`atol/rtol <= 1e-3`） |
| **T03** | `[8, 12]` | `bf16` / `int32` | `sum` | 含重复标签 & `-1` 截断 | **`BF16` 独立 `TilingKey`** + `CAST_RINT` 舍入 |
| **T04** | `[17]`（1D，非 32B 对齐） | `fp32` / `int32` | `none` | 前缀有效 + 尾段 `-1` | 1D 降维为 `(1, 17)`、非对齐 `DataCopyPad`、`y` 形状 |
| **T05** | `[5, 65]`（非 64 对齐） | `fp16` / `int32` | `none` | 全 `-1` 行 + 全正类行 + 越界 `>= C` 行 | 空 target 输出 0、全正类输出 0、`>= C` 跳过、`none` 多行 |
| **T06** | `[7, 13]` | `fp32` / `int32` | `mean` | `[-1, 2, 3, ...]` 与 `[1, -2, 3, ...]` | **首个 `< 0` 即截断**（`-2` 后不继续计数） |
| **T07** | `[64, 1024]`（典型中大包） | `fp32` / `int32` | `mean` | 每行 10~100 个正标签 | 多核均匀切分 + 独占槽 Kahan 合并一致性 |
| **T08** | `[512, 4096]`（大类别全载） | `fp16` / `int32` | `mean` | 密集正标签（$L > 100$） | `ROUTE_ROW_FULL_UB` 极限 UB 容量 + `labelBlock` 精度 |
| **T09** | `[8, 16384]`（超大 `C` 分块） | `fp32` / `int32` | `sum` | 随机标签 + 尾部 `-1` | **`ROUTE_LARGE_C_TILED`** 分段正确性 & 无跨段写污染 |
| **T10** | `[2048, 32]`（高 Batch） | `bf16` / `int32` | `none` | 随机标签 | `none` 多核 `ubFactor` 分块 + `SetAtomicAdd` 无 32B 越界 |
| **T11** | `[0, 8]`（空 Batch） | `fp32` / `int32` | `none`/`mean`/`sum` | 空张量 | `ROUTE_EMPTY_BATCH`：`none->[]`, `sum->0`, `mean->NaN` |
| **T12** | `[2, 4]`（极值稳定性） | `fp32` / `int32` | `none` | 含 `±1e4` / `+inf` 目标位 | `Compares + Select` 目标位屏蔽不产生 `0*inf=NaN` |

---

### 7.2 Gate 1 待拍板决策点（请人类主控确认）

请审核并拍板以下 4 个设计关键分支，确认后即可进入 `[Stage: Impl]` 编码落地：

1. **决策点 1：`InferShape` 中 `y` 在 `reduction = mean / sum` 及 `none`+1D 时的输出形状**
   - **方案 A（推荐）**：设为 **`{1}`**（1 元素 1D 张量）。理由：当前工程 [`case.json`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/MultilabelMarginLoss/code/samples/case.json#L63-L65)、[`reference.py:84-89`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/MultilabelMarginLoss/code/samples/reference.py#L84-L89)（明确标注判题机校验 `{1}`）以及 [`test_aclnn_multilabel_margin_loss.cpp:15`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/MultilabelMarginLoss/code/examples/test_aclnn_multilabel_margin_loss.cpp#L15) 均使用 `{1}`。
   - **方案 B**：设为 **`{}`**（0D 标量）。理由：对齐 PyTorch 与 `ops-nn` 上游 `InferShape`，但存在与判题机 `Expect np.ndarray of dtype[shape]` 校验冲突的风险。

2. **决策点 2：`target` 输入是否扩展支持 `DT_INT64`**
   - **方案 A（推荐）**：在 `def.cpp` 保留 `is_target` 恒为 `DT_INT32` 的前提下，将 `(x, target, y, is_target)` 组合从 3 组扩展为 **6 组**（`x/y ∈ {fp32, fp16, bf16}` × `target ∈ {int32, int64}`），`TilingKey` 同步扩为 6 路。理由：兼容 PyTorch 默认 `int64` 标签输入，且不破坏现有 `int32` 契约。
   - **方案 B**：保持 `def.cpp` 现状仅支持 `target = DT_INT32`（3 路 `TilingKey`）。理由：实现更精简，编译产物更小。

3. **决策点 3：`target` 末维 `K` 是否允许与 `x` 类别数 `C` 不同**
   - **方案 A（推荐）**：`InferShape` 严格校验 `target` 与 `x` 同形（`K == C`），同时 Kernel/`TilingData` 在接口上保留 `K` 字段以低成本兼容。理由：PyTorch、`ops-nn` 与 `aclnnMultilabelMarginLoss` 均要求 `target.shape == x.shape`。
   - **方案 B**：允许 `K != C`（仅校验 2D 时 `N` 相等），完全按 `reference.py` docstring 处理 `(N, K)`。

4. **决策点 4：空 batch（`N == 0`）且 `reduction == mean` 时的返回值约定**
   - **方案 A（推荐）**：输出 `NaN`（`0.0f / 0.0f`），与 `np.mean([])`、`reference.py` 及 `ops-nn` 一致。
   - **方案 B**：输出 `0.0`。
