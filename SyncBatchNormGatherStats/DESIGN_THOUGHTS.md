# SyncBatchNormGatherStats 算子前置深度解构与架构设计思考 (DESIGN_THOUGHTS.md)

> **算子名称**：`SyncBatchNormGatherStats`  
> **所属题库**：华为 ACT 算子开发大赛第一轮（梯队 2）  
> **目标硬件**：Ascend 910B3 (`DAV_2201` / `dav-c220`, SIMD-Membase, UB 192 KiB, CANN 9.0.0)  
> **设计阶段**：`[Stage: Design]`（Gate 1 待确认基线，**严禁在本阶段修改 `SyncBatchNormGatherStats/code/` 下任何源码或配置文件**）  
> **架构师**：`des-syncbngather`

---

## 一、算子规格与接口契约 (Spec Analysis)

综合核对工程骨架 [`sync_batch_norm_gather_stats_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/op_host/sync_batch_norm_gather_stats_def.cpp)、[`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/samples/reference.py)、[`case.json`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/samples/case.json)、[`test_aclnn_sync_batch_norm_gather_stats.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/examples/test_aclnn_sync_batch_norm_gather_stats.cpp) 以及官方 [`ops-nn-master/experimental/norm/sync_batch_norm_gather_stats`](file:///home/bright/win_office/Ascend%20workspace/ascend%E7%AE%97%E5%AD%90%E5%BA%93/ops-nn-master/experimental/norm/sync_batch_norm_gather_stats/op_host/sync_batch_norm_gather_stats_def.cpp)：

### 1.1 输入 / 输出 / 属性契约（以工程 `*_def.cpp` 与 `reference.py` 为准）

| 方向 | 索引 | 参数名 | ParamType | 形状语义 | 注册 Dtype | Format | 说明 |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Input** | 0 | `total_sum` | `REQUIRED` | 2D `[N_ranks, C]` | `DT_FLOAT`, `DT_FLOAT16` | `FORMAT_ND`, `AutoContiguous` | 各卡/设备通道特征一阶和；`N_ranks >= 1`（`case.json` 为 `[1, 6]`） |
| **Input** | 1 | `total_square_sum` | `REQUIRED` | 2D `[N_ranks, C]` | `DT_FLOAT`, `DT_FLOAT16` | `FORMAT_ND`, `AutoContiguous` | 各卡/设备通道特征平方和，shape 与 dtype 须与 `total_sum` 一致 |
| **Input** | 2 | `sample_count` | `REQUIRED` | 1D `[N_ranks]` | `DT_INT32`, `DT_INT64` | `FORMAT_ND`, `AutoContiguous` | 各卡/设备样本计数；长度须等于 `total_sum.dim(0)` |
| **Input** | 3 | `mean` | `REQUIRED` | 1D `[C]` | `DT_FLOAT`, `DT_FLOAT16` | `FORMAT_ND`, `AutoContiguous` | 历史运行均值（running mean），长度须等于 `total_sum.dim(1)` |
| **Input** | 4 | `variance` | `REQUIRED` | 1D `[C]` | `DT_FLOAT`, `DT_FLOAT16` | `FORMAT_ND`, `AutoContiguous` | 历史运行方差（running variance），长度须等于 `total_sum.dim(1)` |
| **Output** | 0 | `batch_mean` | `REQUIRED` | 1D `[C]` | `DT_FLOAT`, `DT_FLOAT16` | `FORMAT_ND`, `AutoContiguous` | 全局批均值，dtype 与 `total_sum` 一致 |
| **Output** | 1 | `batch_invstd` | `REQUIRED` | 1D `[C]` | `DT_FLOAT`, `DT_FLOAT16` | `FORMAT_ND`, `AutoContiguous` | 全局批标准差倒数，dtype 与 `total_sum` 一致 |
| **Output** | 2 | `new_mean` | `REQUIRED` | 1D `[C]` | **`DT_FLOAT`（恒定）** | `FORMAT_ND`, `AutoContiguous` | 更新后运行均值；注意在 `def.cpp` 与 `reference.py` 中恒为 `float32` |
| **Output** | 3 | `new_variance` | `REQUIRED` | 1D `[C]` | **`DT_FLOAT`（恒定）** | `FORMAT_ND`, `AutoContiguous` | 更新后运行方差；注意在 `def.cpp` 与 `reference.py` 中恒为 `float32` |
| **Attr** | 0 | `momentum` | `OPTIONAL` | 标量 `Float` | `float`（默认 `0.1f`） | — | EMA 更新动量因子 |
| **Attr** | 1 | `eps` | `OPTIONAL` | 标量 `Float` | `float`（默认 `1e-05f`） | — | 防除零数值稳定项 $\varepsilon$ |

> **关键契约核对结论**：
> 1. **无 `OPTIONAL` 输入张量，但保留防御性空指针/空 Tensor 处理**：与 `SyncBatchNormGatherStatsWithCounts`（存在 `mean_all`/`invstd_all` 或可选 `running_mean`/`running_var`）不同，本赛题 `sync_batch_norm_gather_stats_def.cpp` 的 5 个输入与 4 个输出全部为 `REQUIRED`（无 `mean_all`/`invstd_all`、`counts` 命名为 `sample_count`、running 状态输入命名为 `mean`/`variance`、更新后输出命名为 `new_mean`/`new_variance`）。即便如此，Host `InferShape`/`Tiling` 仍须以 `GetInputShape`/`GetOptionalInputShape` 做空指针防御，并对 `C == 0`（`aclnnSyncBatchNormGatherStats.md` 声明 `mean`/`variance` 支持空 Tensor）做安全空返回处理。
> 2. **`new_mean` / `new_variance` 恒为 `DT_FLOAT`**：工程骨架 [`sync_batch_norm_gather_stats_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/op_host/sync_batch_norm_gather_stats_def.cpp#L54-L65) 明确将输出 2、3 注册为 `{ge::DT_FLOAT, ge::DT_FLOAT}`，且 [`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/samples/reference.py#L82-L87) 明确注明：*"`batch_mean/batch_invstd` 与输入同 dtype（f16 用例 f16、f32 用例 f32），`new_mean/new_var` 恒 float32"*。这与 `ops-nn-master` 将输出 2、3 设为 `{DT_FLOAT16, DT_FLOAT}` 并由手写 `op_api` 再 Cast 的架构不同——本工程采用自动生成的 `autogen/aclnn_*.cpp`，Kernel 侧写 `new_mean` / `new_variance` 时**必须按 `float`（4B/元素）写回**，绝不能按 `T=half`（2B/元素）写回。
> 3. **硬件配置**：`this->AICore().AddConfig("ascend910b");`。

### 1.2 `op_def` Dtype 配对缺陷与修正

CANN `OpDef` 的 `.DataType({...})` 列表是**按列一一配对**的。当前骨架 [`sync_batch_norm_gather_stats_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/op_host/sync_batch_norm_gather_stats_def.cpp#L12-L65) 仅注册了 2 列：
- 列 0：`(float, float, int32, float, float) -> (float, float, float, float)`
- 列 1：`(float16, float16, int64, float16, float16) -> (float16, float16, float, float)`

该写法遗漏了 **`(float16, int32)`**（`fp16` 最常见测试组合！）与 **`(float, int64)`** 两条合法组合，会导致自动生成的 `aclnnSyncBatchNormGatherStatsGetWorkspaceSize` 直接拒绝 `fp16 + int32` 用例。  
**修正方案**：将 `def.cpp` 扩展为 `{DT_FLOAT, DT_FLOAT16} × {DT_INT32, DT_INT64}` 共 **4 列完整笛卡尔积**（`Format` 与 `UnknownShapeFormat` 同步补齐为 4 个 `ge::FORMAT_ND`）：

| 列索引 | `total_sum` / `total_square_sum` / `mean` / `variance` | `sample_count` | `batch_mean` / `batch_invstd` | `new_mean` / `new_variance` |
| :---: | :---: | :---: | :---: | :---: |
| 0 | `DT_FLOAT` | `DT_INT32` | `DT_FLOAT` | `DT_FLOAT` |
| 1 | `DT_FLOAT` | `DT_INT64` | `DT_FLOAT` | `DT_FLOAT` |
| 2 | `DT_FLOAT16` | `DT_INT32` | `DT_FLOAT16` | `DT_FLOAT` |
| 3 | `DT_FLOAT16` | `DT_INT64` | `DT_FLOAT16` | `DT_FLOAT` |

> 注：若赛题泛化用例不会测试 `DT_BF16`，保持上述 4 列即与 `def.cpp`/`reference.py` 完全一致；是否预留 `DT_BF16` 作为 Gate 1 决策点之一提交人类主控确认。

### 1.3 `InferShape` 校验与推导逻辑修正

当前骨架 [`sync_batch_norm_gather_stats_infershape.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/op_host/sync_batch_norm_gather_stats_infershape.cpp#L16-L32) 直接执行 `*output_shape = *in_shape`（将输入 0/1/2/3 的 shape 分别赋给输出 0/1/2/3），导致输出 0/1 被错误推导为 2D `[N, C]`、输出 2（`new_mean`）被错误推导为 `[N]`（例如 `case.json` 下变为 `[1,6], [1,6], [1], [6]` 而非 `[6], [6], [6], [6]`）。

**修正后的 `InferShapeSyncBatchNormGatherStats` 严格步骤**：
1. **非空指针校验**：获取 5 个输入 shape（`sum_shape`, `square_sum_shape`, `count_shape`, `mean_shape`, `var_shape`）与 4 个输出 shape（`batch_mean_shape`, `batch_invstd_shape`, `new_mean_shape`, `new_var_shape`），任一为 `nullptr` 返回 `ge::GRAPH_FAILED`。
2. **UnknownRank 处理**：若任一关键输入为 `IsUnknownRank()`，则将 4 个输出 shape 的 dimNum 设为 1 并置未知维 `ge::UNKNOWN_DIM` (`-1`)（或依据 `mean_shape` 已知时拷贝其 `[C]`），返回 `ge::GRAPH_SUCCESS`。
3. **秩（Rank）严格校验**：
   - `sum_shape->GetDimNum() == 2` 且 `square_sum_shape->GetDimNum() == 2`；
   - `count_shape->GetDimNum() == 1`、`mean_shape->GetDimNum() == 1`、`var_shape->GetDimNum() == 1`；
   - 否则返回 `ge::GRAPH_FAILED`。
4. **维度一致性校验（兼容动态维 `-1`）**：
   - 令已知正维非 `-1` 时进行等值校验：
     - $N$ 维一致性：`sum_shape[0]`、`square_sum_shape[0]`、`count_shape[0]` 中所有非 `-1` 维度必须相等且非负（`N == 0` 在校验中允许交由 Tiling/Kernel 拦截或按官方 `dim0 > 0` 拒绝，见 §2.3）；
     - $C$ 维一致性：`sum_shape[1]`、`square_sum_shape[1]`、`mean_shape[0]`、`var_shape[0]` 中所有非 `-1` 维度必须相等且 $\ge 0$。
   - 推导出输出通道维 $C_{out}$：从上述 4 个 $C$ 维中取第一个非 `-1` 的确定值；若全为 `-1`，则 $C_{out} = -1$。
5. **写入全部 4 个输出形状**：
   - 将 `batch_mean_shape`、`batch_invstd_shape`、`new_mean_shape`、`new_var_shape` 均设置为 1D `[C_out]`。

---

## 二、数学语义、精度保护与边界条件 (Mathematical Derivation)

### 2.1 多卡统计量聚合通用公式

设设备数为 $N = N_{ranks} \ge 1$，通道数为 $C \ge 0$。输入为：
- $\text{total\_sum} \in \mathbb{R}^{N \times C}$：第 $i$ 张卡上各通道特征之和 $S_{i, c} = \sum_{x \in \mathcal{B}_i} x_c$；
- $\text{total\_square\_sum} \in \mathbb{R}^{N \times C}$：第 $i$ 张卡上各通道特征平方之和 $Q_{i, c} = \sum_{x \in \mathcal{B}_i} x_c^2$；
- $\text{sample\_count} \in \mathbb{Z}^N$：第 $i$ 张卡的局部样本数 $n_i$；
- $\text{mean} \in \mathbb{R}^C$、$\text{variance} \in \mathbb{R}^C$：更新前的 running mean $\mu_{run, c}$ 与 running variance $\sigma^2_{run, c}$；
- 属性：动量 $m = \text{momentum}$、防除零常数 $\varepsilon = \text{eps}$。

对于每个通道 $c \in [0, C)$，聚合计算分为两阶段：

1. **跨设备（沿 $N_{ranks}$ 轴）归约**：
   $$N_{all} = \sum_{i=0}^{N-1} n_i, \qquad S_{all, c} = \sum_{i=0}^{N-1} S_{i, c}, \qquad Q_{all, c} = \sum_{i=0}^{N-1} Q_{i, c}$$
2. **批统计量与 EMA 更新（通道独立逐元素）**：
   $$\mu_{batch, c} = \frac{S_{all, c}}{N_{all}}$$
   $$\sigma^2_{batch, c} = \frac{Q_{all, c}}{N_{all}} - \mu_{batch, c}^2$$
   $$\text{invstd}_{batch, c} = \frac{1}{\sqrt{\sigma^2_{batch, c} + \varepsilon}}$$
   $$\text{new\_mean}_c = (1 - m)\,\mu_{run, c} + m\,\mu_{batch, c}$$
   $$\text{new\_variance}_c = (1 - m)\,\sigma^2_{run, c} + m \cdot \left(\frac{N_{all}}{N_{all} - 1}\right) \cdot \sigma^2_{batch, c}$$

> 注：当 $N_{ranks} = 1$ 时，$N_{all} = n_0$、$S_{all, c} = S_{0, c}$、$Q_{all, c} = Q_{0, c}$，公式无缝退化为单设备统计归约，无需任何跨设备求和。

### 2.2 逐行核对 `reference.py`：TBE FP16 核量化语义与 FP32 累加保护

逐行审阅 [`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/samples/reference.py#L3-L88)，发现了一个**决定赛题评测能否全绿的核心语义事实**：

1. **910B 内置算子实际按 FP16 量化边界执行（[`reference.py:L3-L25`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/samples/reference.py#L3-L25)）**：
   - 910B 原内置 TBE 核本身以 `float16` 为外部数据契约，面对 `float32` 用例时编译期在其外围自动插入 `Cast(fp32->fp16)` 与 `Cast(fp16->fp32)`。
   - **关键证据（`Test_050`）**：当 `total_square_sum = 100.001`（`fp32`）时，经 `fp16` 量化后变为 `100.0`，使得 `batch_var` **恰好为 `0`**，进而 `batch_invstd = 1/sqrt(eps) = 10000`；若直接在 `fp32` 下计算则会得到 `315.86`，直接超出 `rtol=1e-4, atol=1e-4` 阈值而判为 **`Wrong Answer`**！
   - 同样，对于输出 `new_mean` / `new_variance`（虽然接口声明为 `float32`），[`reference.py:L20-L22, L87-L88`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/samples/reference.py#L20-L22) 实测输出值落在 `fp16` 网格上（如 `new_mean = 0.09997559 = fp16(0.1)`、`new_var = 0.89990234 = fp16(0.9)`），对于数值较大的输出（如 $> 10$），纯 `fp32` 输出与 `fp16` 网格值之差会大于 `rtol=1e-4`。
2. **中间运算必须全程在 FP32 中执行（FP16 Cast FP32 累加保护）**：
   - `reference.py` 第 68~80 行明确以 `np.float32(...)` 执行除法、减法、开方倒数与 EMA 乘加（`eps` 也以 `fp32` `1e-5` 参与计算，不回退 `fp16`）。
   - 在 Ascend 910B3 Kernel 中：
     - **FP16 输入**：读入 UB 后首先通过 `Cast(dst_fp32, src_half, RoundMode::CAST_NONE, count)` 转为 `float`（FP32），在 FP32 下完成跨 $N_{ranks}$ 累加及全部方差/invstd/EMA 计算，消除 `half` 累加精度漂移及 `total_square_sum > 65504` 在中间乘方/求和阶段产生的新溢出现象。
     - **FP32 输入（若启用 `reference.py` 量化对齐模式）**：输入 `total_sum`、`total_square_sum`、`mean`、`variance` 搬入 UB 后先执行 `Cast(tmp_half, src_fp32, RoundMode::CAST_RINT, count)` 再 `Cast(src_fp32, tmp_half, RoundMode::CAST_NONE, count)` 完成与 `np.float16(...)` 一致的 RNE 量化；全部中间计算保持在 FP32；写出前再将 4 路 FP32 结果执行一次 `Cast(..., CAST_RINT) -> Cast(..., CAST_NONE)`（其中 `fp16` 模式的 `batch_mean`/`batch_invstd` 只需 `Cast(out_half, res_fp32, CAST_RINT)` 直接写出）。
3. **开方倒数精度保护（禁用低精度 `Rsqrt`）**：
   - 根据知识库 [`rsqrt.md`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/basic_arithmetic/rsqrt.md#L144) 明示：*"使用 Rsqrt 时，half 的算子结果对比误差不满足双千分之一的要求，float 的算子结果对比误差不满足双万分之一的要求，如果需要高精度，建议使用 Div 和 Sqrt 替代实现"*。
   - 因此统一采用 `Adds(batchInvstd, batchVar, eps, cnt)` $\rightarrow$ `Sqrt(batchInvstd, batchInvstd, cnt)` $\rightarrow$ `Duplicate(tmp, 1.0f, cnt)` $\rightarrow$ `Div(batchInvstd, tmp, batchInvstd, cnt)` 计算 $\frac{1}{\sqrt{\sigma^2 + \varepsilon}}$。

### 2.3 边界条件分析表

| 边界场景 | `reference.py` 实测语义 | `ops-nn-master` 现代行为 | 本设计拟定策略（含 Gate 1 确认） |
| :--- | :--- | :--- | :--- |
| **`N_ranks == 1`（单卡）** | 直接用单行统计量计算 | 走向量化快路径 | 独立快路径 `ROUTE_SINGLE_RANK_FAST`，零归约开销 |
| **`N_ranks > 1`（多卡 2~64 及更大）** | `reference.py` 源码注释标注 `total_sum` 为 `[world_size, C]`，但该版 `reference.py` 仅取第 0 行/首元素 | 沿 `N_ranks` 归约 `total_sum`、`total_square_sum` 与 `sample_count` | **必须按真实多卡语义沿 `N_ranks` 轴求和**（`N==1` 时与 `reference.py` 完全等价，且支持泛化多卡用例） |
| **`sample_count_all == 1`** | [`reference.py:L19, L76`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/samples/reference.py#L76) `inv_count_unbias = inf`，导致 `new_variance` 为 `±inf`（若 `batch_var==0` 则 `nan`） | [`ops-nn:L358`](file:///home/bright/win_office/Ascend%20workspace/ascend%E7%AE%97%E5%AD%90%E5%BA%93/ops-nn-master/experimental/norm/sync_batch_norm_gather_stats/op_kernel/sync_batch_norm_gather_stats_kernel.h#L358) 退化为有偏 `momentum`，防 `NaN` | **Gate 1 决策点 #2**：默认提供对齐 `reference.py` 的 IEEE 除法 `countAll / (countAll - 1.0f)`（可由 `TilingData` 位开关切至有偏保护） |
| **`sample_count_all == 0`** | `sum_i / 0` 产生 `±inf` 或 `nan` | `reciprocalCount = 0.0f` 置零保护 | 可通过同一 `strictTbeBehavior` 标志控制，默认按 `reference.py` 还是零保护须与 `count==1` 协同确认 |
| **`batch_var < 0`（浮点抵消）** | 不截断，`var_res` 直接加 `eps` 开方 | 不截断 | 与 `reference.py` 一致：不做 `Max(batchVar, 0)` 截断（除非 `var_res + eps < 0` 触发特殊值） |
| **`C == 0`（空通道）** | 无元素写出 | `aclnn` 直接成功返回 | Host 下发 `ROUTE_EMPTY`，`blockDim = 1`，Kernel 立即 `return` |
| **`N_ranks == 0`** | 非法输入 | `aclnn` 返回 `ACLNN_ERR_PARAM_INVALID` | Host 检查 `N_ranks <= 0` 返回 `ge::GRAPH_FAILED` |
| **大值输入（`half` $>65504$）** | `q16` 阶段即饱和为 `±inf` | `fp32` 原生计算 | `fp16` 输入自带；`fp32` 在 FP16 量化模式按 `CAST_RINT` 饱和，中间累加全程 FP32 |

---

## 三、Ascend 910B3 (`DAV_2201`) 架构适配与禁止清单

本项目严格面向 **Ascend 910B3 (`DAV_2201` / `dav-c220`, SIMD-Membase, CANN 9.0.0)** 开发与调优，严禁混入 Ascend 950 (`arch35` / `DAV_3510`) 专属特性（参见 [`npu-arch/SKILL.md`](file:///home/bright/.gemini/config/skills/npu-arch/SKILL.md)）：

| 架构维度 | Ascend 910B3 (`DAV_2201`) 合法适配方案 | 严禁引入的 Ascend 950 (`arch35`) 特性 |
| :--- | :--- | :--- |
| **执行模型** | 纯 **SIMD-Membase**（`TPipe` + `TQue` / `TBuf` + Vector/MTE 流水） | 严禁 SIMT (`--enable-simt` / `Simt::VF_CALL`) |
| **向量计算指令** | UB `LocalTensor` Vector API：`Add`, `Mul`, `Muls`, `Adds`, `Sub`, `Sqrt`, `Div`, `Duplicate`, `Cast`, `ReduceSum<float, Pattern::Reduce::RA, true>` | 严禁 RegBase (`AscendC::MicroAPI` / `__VEC_SCOPE__`) |
| **DMA 搬运原语** | `DataCopy`（源/目的/长度/stride 全 32B 对齐高速路径）+ `DataCopyPad`（非对齐与尾块搬运） | 严禁 NDDMA (`MultiCopyParams`)、Loop Mode (`SetLoopModePara`)、`PaddingMode::Compact` |
| **DataCopyPad 硬件限制** | `blockCount` 为 `uint16_t`，硬件安全上限 **4095**；GM 侧 stride 单位为**字节**，UB 侧 stride 单位为 **32B Block**；UB 起始地址必须 **32B 对齐** | 严禁假定 `blockCount` 可达 65535；严禁传入负 `srcStride` |
| **类型转换限制** | 依据 [`cast.md`](file:///home/bright/win_office/Ascend%20workspace/cannbot-knowledge-master/knowledge/ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/type_conversion/cast.md#L212-L240)：`half->float` 用 `CAST_NONE`；`float->half` 用 `CAST_RINT`；`int64_t->float` 在 A2 上**不支持 `CAST_NONE`**，仅支持 `CAST_RINT` 等或标量转换 | 严禁对 `int64_t->float` 传入 `RoundMode::CAST_NONE` |
| **运行时资源探测** | Host 侧调用 `GetCoreMemSize(CoreMemType::UB, ubSize)`（910B3 为 `192 KiB = 196,608 B`）与 `GetCoreNumAiv()`（40~48 AIV 核） | 严禁硬编码 UB `192KB`/`248KB` 或固定核数 `40` |

---

## 四、分层路由策略与多核 / UB Tiling (Routing & Tiling)

### 4.1 归约形态抽象：ARA `(A1=1, R=N_ranks, A0=C)`

对照 [`ascendc-tiling-design/references/reduction/patterns.md`](file:///home/bright/.gemini/config/skills/ascendc-tiling-design/references/reduction/patterns.md)：
- 归约对象 `total_sum` / `total_square_sum` 形状为 `[N_ranks, C]`，归约轴为 `axis = 0`（非尾轴）；
- 合轴结果为标准 **ARA 单轴非尾轴归约**：$A_1 = 1,\; R = N_{ranks},\; A_0 = C$；
- 每个通道 $c \in [0, C)$ 在输出 `batch_mean` / `batch_invstd` / `new_mean` / `new_variance` 中占据独立位置，相互正交、零写冲突。

### 4.2 4 路分层路由决策树

Host 侧依据 $(N_{ranks}, C, \text{elemBytes}, \text{coreNum}, \text{ubBudget})$ 唯一确定 `routeMode`，Kernel 侧通过 `switch (tilingData.routeMode)` 真实分发（**禁止退化为单一路径**）：

```text
输入 (N_ranks, C)
  ├─ C == 0                                                    ──▶ ROUTE_EMPTY (0): blockDim=1, 立即返回
  ├─ N_ranks == 1                                              ──▶ ROUTE_SINGLE_RANK_FAST (1): 零归约 1D 流水线
  ├─ N_ranks >= 2 且 (cBlocks >= coreNum/2 或 N_ranks < 256)   ──▶ ROUTE_MULTI_RANK_C_SPLIT (2):
  │     ├─ N_ranks <= nFactor (UB 可全载所有 N 行)               ──▶   子模式: ARA-FullLoad（一次 CopyIn 完成）
  │     └─ N_ranks > nFactor  (沿 N 分块迭代累加，clamp <= 4095) ──▶   子模式: ARA-RowSplit（nChunk 跨块累加）
  └─ N_ranks >= 256 且 cBlocks < coreNum/2 (超大 N 极小 C)      ──▶ ROUTE_LARGE_N_GROUP_REDUCE (3):
        Phase1 多核切分 N_ranks 写入 workspace -> SyncAll() -> Phase2 归并 + 后处理
```

#### 各路由核心设计要点

1. **`ROUTE_SINGLE_RANK_FAST (1)`（`N_ranks == 1` 极速路径）**：
   - 覆盖 `case.json` (`[1, 6]`) 及所有单卡/预聚合场景。
   - 无需 `sumAcc`/`squareAcc` 独立累加清零与 `ReduceSum`，直接搬入单行 `total_sum[0]`、`total_square_sum[0]`、`mean`、`variance`，按 §2.2 流程做一次 Vector 运算并写出 4 个输出；标量 `countAll = static_cast<float>(sampleCountGm.GetValue(0))` 在 `Init` 后直接读取。
   - 当 `cLoop > 1`（超大 `C`）时，开启 `BUFFER_NUM = 2` 双缓冲流水重叠 MTE2 / Vector / MTE3。

2. **`ROUTE_MULTI_RANK_C_SPLIT (2)`（标准多卡 `[N_ranks, C]` 主力路径）**：
   - **主切分方向**：沿 $C$ 轴切分多核，每核独占互不相交的连续通道区间 $[cBase, cBase + cCount)$。
   - **32B 与跨输出类型双对齐原则**：
     - 输出 0/1 在 `T=half` 时为 2B/元素（32B = 16 元素），输出 2/3 恒为 `float` 4B/元素（32B = 8 元素）。
     - 若切分步长 `cBlockAlignBase` 取 **`16` 个元素**（对应 `half` 32B、`float` 64B），则非尾核的起始偏移 `cBase` 和主块长度 `cFactor` **同时满足 2B 和 4B 的 32B 对齐**！
   - **`N_ranks` 维规约实现选择（兼顾小 $N$ 性能与大 $N$ 吞吐）**：
     - 当单次块行数 $n_{cur} \le 16$（覆盖绝大多数 2/4/8/16 卡训练场景）时：在 UB 中执行循环 `Add(sumAcc, sumAcc, sumFp32[row * cAlign], currentCNum)`（直接 Vector 向量加，零 `sharedTmpBuffer` 开销，仅 1~15 条指令，且规避了 `ReduceSum<RA>` 的额外转置整理开销）。
     - 当 $n_{cur} > 16$（例如 32/64/128 卡）时：在 UB 内采用 **二叉树折叠 `Add`（Dichotomy Row Fold）** 或 `ReduceSum<float, Pattern::Reduce::RA, true>`。推荐使用**原地二叉树行折叠 `Add`**（令 `step` 从 $\text{floorPow2}(n_{cur})$ 对半折至 1，先将尾部 `n_cur - p2` 行加到前部，再 `p2 /= 2` 循环 `Add`）：
       - 只需 $O(\log_2 n_{cur})$ 次大向量 `Add`（如 $N=64$ 仅 6 轮向量加！）；
       - 零 `sharedTmpBuffer` 额外占用；
       - 相近量级先加，天然具备二分累加的更高浮点精度（无大数吃小数）；
       - 不受 `ReduceSum<Pattern::Reduce::RA>` 单次 $R \le 255$ 限制（仅受 `DataCopyPad` 硬件 `blockCount <= 4095` 约束）。
   - **ARA-RowSplit（`N_ranks > nFactor`）**：沿 $N$ 轴按步长 $nFactor \le 4095$ 分块迭代搬入，每块先按上述方法归约到 1 行 `[cAlign]` 再 `Add` 进 `sumAcc`/`squareAcc` FP32 累加器；`sample_count` 长度 $\le 32$ 时直接标量读 `sampleCountGm.GetValue(i)`，$> 32$ 时通过 UB `sampleCountQueue` + `HardEvent::MTE2_S` 分块搬入累加。

3. **`ROUTE_LARGE_N_GROUP_REDUCE (3)`（超大 $N_{ranks}$ + 极小 $C$ 兜底路径）**：
   - 当 $C$ 很小（如 $C \le 128$）而 $N_{ranks}$ 极大（如 $N_{ranks} \ge 256$）时，仅切分 $C$ 只能唤醒 1~2 个核，其余 38+ 核空转。
   - 此时将 $N_{ranks}$ 切分为 `groupR` 组（总核数 `usedCores = cBlocks * groupR <= coreNum`），**Phase 1** 各核对分配的 $(cBlock, g)$ 区间求局部 `(sumAcc, squareAcc)` 与局部 `countPart` 并写出至 `workspace`（按 **64B 对齐**槽位防跨核写冲突/cache line 干扰），随后调用 `SyncAll()`；**Phase 2** 由每个 `cBlock` 的首核（`g == 0`）读取该 `cBlock` 下 `groupR` 份部分和归并后完成方差/invstd/EMA 计算并写出最终结果。Routes 0/1/2 下 `workspaceSize = 0`。

### 4.3 小通道保护 (`MIN_BYTES_PER_CORE`) 与 32B 对齐搬运策略

1. **小 Shape 防退化（借鉴 `ConcatD` P0 实测经验）**：
   - 若小通道数强铺 40 核，核启动与调度开销远大于计算时间。
   - 定义每核最小工作量阈值 `MIN_BYTES_PER_CORE = 16384`（16 KB），单通道等效 GM I/O 字节数估算为：
     $$\text{bytesPerChannel} = (2 \cdot N_{ranks} + 2) \cdot \text{sizeof}(T) + 2 \cdot \text{sizeof}(T_{out\_running}) + 2 \cdot \text{sizeof}(T)$$
     其中 `sizeof(T_out_running) = 4`（`new_mean`/`new_variance`），即：
     - `T = float`: $\text{bytesPerChannel} = (2 N_{ranks} + 6) \times 4$ B；
     - `T = half`: $\text{bytesPerChannel} = (2 N_{ranks} + 4) \times 2 + 8$ B。
   - 总有效工作量 $\text{totalWorkBytes} = C \times \text{bytesPerChannel}$；
   - `maxUsefulCores = max(1, totalWorkBytes / MIN_BYTES_PER_CORE)`；
   - 结合最小切分粒度 `MIN_C_PER_CORE = 16`（保证非尾核至少分到 16 元素 = `32B` for fp16 / `64B` for fp32），计算：
     $$\text{usedCores} = \min\big(\text{coreNum},\ \text{maxUsefulCores},\ \lceil C / \text{MIN\_C\_PER\_CORE} \rceil\big)$$
   - 对 `case.json` (`[1, 6]` fp32)：`totalWorkBytes = 192 B` $\rightarrow$ `usedCores = 1`，避免无效多核空转！
   - 对典型 `[8, 4096]` fp32：`totalWorkBytes = 360 KB` $\rightarrow$ `usedCores = 22`；`[16, 16384]` fp32：`2.49 MB` $\rightarrow$ `usedCores = 40`（打满 910B3 全核）。

2. **32B 对齐 `DataCopy` 快路径 vs `DataCopyPad` 通用路径**：
   - 当同时满足：
     1. 起始通道偏移 `(cOffset * sizeof(T)) % 32 == 0` 且 `(cOffset * sizeof(float)) % 32 == 0`（对主块由 `cBlockAlignBase = 16` 自动保证）；
     2. 本次搬运长度 `(currentCNum * sizeof(T)) % 32 == 0`（`new_mean`/`new_variance` 此时也自动满足 `4B` 32B 对齐）；
     3. 对 2D 矩阵搬运：行间跨度 `((cLen - currentCNum) * sizeof(T)) % 32 == 0` 且 `((cLen - currentCNum) * sizeof(T)) / 32 <= 65535` 且 `currentN <= 4095`；
   - 则 CopyIn / CopyOut **直接走原生 `DataCopy`**（无 Pad 引擎开销）；
   - 否则（如 `case.json` 中 `C=6` 仅 24B、或非 16 对齐尾块、或跨度非 32B 倍数时）**安全走 `DataCopyPad`**，且对 `blockCount` 在 Host Tiling 与 Kernel 循环内做**双重 `<= 4095` 钳制**。

---

## 五、UB Buffer 规划与安全同步机制 (UB Budgeting & Sync)

### 5.1 运行时 UB 预算方程

Host 侧运行时获取 `ubSize`（910B3 为 `196,608 B`），扣除 `RESERVED_UB = 16,384 B`（16 KB），得到安全可用上限：
$$\text{ubBudget} = \text{ubSize} - 16384 \quad (\text{910B3 上为 } 180,224\text{ B} \approx 176\text{ KiB})$$

Kernel 内所有通道方向长度统一向上对齐至 `16` 的倍数：
$$c_{align} = \text{CeilAlign}(c_{tile}, 16)$$
此举同时满足：2B (`half`) 与 4B (`float`) 行宽均为 `32B` 的整数倍，且满足 Vector 单元 32B 地址对齐要求。

#### 各路由 UB 空间方程（按最严格情况计算）

1. **`ROUTE_SINGLE_RANK_FAST (1)`（开启 `BUFFER_NUM = 2` 双缓冲，无 $N$ 轴矩阵累加）**：
   - 需同时驻留：
     - 4 路输入 (`total_sum`, `total_square_sum`, `mean`, `variance`)：$4 \times \text{BUFFER\_NUM} \times c_{align} \times \text{sizeof}(T)$
     - 4 路输出 (`batch_mean`, `batch_invstd`, `new_mean`, `new_variance`)：$\text{BUFFER\_NUM} \times c_{align} \times (2\,\text{sizeof}(T) + 2 \times 4)$
     - Vector FP32 计算/Cast 暂存（复用 6 个向量槽）：$6 \times c_{align} \times 4$
   - 公式（`BUFFER_NUM = 2`）：
     - `T = float`: $(16 + 12 + 6) \times 4 \times c_{align} = 136 \cdot c_{align} \le \text{ubBudget} \implies c_{tile\_max} \approx 1312$ 元素（对齐 16）。
     - `T = half`:  $(16 + 4) \times 2 \cdot c_{align} + (8 + 24) \cdot c_{align} = 72 \cdot c_{align} \le \text{ubBudget} \implies c_{tile\_max} \approx 2496$ 元素（注意 `half` 下 `sum/sq/mean/var` 可直接原地 Reuse/Cast，经精细槽位复用后 `T=half` 可进一步降至 `~56 * c_align`）。

2. **`ROUTE_MULTI_RANK_C_SPLIT (2)`（ARA FullLoad / RowSplit）**：
   - Buffer 构成：
     - `sumInBuf` + `sqSumInBuf`：$2 \times \text{BUFFER\_NUM\_N} \times n_{tile} \times c_{align} \times \text{sizeof}(T)$（当 $N$ 需分多块时可取 `BUFFER_NUM_N = 1` 以换取更大 $n_{tile}$×$c_{tile}$，当 `cLoop > 1` 且 UB 充足时取 `2`）；
     - 若 `T = half`（或 `quantizeFp16 == true` 且为 `T = float`）：需要 FP32 Cast 矩阵缓冲（若在 UB 内逐块做 `half->float` 转存或原地从 `sumInBuf` 读取到独立 `sumCastBuf` / `sqCastBuf`）：$2 \times n_{tile} \times c_{align} \times 4$；
     - `sampleCountQueue`：`CeilAlign(min(n_tile, 256), 8) * sizeof(CountT)`（最大 `<= 2048 B`）；
     - 通道常驻缓冲（按单核 `c_tile`）：
       - `sumAccBuf` + `squareAccBuf`：$2 \times c_{align} \times 4$
       - `runningMeanBuf` + `runningVarBuf`（输入 + FP32）：$2 \times c_{align} \times (\text{sizeof}(T) + 4)$
       - `tmp1Buf` + `tmp2Buf`（计算中间量）：$2 \times c_{align} \times 4$
       - `outBuf`（4 路输出，分批/独立写）：$c_{align} \times (2\,\text{sizeof}(T) + 8)$
   - Host 侧**动态求解 $(n_{tile}, c_{tile})$**（优先 `nTile = N_ranks` 走 FullLoad 一次搬入；若 $N_{ranks}$ 过大导致 $c_{tile} < \text{minCTile}$，则沿用 `[256, 128, 64, 32, 16]` 递减搜索 $n_{tile}$ 走 RowSplit；再若 `cLoop` 较大则按大 $C$ 带宽最优策略缩小 $n_{tile}$ 换取更大连续 `blockLen` 以打满 MTE2 突发光带宽）。
   - 全程校验：$\text{totalUBBytes}(n_{tile}, c_{tile}) \le \text{ubBudget}$。

### 5.2 安全同步与红线约束

1. **严禁 `TQueBind`**：防止 CANNJudge 评测机在特定流水线交织下出现同步死锁导致 **TLE**。全部阶段使用独立 `TQue<QuePosition::VECIN, ...>` / `TQue<QuePosition::VECOUT, ...>` 或 `TBuf<TPosition::VECCALC>` + 精确 `HardEvent`。
2. **严禁 `PipeBarrier<PIPE_ALL>`**：禁止使用全局 `PIPE_ALL` 强制串行化流水。
3. **精确 `HardEvent` 配对示例**（使用 `TBuf` 直接交互时）：
   - `sample_count` 搬入后标量读取：`SetFlag<HardEvent::MTE2_S>(id)` $\rightarrow$ `WaitFlag<HardEvent::MTE2_S>(id)`，读取完立即 `SetFlag<HardEvent::S_MTE2>(id)` / `WaitFlag<HardEvent::S_MTE2>(id)`（若同一 buffer 下一循环复用）；
   - `TBuf` 计算结果直接 `DataCopy` / `DataCopyPad` 写出：`SetFlag<HardEvent::V_MTE3>(id)` $\rightarrow$ `WaitFlag<HardEvent::V_MTE3>(id)` $\rightarrow$ 4 路 CopyOut $\rightarrow$ `SetFlag<HardEvent::MTE3_V>(id)` $\rightarrow$ `WaitFlag<HardEvent::MTE3_V>(id)`（下一轮 `cLoop` 复用前等待）；
   - 或通过 `TQue<VECOUT, 1>` / `TQue<VECOUT, 2>` 的 `EnQue`/`DeQue`/`FreeTensor` 自动管理 `V ↔ MTE3` 同步。
4. **32B 地址对齐与跨核写隔离**：
   - `AllocTensor` 与 `TBuf::Get` 基址天然 32B 对齐；行偏移 `row * cAlign` 保证每行起始字节为 32 的倍数；
   - 多核间每个核写 `[cBase, cBase + cCount)`，`cBase` 为 `16` 元素对齐（$\ge 32B$），非对齐尾块仅出现在最后一个核的最后一个 `cTile` 且通过 `DataCopyPad` 按字节截断写出，绝对不会覆盖相邻核数据。

---

## 六、`TilingData` 字段、`TilingKey` 设计与 7 文件改造清单

### 6.1 `SyncBatchNormGatherStatsTilingData` 结构体设计

文件：[`sync_batch_norm_gather_stats_tiling_data.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/op_kernel/sync_batch_norm_gather_stats_tiling_data.h)（纯 POD 平坦结构，共 96 字节，远小于 4096B 上限，支持 `SyncBatchNormGatherStats` 全路由共用单一结构体，避免多结构体切换复杂度）：

```cpp
#ifndef _SYNCBATCHNORMGATHERSTATS_TILING_DATA_H_
#define _SYNCBATCHNORMGATHERSTATS_TILING_DATA_H_

#include <cstdint>

enum SyncBnRouteMode : uint32_t {
    ROUTE_EMPTY = 0,
    ROUTE_SINGLE_RANK_FAST = 1,
    ROUTE_MULTI_RANK_C_SPLIT = 2,
    ROUTE_LARGE_N_GROUP_REDUCE = 3,
};

struct SyncBatchNormGatherStatsTilingData {
    uint32_t routeMode = 0;         // SyncBnRouteMode: 0=Empty, 1=SingleRank, 2=MultiRankCSplit, 3=GroupReduce
    uint32_t blockDim = 1;          // 实际启动 AIV 核数
    uint32_t cFactor = 0;           // 单次 UB 处理的 C 方向元素数 (16 对齐)
    uint32_t nFactor = 0;           // 单次 UB 处理的 N 方向行数 (<= 4095)

    uint64_t nLen = 0;              // N_ranks (total_sum dim0)
    uint64_t cLen = 0;              // C (total_sum dim1)
    uint64_t cPerCore = 0;          // 非尾核分配的 C 元素数 (16 对齐)
    uint64_t cLastCore = 0;         // 尾核分配的 C 元素数

    uint32_t cBlocks = 1;           // 沿 C 切分的核组数 (Route 3 下 blockDim = cBlocks * groupR)
    uint32_t groupR = 1;            // Route 3 下沿 N 归约的分组核数 (Route 0/1/2 为 1)
    uint32_t wsSlotBytes = 0;       // Route 3 workspace 单槽位字节数 (64B 对齐)
    uint32_t flags = 0;             // bit0: quantizeFp16 (对齐 reference.py), bit1: clampCountOne (1=有偏保护, 0=IEEE inf/nan)

    float momentum = 0.1f;          // EMA 动量
    float eps = 1e-5f;              // 防除零 eps
};

#endif
```

> **设计说明**：将 `flags`（`quantizeFp16` / `clampCountOne`）显式写入 `TilingData`，可在不更改结构体和二进制布局的情况下，通过 Host 侧单一配置开关精确控制是否模拟 `reference.py` 的 FP16 量化行为及 `count==1` 行为，并同步更新 `tests/ut/` 中的 TilingData fixture。

### 6.2 `TilingKey` (`schMode`) 模板分发设计

文件：[`sync_batch_norm_gather_stats_tiling_key.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/op_kernel/sync_batch_norm_gather_stats_tiling_key.h)（沿用工程 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL` 机制）：

| `schMode` | 主数据类型 `T` | `sample_count` 类型 `CountT` | 说明 |
| :---: | :---: | :---: | :--- |
| `0` (`SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_0`) | `float` | `int32_t` | FP32 + INT32（含 `case.json`） |
| `1` (`SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_1`) | `float` | `int64_t` | FP32 + INT64 |
| `2` (`SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_2`) | `half` | `int32_t` | FP16 + INT32 |
| `3` (`SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_3`) | `half` | `int64_t` | FP16 + INT64 |

- Host 侧根据 `total_sum->GetDataType()` 与 `sample_count->GetDataType()` 通过 `GET_TPL_TILING_KEY(...)` 选择 `0..3`；
- Kernel 入口 [`sync_batch_norm_gather_stats.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/op_kernel/sync_batch_norm_gather_stats.cpp) 使用 `if constexpr (schMode == ...)` 实例化 `SyncBatchNormGatherStats<T, CountT>`，编译期消除冗余模板分支，控制核内 I-Cache 体积。

### 6.3 CANNJudge 7 核心文件精确改造清单

| # | 文件路径（相对 `SyncBatchNormGatherStats/code/`） | 改造核心内容 |
| :---: | :--- | :--- |
| 1 | `op_host/sync_batch_norm_gather_stats_def.cpp` | 补齐 `{DT_FLOAT, DT_FLOAT16} × {DT_INT32, DT_INT64}` 共 4 列配对（`new_mean` / `new_variance` 在所有列保持 `DT_FLOAT`）；保留 `OPTIONAL` 属性 `momentum=0.1`、`eps=1e-5` 及 `ascend910b`。 |
| 2 | `op_host/sync_batch_norm_gather_stats_infershape.cpp` | 修复输出 shape 推导 bug：校验 5 个输入 rank（2, 2, 1, 1, 1）及 $N$、$C$ 维度一致性（兼容 `-1`），将全部 4 个输出写为 1D `[C]`。 |
| 3 | `op_host/sync_batch_norm_gather_stats_tiling.cpp` | 实现：1) 输入/输出/属性与 dtype/shape 校验；2) 运行时调用 `GetCoreNumAiv()` 与 `GetCoreMemSize(UB)`（扣 16KB 保留区）；3) 4 路 `routeMode` 决策、`MIN_BYTES_PER_CORE = 16KB` 小张量护航、`16` 元素双对齐与 `4095` 钳制、`(cFactor, nFactor)` UB 预算求解；4) `GroupReduce` 时计算 `workspaceSize`（其余路由为 `0`）；5) 下发 `TilingKey (0..3)` 与 `SetBlockDim(usedCores)`。 |
| 4 | `op_kernel/sync_batch_norm_gather_stats_tiling_data.h` | 更新为 §6.1 的 96B `SyncBatchNormGatherStatsTilingData` 平坦结构与 `SyncBnRouteMode` 枚举。 |
| 5 | `op_kernel/sync_batch_norm_gather_stats_tiling_key.h` | 使用 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL` 定义 4 个 `schMode` (`0, 1, 2, 3`) 覆盖 `(float/half) × (int32/int64)`。 |
| 6 | `op_kernel/sync_batch_norm_gather_stats.cpp` | 通过 `if constexpr (schMode == 0..3)` 分发实例化 `SyncBatchNormGatherStats<T, CountT>` 并传入 `workspace` 与 `tilingData`。 |
| 7 | `op_kernel/sync_batch_norm_gather_stats.h` | 实现 `switch (routeMode)` 分发：`ProcessSingleRankFast`、`ProcessMultiRankCSplit`（FullLoad + RowSplit、原地二叉树行折叠 `Add`、`Cast` FP16 量化/保护、`Adds->Sqrt->Div` 高精度倒数、`DataCopy` 32B 快路径 vs `DataCopyPad` `<=4095` 保护、独立 `TQue`/`TBuf` + `HardEvent` 同步）、`ProcessLargeNGroupReduce`（`SyncAll` 两阶段归并）。 |

> 同步说明：进入 `[Stage: Impl]` 修改 `TilingData` 与 `TilingKey` 后，须同步更新 `tests/ut/op_host/test_sync_batch_norm_gather_stats_tiling.cpp` 与 `tests/ut/op_kernel/test_sync_batch_norm_gather_stats.cpp` 中的期望值与 fixture（不提交给 CANNJudge，仅用于本地 UT）。

---

## 七、泛化自测用例矩阵与 Gate 1 待拍板决策点

### 7.1 泛化自验证用例矩阵（`[Stage: Impl]` 执行）

| # | 用例名 | `total_sum` Shape | `dtype` (`T` / `CountT`) | `sample_count` | 覆盖核心验证点 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | `case0_sample_fp32` | `[1, 6]` | `fp32` / `int32` | `[100]` | 首点 `case.json`：非 32B 对齐（24B）、`N=1` 快路径、单核保护 |
| 2 | `test050_q16_precision` | `[1, 4]` | `fp32` / `int32` | `[10]` (`sq=100.001`) | 复现 `reference.py` `Test_050`：`fp16` 量化后 `batch_var==0`、`invstd==10000` |
| 3 | `fp16_int32_unaligned` | `[1, 15]` | `fp16` / `int32` | `[64]` | `def.cpp` 4 列补齐验证、`half` 30B 非 32B 对齐、`new_mean/var` 输出 `fp32` |
| 4 | `fp16_int64_multi_rank` | `[8, 64]` | `fp16` / `int64` | `[16]*8` | `int64_t` `CountT` A2 `CAST_RINT`/标量读取、8 卡归约、`DataCopy` 32B 对齐 |
| 5 | `fp32_int64_large_vals` | `[4, 128]` | `fp32` / `int64` | `[32]*4` | `total_square_sum` 大值（`> 1e4`）FP32 累加保护与精度边界 |
| 6 | `multi_rank_odd_c` | `[16, 129]` | `fp32` / `int32` | `[8..24]` | 16 卡 + 奇数非对齐 `C=129`、多核边界跨 `DataCopyPad` 写隔离 |
| 7 | `multi_rank_n64_binary_fold` | `[64, 512]` | `fp16` / `int32` | `[4]*64` | `N=64 > 16` 原地二叉树行折叠 `Add` 精度与多核切分 |
| 8 | `large_c_multi_cloop` | `[8, 16384]` | `fp32` / `int32` | `[128]*8` | `40+` 核打满、`cLoop > 1` 分片流水与 `32B` `DataCopy` 峰值带宽 |
| 9 | `huge_n_row_split_4095` | `[5000, 64]` | `fp32` / `int32` | `[2]*5000` | `N=5000 > 4095` 触发 `ARA-RowSplit` + `blockCount <= 4095` 钳制 + `Count` 分块 |
| 10 | `huge_n_tiny_c_group` | `[4096, 8]` | `fp32` / `int32` | `[1]*4096` | 触发 `ROUTE_LARGE_N_GROUP_REDUCE` 跨核 `SyncAll` 归并 |
| 11 | `edge_count_one` | `[1, 8]` | `fp32` / `int32` | `[1]` | `sample_count_all == 1` 边界（验证 Gate 1 拍板语义） |
| 12 | `edge_empty_c` | `[4, 0]` | `fp32` / `int32` | `[10]*4` | 空通道 `C=0` 零输出安全返回（`ROUTE_EMPTY`） |

> **内存安全门禁**：对用例 `#1`、`#6`、`#9`、`#10`、`#12` 必跑 `./scripts/opdev sanitize SyncBatchNormGatherStats` (`mssanitizer`)，要求 0 越界写、0 未初始化读、0 同步异常。

---

### 7.2 待人类主控确认的决策点 (Gate 1)

1. **【关键精度对齐】FP32 路径是否按 `reference.py` 启用首尾 FP16 量化舍入？（推荐：启用）**
   - **选项 A（推荐）**：按 [`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/samples/reference.py#L5-L25) 实测语义，FP32 输入进 UB 后先做 `fp32 -> fp16 -> fp32` 量化（中间全 FP32 累加计算，输出前再 `fp16` 舍入写出），确保 CANNJudge 50 条题目测试集（含 `Test_050`）100% 通过。
   - **选项 B**：走纯 FP32 原生精度不做 FP16 量化（在 `Test_050` 及大值输出场景下会偏离 `reference.py` 黄金基准而 `Wrong Answer`）。
   - *说明*：本设计通过 `TilingData::flags` bit0 控制该行为，可在两档间一键切换，但默认行为需 Gate 1 拍板。

2. **【关键边界语义】`sample_count_all == 1` 时 `new_variance` 的无偏系数行为？（推荐：对齐 `reference.py`）**
   - **选项 A（推荐）**：严格对齐 [`reference.py:L76`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/SyncBatchNormGatherStats/code/samples/reference.py#L76)，当 `countAll == 1` 时按 `countAll / (countAll - 1.0f)` 执行（产生 `+inf` / `nan`，与 `np.isclose(..., equal_nan=True)` 匹配）。
   - **选项 B**：采用 `ops-nn-master` 保护逻辑，当 `countAll <= 1` 时退化为有偏系数 `momentum`（若 CANNJudge 存在 `count==1` 用例且标杆由 `reference.py` 生成，选项 B 会因有限值 vs `inf/nan` 不一致而 `Wrong Answer`）。

3. **【Dtype 注册范围】`def.cpp` 是否仅扩展 `{DT_FLOAT, DT_FLOAT16} × {DT_INT32, DT_INT64}`（4 列），还是额外补充 `DT_BF16`？**
   - **建议（推荐）**：保持与工程骨架 `def.cpp`、`reference.py` 及官方 910B `ops-nn-master` 一致的 `{DT_FLOAT, DT_FLOAT16} × {DT_INT32, DT_INT64}` 4 列组合（不主动引入 `DT_BF16`，因 910B 上 `Cast`/`new_mean` 语义未在 `reference.py` 中定义）。
