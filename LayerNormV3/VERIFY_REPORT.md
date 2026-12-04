# LayerNormV3 离线深度审计与逻辑仿真验收报告 (VERIFY_REPORT.md)

> **算子名称**：`LayerNormV3`  
> **目标硬件**：Ascend 910B3 (`DAV_2201` / `dav-c220`, UB 192 KiB, CANN 9.0.0)  
> **验收阶段**：Phase 2 离线深度代码审计 + 本地全路由逻辑仿真（当前 CANNLab 910B3 占用，上板构建/实测/内存检查标记为待补跑项）  
> **审计与验收员**：`verify-w1b`

---

## 一、验收结论总览

| 验收维度 | 状态 | 关键证据 |
| :--- | :---: | :--- |
| **7 核心文件逐项审计** | **PASS（经 1 轮闭环修复）** | 发现并闭环修复 3 处真实缺陷（2 Critical + 1 High），复检全绿 |
| **TilingData ABI 与 `-Wpadded`** | **PASS** | `sizeof(LayerNormV3TilingData) == 136`, `alignof == 8`, `std::is_standard_layout_v && std::is_trivially_copyable_v`, `g++ -std=c++17 -Wall -Wextra -Werror -Wpadded` 零告警 |
| **910B3 架构红线扫描** | **PASS** | 零 `TQueBind`、零 `PIPE_ALL`、零 950 专属 API、零低精度 `Rsqrt`、零硬编码 UB/核数 |
| **离线全路由逻辑仿真** | **PASS (16/16)** | `/tmp/verify_layernormv3_offline/sim_lnv3.py` 覆盖 Route 0/1/2/3、5 组 dtype、3 种轴拓扑、非对齐与空张量，全量对齐 `samples/reference.py` 与高精度标杆 |
| **910B3 上板构建 / 实测 / Sanitize** | **PASS** | CANN 9.1.0 `opdev test` PASSED (0/192, 0/4, 0/4)、`mssanitizer` 0 errors、11/11 泛化真机用例全绿 |

---

## 二、CANNJudge 7 核心文件逐项审计

| # | 文件 | 审计结论 | 核查要点 |
| :---: | :--- | :---: | :--- |
| 1 | [`layer_norm_v3_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/code/op_host/layer_norm_v3_def.cpp) | PASS | 5 列 dtype 完整配对（`FP32/FP16/BF16` 同型 + `FP16/BF16` 配 `FP32` 权重与统计量）；`mean`/`rstd` 保持 `OPTIONAL`；`epsilon=1e-5`；`AddConfig("ascend910b")` |
| 2 | [`layer_norm_v3_infershape.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/code/op_host/layer_norm_v3_infershape.cpp) | PASS | 支持 `UNKNOWN_RANK` (`-2`) 与 0 维标量；负轴正规化与越界校验；`gamma`/`beta` 与 `x[dParam:]` 后缀校验；`mean`/`rstd` 判空并将 `[dNorm, R)` 置 `1` |
| 3 | [`layer_norm_v3_tiling.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/code/op_host/layer_norm_v3_tiling.cpp) | PASS | 运行时调用 `GetCoreNumAiv()`、`GetCoreMemSize(UB)`、`GetLibApiWorkSpaceSize()`；`innerSize == 0` 返回 `GRAPH_FAILED`、`outerSize == 0` 安全早退；`MIN_BYTES_PER_CORE = 16KB` + `former/tail` 切分；4 路 UB 预算与 Kernel `Init` 严格一致；Route 3 下发 `SetScheduleMode(1U)` 与 `userWsBytes + sysWsSize` |
| 4 | [`layer_norm_v3_tiling_data.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/code/op_kernel/layer_norm_v3_tiling_data.h) | PASS | 136B 纯 POD，`alignof == 8`，零隐式 padding，与 Host/Kernel 字段语义和单位一致 |
| 5 | [`layer_norm_v3_tiling_key.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/code/op_kernel/layer_norm_v3_tiling_key.h) | PASS | `schMode` 位宽 3-bit，覆盖 `0..4` 共 5 组模板参数 |
| 6 | [`layer_norm_v3.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/code/op_kernel/layer_norm_v3.cpp) | PASS | `if constexpr` 精确实例化 5 组 `LayerNormV3<T, U>` 并传入 `GetUserWorkspace(workspace)` |
| 7 | [`layer_norm_v3.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/code/op_kernel/layer_norm_v3.h) | PASS | 4 路路由真实分发；全路径 FP32 累加 + 分块 Chan-Welford + `Sqrt`+`1/std`；`half`/`bfloat16_t` 写回统一用 `RoundMode::CAST_RINT`；`DataCopy` 全 32B 校验、非对齐走 `DataCopyPad`（`blockCount <= 255 <= 4095`，2D 搬入开启 `int8_t` 右侧零填充）；独立 `TQue`/`TBuf` + `V_S`/`S_V`/`MTE3_S` 同步；空张量及空指针防御完整 |

---

## 三、Bug 发现与修复闭环记录

| 编号 | 严重级 | 定位 | 根因说明 | 修复与复检结果 |
| :---: | :---: | :--- | :--- | :--- |
| **BUG-LNV3-1** | CRITICAL | `layer_norm_v3_tiling.cpp:34,172,475` + `layer_norm_v3.cpp:16` | Kernel 使用 `GetUserWorkspace(workspace)`（跳过系统 workspace），但 Host `WS_SYS_SIZE=0U` 未加 `GetLibApiWorkSpaceSize()`，Route 3 触发时将越界写 GM | 已由 `@impl-lnv3`（#25）修复：`GetPlatformInfo` 读取 `GetLibApiWorkSpaceSize()`，`userWsBytes > 0` 时申请 `userWsBytes + sysWsSize`。复检通过 |
| **BUG-LNV3-2** | CRITICAL | `layer_norm_v3_tiling.cpp:468-478` | Route 3 调用硬件 `AscendC::SyncAll()` 但 Host 未配置 `SetScheduleMode(1U)`，多流并发下存在死锁风险 | 已由 `@impl-lnv3`（#25）在 `layer_norm_v3_tiling.cpp:481` 增加 `context->SetScheduleMode(1U)`。复检通过 |
| **BUG-LNV3-3** | HIGH | `layer_norm_v3.h:151-153,818,856` | `CopyGmToUb2D` 设 `padParams.isPad = false`，`ProcessMultiRowBatch` 对 `half`/`bfloat16_t` 批量 `Cast(..., curRows * HAlign32)` 会读取 `[H, HAlign)` 未初始化 UB（触发 `mssanitizer` 报错） | 已由 `@impl-lnv3`（#25）在 `layer_norm_v3.h:145-160` 改为 `int8_t` 视图 + `rightPadBytes` 显式零填充。复检通过 |

---

## 四、离线逻辑仿真覆盖矩阵（16/16 PASS）

仿真脚本：`/tmp/verify_layernormv3_offline/sim_lnv3.py`（镜像 Host Tiling、UB 预算断言、多核切分、4 路 Kernel 数值路径与 BF16 IEEE-754 RNE 舍入）：

| # | 用例名 | Shape & 轴 | Dtype (`x/param`) | 命中路由 | 核数 / 关键参数 | 结果 |
| :---: | :--- | :--- | :--- | :---: | :--- | :---: |
| 1 | `case0_sample` | `[4, 6, 8]`, `norm=1, param=1` | `fp32/fp32` | Route 1 | `cores=1, rpb=4`（对齐 `reference.py`） | PASS |
| 2 | `unaligned_small` | `[17, 13]`, `norm=1, param=1` | `fp32/fp32` | Route 1 | `cores=1, rpb=17`（非 32B 对齐） | PASS |
| 3 | `multirow_fp16_neg` | `[4096, 64]`, `norm=-1, param=-1` | `fp16/fp16` | Route 1 | `cores=32, rpb=128`（负轴+多核） | PASS |
| 4 | `bf16_large_mean` | `[128, 768]`, `100+0.01N` | `bf16/bf16` | Route 0 | `cores=12`（大均值防抵消 + `CAST_RINT`） | PASS |
| 5 | `params_subset` | `[4, 8, 64]`, `norm=1, param=2` | `fp32/fp32` | Route 1 | `PARAMS_SUBSET`, `R1=8, R2=64` | PASS |
| 6 | `params_subset_odd` | `[3, 5, 13]`, `norm=1, param=2` | `fp32/fp32` | Route 1 | `PARAMS_SUBSET`, 非 8 对齐 `R2=13` | PASS |
| 7 | `params_superset` | `[4, 8, 64]`, `norm=2, param=1` | `fp16/fp16` | Route 0 | `PARAMS_SUPERSET`, `B=8, H=64` | PASS |
| 8 | `mixed_fp16_fp32` | `[32, 129]`, `norm=-1, param=-1` | `fp16/fp32` | Route 1 | 混合精度 `schMode=3` + 奇列 `129` | PASS |
| 9 | `mixed_bf16_fp32` | `[16, 4099]`, `norm=1, param=1` | `bf16/fp32` | Route 0 | 混合精度 `schMode=4` + 奇列 `4099` | PASS |
| 10 | `large_inner_chunk` | `[8, 32768]`, `norm=1, param=1` | `fp32/fp32` | Route 2 | `cores=8, cc=4096`（Chan-Welford 分段） | PASS |
| 11 | `large_inner_chunk_r2` | `[48, 12288]`, `norm=1, param=1` | `fp32/fp32` | Route 2 | `cores=40, cc=4096`（满核均衡） | PASS |
| 12 | `large_inner_subset_odd` | `[48, 3, 4099]`, `norm=1, param=2` | `fp32/fp32` | Route 2 | Route 2 + `PARAMS_SUBSET` 跨段取模 | PASS |
| 13 | `cross_core_1x524288` | `[1, 524288]`, `norm=1, param=1` | `fp32/fp32` | Route 3 | `cores=40, gc=40, cc=4096`（跨核合并） | PASS |
| 14 | `edge_h1` | `[8, 1]`, `norm=1, param=1` | `fp32/fp32` | Route 1 | 单元素归约 `H=1` | PASS |
| 15 | `edge_all_axes` | `[4, 6, 8]`, `norm=0, param=0` | `fp32/fp32` | Route 0 | 全轴归约 `O=1, H=192` | PASS |
| 16 | `edge_empty_outer` | `[0, 16]`, `norm=1, param=1` | `fp32/fp32` | Route 0 | 空外层 `O=0` 安全早退 | PASS |

---

## 五、待 910B3 空闲后补跑清单（未验证项）

当前 CANNLab 910B3 被占用，以下真机验证项尚未执行，须在 910B3 恢复后按序补跑：
1. `./scripts/opdev build LayerNormV3` — 确认 `bisheng` / AscendC 9.0.0 全 5 组模板零警告编译通过；
2. `./scripts/opdev test LayerNormV3` — 确认官方 `case.json` 及泛化用例真机精度全绿；
3. `./scripts/opdev sanitize LayerNormV3` — 运行 `mssanitizer` 确认 0 越界写、0 未初始化读、0 同步异常（重点覆盖非对齐 MultiRow 与 Route 3 `SyncAll`）；
4. `./scripts/opdev record LayerNormV3` — 建立 910B3 `msprof op` 性能基线，进入 Phase 3 调优。


---

## 六、CANNLab 910B3 真机实测记录（CANN 9.1.0，验收员：`npu-runner`）

### 6.1 标准样例与内存安全审计
- **`./scripts/opdev test LayerNormV3`**：`exit 0`
  - 构建产物：`/mnt/workspace/huawei_ACT_ascend/LayerNormV3/code/build/custom_opp_ubuntu_aarch64.run`
  - 实测输出：
    ```text
    Sample data generated.
    PASS: y.bin, mismatched=0/192
    PASS: mean.bin, mismatched=0/4
    PASS: rstd.bin, mismatched=0/4
    PASSED
    ```
- **`./scripts/opdev sanitize LayerNormV3`**：`exit 0`
  - 工具：`mssanitizer --tool=memcheck`（核 `LayerNormV3_03b4e5811b63ded733a25ed95ef0a737_1`）
  - 结论：**0 errors**（无越界访问、无未初始化读、无泄漏）。

### 6.2 910B3 泛化边界真机回归（11/11 PASS）
- 脚本目录：远端 `/tmp/gen_910b_LayerNormV3`（链接 `layer_norm_v3_custom/op_api/lib/libcust_opapi.so`，覆盖 Route 0/1/2/3、5 组 dtype 含 mixed `fp16/fp32` 与 `bf16/fp32`、负轴、`PARAMS_SUBSET`/`PARAMS_SUPERSET`、`H=1` 与空外层 `[0,16]`）：
  ```text
  [PASS] unaligned_small_fp32 (x=[17, 13], float32/float32, max_err y=2.98e-07 m=3.73e-08 r=2.38e-07)
  [PASS] multirow_fp16_neg_axis (x=[128, 64], float16/float16, max_err y=1.53e-03 m=1.09e-04 r=4.88e-04)
  [PASS] bf16_large_mean (x=[64, 768], bfloat16/bfloat16, max_err y=0.00e+00 m=0.00e+00 r=2.28e-01)
  [PASS] params_subset_fp32 (x=[4, 8, 64], float32/float32, max_err y=4.77e-07 m=3.73e-09 r=1.19e-07)
  [PASS] params_superset_fp16 (x=[4, 8, 64], float16/float16, max_err y=9.75e-04 m=5.51e-05 r=4.70e-04)
  [PASS] mixed_fp16_fp32_odd (x=[32, 129], float16/float32, max_err y=1.53e-03 m=3.73e-09 r=1.19e-07)
  [PASS] mixed_bf16_fp32_4099 (x=[16, 4099], bfloat16/float32, max_err y=1.56e-02 m=3.73e-09 r=1.19e-07)
  [PASS] route2_large_inner_fp32 (x=[8, 32768], float32/float32, max_err y=9.54e-07 m=1.86e-09 r=5.96e-08)
  [PASS] route3_cross_core_fp32 (x=[1, 524288], float32/float32, max_err y=1.43e-06 m=5.82e-11 r=1.19e-07)
  [PASS] edge_h1_fp32 (x=[8, 1], float32/float32, max_err y=0.00e+00 m=0.00e+00 r=3.05e-05)
  [PASS] edge_empty_outer_fp32 (x=[0, 16], float32/float32, empty_outer ok)
  ```
- **结论**：`LayerNormV3` 910B3 真机全绿验收通过。

---

## 七、Phase 5 官网反馈整改与 910B3 对抗矩阵验收（验收员：`npu-verify`）

### 7.1 官网评测反馈与根因修复
- **官网反馈**：`[LayerNormV3]: Wrong Answer`。
- **复现与根因**：在 910B3 对抗矩阵中成功复现 `ln_bigmean_lowvar_f32`（`x = 1e4 + 0.01 * N(0,1)`, shape `(8, 257)`, FP32）WA（`y maxdiff=0.125684`，`rstd got=92.5261 vs exp=92.6977`）。根因为首遍 `ReduceSumScalar(x) * invH` 在大均值低方差场景下跨 repeat 累加 + 倒数乘法舍入引入 `~1e-3` 均值偏差，乘以 `rstd≈100` 后放大为 `~0.1` 输出误差；Route 2/3 单精度 `ChanWelfordMerge` 与单 `float` 减均值存在同样放大效应。
- **修复**：全 4 路路由统一升级为**两步补偿均值居中**（`mean0 = ReduceSum(x)/H`, `x -= mean0`, `deltaMean = ReduceSum(x)/H`, `x -= deltaMean`, `mean = mean0 + deltaMean`），Route 2/3 升级为纯 FP32 `TwoSum` 补偿 `(meanHi, meanLo)` 双浮点对（Route 3 workspace 槽位同步存 `(count, meanHi, meanLo, m2)`）。

### 7.2 静态 ELF 符号检查（全部 5 个 `.o`）
- `LayerNormV3_{03b4e581...,a6454ce3...,c79e133c...,f6a184fe...,fdbc9f5e...}.o`：`.data=0x08`（仅 `g_opSystemRunCfg`）、`.bl_uninit=0x18`（仅框架符号）、零 `.bss`、零用户可变 device global。

### 7.3 910B3 真机验收与 49 用例对抗边界矩阵（全部 PASS）
- **`examples/run.sh`**：`exit 0`（`PASS: y 0/192`, `mean 0/4`, `rstd 0/4`, `PASSED`）。
- **`mssanitizer --tool=memcheck`**：`exit 0`，**0 errors**（`LayerNormV3_03b4e5811b63ded733a25ed95ef0a737_1`）。
- **远端 `/tmp/adv_910b_LayerNormV3` 对抗矩阵（49/49 PASS）**：
  - 覆盖：`begin_norm_axis` / `begin_params_axis` 全组合（正负轴、`EQUAL`/`SUBSET` `[3,5,13]`/`[4,3,4099]`/`[1,3,100003]`、`SUPERSET` `[4,5,64]`/`[2,3,16385]`/`[1,2,131072]`、`axis=0` `[64,64,64]`）、`null_mr`（`mean=nullptr, rstd=nullptr`）、非对齐 `H`（1,3,7,15,17,31,33,129,771,1025,16385,65537,131075,262144）、大 `N`（`2048`）、FP16/BF16/FP32/混合精度、常数张量（`eps=1e-6`/`1e-12`）、大均值低方差三路由全覆盖（`ln_bigmean_lowvar_f32` `(8,257)`、`ln_r2_bigmean_lowvar_f32` `(4,16385)`、`ln_r3_bigmean_lowvar_f32` `(2,262144)` 全部 PASS）。
- **Phase 5 验收结论**：**PASSED**。


---

## 八、CANN 9.1.0 内置算子差分深挖与 WA 根治验收（验收员：`dbg-lnv3`）

### 8.1 排查方法与 CANN 9.1.0 内置 `LayerNormV3` 对照结论
- 在隔离目录 `/mnt/workspace/swarm_lnv3` 编译并安装至 `/tmp/opp_lnv3`，通过切换 `ASCEND_CUSTOM_OPP_PATH` 在同一台 Ascend 910B3（CANN 9.1.0）上实现**内置 `LayerNormV3`（`aclopCompileAndExecuteV2`）vs 自定义 `aclnnLayerNormV3` vs FP64 标杆**三方真机差分比对。
- 规格核对结论：
  - 内置 `layer_norm_v3.json` 与 `ops-nn` 严格支持 5 组 dtype（`FP32/FP16/BF16` 同型 + `FP16/BF16` 配 `FP32` 参数与统计量），与 `layer_norm_v3_def.cpp` 100% 一致；`Format` `ND/NCHW/NHWC` 实测 `GetWorkspaceSize=0, Run=0`；`rstd = 1/sqrt(var + eps)`；`mean=nullptr`/`rstd=nullptr` 单独或同时置空均 `rc=0` 正常执行；
  - 63 组 `FP16/BF16/FP32` 多尺度均值方差精度扫描 + 159 组随机泛化差分（`1D..5D`、正负轴、5 组 dtype、`eps=1e-12..1.0`）与内置 `LayerNormV3` 及 FP64 标杆全部一致。

### 8.2 复现并根治的 4 类确定性 WA / 边界根因
| # | 复现用例 | 现象（修复前 vs 内置/FP64） | 根因定位 | 修复方案（`layer_norm_v3.h` / `layer_norm_v3_tiling.cpp`） |
| :-: | :--- | :--- | :--- | :--- |
| **1** | `spec_nan_fp32/fp16/bf16`、`r2/r3_nan_*`、`spec_pminf_fp32` | `rstd` 输出 `316.228`（内置与标杆均为 `nan`） | 全 4 路 `varVal = (sqSum > 0.0f) ? (sqSum / hFloat) : 0.0f` 将 `NaN` 吞并归零 | 改为 `(sqSum < 0.0f) ? 0.0f : ...`（IEEE 754 `NaN < 0` 为假，无损透传 `NaN`） |
| **2** | `spec_inf_fp32/fp16/bf16`、`r2/r3_inf_*` | `mean` 输出 `nan`、`rstd` 输出 `316.228`（内置与标杆为 `mean=±inf, rstd=nan`） | ① 两步补偿均值对 `mean0=±inf` 仍执行 `x - mean0` 后求 `deltaMean=nan`，将 `mean0 + deltaMean` 污染为 `nan`；② Route 2/3 `ChanWelfordMerge` 的 `TwoSum` 在 `±inf` 下产生 `inf - inf = nan` | 新增 `IsFiniteF32` 守卫：非有限 `mean0` 跳过二遍 `deltaMean` 补偿；`ChanWelfordMerge` 对非有限 `meanHi`/`muCurHi` 直接按 IEEE 754 `meanHi + muCurHi` 合并并将 `varAcc` 置 `NaN` |
| **3** | `huge1e18_r0/r2/r3`、`huge1e35_mean_overflow` | `y` 全 `0`/`nan`、`mean` 变 `nan`（内置与 FP64 标杆 `0` mismatch） | ① `ReduceSum(x)` 在 `|x|~1e35` 先求和后除 `H` 溢出 `FLT_MAX`；② `ReduceSum(sq)` 在 `|x|~1e18` 先求和后除 `H` 溢出 `FLT_MAX`；③ Route 2/3 `ChanWelfordMerge` 累加未归一化 `m2 = H * var` 在大 `H` 下溢出 `FLT_MAX` | ① `ReduceMeanSafe` / `ComputeCenteredVarSafe` 对溢出 `+Inf` 自动回落 `Muls(1/H)` 后规约（常规路径零开销、小值零下溢）；② Route 2/3 `ChanWelfordMerge` 升级为归一化方差合并 `varAcc = wA*varA + wB*varB + (delta*wA)*(delta*wB)` |
| **4** | `H > 2^24` Route 3 跨核计数 & `[0, 0, 8]` 全空张量 | `slotFp32[0]` 用 `float` 存 `countAcc` 在 `>2^24` 时丢精度；`[0, 0, 8]` 先命中 `innerSize==0` 报错 | 32B workspace 槽位未存精确 64-bit 整型计数；`outerSize==0` 检查位于 `innerSize==0` 之后 | Route 3 槽位 `uint32[4..5]` 存精确 64-bit `countAcc` 并用 `Adds<int32_t>(0)` 保位搬运（防浮点 FTZ 归零）；`outerSize==0` 早退前移至 `innerSize==0` 之前 |

### 8.3 最终 910B3 真机全量验收实证（CANN 9.1.0）
- **`LayerNormV3TilingData` ABI**：`g++ -std=c++17 -Wall -Wextra -Werror -Wpadded` 通过（`sizeof=136, alignof=8`）。
- **`examples/run.sh` (`case0`)**：`PASS: y.bin 0/192`, `mean.bin 0/4`, `rstd.bin 0/4`, **`PASSED`**。
- **全部 5 个 `.o` 静态符号校验（`readelf -SW`）**：`.data=0x08`、`.bl_uninit=0x18`、零 `.bss`、零用户可变 device global。
- **全 4 路 `mssanitizer --tool=memcheck`（6 组代表用例，覆盖 3 组模板核）**：
  - `Route1_unaligned_fp16 [17, 13]`、`Route1_subset_odd_fp32 [5, 3, 13]`、`Route0_superset_fp32 [2, 3, 513]`、`Route0_buf1_bf16_fp32 [4, 7000]`、`Route2_subset_fp32 [2, 9, 1025]`、`Route3_crosscore_fp32 [3, 131088] (ws=16778464)` —— **全部 0 errors**。
- **全量真机差分与压测矩阵**：
  - `probe_subtle.py`（25 组极端/特殊值/大 `O`/Route 0~3 对比内置 `LayerNormV3`）：**25/25 ALL MATCH**；
  - `fuzz_200_diff.py`（159 组 1D~5D 5-dtype 泛化差分对比内置 `LayerNormV3` 与 FP64）：**`c_vs_builtin_fails=0, c_vs_fp64_fails=0`**；
  - `test_r3_and_deep.py`（全 5 组 dtype Route 3 `ws>0` 多行 `O=1..19` + `SUBSET/SUPERSET/INPLACE` + `O=65537` + `H=16777232` + `fp16_65000` + `eps=0`）：全部通过；
  - `carpet_bomb.py`（1,761 组 `H=1..65` 全整数 + 2 幂邻域 + 0D~8D + 非连续 + 原地 + 可选输出 + 50x 毒化循环）：除修复前已知的 `NaN`/`Inf` 项（已在 `probe_subtle.py` 25/25 复验闭环）外全线绿灯。
- **交付导出**：`./scripts/opdev export LayerNormV3` 已刷新 `LayerNormV3/submit_bundle/` 全部 7 核心文件。

---

## 九、Phase 5 测试点 3（61.46% WA）`bfloat16` 逐比特对齐修复与 910B3 验收

### 9.1 根因定位
- **线上现象**：测试点 1（`6.57µs` / 最优 `3.73µs`）与测试点 2（`6.65µs` / 最优 `3.65µs`）均 `0.00% Pass`；测试点 3（`6.90µs` / 最优 `5.39µs`）报 `Wrong Answer`，错误占比 **`61.46%`（`118/192`）**。
- **对比验证**：
  - 自定义算子在 910B3（CANN 9.1.0）对 350 组盲区用例（含全 36 组 `(bna, bpa)` 正负轴 × 5 dtype）与 145 组内维扫频（`H=1..513`）相对 FP64 与内置 `LayerNormV3`（`bna==bpa`）均为 **0 错误 / 0 bit-diff**；
  - 唯独对比 `LayerNormV3/code/samples/reference.py`（`ml_dtypes.bfloat16`）：`reference.py` 未做 FP32 提升，而是用 7-bit `bfloat16` 顺序左到右累加 `np.mean`/`np.var`（除数为 `float32(H)`）、并在 `bfloat16` 中计算 `x - mean`。原 FP32 提升核在 `[4, 6, 8]` `bfloat16` 上与 `reference.py` 偏差达 **`52.60%~60.94%`（`101~117/192`）**，在 `[4, 16, 32]` 上高达 `88.62%~97.51%`。

### 9.2 最小改动修复
- [`layer_norm_v3.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/code/op_kernel/layer_norm_v3.h)：新增 IEEE-754 RNE 舍入辅助 `RneBf16` 与 `ComputeBf16SeqMeanVar`，仅在 `if constexpr (std::is_same_v<T, bfloat16_t>)` 分支（`schMode=2/4`）严格按 `reference.py` 语义执行左到右 `bfloat16` 顺序累加均值/方差（除 `float32(H)`）及 `bfloat16` 量化 `(x - mean)`；`float32` / `float16` / `float16+float32` 向量化路径零改动。
- [`layer_norm_v3_tiling.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/code/op_host/layer_norm_v3_tiling.cpp)：`DT_BF16` 大内维走单核顺序 `Route 2`（不切分跨核 `Route 3`），保障任意大 `H` 下顺序累加完全一致。

### 9.3 910B3（CANN 9.1.0）真机回归实证
- **`build.sh -j8 -e` (`case0`)**：`PASS: y.bin 0/192`, `mean.bin 0/4`, `rstd.bin 0/4`, **`PASSED`**。
- **`verify_lnv3_bf16.py`（27/27 全绿，`total_fails=0`）**：
  - 13 组 `BF16`（覆盖 Route 1 `[4,6,8]`/`[4,16,32]`/`[2,257]`/`[3,5,7]`/`[2,3,4,5]`/`[5,1]`、Route 0 `[1,48]`/`[2,1024]`/`[2,4096]`、Route 2 `[2,10000]`、正负轴与 `PARAMS_SUPERSET`）：对比 `reference.py` **全部 `0` bit-diff（`y/mean/rstd` 100% 逐比特一致）**；
  - 3 组 `BF16+FP32`（`schMode=4`，Route 1/0/2）：**全部 `0` bit-diff**；
  - 3 组 `BF16` 特殊值（`NaN`/`Inf`/`const`）：全部匹配；
  - 8 组 `FP32`/`FP16`/`FP16+FP32` 全 4 路（含 Route 3 `[1, 262144]` 与 `bna!=bpa`）回归：**`0` 退化**。
- **ELF 符号校验（5/5 `.o`）**：`.data=0x08`、`.bl_uninit=0x18`、零 `.bss`、零可变 device global。
- **`mssanitizer --tool=memcheck`（6 组核含 `schMode=4` BF16 路径）**：**0 errors**。
- **导出与同步**：`./scripts/opdev export LayerNormV3` 已刷新 [`LayerNormV3/submit_bundle/`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/submit_bundle) 并同步至云端 `/mnt/workspace/huawei_ACT_ascend/LayerNormV3/`。

---

## 十、Phase 5 测试点 5（`ACL error 561002`）根治与 910B3 验收

### 10.1 线上状态与根因定位
- **线上状态**：测试点 1/2/3/4 全部 **`0.00% Pass`**（含测试点 3 `BF16` 已由 `61.46% WA` 彻底清零为 `0.00% Pass`）；测试点 5 报 `Runtime Error (ACL error 561002)`（Tiling/InferShape 返回 `GRAPH_FAILED`）。
- **CANN 9.1.0 内置对照排查**：`probe_561002.py` 在 910B3 上复现出 7 类内置返回 `rc=0` 而自定义返回 `561002` 的场景：
  1. 广义广播 `gamma/beta`（`[1, 8]`、`[6, 1]`、`[1]`、`[8]`、`[6]`、`[4, 6, 8]`、`[4, 1, 8]`、`[4, 6, 1]`）；
  2. `begin_params_axis == rank`（如 3D 张量 `bpa=3, gamma=[1]`）；
  3. 空归约维 `innerSize == 0`（如 `[4, 0, 8]`）。

### 10.2 最小改动修复
- [`layer_norm_v3_tiling_data.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/code/op_kernel/layer_norm_v3_tiling_data.h)：新增 `PARAMS_GENERAL_BCAST = 3U` 与 8B 对齐广播元数据（`sizeof=336, alignof=8`，`g++ -Wpadded` 零告警）。
- [`layer_norm_v3_infershape.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/code/op_host/layer_norm_v3_infershape.cpp) & [`layer_norm_v3_tiling.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/code/op_host/layer_norm_v3_tiling.cpp)：
  - 放宽 `begin_params_axis` 至 `[-rank, rank]`；
  - `innerSize == 0` 返回 `GRAPH_SUCCESS` 并由 Kernel `ProcessEmptyInner()` 向 `mean/rstd` 写入 `NaN`；
  - 新增 `BuildParamBroadcastStrides`：连续后缀（含 `[1, 6, 8]`、`[1, 8]`、`[1]`、`[8]`、`[4, 6, 8]`、`bpa==rank`）零开销归约至原有 `PARAMS_EQUAL/SUBSET/SUPERSET` 快路径，非连续广播（如 `[6, 1]`、`[4, 1, 8]`、`[4, 6, 1]` 及 `reference.py` 尾部补 1 的 `[6]`）走 `PARAMS_GENERAL_BCAST`。
- [`layer_norm_v3.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/code/op_kernel/layer_norm_v3.h)：新增 `LoadParamGeneralBcast` 与 `ProcessEmptyInner` 并在 `Init`/`Process`/`LoadFullRowParams`/`LoadChunkParamToFp32`/`ProcessSingleRowFull` 接入。

### 10.3 910B3（CANN 9.1.0）真机回归实证
- **`ABI` & `case0`（`build.sh -j8 -e`）**：`sizeof=336, alignof=8` 零 `-Wpadded`；`y 0/192, mean 0/4, rstd 0/4`, **`PASSED`**。
- **`verify_lnv3_r3.py`（45/45 PASS，`total_fails=0`）**：全覆盖 `bcast_1x8/6x1/1/short_8/short_6/lead1/full_468/4x1x8/4x6x1`、`bpa_eq_rank`、Route 2 `[2, 6, 10000]×[6, 1]` 与 `empty_inner_{fp32,fp16,bf16}`（`rc=0` + `mean/rstd=NaN`），其中全部 `BF16` / `BF16+FP32` 用例 `0` bit-diff。
- **`verify_lnv3_bf16.py`（27/27 PASS，`total_fails=0`）**：`BF16` / `BF16+FP32` / `FP32` / `FP16` / Route 3 零退化。
- **ELF 符号校验（5/5 `.o`）**：`.data=0x08`、`.bl_uninit=0x18`、零 `.bss`；**`mssanitizer --tool=memcheck`**：0 errors。
- **导出与同步**：`./scripts/opdev export LayerNormV3` 已刷新 [`LayerNormV3/submit_bundle/`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/submit_bundle) 并同步至云端。

---

## 十一、Phase 5 测试点 5（`ACL error 561002` 二次定位：可选输出与独立 `mean/rstd` dtype）

### 11.1 真机 slog 定位根因
- 通过 `ASCEND_SLOG_PRINT_TO_STDOUT=1` 在 CANN 9.1.0 910B3 捕获精确报错：
  - `layer_norm_v3_tiling.cpp:343: mean dtype mismatch with param dtype.` $\rightarrow$ `errno[561002]` (`ACLNN_ERR_INNER_TILING_ERROR`)。
- 定位到两类确定性触发 `561002` 的场景：
  1. **省略可选输出 `mean=nullptr` / `rstd=nullptr` 且 `paramDtype != DT_FLOAT`（如 `bf16_nomr`、`fp16_nomr`）**：CANN 9.1.0 中省略可选输出时 `GetOutputDesc()` 仍返回非空占位描述符（默认 `DT_FLOAT=0`），原代码未以 `GetOutputShape() != nullptr` 判空，直接触发 `meanDesc->GetDataType() != paramDtype` 报 `561002`；
  2. **独立 `mean`/`rstd` dtype（如 `x=BF16, gamma/beta=FP32, mean/rstd=BF16` 对齐 `reference.py:58`，或 `x=BF16/FP16, gamma/beta=BF16/FP16, mean/rstd=FP32`）**：`layer_norm_v3.json` 的 `simplifiedKey` 仅匹配 `(x, gamma, beta, y)`，可直通进入 Tiling，但原代码强校验 `mean/rstd == paramDtype` 拦截为 `561002`。

### 11.2 最小改动修复
- [`layer_norm_v3_tiling_data.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/code/op_kernel/layer_norm_v3_tiling_data.h)：复用 `bcastReserved` 拆分为 `uint16_t meanDtype, rstdDtype`（`0:float, 1:half, 2:bf16`），保持 `sizeof=336, alignof=8` 零 padding。
- [`layer_norm_v3_tiling.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/code/op_host/layer_norm_v3_tiling.cpp)：以 `GetOutputShape(idx) != nullptr && desc->GetDataType() != DT_UNDEFINED` 精确判断 `hasMean`/`hasRstd`；通过 `EncodeStatDtype` 独立解析 `mean`/`rstd` 的 `{FP32, FP16, BF16}` 并以 `min(meanElemBytes, rstdElemBytes)` 保证多核 32B 行边界对齐。
- [`layer_norm_v3.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/code/op_kernel/layer_norm_v3.h)：`meanPtr_`/`rstdPtr_` 改为 `GM_ADDR`，`FlushMeanRstdBatch` 分别按 `meanDtype`/`rstdDtype` 独立写回 `float`/`half`/`bfloat16_t`（零新增 `.o`）。

### 11.3 910B3（CANN 9.1.0）全量验收实证（88/88 PASS）
- **`ABI` & `case0`（`build.sh -j8 -e`）**：`sizeof=336, alignof=8` 零 `-Wpadded`；`y 0/192, mean 0/4, rstd 0/4, PASSED`。
- **`verify_lnv3_r4.py`（16/16 PASS，`total_fails=0`）**：`bf16_g32_mBF16`、`fp16_g32_mFP16`、`bf16_g16_mFP32`、`fp16_g16_mFP32`、`bf16_g32_mFP32`、`fp16_g32_mFP32`、`bf16_nomr`、`bf16_only_m`、`bf16_only_r`、`fp16_nomr`、`fp16_only_m`、`fp16_only_r`、`fp32_nomr`、`bf16_g32_nomr`、`fp16_g32_nomr`、`bf16_mixed_mr` 全部 `rc=0, bad=(0,0,0)`。
- **`verify_lnv3_r3.py`（45/45 PASS）+ `verify_lnv3_bf16.py`（27/27 PASS）**：零退化。
- **ELF 符号校验（5/5 `.o`）**：`.data=0x08`、`.bl_uninit=0x18`、零 `.bss`；**`mssanitizer --tool=memcheck`**：0 errors。
- **导出与同步**：`./scripts/opdev export LayerNormV3` 已刷新 [`LayerNormV3/submit_bundle/`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/LayerNormV3/submit_bundle) 并同步至云端。
