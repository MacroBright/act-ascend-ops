# CtcLossV2 离线代码审计与 C++ 仿真验收报告 (VERIFY_REPORT.md)

> **算子名称**：`CtcLossV2`  
> **验收阶段**：Wave 2 离线深度审计 + 本地 C++/Python 双路由仿真闭环（当前 CANNLab 910B3 占用，上板构建/测试/消毒待硬件恢复后补跑）  
> **验证者**：`verify-w2b`  
> **验收结论**：**PASS（离线审计与双路由仿真全绿，含 1 轮 3 类 Bug 闭环修复复检）**

---

## 一、7 核心文件逐项审计清单

| # | 文件路径（相对 `CtcLossV2/code/`） | 审计要点 | 状态 |
| :-: | :--- | :--- | :-: |
| 1 | `op_host/ctc_loss_v2_def.cpp` | 扩展 6 组 dtype（`{DT_FLOAT, DT_FLOAT16, DT_BF16} × {DT_INT32, DT_INT64}`）；为 `input_lengths`/`target_lengths` 配置 `.ValueDepend(OPTIONAL)`；保留 `blank`/`reduction`/`zero_infinity` 属性与 `ascend910b` | PASS |
| 2 | `op_host/ctc_loss_v2_infershape.cpp` | 校验 3D/2D `log_probs`、1D/2D `targets`、`input_lengths`/`target_lengths`、`blank`；推导 `neg_log_likelihood`（`[N]` 或 2D 时 `[]`）与 `log_alpha`（`[N, T, 2*s_max+1]`，非 Const 时 `-1`）；绑定 `InputsDataDependency({2, 3})`；已补齐 `InferDataTypeCtcLossV2` 并挂载 `.InferDataType(...)` | PASS |
| 3 | `op_host/ctc_loss_v2_tiling.cpp` | 运行时查 `GetCoreNumAiv()`/`GetCoreMemSize(UB)`（扣 16KB 保留区）与 `GetLibApiWorkSpaceSize()`；优先从 `log_alpha` `dim[2]` 反推 `U` 与 `s_max`（规避 `aclnn` 设备张量空指针）；空张量（`N==0` 或 `T==0`）安全早退；按 `batchAlign = 32 / sizeof(TProb)` 分组实现 `neg_log_likelihood` 与 `log_alpha` 双输出严格 32B 写互斥；两级路由 `ROUTE_SMALL_S_UB_DP`（0 Workspace）与 `ROUTE_LARGE_S_GM_CHUNK`（`userWsBytes + sysWsSize`）；`probBatchT <= 64 <= 4095`；绑定 `TilingInputsDataDependency({2, 3})` | PASS |
| 4 | `op_kernel/ctc_loss_v2_tiling_data.h` | 18 × `int64_t` = 144B，经 `g++ -std=c++17 -Wall -Wextra -Werror -Wpadded` 确认 0 隐式 padding、单位与 Host/Kernel 100% 一致 | PASS |
| 5 | `op_kernel/ctc_loss_v2_tiling_key.h` | 6 路 `schMode`（`0..5`）覆盖 `{float, half, bfloat16_t} × {int32_t, int64_t}` | PASS |
| 6 | `op_kernel/ctc_loss_v2.cpp` | 6 路 `if constexpr` 独立模板实例化；Route 1 通过 `AscendC::GetUserWorkspace(workspace)` 隔离系统区，Route 0 传 `nullptr` | PASS |
| 7 | `op_kernel/ctc_loss_v2.h` | 完整实现双路由：`ProcessSmallSUbDp`（UB Ping-Pong + 批量 `B_t` CopyIn + UB `Gather` 发射概率/右移 + 大 C 切片 Gather + 1D 分块前缀扫描 + `[start(t), end(t))` 剪枝窗口）与 `ProcessLargeSGmChunk`（`tileS=512` Workspace 分块 + 流式窗口快进）；全路径 FP32 累加、`all(-inf)` 保护、`zero_infinity`、`T_n==0`/`T_n<L_n`/`L_n==0`/负标签边界、`DataCopy` 全 32B 校验否则 `DataCopyPad`（`blockCount <= 4095` + 右填充清零）；全路径零 `TQueBind`、零 `PIPE_ALL`、零 950 API | PASS |

### 静态红线核查
- 禁用 API 扫描（`TQueBind|PIPE_ALL|__simt_vf__|AscendC::Reg|PaddingMode|NDDMA`）：**0 命中**。
- 多核 32B 写所有权核查：`batchAlign = 32 / sizeof(TProb)`（FP32 为 8，FP16/BF16 为 16），各核组起点 `nStart = g * batchAlign` 满足 `nStart * sizeof(TProb) % 32 == 0` 且 `nStart * T * U * sizeof(TProb) % 32 == 0`，`neg_log_likelihood` 与 `log_alpha` 均严格 32B 互斥无跨核 RMW。
- UB 尾槽初始化与同步核查：已闭环修复 `ComputeTailLoss`、`WriteLossGroupToGm` 未初始化尾槽及 `wsFinal`/`blankProb` 流水线同步风险。

---

## 二、Bug 发现与修复闭环记录

| 编号 | 级别 | 位置 | 问题描述与复现 | 修复确认 |
| :-: | :-: | :--- | :--- | :-: |
| **CTC-B1** | Real Bug (Logic) | `op_kernel/ctc_loss_v2.h:1374-1424` | `ProcessLargeSGmChunk` 流式窗口游标在 `initRemain = s_i + repeats - t_i + 1 > 0`（如 `C01` `T=10, s=8, repeats=2` 与 `C05` `T=12, s=10, repeats=5`）时未快进 `s_inc` 游标，导致 `start` 与 Route 0 / `reference.py` 错位、`log_alpha` 失败 | 已修复并复检通过：循环前按 `skipStart = s_i + repeats - t_i + 1` 快进游标，越界增量默认 `0` |
| **CTC-B2** | Real Bug (`initcheck`) | `op_kernel/ctc_loss_v2.h:610-623`, `690-718` | `ComputeTailLoss` 未初始化 `scalarVec[1..7]` 即执行 `Exp/Adds/Ln(..., 8U)`；`WriteLossGroupToGm` 的 `half`/`bf16` 分支当 `groupCount < 16` 时未清零 `lossFp32[groupCount..15]` 即 `Cast(..., 16U)` | 已修复并复检通过：`ComputeTailLoss` 前置 `Duplicate(..., 0.0f, 8U)` + `V_S`；`WriteLossGroupToGm` 清零 `[groupCount..15]` |
| **CTC-B3** | Real Bug (Sync) | `op_kernel/ctc_loss_v2.h:786-796`, `1652-1671` | `ProcessLargeSGmChunk` 读 `wsFinal` 前缺 `MTE3 -> S` 同步，存在 GM MTE3→MTE2 乱序；`GatherEmitLogProbsLargeC` 读 `blankProb` 后缺 `S -> MTE2` / `S -> V` 防 WAR 同步 | 已修复并复检通过：读 `wsFinal` 前补 `SyncMTE3ToS()`；读 `blankProb` 后补 `SyncSToMTE2()` / `SyncSToV()` |
| **CTC-M1** | Minor | `op_host/ctc_loss_v2_infershape.cpp:232-246` | 缺少 `InferDataType` 注册（对照 `DESIGN_THOUGHTS.md §6.3`） | 已补齐 `InferDataTypeCtcLossV2` 并挂载 `.InferDataType(...)` |

---

## 三、离线 C++ / Python 双路由仿真验证结果

仿真工程位于 `/tmp/verify_ctc_offline/test_ctc_matrix.py`（编译 `libctc.so` 并逐样本对照 [`CtcLossV2/code/samples/reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/CtcLossV2/code/samples/reference.py)）：

| 用例 | Shape / 参数特征 | 路由 | `neg_log_likelihood` | `log_alpha` | 状态 |
| :--- | :--- | :---: | :---: | :---: | :-: |
| `C01_case0_T10_N1_s8` | `T=10, N=1, C=5, s=8, repeats=2, blank=0` | Route 0 & 1 | `28.103514 == 28.103514` | 全元素一致 | PASS |
| `C02_multibatch_uneven` | `T=20, N=4, C=8, T_n=[20,12,5,18], L_n=[6,4,6,3], zero_inf=True` | Route 0 & 1 | 一致 (`<= 1e-4`) | 全元素一致 | PASS |
| `C03_1d_targets_L0` | `T=15, N=4, C=7`, 1D 变长 `targets`, `L_n=[3,0,5,2], blank=6` | Route 0 & 1 | 一致 (`<= 1e-4`) | 全元素一致 | PASS |
| `C04_empty_T0_L0` | `T_n=[0,0,5], L_n=[0,3,0], zero_inf=False` | Route 0 & 1 | `[0.0, +inf, ...]` 精确一致 | 全 `-inf` / 精确一致 | PASS |
| `C05_unreach_repeats_bug` | `T=12, N=1, C=6, s=10, repeats=5` (`t_i < s_i + repeats`) | Route 0 & 1 | `+inf == +inf` | 全元素一致 | PASS |
| `C06_large_S550_chunked` | `T=1200, N=1, C=8, s=550` ($U=1101 > 512$, 多 chunk) | Route 1 | `804.347 == 804.34717` | 全元素一致 | PASS |

---

## 四、待 CANNLab 910B3 恢复后补跑清单

- [ ] `./scripts/opdev build CtcLossV2`（验证 CANN 9.0.0 910B3 实机编译与 6 路模板实例化）
- [ ] `./scripts/opdev test CtcLossV2`（验证 `case.json` 及 FP16/BF16/INT64/1D/大 C/大 S 泛化用例真机精度）
- [ ] `./scripts/opdev sanitize CtcLossV2`（验证 `mssanitizer` `memcheck` / `initcheck` / `synccheck` 0 报错）
- [ ] `./scripts/opdev record CtcLossV2`（采集 `msprof op` 性能基线，进入 Phase 3 调优）


---

## 五、CANNLab 910B3 真机实测记录（CANN 9.1.0，验收员：`npu-runner`）

### 5.1 标准样例与内存安全审计
- **`./scripts/opdev test CtcLossV2`**：`exit 0`（修复移除 `.ValueDepend(OPTIONAL)` 与 `GetPlacement()` 保护后）
  - 构建产物：`/mnt/workspace/huawei_ACT_ascend/CtcLossV2/code/build/custom_opp_ubuntu_aarch64.run`
  - 实测输出：
    ```text
    Sample data generated.
    PASS: neg_log_likelihood.bin, mismatched=0/1
    PASS: log_alpha.bin, mismatched=0/170
    PASSED
    ```
- **`mssanitizer --tool=memcheck`（case=0）**：`exit 0`
  - 核：`CtcLossV2_b73a5b182e25640b3ac6e5e8ad36981b_0`
  - 实测输出：`[mssanitizer] Sanitizer finished on kernel CtcLossV2_b73a5b182e25640b3ac6e5e8ad36981b_0. No error detected.`（**0 errors**）。

### 5.2 910B3 泛化边界真机回归（8/8 PASS）
- 脚本目录：远端 `/tmp/gen_910b_CtcLossV2`（链接 `ctc_loss_v2_custom/op_api/lib/libcust_opapi.so`，对照 `samples/reference.py`，覆盖 `fp32/fp16/bf16 × int32/int64`、非零 `blank=6`、`N=4` 不等长+`zero_infinity=True`、`N=16` 多核、不可达 repeats `+inf`、Route 1 `T=1200, s_max=550` 分块与空张量 `N=0`）：
  ```text
  [PASS] fp32_i32_repeats_T10_N1_s8 (T=10, N=1, s_max=8, float32/int32, max_nll_err=0.00e+00)
  [PASS] fp16_i32_T15_N1_s6 (T=15, N=1, s_max=6, float16/int32, max_nll_err=1.42e-03)
  [PASS] bf16_i64_blank6_T16_N1_s5 (T=16, N=1, s_max=5, bfloat16/int64, max_nll_err=1.68e-02)
  [PASS] multibatch_fp32_N4_uneven (T=20, N=4, s_max=6, float32/int32, max_nll_err=3.81e-06)
  [PASS] multicore_fp32_N16_T12 (T=12, N=16, s_max=5, float32/int64, max_nll_err=9.54e-07)
  [PASS] unreach_repeats_zeroinf_false (T=12, N=1, s_max=10, float32/int32, max_nll_err=0.00e+00)
  [PASS] route1_largeS_550_chunked (T=1200, N=1, s_max=550, float32/int32, max_nll_err=1.46e-03)
  [PASS] empty_N0_T10 (N=0, empty ok)
  ```
- **结论**：`CtcLossV2` 910B3 真机全绿验收通过。

---

## 六、Phase 5 官网反馈整改与 910B3 对抗矩阵验收（验收员：`npu-verify`）

### 6.1 官网评测反馈与根因修复
- **官网反馈**：`[CTCLossV2]: [Execution failed] returncode=2` + `ACL error 161002`（`ACLNN_ERR_PARAM_INVALID`）。
- **根因**：
  1. `op_host/ctc_loss_v2_def.cpp` 仅注册 9 组 dtype（缺失 `(targets=INT64, lens=INT32)` 及 `input_lengths`/`target_lengths` 独立混用 `INT32`/`INT64`），`ctc_loss_v2_tiling.cpp` 同步拒收；
  2. `ctc_loss_v2_infershape.cpp` / `ctc_loss_v2_tiling.cpp` 拒收 0D 标量 `input_lengths`/`target_lengths`（2D `log_probs`/`N=1`）、未从 2D `log_alpha` `[T, U]` 反推 `alphaLen`、拒收带尾填充的 1D `targets` 及 `N==0 || T==0` 时 `C==0` 空张量。
- **修复**：扩充 `ctc_loss_v2_def.cpp` 至完整 24 组 `{FP32, FP16, BF16} × {INT32, INT64}^3`；Tiling/Kernel 拆分 `inLenIsInt64` 与 `tgtLenIsInt64`；放行 0D 长度张量、2D `log_alpha`、带尾填充 1D `targets` 与空张量 `C==0`。

### 6.2 静态 ELF 符号检查
- 编译产出的 `CtcLossV2_*.o`：`.data=0x08`（仅 `g_opSystemRunCfg`）、`.bl_uninit=0x18`（仅框架符号）、零 `.bss`、零用户可变 device global。

### 6.3 910B3 真机验收与 21 用例对抗边界矩阵（全部 PASS）
- **`./scripts/opdev test CtcLossV2`**：`exit 0`（`PASS: neg_log_likelihood.bin 0/1`, `PASS: log_alpha.bin 0/170`, `PASSED`）。
- **`./scripts/opdev sanitize CtcLossV2`**（`mssanitizer --tool=memcheck`）：`exit 0`，**No error detected (0 errors)**（`CtcLossV2_b73a5b182e25640b3ac6e5e8ad36981b_0`）。
- **远端 `/tmp/adv_910b_CtcLossV2` 对抗矩阵（21/21 PASS）**：
  - 覆盖：3D `[T,N,C]` & 2D `[T,C]` `log_probs`、2D 填充 / 1D 拼接 / 1D 带尾填充 `targets`、0D 标量长度、`FP32`/`FP16`/`BF16` × `INT32`/`INT64` 全组合及三路整型混用（`i64/i32/i32`、`i32/i64/i32`、`i64/i32/i64`）、`blank!=0`、`zero_infinity=true/false`、`reduction=none/mean/sum`、`t_i < s_i + repeats`、`s_i == 0`、`t_i < s_i`、Route 1 大 `S=180, T=400`、`N==0` / `T==0` 空张量。
- **Phase 5 验收结论**：**PASSED**。
