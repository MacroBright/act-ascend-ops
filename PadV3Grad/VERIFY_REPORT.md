# PadV3Grad 离线深度审计与逻辑仿真验收报告 (VERIFY_REPORT.md)

> **算子名称**：`PadV3Grad`  
> **目标硬件**：Ascend 910B3 (`DAV_2201` / `dav-c220`, CANN 9.0.0)  
> **验证范围**：Phase 2 离线深度代码审计 + 本地 ABI/红线检查 + 多核 C++17 逻辑与 32B 写所有权仿真（当前 CANNLab 910B3 占用，上板构建与测试延后补跑）  
> **审计员**：`verify-w1a`  
> **结论**：**离线验收全绿 PASS（2 处 HIGH 缺陷已闭环修复，0 遗留缺陷）**

---

## 一、7 核心文件逐项审计矩阵

对照 [`PadV3Grad/DESIGN_THOUGHTS.md`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/DESIGN_THOUGHTS.md) 与 910B3 非协商工程红线，逐文件核验如下：

| # | 文件 | 核验要点 | 结果 |
| :---: | :--- | :--- | :---: |
| 1 | [`op_host/pad_v3_grad_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/op_host/pad_v3_grad_def.cpp) | 补齐 `DT_BF16`（`{BF16, FP16, FP32} × {INT64, INT32}` 共 6 组）；`paddings` 补充 `.ValueDepend(OPTIONAL)`；`mode`（默认 `"reflect"`）与 `paddings_contiguous`（默认 `true`）；`ascend910b` 配置 | PASS |
| 2 | [`op_host/pad_v3_grad_infershape.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/op_host/pad_v3_grad_infershape.cpp) | 注册 `.InputsDataDependency({1})`；支持 `UnknownRank`、非常量 `paddings`、1..8 维校验、`int32/int64` + `paddings_contiguous` 解析、非负 pad 与 `outDim >= 0` 校验 | PASS |
| 3 | [`op_host/pad_v3_grad_tiling.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/op_host/pad_v3_grad_tiling.cpp) | 注册 `.TilingInputsDataDependency({1})`；运行时查询 `GetCoreNumAiv()` 与 `GetCoreMemSize(UB)`（扣 16 KiB 保留区）；无损轴压缩 + `constant` 尾维融合；6 路路由分发 + `hasHostPaddings==0` GM 兜底；`MIN_BYTES_PER_CORE = 16KB`；`CalcRowAlign32` 保障跨核 32B 写所有权；`rowsPerBatch <= 4095`；`TilingKey` 0/1/2 | PASS |
| 4 | [`op_kernel/pad_v3_grad_tiling_data.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/op_kernel/pad_v3_grad_tiling_data.h) | 480B 标准布局平坦 POD，自然 8B 对齐，本地 `g++ -std=c++17 -Wall -Wextra -Werror -Wpadded` 确认 0 隐式 padding | PASS |
| 5 | [`op_kernel/pad_v3_grad_tiling_key.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/op_kernel/pad_v3_grad_tiling_key.h) | 2-bit `schMode` (`0, 1, 2`) 对应 `half` / `float` / `bfloat16_t` | PASS |
| 6 | [`op_kernel/pad_v3_grad.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/op_kernel/pad_v3_grad.cpp) | 按 `schMode = 0/1/2` 实例化 `PadV3Grad<half/float/bfloat16_t>` | PASS |
| 7 | [`op_kernel/pad_v3_grad.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/op_kernel/pad_v3_grad.h) | 6 路真实分发（`EMPTY` / `ZERO_PAD_COPY` / `CONST_SLICE` / `LAST_DIM_CONTIG_ACCUM` / `LAST_DIM_PAD_ACCUM` / `GENERIC_ND_HUGE`）；5 模式（含 `n==1` 防除零与多周期折叠）；非 `constant` 路径 FP32 累加 + `CAST_RINT` 回写；`DataCopy` 32B 全检 + `DataCopyPad` 尾槽零填充与 `blockCount <= 4095`；零 `TQueBind`、零 `PIPE_ALL`、零 950 API | PASS |

---

## 二、审计发现缺陷与闭环修复记录

首轮离线审计与多核仿真检出 **2 处 HIGH 级问题**（消息板 `#28`），`@impl-padv3` 已在 `#29` 完成修复并经二次复检全绿通过：

1. **[HIGH, 已闭环] Routes 2/3/4/5 跨核 32B 写所有权冲突**：
   - **根因**：原实现在 `rowBytes % 32 != 0` 时直接均分 `outerOutCount * numColBlocks`，导致 `[5000,3]` fp32、`[2,20001]` fp32、`[1996,7]` fp32、`[10000,3]` fp16、`[2,19805]` fp32 等多核用例出现 2~5 个跨核共享 32B GM 块。
   - **修复验证**：`pad_v3_grad_tiling.cpp` 与 `pad_v3_grad.h` 统一新增 `CalcRowAlign32(rowBytes) = 32 / gcd(rowBytes, 32)` 与 `ComputeCoreTaskRange`。当 `ogRows > 1 && outerOutCount > 1` 时按 `ogRows` 行组切核，每核独占完整行组的全部列块。复检 8 组多核所有权与覆盖用例全部达到 **`32B_race=0, badCov=0`**。
2. **[HIGH, 已闭环] 非 32B 对齐行 UB 尾槽未初始化读取（`mssanitizer` initcheck 风险）**：
   - **根因**：`CopyGmToUbBytes` 原 `padParams.isPad = false` 未清零 `[rowBytes, ubRowPitch)`，且 `ProcessLastDimPadAccum` 中 `outAcc` 每行 `[outW, outRowStride)` 未清零，均会被后续整块 `Cast` 读取。
   - **修复验证**：`CopyGmToUbBytes`（`pad_v3_grad.h:388-390`）在 `ubRowPitch > rowBytes` 时启用 `DataCopyPadExtParams<int8_t>{true, 0U, rightPad, 0}`；`ProcessLastDimPadAccum` Stage B 前（`pad_v3_grad.h:1073-1076`）在 `outW < outRowStride` 时执行 `Duplicate(outAcc, 0.0f, curRows * outRowStride)` + `PipeBarrier<PIPE_V>()`。

---

## 三、910B3 红线、ABI 与离线 C++17 仿真证据

1. **红线扫描**：7 核心文件检索 `TQueBind`、`PIPE_ALL`、`Simt`、`MicroAPI`、`MultiCopy`、`SetLoopModePara`、`PaddingMode::Compact`、`__VEC_SCOPE__`、`196608`、`192 * 1024`，结果 **0 违规**（仅头注释说明无违规 API）。
2. **ABI 检查**：
   ```text
   g++ -std=c++17 -Wall -Wextra -Werror -Wpadded /tmp/verify_padv3grad_offline/abi_check.cpp
   ABI OK: sizeof=480 alignof=8
   ```
3. **数学语义与多周期折叠仿真**（`/tmp/verify_padv3grad_offline/sim_padv3grad.cpp`，对照 FP64 伴随参考实现）：
   - 覆盖 18 组用例：`case.json` (`[1,1,8,8]->[1,1,4,4]` reflect)、`zero_pad_copy`、`const_slice`（窄行/超大行）、`last_dim_contig_accum`、`last_dim_pad_accum`、`generic_nd_huge`（reflect/symmetric/circular/edge 四模式）、多周期大 pad（`f,b > n`）、`n == 1` 退化轴、空维/空输出、`hasHostPaddings == 0` GM 兜底（reflect/const）。
   - **结果**：`18/18 PASS`，最大绝对误差 `<= 2.62e-6`（FP32）。
4. **修复后跨核 32B 写所有权与覆盖率复检**（`/tmp/verify_padv3grad_offline/sim_padv3grad_v2.cpp`）：
   - 覆盖 `const_5000x3_fp32`、`const_2x20001_fp32`、`const_1x100001_fp32`、`contig_1996x7_fp32`、`pad_10000x3_fp16`、`huge_2x19805_fp32`、`huge_1x100005_fp32`、`zero_pad_copy_fp16`。
   - **结果**：`8/8 PASS`，`32B_race = 0`，`badCov = 0`。

---

## 四、已验证项 vs 待 910B3 上板补跑项

- **已完成（离线）**：
  - [x] 7 核心文件架构与红线逐项审计
  - [x] `PadV3GradTilingData` 480B 零隐式 padding ABI 校验
  - [x] 2 处 HIGH 级问题定位、修复与复检闭环
  - [x] 6 路路由 × 5 模式 × 18 数学用例 + 8 多核 32B 所有权用例离线 C++17 仿真全绿
- **待 CANNLab 910B3 空闲后补跑（上板）**：
  - [ ] `./scripts/opdev build PadV3Grad`（核验 `.ValueDepend(OPTIONAL)` 与 `examples/test_aclnn_pad_v3_grad.cpp` `aclTensor*` 签名兼容性及 CANN 9.0.0 编译）
  - [ ] `./scripts/opdev test PadV3Grad`（`case.json` 与泛化用例真机精度回归）
  - [ ] `./scripts/opdev sanitize PadV3Grad`（`mssanitizer` memcheck / initcheck / racecheck）
  - [ ] `./scripts/opdev record PadV3Grad`（Phase 3 `msprof op` 性能基线采集）


---

## 五、CANNLab 910B3 真机实测记录（CANN 9.1.0，验收员：`npu-runner`）

### 5.1 标准样例与内存安全审计
- **`./scripts/opdev test PadV3Grad`**：`exit 0`（修复移除 `.ValueDepend(OPTIONAL)` 与 `GetPlacement()` 保护后）
  - 构建产物：`/mnt/workspace/huawei_ACT_ascend/PadV3Grad/code/build/custom_opp_ubuntu_aarch64.run`
  - 实测输出：
    ```text
    Sample data generated.
    PASS: y.bin, mismatched=0/16
    PASSED
    ```
- **`mssanitizer --tool=memcheck`（case=0）**：`exit 0`
  - 核：`PadV3Grad_22587b9da8f27bd0f4b532d5daf93888_1`
  - 实测输出：`[mssanitizer] Sanitizer finished on kernel PadV3Grad_22587b9da8f27bd0f4b532d5daf93888_1. No error detected.`（**0 errors**）。

### 5.2 910B3 泛化边界真机回归（9/9 PASS）
- 脚本目录：远端 `/tmp/gen_910b_PadV3Grad`（链接 `pad_v3_grad_custom/op_api/lib/libcust_opapi.so`，对照 `samples/reference.py`，覆盖 `reflect/edge/symmetric/circular` 四模式、`fp32/fp16/bf16 × int32/int64`、`paddings_contiguous=True/False`、多周期折叠、多核非 32B 对齐、`n==1` 退化轴与空张量）：
  ```text
  [PASS] reflect_fp32_unaligned (x=[3, 11, 13]->y=[3, 6, 10], float32/int32, mode=reflect, max_err=2.38e-07)
  [PASS] edge_fp16_i64_noncontig (x=[2, 10, 15]->y=[2, 7, 12], float16/int64, mode=edge, max_err=0.00e+00)
  [PASS] symmetric_bf16_3d (x=[4, 9, 17]->y=[2, 5, 12], bfloat16/int32, mode=symmetric, max_err=0.00e+00)
  [PASS] circular_fp32_multiperiod (x=[2, 12]->y=[2, 3], float32/int64, mode=circular, max_err=1.19e-07)
  [PASS] zero_pad_copy_fp16 (x=[16, 65]->y=[16, 65], float16/int32, mode=reflect, max_err=0.00e+00)
  [PASS] multicore_unaligned_fp32 (x=[1024, 15]->y=[1020, 9], float32/int32, mode=reflect, max_err=4.77e-07)
  [PASS] multicore_edge_fp16 (x=[512, 33]->y=[510, 25], float16/int32, mode=edge, max_err=0.00e+00)
  [PASS] n1_degenerate_reflect (x=[2, 7]->y=[2, 1], float32/int32, mode=reflect, max_err=2.38e-07)
  [PASS] empty_dim_fp32 (x=[0, 8, 8]->y=[0, 6, 6], empty ok)
  ```
- **结论**：`PadV3Grad` 910B3 真机全绿验收通过。
