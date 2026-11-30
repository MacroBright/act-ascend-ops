# MultilabelMarginLoss 离线代码审计与 C++ 仿真验收报告 (VERIFY_REPORT.md)

> **算子名称**：`MultilabelMarginLoss`  
> **验收阶段**：Wave 2 离线深度审计 + 本地 C++/Python 仿真闭环（当前 CANNLab 910B3 占用，上板构建/测试/消毒待硬件恢复后补跑）  
> **验证者**：`verify-w2b`  
> **验收结论**：**PASS（离线审计与全矩阵仿真全绿，含 1 轮 Bug 闭环修复复检）**

---

## 一、7 核心文件逐项审计清单

| # | 文件路径（相对 `MultilabelMarginLoss/code/`） | 审计要点 | 状态 |
| :-: | :--- | :--- | :-: |
| 1 | `op_host/multilabel_margin_loss_def.cpp` | 6 路 dtype 组合（`x/y` ∈ `{FP32, FP16, BF16}` × `target` ∈ `{INT32, INT64}`，`is_target` 恒为 `DT_INT32`），`reduction` OPTIONAL 默认 `"mean"`，`ascend910b` 配置 | PASS |
| 2 | `op_host/multilabel_margin_loss_infershape.cpp` | 校验 1D/2D 秩、`C > 0`、`x`/`target` 形状兼容、`reduction` 合法性；未知秩透传；`y` 在 `none`+2D 输出 `{N}`、其余输出 `{1}`；已补齐 `InferDataTypeMultilabelMarginLoss` 并挂载 `.InferDataType(...)` | PASS |
| 3 | `op_host/multilabel_margin_loss_tiling.cpp` | 运行时查 `GetCoreNumAiv()`/`GetCoreMemSize(UB)`（扣 16KB 保留区）与 `GetLibApiWorkSpaceSize()`；三路路由（`ROUTE_EMPTY_BATCH` / `ROUTE_ROW_FULL_UB` / `ROUTE_LARGE_C_TILED`）；`MIN_WORK_PER_CORE=16384` 防小包空转；`ComputeRowAlignStep(C)` 保证跨核 `is_target` 起始/结束偏移严格 32B 互斥；多核设置 `SetScheduleMode(1)` 与 `userWsBytes + sysWsSize`，单核零 Workspace、零 `SyncAll` | PASS |
| 4 | `op_kernel/multilabel_margin_loss_tiling_data.h` | 14 字段 56B，经 `g++ -std=c++17 -Wall -Wextra -Werror -Wpadded` 确认 0 隐式 padding、单位与 Host/Kernel 100% 一致 | PASS |
| 5 | `op_kernel/multilabel_margin_loss_tiling_key.h` | 6 路独立 `schMode`（`0..5`）覆盖 `{FP32, FP16, BF16} × {INT32, INT64}` | PASS |
| 6 | `op_kernel/multilabel_margin_loss.cpp` | 6 路 `if constexpr` 独立模板实例化（彻底修复原骨架 BF16 误派至 `half`）；多核通过 `AscendC::GetUserWorkspace(workspace)` 隔离系统区 | PASS |
| 7 | `op_kernel/multilabel_margin_loss.h` | 完整实现三路路由；首个 `< 0` 截断 + `>= C` 跳过 + `is_target` 出现次数计数；FP16/BF16 升 FP32 累加 + `RoundMode::CAST_RINT` 回转；频次合并向量累加 + `Compares(LE) + Select` NaN/Inf-safe 目标屏蔽 + `labelBlock` 分块 `ReduceSum` + Kahan 补偿；`DataCopy` 全 32B 校验否则 `DataCopyPad`（`blockCount = 1 <= 4095`，右填充清零）；全路径零 `TQueBind`、零 `PIPE_ALL`、零 950 API | PASS |

### 静态红线核查
- 禁用 API 扫描（`TQueBind|PIPE_ALL|__simt_vf__|AscendC::Reg|PaddingMode|NDDMA`）：**0 命中**。
- UB 缓冲总量核查：`Init()` 中 `ROUTE_ROW_FULL_UB` 与 `ROUTE_LARGE_C_TILED` 分配字节与 `tiling.cpp` 中 `CalcFullRowUbBytes` / `CalcTiledUbBytes` 逐项一致（杂项缓冲 640B <= `FIXED_MISC_UB_BYTES` 1024B，预留区 16KB 覆盖 `Select` 8KB 隐式临时空间）。
- UB 尾槽初始化核查：`xRow`/`isTargetOut`/`isTgtF`/`accVec` 均按 `cAlign64`/`cAlign8` 清零；`FlushRowLossesToY`/`FlushRowLossesToWs` 均清零 `[count, AlignUp(count, 8))` 尾槽；`CopyGmToUb1D` 在 `DataCopyPad` 路径设置 `rightPadBytes` 零填充。

---

## 二、Bug 发现与修复闭环记录

| 编号 | 级别 | 位置 | 问题描述与复现 | 修复确认 |
| :-: | :-: | :--- | :--- | :-: |
| **MML-B1** | Real Bug | `op_kernel/multilabel_margin_loss.h:58-65` | `KahanAdd` 当输入 `val = +inf`（如 `x = [[-inf, 1, 2, 3], [1, 2, 3, 4]]`, `target = [[0,-1,-1,-1], [1,-1,-1,-1]]`, `reduction = "sum"`）时，`comp = (t - sum) - y = (+inf - 0) - (+inf) = NaN`，导致后续行/块/核累加被污染为 `NaN`（预期 `+inf`） | 已修复并复检通过：`nextComp` 为 `NaN` 时清零 `comp`，保留 `sum = +inf` 且不阻断真实 `NaN` 传播 |
| **MML-M1** | Minor | `op_host/multilabel_margin_loss_infershape.cpp:147-160` | 缺少 `InferDataType` 注册（对照 `DESIGN_THOUGHTS.md §6.3`） | 已补齐 `InferDataTypeMultilabelMarginLoss` 并挂载 `.InferDataType(...)` |

---

## 三、离线 C++ / Python 仿真验证结果

仿真工程位于 `/tmp/verify_mml_offline/test_mml_matrix.py`（编译 `libmml.so` 并逐用例对照 [`MultilabelMarginLoss/code/samples/reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/MultilabelMarginLoss/code/samples/reference.py)）：

| 用例 | Shape `(N, C)` | `reduction` | 命中路由 | 启用核数 | `is_target` | `y` 最大误差 | 状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :-: |
| `T01_4x6_mean` | `(4, 6)` | `mean` | `ROUTE_ROW_FULL_UB (1)` | 1 | 精确一致 | `0.00e+00` | PASS |
| `T02_dup_and_edge` | `(4, 6)` | `mean` | `ROUTE_ROW_FULL_UB (1)` | 1 | 精确一致 | `0.00e+00` | PASS |
| `T03_8x12_sum_i64` | `(8, 12)` | `sum` | `ROUTE_ROW_FULL_UB (1)` | 1 | 精确一致 | `1.91e-06` | PASS |
| `T04_1x17_none` | `(1, 17)` | `none` | `ROUTE_ROW_FULL_UB (1)` | 1 | 精确一致 | `0.00e+00` | PASS |
| `T05_5x65_boundaries` | `(5, 65)` | `none` | `ROUTE_ROW_FULL_UB (1)` | 1 | 精确一致 | `3.81e-06` | PASS |
| `T06_64x1024_mc_mean` | `(64, 1024)` | `mean` | `ROUTE_ROW_FULL_UB (1)` | 40 | 精确一致 | `0.00e+00` | PASS |
| `T07_2x8192_tiled_sum` | `(2, 8192)` | `sum` | `ROUTE_LARGE_C_TILED (2)` | 2 | 精确一致 | `1.53e-05` | PASS |
| `T08_2x6500_tiled_none` | `(2, 6500)` | `none` | `ROUTE_LARGE_C_TILED (2)` | 1 | 精确一致 | `4.58e-05` | PASS |
| `T09_137x33_mc_none` | `(137, 33)` | `none` | `ROUTE_ROW_FULL_UB (1)` | 8 | 精确一致 | `3.81e-06` | PASS |
| `T10_0x8_none/sum/mean` | `(0, 8)` | `none/sum/mean` | `ROUTE_EMPTY_BATCH (0)` | 1 | 空张量一致 | `[] / 0.0 / NaN` | PASS |
| `T11_pos_inf_target` | `(2, 4)` | `mean` | `ROUTE_ROW_FULL_UB (1)` | 1 | 精确一致 | `0.00e+00` | PASS |
| `T12_neg_inf_target_kahan` | `(2, 4)` | `sum` | `ROUTE_ROW_FULL_UB (1)` | 1 | 精确一致 | `+inf == +inf` | PASS |

- 多核 32B 边界断言：全部多核用例（含奇偶 `N`/`C` 如 `(137, 33)`）的 `startRow * C * 4 % 32 == 0` 且行区间无遗漏/无重叠，全部通过。

---

## 四、待 CANNLab 910B3 恢复后补跑清单

- [ ] `./scripts/opdev build MultilabelMarginLoss`（验证 CANN 9.0.0 910B3 实机编译与 6 路模板实例化）
- [ ] `./scripts/opdev test MultilabelMarginLoss`（验证 `case.json` 及 FP16/BF16/INT64/多核/大 C 泛化用例真机精度）
- [ ] `./scripts/opdev sanitize MultilabelMarginLoss`（验证 `mssanitizer` `memcheck` / `initcheck` / `synccheck` 0 报错）
- [ ] `./scripts/opdev record MultilabelMarginLoss`（采集 `msprof op` 性能基线，进入 Phase 3 调优）


---

## 五、CANNLab 910B3 真机实测记录（CANN 9.1.0，验收员：`npu-runner`）

### 5.1 标准样例与内存安全审计
- **`./scripts/opdev test MultilabelMarginLoss`**：`exit 0`
  - 构建产物：`/mnt/workspace/huawei_ACT_ascend/MultilabelMarginLoss/code/build/custom_opp_ubuntu_aarch64.run`
  - 实测输出：
    ```text
    Sample data generated.
    PASS: y.bin, mismatched=0/1
    PASS: is_target.bin, mismatched=0/24
    PASSED
    ```
- **`mssanitizer --tool=memcheck`（case=0）**：`exit 0`
  - 核：`MultilabelMarginLoss_28930a8dec6376f6e5c15676af76df1f_0`
  - 结论：**0 errors**（无越界访问、无未初始化读、无同步异常）。

### 5.2 910B3 泛化边界真机回归（9/9 PASS）
- 脚本目录：远端 `/tmp/gen_910b_MultilabelMarginLoss`（链接 `multilabel_margin_loss_custom/op_api/lib/libcust_opapi.so`，对照 `samples/reference.py`，覆盖 `fp32/fp16/bf16 × int32/int64`、`mean/sum/none`、重复标签+首个 `-1` 截断、多核奇偶 `137x33`、大 C 分块 `8192/6500` 与空 batch `0x8`）：
  ```text
  [PASS] fp32_i32_mean_dup (shape=[4,6], float32/int32, red=mean, max_err=0.00e+00, is_target_bad=0)
  [PASS] fp32_i64_sum (shape=[8,12], float32/int64, red=sum, max_err=0.00e+00, is_target_bad=0)
  [PASS] fp16_i32_none_unaligned (shape=[5,17], float16/int32, red=none, max_err=1.51e-03, is_target_bad=0)
  [PASS] bf16_i64_mean_unaligned (shape=[7,33], bfloat16/int64, red=mean, max_err=6.69e-03, is_target_bad=0)
  [PASS] multicore_fp32_mean_64x1024 (shape=[64,1024], float32/int32, red=mean, max_err=0.00e+00, is_target_bad=0)
  [PASS] multicore_odd_137x33_none (shape=[137,33], float32/int32, red=none, max_err=9.54e-07, is_target_bad=0)
  [PASS] largeC_tiled_2x8192_sum (shape=[2,8192], float32/int32, red=sum, max_err=4.77e-07, is_target_bad=0)
  [PASS] largeC_tiled_2x6500_none (shape=[2,6500], float16/int32, red=none, max_err=5.22e-04, is_target_bad=0)
  [PASS] empty_batch_0x8_sum (N=0, y=0.0, empty ok)
  ```
- **结论**：`MultilabelMarginLoss` 910B3 真机全绿验收通过。
