# PReluGradUpdate 离线深度审计与仿真验收报告 (VERIFY_REPORT.md)

> **算子名称**：`PReluGradUpdate`  
> **验收阶段**：Wave 2 离线深度代码审计 + C++ 行为仿真验收（CANNLab 910B3 当前占用，上板测试待补跑）  
> **验收员**：`verify-w2a`  
> **验收结论**：**910B3 真机全绿通过（PASS — CANN 9.1.0 `opdev test` PASSED、`mssanitizer` 0 errors、9/9 泛化真机用例 `max_err=0.00e+00`）**

---

## 一、7 核心文件逐项代码审计

对照 [DESIGN_THOUGHTS.md](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/DESIGN_THOUGHTS.md) 对 CANNJudge 7 核心文件完成逐行静态审计：

| # | 文件 | 审计结论 | 核验要点与证据 |
| :---: | :--- | :---: | :--- |
| 1 | [p_relu_grad_update_def.cpp](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/op_host/p_relu_grad_update_def.cpp) | PASS | 3 输入（`grads`, `features`, `weights`）+ 2 输出（`dx`, `update`），支持 `DT_FLOAT16`/`DT_FLOAT`/`DT_BF16`、`FORMAT_ND`、`AutoContiguous()`、`ascend910b`；无多余属性。 |
| 2 | [p_relu_grad_update_infershape.cpp](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/op_host/p_relu_grad_update_infershape.cpp) | PASS | 修复原骨架输出推导缺陷：通过 `BroadcastTwoShapes` 推导 `dx` 与 `update` 同形输出；`ValidateWeightsShape` 完整校验标量/`[C]`/`[1,C,1,...]`/`[C,1,...]` 及空张量；支持 `UnknownRank` 透传与溢出防护。 |
| 3 | [p_relu_grad_update_tiling.cpp](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/op_host/p_relu_grad_update_tiling.cpp) | PASS | 运行时查 `GetCoreNumAiv()`/`GetCoreMemSize(UB)`，扣除 `RESERVED_UB_BYTES=24576`（16KB 余量 + 8KB `Select` 隐式 UB）与 `SCALAR_AUX_UB_BYTES=128`；五张量 dtype 一致性校验；空张量 `totalOut==0` 早退（`blockDim=1`）；4 路路由 + Route 2 三子模式 + `GcdU64` 32B 互斥多核分组；`rowsPerBatch <= 4095`；无核间同步故 `WS_SYS_SIZE=0`。 |
| 4 | [p_relu_grad_update_tiling_data.h](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/op_kernel/p_relu_grad_update_tiling_data.h) | PASS | `g++ -std=c++17 -Wall -Wextra -Werror -Wpadded` 通过：**`sizeof=368, alignof=8, trivially_copyable=1`**，显式 `rsv0` 对齐，0 隐式 padding。 |
| 5 | [p_relu_grad_update_tiling_key.h](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/op_kernel/p_relu_grad_update_tiling_key.h) | PASS | 3 路独立 dtype 模板键（`0: FP16`, `1: FP32`, `2: BF16`），`schMode` 2-bit 声明，彻底修正原骨架 BF16 误路由缺陷。 |
| 6 | [p_relu_grad_update.cpp](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/op_kernel/p_relu_grad_update.cpp) | PASS | `REGISTER_TILING_DEFAULT` + `GET_TILING_DATA_WITH_STRUCT`，入口首行 `totalOut == 0ULL` 早退；3 路 `if constexpr` 实例化 `half` / `float` / `bfloat16_t`。 |
| 7 | [p_relu_grad_update.h](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/PReluGradUpdate/code/op_kernel/p_relu_grad_update.h) | PASS | 4 路路由全实现；全路径统一 FP32 `Compares(..., 0.0f, CMPMODE::GT)` + `Select(..., VSEL_TENSOR_TENSOR_MODE)`，确保 `f==0` 与 `f==NaN` 均落入 `<=0` 分支与 `reference.py` 等价；FP16/BF16 升 FP32 计算后 `CAST_RINT` 回转；`DataCopy` 严格校验源/目的 32B 对齐与 `<=65535` 块长，否则走 `DataCopyPad` 且右填充清零（`0`），`calcCount > validAligned32` 尾槽 `Duplicate(0.0f)` 防 `initcheck` 告警；精确 `HardEvent` 配对无泄漏。 |

### 关键红线扫描证据
- **禁用 API 扫描**（`TQueBind`、`PIPE_ALL`、`RegTensor`、`__VEC_SCOPE__`、`PaddingMode`、`SyncAllConfig`、`LoadAlign`、`StoreAlign`、`SetCtrlSpr`、`atvoss`）：**0 命中（CLEAN）**。
- **Workspace 隔离**：本算子无核间同步（零 `SyncAll`）与零 GM 中间态，`WS_SYS_SIZE = 0U`，不触碰系统 Workspace。
- **UB 预算精确核对**：`Init()` 实际分配字节数在 4 路路由及 FP32/FP16/BF16 下均严格 `<= ubSize - 24576`（192KB 平台上保留完整 16KB 安全余量 + 8KB `Select` 内部空间）。

---

## 二、离线 C++ 行为仿真与 `reference.py` 对拍结果

在 `/tmp/verify_prelu_offline/` 构建轻量 AscendC/GE 行为仿真层（**直接 `#include` 生产 `p_relu_grad_update_infershape.cpp`、`p_relu_grad_update_tiling.cpp` 与 `p_relu_grad_update.h`**），启用 `g++ -std=c++17 -O2 -Wall -Wextra` 零告警编译，并在运行时强制断言：
1. `TPipe::InitBuffer` 总 UB 占用 `<= 196608 - 24576` 且每块 32B 对齐；
2. `DataCopy` 源/目的指针与字节长全 32B 对齐，`DataCopyPad` `blockCount <= 4095`；
3. `Compares` 长度满足 256B 对齐（`calcCount % 64 == 0`）；
4. 全核 `HardEvent` SetFlag/WaitFlag 严格 1:1 平衡；
5. 全核 GM 32B 缓存行写所有权互斥（无跨核同 32B 块写竞争）。

### 仿真用例结果（22/22 PASS）

| 类别 | 用例（节选代表） | Dtype | 路由/子模式 | 核数 | `ubTile` | 结果 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 基线 | `case0_base_3d_fp32` (`[4,6,8]`, `w=[6]`) | `fp32` | R2 / 2B | 1 | 3520 | **PASS** |
| Route 0 | `scalar_w_1d_fp16` (`[7]`), `scalar_w_4d_bf16` (`[4,16,14,14]`), `scalar_w_0d_fp32` (`w=[]`) | `fp16`/`bf16`/`fp32` | R0 | 1 | 3840~4736 | **PASS** |
| 数值边界 | `zero_nan_inf_fp32/fp16/bf16`（含 `0.0, -0.0, ±1e-4, NaN, ±Inf`） | 全 3 种 | R2 / 2B | 1 | 3520~4224 | **PASS** |
| Route 2A | `2d_nc_unaligned_bf16` (`[129,17]`), `2d_nc_multicore_fp32` (`[512,33]`), `2d_1x4097_fp32`, `2d_1x5000_fp16`, `2d_4x7000_fp32` | 全 3 种 | R2 / 2A_N & 2A_C | 1~4 | 3520~4224 | **PASS** |
| Route 2B | `3d_short_s_multicore_fp32` (`[32,19,13]`) | `fp32` | R2 / 2B | 1 | 3520 | **PASS** |
| Route 1 | `large_s_4d_fp16` (`[2,16,32,32]`), `large_s_unaligned_fp32` (`[4,11,73]`), `small_nc_huge_s_fp32` (`[1,4,256,64]`) | `fp16`/`fp32` | R1 | 1~10 | 3840~4736 | **PASS** |
| Route 3 | `bcast_grads_4d_fp32`, `bcast_features_5d_bf16` (`[5,1,1,1]`), `bcast_inner_fp16` | 全 3 种 | R3 | 1~6 | 3008~4224 | **PASS** |
| 空张量/负向 | `empty_c0_fp32` (`[4,0,8]`), `empty_n0_fp16` (`[0,6,8]`), `negative_mismatched_dtype_rejected` | `fp32`/`fp16` | R0 / Reject | 1 | 64 | **PASS** |
| Python 对拍 | 直接调用 `PReluGradUpdate/code/samples/reference.py` 验证 `f=0.0`/`f=NaN` 语义 | `fp32` | — | — | — | **PASS** |

---

## 三、已完成项 vs 待 910B3 恢复后补跑项

### 已完成（离线）
- [x] 7 核心文件逐项静态审计与 `DESIGN_THOUGHTS.md` 一致性核验
- [x] `TilingData` ABI 零隐式 padding 验证（`g++ -Wpadded -Werror`）
- [x] 禁用 API（`TQueBind` / `PIPE_ALL` / 950 API）零命中扫描
- [x] 22 组生产代码 C++ 行为仿真（全路由、全 Dtype、NaN/Inf/±0、多核 32B 互斥、UB 预算、HardEvent 平衡）与 `reference.py` 语义对拍

### 待 910B3 恢复后补跑（上板实测）
- [ ] `./scripts/opdev build PReluGradUpdate`（Ascend 910B3 `bisheng` 交叉编译与 3 模板实例化验证）
- [ ] `./scripts/opdev test PReluGradUpdate`（官方 `case.json` + 泛化用例真机精度比对）
- [ ] `./scripts/opdev sanitize PReluGradUpdate`（`mssanitizer` `memcheck` / `initcheck` / `synccheck` 真机内存与同步检查）
- [ ] `./scripts/opdev record PReluGradUpdate`（`msprof op` 真机性能基线采集）


---

## 四、CANNLab 910B3 真机实测记录（CANN 9.1.0，验收员：`npu-runner`）

### 4.1 标准样例与内存安全审计
- **`./scripts/opdev test PReluGradUpdate`**：`exit 0`
  - 构建产物：`/mnt/workspace/huawei_ACT_ascend/PReluGradUpdate/code/build/custom_opp_ubuntu_aarch64.run`
  - 实测输出：
    ```text
    Sample data generated.
    PASS: dx.bin, mismatched=0/192
    PASS: update.bin, mismatched=0/192
    PASSED
    ```
- **`./scripts/opdev sanitize PReluGradUpdate`**：`exit 0`
  - 工具：`mssanitizer --tool=memcheck`（核 `PReluGradUpdate_40c7c86afed688dc3472607bbb5e140b_1`）
  - 实测输出：`[mssanitizer] Sanitizer finished on kernel PReluGradUpdate_40c7c86afed688dc3472607bbb5e140b_1. No error detected.`（**0 errors**）。

### 4.2 910B3 泛化边界真机回归（9/9 PASS，`max_err=0.00e+00`）
- 脚本目录：远端 `/tmp/gen_910b_PReluGradUpdate`（链接 `p_relu_grad_update_custom/op_api/lib/libcust_opapi.so`，对照 `samples/reference.py`，覆盖 Route 0/1/2A/2B/3、FP32/FP16/BF16、非对齐、NaN/Inf/±0、广播与空张量）：
  ```text
  [PASS] r2b_unaligned_fp32 (out=[32, 19, 13], float32, max_err dx=0.00e+00 up=0.00e+00)
  [PASS] r0_scalar_w_fp16 (out=[4, 16, 14, 14], float16, max_err dx=0.00e+00 up=0.00e+00)
  [PASS] r2a_2d_unaligned_bf16 (out=[129, 17], bfloat16, max_err dx=0.00e+00 up=0.00e+00)
  [PASS] r2b_special_vals_fp32 (out=[2, 4, 8], float32, max_err dx=0.00e+00 up=0.00e+00)
  [PASS] r1_large_s_fp16 (out=[2, 16, 32, 32], float16, max_err dx=0.00e+00 up=0.00e+00)
  [PASS] r1_unaligned_s_fp32 (out=[4, 11, 73], float32, max_err dx=0.00e+00 up=0.00e+00)
  [PASS] r2a_large_c_fp16 (out=[4, 5000], float16, max_err dx=0.00e+00 up=0.00e+00)
  [PASS] r3_bcast_bf16 (out=[4, 5, 8], bfloat16, max_err dx=0.00e+00 up=0.00e+00)
  [PASS] empty_c0_fp32 (out=[4, 0, 8], float32, empty ok)
  ```
- **结论**：`PReluGradUpdate` 910B3 真机全绿验收通过。
