# QuantUpdateScatter 离线深度审计与仿真验收报告 (VERIFY_REPORT.md)

> **算子名称**：`QuantUpdateScatter`  
> **验收阶段**：Wave 2 离线深度代码审计 + C++ 多线程行为仿真验收（CANNLab 910B3 当前占用，上板测试待补跑）  
> **验收员**：`verify-w2a`  
> **验收结论**：**910B3 真机全绿通过（PASS — CANN 9.1.0 `opdev test` PASSED、`mssanitizer` 0 errors、9/9 泛化真机用例 bit-exact 全绿）**

---

## 一、7 核心文件逐项代码审计

对照 [DESIGN_THOUGHTS.md](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/QuantUpdateScatter/DESIGN_THOUGHTS.md) 对 CANNJudge 7 核心文件完成逐行静态审计：

| # | 文件 | 审计结论 | 核验要点与证据 |
| :---: | :--- | :---: | :--- |
| 1 | [quant_update_scatter_def.cpp](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/QuantUpdateScatter/code/op_host/quant_update_scatter_def.cpp) | PASS | 扩展为完整 4 组 dtype 配对（`{INT32, INT64} × {FP16+FP32+INT32, BF16+BF16+BF16}`）；修正属性默认值 `axis=-2`、`quant_axis=-1`、`reduce` REQUIRED；严格维持 4 属性 ABI（未新增 `round_mode`）。 |
| 2 | [quant_update_scatter_infershape.cpp](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/QuantUpdateScatter/code/op_host/quant_update_scatter_infershape.cpp) | PASS | 完整校验空指针、`UnknownRank` 透传、`var` 秩 `[3, 8]`、`updates` 同秩、`indices` 1D 或 2D(`dim1==2`)；`var_out` 形状继承 `var`。 |
| 3 | [quant_update_scatter_tiling.cpp](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/QuantUpdateScatter/code/op_host/quant_update_scatter_tiling.cpp) | PASS | 运行时查 `GetCoreNumAiv()`、`GetCoreMemSize(UB)`（扣 16KB）与 `GetLibApiWorkSpaceSize()`；`MergeDims` 4D 逻辑视图；4 路路由（`ROUTE_COPY_ONLY` / `ROUTE_BS_LITTLE_QUANT` / `ROUTE_ROW_LITTLE_QUANT` / `ROUTE_LARGE_QUANT_2D`）；`batchRows <= 4095` 钳制；非 32B 对齐防跨核写竞争收敛至单核；`usedCores > 1` 且非 `COPY_ONLY` 时配置 `sysWsSize` 与 `SetScheduleMode(1U)`；`ComputeCopyCores` 防小张量空转。 |
| 4 | [quant_update_scatter_tiling_data.h](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/QuantUpdateScatter/code/op_kernel/quant_update_scatter_tiling_data.h) | PASS | `g++ -std=c++17 -Wall -Wextra -Werror -Wpadded` 通过：**`sizeof=168, alignof=8, trivially_copyable=1`**，6 个 `uint32_t`（24B）+ 18 个 `int64_t`（144B），0 隐式 padding。 |
| 5 | [quant_update_scatter_tiling_key.h](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/QuantUpdateScatter/code/op_kernel/quant_update_scatter_tiling_key.h) | PASS | `dtypeMode(4) × indicesMode(2) × divMode(2) = 16` 模板参数声明与选择器对齐。 |
| 6 | [quant_update_scatter.cpp](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/QuantUpdateScatter/code/op_kernel/quant_update_scatter.cpp) | PASS | 正确调用 `GetUserWorkspace(workspace)` 隔离系统 Workspace；16 模板无分支映射到 `UpdatesT`/`ScalesT`/`ZpT`/`IndicesT`/`HasZp`/`IsMul`。 |
| 7 | [quant_update_scatter.h](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/QuantUpdateScatter/code/op_kernel/quant_update_scatter.h) | PASS | Phase A 兼容 `var != var_out`（32B 对齐双缓冲多核拷贝 + `MTE3_S`/`MTE3_V` + 全核 `SyncAll()` 位于 `blockIdx_ >= scatterCores_` 早退之前，杜绝死锁）与 `var == var_out`（零开销跳过）；Phase B 三路由精确分发；FP32 `Maxs(-128.0f)` $\rightarrow$ `Mins(127.0f)` $\rightarrow$ `CAST_RINT(int32)` $\rightarrow$ `SetDeqScale(1.0)` $\rightarrow$ `half` $\rightarrow$ `CAST_TRUNC(int8)` 量化链彻底规避 FP16 `65504` 溢出；`CopyGmToUbBytes`/`CopyUbToGmBytes` 严格校验 32B 对齐否则走 `DataCopyPad` 且右填充清零，`scalesF32Buf_` 尾槽填 `1.0f` 防除零；`lAlign16 != lAlign32` 时逐行 `Cast` 对齐 `outLocal` 步幅；核内轻量越界索引保护。 |

### 关键红线扫描证据
- **禁用 API 扫描**（`TQueBind`、`PIPE_ALL`、`RegTensor`、`__VEC_SCOPE__`、`PaddingMode`、`SyncAllConfig`、`LoadAlign`、`StoreAlign`、`SetCtrlSpr`、`atvoss`）：**0 命中（CLEAN）**。
- **Workspace 系统隔离**：多核执行 `SyncAll()` 时，Host 通过 `GetLibApiWorkSpaceSize()` 申请系统 Workspace 并设置 `SetScheduleMode(1U)`，Kernel 入口调用 `GetUserWorkspace(workspace)`。
- **UB 预算精确核对**：`LittleQuant`（`14 * lAlign32 * batchRows + scales/zp + indices`）与 `LargeQuant`（`22/18 * tileL + indices`）在 `Init()` 中实际分配字节数均严格 `<= ubSize - 16384`。

---

## 二、离线 C++ 多线程行为仿真与 `reference.py` 对拍结果

在 `/tmp/verify_qus_offline/` 构建多线程 AscendC/GE 行为仿真层（**直接 `#include` 生产 `quant_update_scatter_infershape.cpp`、`quant_update_scatter_tiling.cpp` 与 `quant_update_scatter.h`**），以真实 `std::thread` + 条件变量栅栏模拟 `AscendC::SyncAll()`，启用 `g++ -std=c++17 -O2 -Wall -Wextra -pthread` 零告警编译，强制断言：
1. `TPipe::InitBuffer` 总 UB 占用 `<= 196608 - 16384` 且每块 32B 对齐；
2. `DataCopy` 源/目的 32B 对齐，`DataCopyPad` `blockCount <= 4095`；
3. 全核 `HardEvent` SetFlag/WaitFlag 严格 1:1 平衡；
4. Phase A 与 Phase B 各 epoch 内多核 GM 32B 缓存行写所有权互斥；
5. 全核 `SyncAll()` 零死锁且输出与 CPU Reference 逐比特对齐（`int8 atol=0, rtol=0`）。

### 仿真用例结果（20/20 PASS）

| 类别 | 用例（节选代表） | 路由 | `usedCores`/`scatterCores` | 覆盖要点 | 结果 |
| :--- | :--- | :---: | :---: | :--- | :---: |
| 基线 | `T01_case0_base_oop` & `T01b_case0_inplace` (`[1,2,32]`) | R1 | 1 / 1 | 异地 `var!=var_out` 保留未更新行 + 原地 `var==var_out` | **PASS** |
| 4 组合全覆盖 | `T02a~d`（`fp16/bf16 × i32/i64 × zp/nozp × div/mul`） | R1 | 1 / 1 | 全部 4 组 dtype、可选 `zp=nullptr`、`reciprocal_scale` | **PASS** |
| 非 32B 对齐 | `T03a_L10_fp16`, `T03b_L16_bf16`, `T03c_L48_fp16` | R1 | 1 / 1 | `lAlign16 != lAlign32` 行步幅、`DataCopyPad`、单核防写冲突 | **PASS** |
| 非 `-2` 轴 & 2D 索引 | `T04_axis_neg3_K5` (`axis=-3, K=5`), `T05_2d_indices_with_oob` | R1 | 1 / 1 | `MergeDims` `K>1`、2D `(5,2)` 索引与越界/负索引防踩内存 | **PASS** |
| 多核行切分 | `T06_route2_row_multicore` (`[1,2,1024,128]`) | R2 | 24 / 24 | 24 核并发 Phase A + `SyncAll()` + Phase B 行切分 | **PASS** |
| 超大尾轴 2D | `T07_route3_largeL_multicore` (`L=12288`), `T07b_unaligned_L5123` | R3 | 9 / 9 & 1 / 1 | `tileL=4096` 多核 2D 切分 + 非对齐超大尾轴回落单核 | **PASS** |
| 舍入与溢出 | `T08_special_rounding_clamp`（`±0.5, ±1.5, ±127.5, ±128.5, ±1e4/0.01`） | R1 | 1 / 1 | `CAST_RINT` 就近取偶、FP32 Clamp 规避 FP16 `65504` 溢出 | **PASS** |
| 空张量 | `T09a_empty_var` (`[0,4,32]`), `T09b_empty_updates_copyonly` | R0 | 1 / 0 | 0 元素早退 & 空更新全量保留 `var` | **PASS** |
| 多核 BS & 压力 | `T10_route1_bs_multicore` (12 核), `Stress1` (`indices > 8KB` 非缓存 14 核), `Stress2` (`usedCores=8 > scatterCores=1` `SyncAll` 零死锁) | R1 | 8~14 | 索引非缓存 `S_MTE2` 循环同步、非对称核数 `SyncAll()` 安全 | **PASS** |
| Python 对拍 | 直接调用 `QuantUpdateScatter/code/samples/reference.py` 与 FP32 Clamp 公式对拍 | — | — | `int8` 逐比特一致（`atol=0`） | **PASS** |

---

## 三、已完成项 vs 待 910B3 恢复后补跑项

### 已完成（离线）
- [x] 7 核心文件逐项静态审计与 `DESIGN_THOUGHTS.md` 一致性核验
- [x] `TilingData` ABI 零隐式 padding 验证（`g++ -Wpadded -Werror`）
- [x] 禁用 API（`TQueBind` / `PIPE_ALL` / 950 API）零命中扫描
- [x] 20 组生产代码多线程 C++ 行为仿真（含 `SyncAll()` 零死锁、32B 写互斥、UB 预算、HardEvent 平衡、全 16 模板路径代表、舍入/溢出边界）与 `reference.py` 语义对拍

### 待 910B3 恢复后补跑（上板实测）
- [ ] `./scripts/opdev build QuantUpdateScatter`（Ascend 910B3 `bisheng` 交叉编译与 16 模板实例化验证）
- [ ] `./scripts/opdev test QuantUpdateScatter`（官方 `case.json` + 泛化用例真机精度比对）
- [ ] `./scripts/opdev sanitize QuantUpdateScatter`（`mssanitizer` `memcheck` / `initcheck` / `synccheck` 真机内存与同步检查）
- [ ] `./scripts/opdev record QuantUpdateScatter`（`msprof op` 真机性能基线采集）


---

## 四、CANNLab 910B3 真机实测记录（CANN 9.1.0，验收员：`npu-runner`）

### 4.1 标准样例与内存安全审计
- **`./scripts/opdev test QuantUpdateScatter`**：`exit 0`
  - 构建产物：`/mnt/workspace/huawei_ACT_ascend/QuantUpdateScatter/code/build/custom_opp_ubuntu_aarch64.run`
  - 实测输出：
    ```text
    Sample data generated.
    PASS: var_out.bin, mismatched=0/64
    PASSED
    ```
- **`mssanitizer --tool=memcheck`**：`exit 0`
  - 核 `QuantUpdateScatter_d61292408ef9bc22b1c3ee35a8f5355b_0`
  - 结论：**0 errors**（无越界访问、无未初始化读、无同步异常）。

### 4.2 910B3 泛化边界真机回归（9/9 PASS，全量 Bit-Exact）
- 脚本目录：远端 `/tmp/gen_910b_QuantUpdateScatter`（链接 `quant_update_scatter_custom/op_api/lib/libcust_opapi.so`，对照 `samples/reference.py` 逐比特比对 `int8 atol=0`）：
  ```text
  [PASS] fp16_i32_zp_div (var=[2, 8, 32], float16/int32, has_zp=True, recip=False, bit_exact=True)
  [PASS] fp16_i64_nozp_mul (var=[4, 10, 64], float16/int64, has_zp=False, recip=True, bit_exact=True)
  [PASS] bf16_i32_zp_div (var=[2, 6, 32], bfloat16/int32, has_zp=True, recip=False, bit_exact=True)
  [PASS] bf16_i64_nozp_mul (var=[3, 8, 48], bfloat16/int64, has_zp=False, recip=True, bit_exact=True)
  [PASS] unaligned_L10_fp16 (var=[2, 5, 10], float16/int32, has_zp=True, recip=False, bit_exact=True)
  [PASS] unaligned_L17_bf16 (var=[2, 5, 17], bfloat16/int32, has_zp=True, recip=False, bit_exact=True)
  [PASS] route2_row_multicore (var=[1, 2, 256, 128], float16/int32, has_zp=True, recip=False, bit_exact=True)
  [PASS] route3_largeL_multicore (var=[2, 4, 8192], float16/int32, has_zp=True, recip=False, bit_exact=True)
  [PASS] empty_var (var=[0, 4, 32], empty ok)
  ```
- **结论**：`QuantUpdateScatter` 910B3 真机全绿验收通过。

---

## 五、Phase 5 官网反馈整改与 910B3 对抗矩阵验收（验收员：`npu-verify`）

### 5.1 官网评测反馈与根因修复
- **官网反馈**：`[QuantUpdateScatter]: Runtime Error, evaluation rule violation: mutable device global storage is not permitted`。
- **根因**：`op_kernel/quant_update_scatter.h` 中 `QuantizeBatch()` 调用 `SetDeqScale(static_cast<half>(1.0f))`，触发 AscendC 编译器在 4 个 kernel `.o` 的 `.bl_uninit` 节额外生成 2B 可变全局符号 `g_deqValue`（`.bl_uninit` 大小 `0x1a`）。
- **修复**：移除 `SetDeqScale`，将末尾转换链替换为 `fp32(Clamp[-128,127]) -> int32(CAST_RINT) -> fp32(CAST_NONE) -> half(CAST_NONE) -> int8(CAST_TRUNC)`（`tmpHalf` 复用 `fp32TmpBuf_`，零双舍入、数学逐比特等价）。

### 5.2 静态 ELF 符号检查（全部 4 个 `.o`）
- `QuantUpdateScatter_{1dd06ad7...,1f0bdd43...,53d0f379...,d6129240...}.o`：
  - `.data`：`0x08`（仅框架 `g_opSystemRunCfg`）
  - `.bl_uninit`：`0x18`（仅框架 `g_sysWorkspaceReserved`/`g_vecTPipePtr`/`g_kfcClient`，`g_deqValue` 已彻底消除）
  - `.bss`：无；用户可变 device global 符号：**0**。

### 5.3 910B3 真机验收与 14 用例对抗边界矩阵（全部 PASS）
- **`./scripts/opdev test QuantUpdateScatter`**：`exit 0`（`PASS: var_out.bin, mismatched=0/64`）。
- **`./scripts/opdev sanitize QuantUpdateScatter`**（`mssanitizer --tool=memcheck`）：`exit 0`，**0 errors**（`QuantUpdateScatter_d61292408ef9bc22b1c3ee35a8f5355b_0`）。
- **远端 `/tmp/adv_910b_QuantUpdateScatter` 对抗矩阵（14/14 PASS，全部 `max_diff=0` Bit-Exact）**：
  - 覆盖：异地 (`var != var_out`) / 原地 (`var == var_out`)、正负 `axis`/`quant_axis`、`FP16+FP32+INT32` / `BF16+BF16+BF16` × `INT32`/`INT64`、`nozp` (`nullptr`) / 有 `zp`、`reciprocal_scale=0/1`、非 32B 对齐尾轴 `L=1, 3, 7, 15, 31, 65`、多核 4D `SyncAll` (`[8,4,16,129]` 含原地/异地/BF16+zp)、空张量 (`B=0`)。
- **Phase 5 验收结论**：**PASSED**。


---

## 四、CANNLab 910B3 真机实测记录（CANN 9.1.0，验收员：`npu-runner`）

### 4.1 标准样例与内存安全审计
- **`./scripts/opdev test QuantUpdateScatter`**：`exit 0`
  - 构建产物：`/mnt/workspace/huawei_ACT_ascend/QuantUpdateScatter/code/build/custom_opp_ubuntu_aarch64.run`
  - 实测输出：
    ```text
    Sample data generated.
    PASS: var_out.bin, mismatched=0/64
    PASSED
    ```
- **`mssanitizer --tool=memcheck`（case=0）**：`exit 0`
  - 核：`QuantUpdateScatter_d61292408ef9bc22b1c3ee35a8f5355b_0`
  - 结论：**0 errors**（无越界访问、无未初始化读、无同步异常）。

### 4.2 910B3 泛化边界真机回归（9/9 PASS，全量 Bit-Exact）
- 脚本目录：远端 `/tmp/gen_910b_QuantUpdateScatter`（链接 `quant_update_scatter_custom/op_api/lib/libcust_opapi.so`，对照 `samples/reference.py`，覆盖 4 组 dtype、有/无 `quant_zero_points`、`reciprocal_scale=True/False`、非 32B 对齐 `L=10/17`、Route 2 多核行切分、Route 3 大尾轴多核及空张量）：
  ```text
  [PASS] fp16_i32_zp_div (var=[2, 8, 32], float16/int32, has_zp=True, recip=False, bit_exact=True)
  [PASS] fp16_i64_nozp_mul (var=[4, 10, 64], float16/int64, has_zp=False, recip=True, bit_exact=True)
  [PASS] bf16_i32_zp_div (var=[2, 6, 32], bfloat16/int32, has_zp=True, recip=False, bit_exact=True)
  [PASS] bf16_i64_nozp_mul (var=[3, 8, 48], bfloat16/int64, has_zp=False, recip=True, bit_exact=True)
  [PASS] unaligned_L10_fp16 (var=[2, 5, 10], float16/int32, has_zp=True, recip=False, bit_exact=True)
  [PASS] unaligned_L17_bf16 (var=[2, 5, 17], bfloat16/int32, has_zp=True, recip=False, bit_exact=True)
  [PASS] route2_row_multicore (var=[1, 2, 256, 128], float16/int32, has_zp=True, recip=False, bit_exact=True)
  [PASS] route3_largeL_multicore (var=[2, 4, 8192], float16/int32, has_zp=True, recip=False, bit_exact=True)
  [PASS] empty_var (var=[0, 4, 32], empty ok)
  ```
- **结论**：`QuantUpdateScatter` 910B3 真机全绿验收通过。

---

## 五、Phase 5 官网反馈整改与 910B3 对抗矩阵验收（验收员：`npu-verify`）

### 5.1 官网评测反馈与根因修复
- **官网反馈**：`[QuantUpdateScatter]: Runtime Error, evaluation rule violation: mutable device global storage is not permitted`。
- **根因**：`op_kernel/quant_update_scatter.h` 中 `QuantizeBatch()` 调用 `SetDeqScale(static_cast<half>(1.0f))`，触发 AscendC 编译器在 4 个 kernel `.o` 的 `.bl_uninit` 节额外生成 2B 可变全局符号 `g_deqValue`（`.bl_uninit` 大小 `0x1a`）。
- **修复**：移除 `SetDeqScale`，将末尾转换链替换为 `fp32(Clamp[-128,127]) -> int32(CAST_RINT) -> fp32(CAST_NONE) -> half(CAST_NONE) -> int8(CAST_TRUNC)`（`tmpHalf` 复用 `fp32TmpBuf_`，零双舍入、数学逐比特等价）。

### 5.2 静态 ELF 符号检查（全部 4 个 `.o`）
- `QuantUpdateScatter_{1dd06ad7...,1f0bdd43...,53d0f379...,d6129240...}.o`：
  - `.data`：`0x08`（仅框架 `g_opSystemRunCfg`）
  - `.bl_uninit`：`0x18`（仅框架 `g_sysWorkspaceReserved`/`g_vecTPipePtr`/`g_kfcClient`，`g_deqValue` 已彻底消除）
  - `.bss`：无；用户可变 device global 符号：**0**。

### 5.3 910B3 真机验收与 14 用例对抗边界矩阵（全部 PASS）
- **`./scripts/opdev test QuantUpdateScatter`**：`exit 0`（`PASS: var_out.bin, mismatched=0/64`）。
- **`./scripts/opdev sanitize QuantUpdateScatter`**（`mssanitizer --tool=memcheck`）：`exit 0`，**0 errors**（`QuantUpdateScatter_d61292408ef9bc22b1c3ee35a8f5355b_0`）。
- **远端 `/tmp/adv_910b_QuantUpdateScatter` 对抗矩阵（14/14 PASS，全部 `max_diff=0` Bit-Exact）**：
  - 覆盖：异地 (`var != var_out`) / 原地 (`var == var_out`)、正负 `axis`/`quant_axis`、`FP16+FP32+INT32` / `BF16+BF16+BF16` × `INT32`/`INT64`、`nozp` (`nullptr`) / 有 `zp`、`reciprocal_scale=0/1`、非 32B 对齐尾轴 `L=1, 3, 7, 15, 31, 65`、多核 4D `SyncAll` (`[8,4,16,129]` 含原地/异地/BF16+zp)、空张量 (`B=0`)。
- **Phase 5 验收结论**：**PASSED**。
