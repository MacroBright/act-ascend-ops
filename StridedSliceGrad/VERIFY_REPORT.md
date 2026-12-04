# StridedSliceGrad 离线深度审计与逻辑仿真验收报告 (VERIFY_REPORT.md)

> **算子名称**：`StridedSliceGrad`  
> **目标硬件**：Ascend 910B3 (`DAV_2201` / `dav-c220`, CANN 9.0.0)  
> **验证范围**：Phase 2 离线深度代码审计 + 本地 ABI/红线检查 + 多核 C++17 逻辑与 32B 写所有权仿真（当前 CANNLab 910B3 占用，上板构建与测试延后补跑）  
> **审计员**：`verify-w1a`  
> **结论**：**离线验收全绿 PASS（0 遗留缺陷）**

---

## 一、7 核心文件逐项审计矩阵

对照 [`StridedSliceGrad/DESIGN_THOUGHTS.md`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/DESIGN_THOUGHTS.md) 与 910B3 非协商工程红线，逐文件核验如下：

| # | 文件 | 核验要点 | 结果 |
| :---: | :--- | :--- | :---: |
| 1 | [`op_host/strided_slice_grad_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/op_host/strided_slice_grad_def.cpp) | 未添加 `ValueDepend`（保护 `test_aclnn_strided_slice_grad.cpp` 的 `const aclTensor*` ABI）；补齐 `{DT_INT32, DT_INT64} × 15` 种 `dy`/`y` dtype（30 组）；5 个可选 mask 属性；`ascend910b` 配置 | PASS |
| 2 | [`op_host/strided_slice_grad_infershape.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/op_host/strided_slice_grad_infershape.cpp) | 注册 `.InputsDataDependency({0})`；Const `shape` 分支读取张量元素值并校验非负（支持 0D 标量）；动态图分支处理 `UnknownRank`、0 维、全 mask 为 0 时保留 `dy` 尾维 | PASS |
| 3 | [`op_host/strided_slice_grad_tiling.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/op_host/strided_slice_grad_tiling.cpp) | 运行时查 `GetCoreNumAiv()` 与 `GetCoreMemSize(UB)`（扣 16 KiB 保留区）；支持 Host-Const 5-Mask 规范化/轴折叠直通与 Device-GM 参数兜底双模式；空输出/空切片早退；`MIN_BYTES_PER_CORE = 16KB`；4 位宽 `TilingKey` (`0..3`)；Route 2 基于 `CalcRowAlign32` 限制 `usedCores` | PASS |
| 4 | [`op_kernel/strided_slice_grad_tiling_data.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/op_kernel/strided_slice_grad_tiling_data.h) | 424B 标准布局平坦 POD，自然 8B 对齐，本地 `g++ -std=c++17 -Wall -Wextra -Werror -Wpadded` 确认 0 隐式 padding | PASS |
| 5 | [`op_kernel/strided_slice_grad_tiling_key.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/op_kernel/strided_slice_grad_tiling_key.h) | 2-bit `schMode` (`0, 1, 2, 3`) 按 1B/2B/4B/8B 模板分发 | PASS |
| 6 | [`op_kernel/strided_slice_grad.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/op_kernel/strided_slice_grad.cpp) | 保持 8 参数入口 `(shape, begin, end, strides, dy, y, workspace, tiling)`，绑定 `uint8_t`/`uint16_t`/`uint32_t`/`uint64_t` | PASS |
| 7 | [`op_kernel/strided_slice_grad.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/op_kernel/strided_slice_grad.h) | Device-GM 参数安全搬入 `paramBuf_`（512B）+ 与 Host 同构 5-Mask 规范化/轴折叠；5 路无 `SyncAll` 真实分发（`EmptyClear` / `ContiguousCopy` / `LastDimContiguous` / `StridedUbScatter` / `SparseClearScatter`）；2B/4B 原生 `Gather`、8B 拆 `2×uint32_t` `Gather`、1B UB 零基底标量散射；全部 `AllocEventID`/`ReleaseEventID` 严格配对 | PASS |

---

## 二、910B3 红线与 ABI 静态检查证据

1. **红线扫描**：对全部 7 核心文件检索 `TQueBind`、`PIPE_ALL`、`Simt`、`MicroAPI`、`MultiCopy`、`SetLoopModePara`、`PaddingMode::Compact`、`__VEC_SCOPE__`、`SyncAll`、`196608`、`192 * 1024`，结果 **0 违规**（仅注释中说明无 `SyncAll`）。
2. **`DataCopy` / `DataCopyPad` 保护**：
   - `CopyGmToUbBytes` / `CopyUbToGmBytes` 严格校验 `ptr/rowBytes/gap` 全 32B 对齐及 `blockLen/stride <= 65535`，否则走 `DataCopyPad`；
   - `rows > 4095` 自动递归分块满足 `blockCount <= 4095` 硬件上限；`effGap > UINT32_MAX` 自动退化逐行搬运。
3. **ABI 检查**：
   ```text
   g++ -std=c++17 -Wall -Wextra -Werror -Wpadded /tmp/verify_stridedslicegrad_offline/abi_check.cpp
   ABI OK: sizeof=424 alignof=8
   ```

---

## 三、离线 C++17 多核仿真与 32B 写所有权验证

在 `/tmp/verify_stridedslicegrad_offline/sim_ssg.cpp` 对 5 路路由、5 种 Mask 组合、正/负步长、非 32B 对齐 1B/2B/4B/8B、多核切分、极稀疏 3D、空切片/零维/0D 标量与 1D 大行切列进行全量仿真，并逐 32B 块检测跨核写冲突：

| 用例 | 期望路由 | 有效核数 | 逐元素比对 | 跨核 32B 冲突块 |
| :--- | :---: | :---: | :---: | :---: |
| `case.json` (`[2,4,5,6]` 末维连续) | `ROUTE_LAST_DIM_CONTIGUOUS (2)` | 1 | 0 mismatch | 0 |
| `full_copy_fp16` (`[32,64,128]` 全切) | `ROUTE_CONTIGUOUS_COPY (1)` | 32 | 0 mismatch | 0 |
| `ellipsis_new_shrink` (`ellipsis+new+shrink`) | `ROUTE_LAST_DIM_CONTIGUOUS (2)` | 1 | 0 mismatch | 0 |
| `neg_stride_full_rev` (`[16,128]`, `s=-1`) | `ROUTE_STRIDED_UB_SCATTER (3)` | 1 | 0 mismatch | 0 |
| `neg_stride_open_end0` (`end=0, s=-1/-2`) | `ROUTE_STRIDED_UB_SCATTER (3)` | 1 | 0 mismatch | 0 |
| `pos_stride_2_3_multicore` (`[500,100]`, fp16) | `ROUTE_STRIDED_UB_SCATTER (3)` | 6 | 0 mismatch | 0 |
| `unaligned_1B_multicore` (`[10000,7]`, 1B) | `ROUTE_LAST_DIM_CONTIGUOUS (2)` | 4 | 0 mismatch | 0 |
| `unaligned_8B_multicore` (`[2000,3]`, 8B) | `ROUTE_LAST_DIM_CONTIGUOUS (2)` | 2 | 0 mismatch | 0 |
| `unaligned_1B_strided` (`[5000,7]`, `s=-2`, 1B) | `ROUTE_STRIDED_UB_SCATTER (3)` | 2 | 0 mismatch | 0 |
| `unaligned_8B_strided` (`[2000,5]`, `s=2`, 8B) | `ROUTE_STRIDED_UB_SCATTER (3)` | 4 | 0 mismatch | 0 |
| `sparse_3d_multicore` (`[64,64,64]`, `s=32`) | `ROUTE_SPARSE_CLEAR_SCATTER (4)` | 40 | 0 mismatch | 0 |
| `empty_slice_clear` (`begin==end`) | `ROUTE_EMPTY_CLEAR (0)` | 1 | 0 mismatch | 0 |
| `empty_zero_dim` (`[3,0,4]`) | `ROUTE_EMPTY_CLEAR (0)` | 1 | 0 mismatch | 0 |
| `scalar_0d` (`shape=[]`) | `ROUTE_CONTIGUOUS_COPY (1)` | 1 | 0 mismatch | 0 |
| `1d_huge_strided_col_split` (`[100000], s=-3`) | `ROUTE_STRIDED_UB_SCATTER (3)` | 24 | 0 mismatch | 0 |

**结果**：`15/15 PASS`，0 数值差异，0 跨核 32B 写冲突。

---

## 四、已验证项 vs 待 910B3 上板补跑项

- **已完成（离线）**：
  - [x] 7 核心文件架构与红线逐项审计（含 `aclTensor*` ABI 保护）
  - [x] `StridedSliceGradTilingData` 424B 零隐式 padding ABI 校验
  - [x] 5 路路由 × 15 用例离线 C++17 多核逻辑与 32B 写所有权仿真
- **待 CANNLab 910B3 空闲后补跑（上板）**：
  - [ ] `./scripts/opdev build StridedSliceGrad`（验证 CANN 9.0.0 头文件、C++ 模板与 `aclnn` 链接）
  - [ ] `./scripts/opdev test StridedSliceGrad`（`case.json` 与泛化用例真机精度回归）
  - [ ] `./scripts/opdev sanitize StridedSliceGrad`（`mssanitizer` memcheck / initcheck / racecheck）
  - [ ] `./scripts/opdev record StridedSliceGrad`（Phase 3 `msprof op` 性能基线采集）


---

## 五、CANNLab 910B3 真机实测记录（CANN 9.1.0，验收员：`npu-runner`）

### 5.1 标准样例与内存安全审计
- **标准样例实测**（修复 `GetPlacement()` 保护后；注：CANNLab 910B3 环境未安装 `tensorflow`，`samples/reference.py` 顶层 `import tensorflow` 报 `ModuleNotFoundError`，故按 `samples/case.json` 生成输入并运行原生 `examples/build/sample` 与 `_numpy_impl` 逻辑逐元素比对）：`exit 0`
  - 构建产物：`/mnt/workspace/huawei_ACT_ascend/StridedSliceGrad/code/build/custom_opp_ubuntu_aarch64.run`
  - 实测输出：
    ```text
    Case0 inputs generated: {'shape': ((4,), 'int32'), 'begin': ((4,), 'int32'), 'end': ((4,), 'int32'), 'strides': ((4,), 'int32'), 'dy': ((2, 3, 5, 6), 'float32')}
    PASS: y.bin, mismatched=0/240
    PASSED
    ```
- **`mssanitizer --tool=memcheck`（case=0）**：`exit 0`
  - 核：`StridedSliceGrad_9dc842a8ad6002a733e6144927494b94_2`
  - 实测输出：`[mssanitizer] Sanitizer finished on kernel StridedSliceGrad_9dc842a8ad6002a733e6144927494b94_2. No error detected.`（**0 errors**）。

### 5.2 910B3 泛化边界真机回归（10/10 PASS，全量 Bit-Exact）
- 脚本目录：远端 `/tmp/gen_910b_StridedSliceGrad`（链接 `strided_slice_grad_custom/op_api/lib/libcust_opapi.so`，覆盖 1B/2B/4B/8B、`fp16/bf16/fp32/int8/int64`、`int32/int64` 索引、正负步长、`begin_mask/end_mask/shrink_axis_mask`、多核非 32B 对齐、稀疏 3D 多核、1D 100k 负步长、空切片与零维张量）：
  ```text
  [PASS] full_copy_fp16 (dy=[16, 32, 64]->y=[16, 32, 64], float16/int32, bit_exact=True)
  [PASS] neg_stride_rev_fp32 (dy=[16, 64]->y=[16, 64], float32/int32, bit_exact=True)
  [PASS] pos_stride_2_3_bf16 (dy=[49, 16]->y=[100, 50], bfloat16/int64, bit_exact=True)
  [PASS] unaligned_1B_multicore (dy=[4080, 5]->y=[4096, 7], int8/int32, bit_exact=True)
  [PASS] unaligned_8B_strided (dy=[250, 3]->y=[512, 5], int64/int64, bit_exact=True)
  [PASS] shrink_axis_fp32 (dy=[3, 2]->y=[4, 5, 6], float32/int32, bit_exact=True)
  [PASS] sparse_3d_multicore (dy=[2, 2, 2]->y=[32, 32, 32], float32/int32, bit_exact=True)
  [PASS] empty_slice_clear (dy=[0, 0, 8]->y=[4, 8, 8], float32/int32, bit_exact=True)
  [PASS] empty_zero_dim (y=[3, 0, 4], empty ok)
  [PASS] 1d_huge_strided_neg3 (dy=[33334]->y=[100000], float32/int32, bit_exact=True)
  ```
- **结论**：`StridedSliceGrad` 910B3 真机全绿验收通过。

---

## 六、Phase 5 官网反馈整改与 910B3 对抗矩阵验收（验收员：`npu-verify`）

### 6.1 官网评测反馈与根因修复
- **官网反馈**：`[StridedSliceGrad]: Runtime Error`。
- **根因**：
  1. **混用 `INT32`/`INT64` 索引拒收（`161002`）**：原 `strided_slice_grad_def.cpp` 仅注册全 `INT32` 或全 `INT64`（缺失四路参数张量混用组合），`strided_slice_grad_tiling.cpp` 显式校验四者同型否则返回 `GRAPH_FAILED`，且 `TilingData` 仅传单一 `indexBytes`。
  2. **`new_axis_mask` 与 `dy` 形状不匹配引发 `dy` HBM 越界读**：当用例设置 `new_axis_mask` 但 `dy` 未插入 1 维（`reference.py` TF 报错后回落 `_numpy_impl` 忽略 `new_axis_mask`），原 `BuildDenseSpec` 跳过对应 `begin/end/strides` 导致推导出的 `prod(pDim) > totalDyElems`，Kernel 按推导形状读 `dy` 触发 AICore Runtime Error。
  3. 其余加固：秩扩展至 `MAX_SSG_DIMS = 16`（744B 零 padding ABI）、`ellipsis_mask` 按 `specLen` 掩码、`shrink_axis_mask` 允许负步长、`LoadParamsFromGmAndNormalize` 使用 Host 校验的 `tiling_->yShape`、防溢出向上取整、单 TilingKey + 编译期 `sizeof(DTYPE_DY)` 分发（138 组 dtype 组合）。

### 6.2 静态 ELF 符号检查（全部 138 个 `.o`）
- 扫描全部 138 个 `StridedSliceGrad_*.o`：**`abnormal=0`**，全部 `.data=0x08`（仅 `g_opSystemRunCfg`）、`.bl_uninit=0x18`（仅框架符号）、零 `.bss`、零用户可变 device global。

### 6.3 910B3 真机验收与 18 用例对抗边界矩阵（全部 PASS）
- **原生样例 `examples/build/sample`**：`exit 0`（`PASS: y.bin, mismatched=0/240`）。
- **`mssanitizer --tool=memcheck`**：
  - 原生样例（`StridedSliceGrad_9dc842a8ad6002a733e6144927494b94_0`）：**No error detected (0 errors)**；
  - 混用索引 `ssg_mixed_idx_1`（`StridedSliceGrad_92a7f50e26aaae78b85f77f6111996e4_0`）：**No error detected (0 errors)**；
  - `new_axis_mask` 失配 `ssg_3d_new_axis_mismatch`（`StridedSliceGrad_9dc842a8ad6002a733e6144927494b94_0`）：**No error detected (0 errors)**。
- **远端 `/tmp/adv_910b_StridedSliceGrad` 对抗矩阵（18/18 PASS，全部 Bit-Exact）**：
  - 覆盖：1D~6D、`shape`/`begin`/`end`/`strides` 混用 `INT32`/`INT64`（3 组）、`new_axis_mask` 正常与 `dy` 失配两类构造、5-Mask 全组合（`begin`/`end`/`ellipsis`/`new_axis`/`shrink_axis`）、负步长与开区间、越界 `begin`/`end` clamp、空切片、1B(`int8`)/2B(`fp16`)/4B(`fp32`)/8B(`int64`) 非 32B 对齐、大张量多核（`[64,128,33]`）。
- **Phase 5 验收结论**：**PASSED**。

---

## 七、Phase 5 编译超时优化与 `DataTypeForBinQuery` 910B3 复测

- **问题**：`138` 组独立 dtype 组合生成 `138` 个 `.o` 二进制，触发评测机 600s 编译超时。
- **修复**：在 [`strided_slice_grad_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/StridedSliceGrad/code/op_host/strided_slice_grad_def.cpp) 引入 CANN 8.x/9.0.0 标准 `.DataTypeForBinQuery(...)` 接口，对外完整注册 `15` 种 `dy`/`y` 类型 × `16` 组 `{INT32, INT64}^4`（共 **240 组**），二进制查询映射至 4 路基准类型（`INT32` 索引 × `{INT8, FLOAT16, FLOAT, INT64}`），将编译产物从 `138` 个 `.o` 折叠为 **4 个 `.o`**。
- **910B3 实测结果**：
  - 全量 `sync + cmake + host + 4×kernel.o + .run + examples` 总耗时 **31.4s**（从 231s 压缩 **7.4x**）；
  - 全部 4 个 `.o` 静态 ELF 校验：`.data=0x08`、`.bl_uninit=0x18`、零 `.bss`、零用户可变 device global；
  - 原生样例 `case0`：`bad=0/240` PASS；`mssanitizer --tool=memcheck`：**0 errors**；
  - 13 组 `DataTypeForBinQuery` 重映射覆盖测试（含全 `INT64`、四路 `INT32`/`INT64` 混用、`BF16`/`BOOL`/`UINT8`/`INT16`/`INT32`/`DOUBLE`/`FP16`/`FP32`、`new_axis_mask` 失配、`shrink+new_axis`、`ellipsis`、空切片/零维、多核大张量）：**13/13 全部 `bit_exact=True` PASS**。
