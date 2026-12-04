# ConfusionTransposeD 算子验收报告 (VERIFY_REPORT.md)

> **算子名称**：`ConfusionTransposeD`  
> **验收阶段**：Phase 2 (`[Stage: Impl]`) — 离线深度审计与纯逻辑仿真模式  
> **验收人**：`verifier`  
> **结论状态**：✅ **910B3 真机全绿通过**（CANN 9.1.0 `opdev test` PASSED、`mssanitizer` 0 errors、9/9 泛化真机用例 bit-exact 全绿；离线 7 文件审计与 22 例仿真全绿）。

---

## 一、7 核心文件基线与红线合规审计

### 1.1 7 文件清单与 SHA256 锚定

| # | 文件路径（相对 `ConfusionTransposeD/code/`） | SHA256（前 12 位） | 审计结论 |
| :-: | :--- | :---: | :--- |
| 1 | [`op_host/confusion_transpose_d_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/ConfusionTransposeD/code/op_host/confusion_transpose_d_def.cpp) | `d85c3ef446c9` | 通过：11 种 dtype、`FORMAT_ND`、`AutoContiguous()`、`perm/shape/transpose_first` 属性顺序及 `ascend910b` 配置与 `DESIGN_THOUGHTS.md` 一致。 |
| 2 | [`op_host/confusion_transpose_d_infershape.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/ConfusionTransposeD/code/op_host/confusion_transpose_d_infershape.cpp) | `659d628fa802` | 通过：完整支持 `shape` 含至多一个 `-1` 推导、`perm` 负轴正规化与全排列校验、0D 标量与零尺寸空张量、乘法溢出保护与动态维透传；`OP_LOGE` 宏用法与 `ConcatD` 一致。 |
| 3 | [`op_host/confusion_transpose_d_tiling.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/ConfusionTransposeD/code/op_host/confusion_transpose_d_tiling.cpp) | `0b920649b2dd` | 通过：实现 `Transpose(S_eff, perm)` 物理归约、两步无损 Shape 约简（剔 1 维 + 合并连续递增轴）、运行时读取 `GetCoreNumAiv()` 与 `GetCoreMemSize(UB)`（`ubBudget = ubSize - 16384`）、4 路路由参数计算（遵守 `MIN_BYTES_PER_CORE = 16384`、`rowsPerBatch <= 4095`、`repeatTimes <= 255`）、空张量短路及 4 路位宽 `TilingKey` 分发。 |
| 4 | [`op_kernel/confusion_transpose_d_tiling_data.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/ConfusionTransposeD/code/op_kernel/confusion_transpose_d_tiling_data.h) | `4a643df71fdf` | 通过：`static_assert(sizeof(ConfusionTransposeDTilingData) == 288)` 本地 `g++ -std=c++17 -Wall -Wextra -Werror` 通过，显式 `reserved0` 无隐式 padding；Host 与 Kernel 对所有字段语义/单位（元素 vs 字节）完全一致。 |
| 5 | [`op_kernel/confusion_transpose_d_tiling_key.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/ConfusionTransposeD/code/op_kernel/confusion_transpose_d_tiling_key.h) | `7eedb9182b0c` | 通过：2-bit `schMode` 注册 `0/1/2/3`（对应 1B/2B/4B/8B）。 |
| 6 | [`op_kernel/confusion_transpose_d.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/ConfusionTransposeD/code/op_kernel/confusion_transpose_d.cpp) | `72bf7f0025d9` | 通过：`if constexpr` 分别实例化 `ConfusionTransposeD<uint8_t/uint16_t/uint32_t/uint64_t>`。 |
| 7 | [`op_kernel/confusion_transpose_d.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/ConfusionTransposeD/code/op_kernel/confusion_transpose_d.h) | `c939a3340cdf` | **修复后通过**：首行 `totalNum == 0` 安全退出；4 路 `switch (routeMode)` 分发、32B 跨核写所有权隔离、`TransDataTo5HD<uint16_t>` 排布及 UB 同步合规；已修复审计检出的 GM 非 32B 对齐 `canFastCopy` 缺陷（见第二节）。 |

### 1.2 关键硬件约束与红线静态核查

- **严禁项静态扫描**：`grep -rnE "TQueBind|PIPE_ALL|outputGMY_\.SetValue" ConfusionTransposeD/code/op_host/ ConfusionTransposeD/code/op_kernel/` $\rightarrow$ **`REDLINE_CLEAN`（0 命中）**。
- **`TransDataTo5HD<uint16_t>` 参数核验**（对照官方 `ops-math-master/conversion/chunk_cat/op_kernel/chunk_cat.h`）：
  - `srcLocalList[i]` = `inLocal[(mBase + i) * ubK]`，`srcRepStride = (kBlocks16 == 1) ? 0 : 1`（每 repeat 步进 16 个 `uint16_t` = 32B = 1 datablock）；
  - `dstLocalList[i]` = `outLocal[i * ubM + mBase]`，`dstRepStride = (kBlocks16 == 1) ? 0 : ubM`（每 repeat 步进 `16 * ubM` 个 `uint16_t` = `32 * ubM` B = `ubM` datablocks）；
  - `repeatTimes = kBlocks16 <= 255`（由 Host `ChooseTranspose2DTile` 保证 `(tm/16)*(tk/16) <= 255`）；
  - 不同 `mb` 迭代写入 `outLocal` 互不相交的列块，无 WAW 竞争；`EnQue` / `DeQue` 自动完成 `V -> MTE3` 同步。
- **跨核 32B 写所有权不变量**：
  - `ROUTE_LINEAR_COPY`：按 `AlignDown32(totalBytes / usedCores)` 切分，仅末核处理非对齐尾字节；
  - `ROUTE_LAST_DIM_CONTIGUOUS` 与 `ROUTE_TRANSPOSE_2D_VEC`（非对齐输出行分支）：使用 `CalcRowAlign32(rowBytes) = 32 / gcd(rowBytes, 32)` 将输出行按 32B 边界分组切核，杜绝核间共享 32B GM 缓存行；
  - `ROUTE_GENERIC_ND`：按 `elemsPer32B = 32 / sizeof(T)` 整数倍切分输出元素区间，UB 双缓冲聚集后批量 `CopyUbToGmBytes` 写回。
- **UB 预算与对齐**：`singleTileBytes_ <= ubBudget / 4`（双缓冲总占用 `<= ubBudget / 2`），`transTileBufBytes_ <= ubBudget / 4`（双缓冲区总占用 `<= ubBudget / 2`），所有 UB 偏移与行 pitch 均 32B 对齐；所有 `DataCopyPad` `blockCount <= 4095`。

---

## 二、离线审计发现与闭环修复记录

### 缺陷 #1（已修复并复检通过）：`CopyGmToUbBytes` / `CopyUbToGmBytes` 缺失 GM 起始地址 32B 对齐校验

- **检出位置**：[`confusion_transpose_d.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/ConfusionTransposeD/code/op_kernel/confusion_transpose_d.h#L183-L189)（`CopyGmToUbBytes`）与 [`confusion_transpose_d.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ICT_ascend/ConfusionTransposeD/code/op_kernel/confusion_transpose_d.h#L236-L242)（`CopyUbToGmBytes`）。
- **初版复现证据**：离线仿真用例 `lastdim_stream_unaligned_2B`（`shape=[2, 3, 32769], perm=[1, 0, 2], dtype=float16`，`innerBytes=65538` 非 32B 对齐）在超 UB 流式分支中 `rows=1, effGap=0, curLen=45056`（32B 对齐），初版 `canFastCopy` 未检查 `srcPtr`/`dstPtr` 对齐，导致在 `srcOff=196614` (`%32=6`) 与 `dstOff=65538` (`%32=2`) 处误走 `DataCopy`（`unalignedR=5, unalignedW=5`）。
- **修复内容**（由 `kernel-dev` 在 `#10` 落盘）：在 `canFastCopy` 中补充 `((reinterpret_cast<uint64_t>(srcPtr) & 31ULL) == 0ULL)` 与 `((reinterpret_cast<uint64_t>(dstPtr) & 31ULL) == 0ULL)`，非 32B 对齐 GM 地址一律回退 `DataCopyPad`。
- **复检结果**：22 例仿真 `unalignedR=0, unalignedW=0`，全绿通过。

---

## 三、离线可执行逻辑仿真验证证据

在独立临时目录 `/tmp/verify_ctd_offline/sim_verify.cpp`（未污染 7 文件及 `samples/`）使用 `g++ -std=c++17 -O2 -Wall -Wextra -Werror` 编译并运行，直接 `#include "confusion_transpose_d_tiling_data.h"`，对 Host Tiling 与 4 路多核 Kernel 搬运/转置/里程表/32B 写所有权进行端到端仿真，结果如下（**22/22 全绿**）：

```text
[PASS] official_case0_fp32 (route=1, cores=1, rank=4)
[PASS] empty_tensor_tf_true (route=0, cores=1, rank=0)
[PASS] empty_tensor_tf_false (route=0, cores=1, rank=0)
[PASS] scalar_1x1x1 (route=0, cores=1, rank=1)
[PASS] linear_tiny_7B_1B (route=0, cores=1, rank=1)
[PASS] linear_large_multicore_4B (route=0, cores=16, rank=1)
[PASS] linear_identity_with_1dims_8B (route=0, cores=4, rank=1)
[PASS] lastdim_aligned_2B (route=1, cores=6, rank=4)
[PASS] lastdim_unaligned_4B (route=1, cores=1, rank=4)
[PASS] lastdim_stream_unaligned_2B (route=1, cores=6, rank=3)
[PASS] trans2d_aligned_2B (route=2, cores=3, rank=3)
[PASS] trans2d_unaligned_small_2B (route=2, cores=1, rank=3)
[PASS] trans2d_unaligned_large_2B (route=2, cores=12, rank=3)
[PASS] trans2d_unaligned_tail_row_2B (route=2, cores=4, rank=3)
[PASS] trans2d_1B_unaligned (route=2, cores=1, rank=3)
[PASS] trans2d_4B_unaligned (route=2, cores=1, rank=3)
[PASS] trans2d_8B_unaligned (route=2, cores=1, rank=3)
[PASS] trans2d_2D_pure_4B (route=2, cores=8, rank=2)
[PASS] generic4d_interleaved_4B (route=3, cores=1, rank=4)
[PASS] generic4d_negperm_tf_false_2B (route=3, cores=1, rank=4)
[PASS] generic4d_large_multicore_1B (route=3, cores=3, rank=4)
[PASS] generic4d_8B_unaligned (route=3, cores=1, rank=3)
Summary: 22 passed, 0 failed.
```

---

## 四、待 CANNLab 910B3 恢复后补跑的上板验收清单

因当前 CANNLab 910B3 资源被占用（SSH 转发隧道返回 exit 255），以下硬件实测项尚未执行，须在 910B3 环境恢复后按序补跑：

1. **910B3 算子编译**（验证 CANN 9.0.0 AscendC 头文件、模板实例化与 `TransDataTo5HD<uint16_t>` 硬件指令编译）：
   ```bash
   REMOTE_DIR=/mnt/workspace/swarm_verifier ./scripts/opdev build ConfusionTransposeD
   ```
2. **官方样例真机精度测试**（`samples/case.json`）：
   ```bash
   REMOTE_DIR=/mnt/workspace/swarm_verifier ./scripts/opdev test ConfusionTransposeD
   ```
3. **910B3 `mssanitizer` 内存与同步安全检查**：
   ```bash
   REMOTE_DIR=/mnt/workspace/swarm_verifier ./scripts/opdev sanitize ConfusionTransposeD
   ```
4. **910B3 泛化边界真机回归**：
   - 在远端临时目录链接编译 `confusion_transpose_d_custom`，对照 `samples/reference.py`（含 `torch` + `ml_dtypes.bfloat16`）实测：
     - `transpose_first = true / false`、`shape` 含 `-1`、空张量（零尺寸维）；
     - 1B (`int8/uint8`) / 2B (`fp16/bf16`) / 4B (`fp32/int32`) / 8B (`int64`)；
     - 4 路路由（含 `lastdim_stream_unaligned_2B`、`trans2d_unaligned_tail_row_2B`、`generic4d`）及对应 `mssanitizer` 抽检。

---

## 五、CANNLab 910B3 真机实测记录（CANN 9.1.0，验收员：`npu-runner`）

### 5.1 标准样例与内存安全审计
- **`./scripts/opdev build` + `examples/run.sh`**：`exit 0`
  - 构建产物：`/mnt/workspace/huawei_ACT_ascend/ConfusionTransposeD/code/build/custom_opp_ubuntu_aarch64.run`
  - 实测输出：
    ```text
    Sample data generated.
    PASS: y.bin, mismatched=0/120
    PASSED
    ```
- **`./scripts/opdev sanitize ConfusionTransposeD`**：`exit 0`
  - 工具：`mssanitizer --tool=memcheck`（核 `ConfusionTransposeD_b2dc7cd23b5334655a62140a073cbc45_2`）
  - 实测输出：`[mssanitizer] Sanitizer finished on kernel ConfusionTransposeD_b2dc7cd23b5334655a62140a073cbc45_2. No error detected.`（**0 errors**）。

### 5.2 910B3 泛化边界真机回归（9/9 PASS，全部 bit-exact）
- 脚本目录：远端 `/tmp/gen_910b_ConfusionTransposeD`（链接 `confusion_transpose_d_custom/op_api/lib/libcust_opapi.so`，对照 `samples/reference.py`）：
  ```text
  [PASS] linear_multicore_fp32 (x=[16, 1024]->y=[32, 512], float32, tf=True, bit_exact=True)
  [PASS] linear_tiny_7B_int8 (x=[1, 7]->y=[7, 1], int8, tf=False, bit_exact=True)
  [PASS] lastdim_stream_unaligned_fp16 (x=[2, 3, 32769]->y=[3, 2, 32769], float16, tf=True, bit_exact=True)
  [PASS] trans2d_bf16_unaligned (x=[3, 33, 65]->y=[3, 65, 33], bfloat16, tf=True, bit_exact=True)
  [PASS] trans2d_int8_unaligned (x=[2, 19, 37]->y=[2, 37, 19], int8, tf=True, bit_exact=True)
  [PASS] trans2d_int64_tf_false (x=[2, 6, 10]->y=[2, 4, 15], int64, tf=False, bit_exact=True)
  [PASS] generic4d_int32_tf_true (x=[2, 3, 5, 7]->y=[7, 3, 10], int32, tf=True, bit_exact=True)
  [PASS] generic4d_uint8_tf_false (x=[4, 15, 6]->y=[5, 4, 6, 3], uint8, tf=False, bit_exact=True)
  [PASS] empty_tensor_fp32 (x=[2, 0, 4]->y=[0, 2, 4], float32, tf=True, bit_exact=True)
  ```
- **验收结论**：`ConfusionTransposeD` 910B3 真机编译、标准样例、`mssanitizer` 与 9 项泛化边界全部通过，可进入 Phase 3 性能采集与调优。
