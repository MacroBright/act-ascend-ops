# PadV3Grad 调优历史与避坑台账 (TUNING_LOG)

> **平台基线**：Ascend 910B3（CANN 9.1.0，40 AIV）  
> **7 核心提交文件**：`pad_v3_grad_def.cpp`、`pad_v3_grad_infershape.cpp`、`pad_v3_grad_tiling.cpp`、`pad_v3_grad.cpp`、`pad_v3_grad.h`、`pad_v3_grad_tiling_data.h`、`pad_v3_grad_tiling_key.h`  
> **当前状态**：官网 **`40.50`**（V3-C，Rank 113，2026-12-03），按 ROI 暂存并轮转其他算子；本地 25 用例明细归档于 `perf_records/suites/`（未入库）。

---

## 一、 版本演进与官网得分快照

| 轮次 | 日期 & 作者 | 7-File SHA256 / Tag | 核心单变量改动 | 910B3 本地 Geomean (`msprof`) | 精度 & `memcheck` | 官网状态 & 得分 | 决策 |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Init** | 2026-11 @Bright | — | 初始全功能通关（禁止 `.ValueDepend` + `GetPlacement()` 保护） | — | `0/16` + `9/9` PASS / 0错 | `AC` / **`17.28`** | `BASELINE` |
| **Base18** | 2026-11-27 | `b20dcda63f9c` | 18 用例性能基线（单核/标量主路径） | `534.56 us`（18 用例） | PASS | — | `BASELINE` |
| **R1** | 2026-11-27 | `r1_route40` | 解锁 `!hasHostPaddings` 下 40 核 6 路由分发 | `75.50 us`（**7.08x** vs Base18） | PASS | — | `KEEP` |
| **R2** | 2026-11-27 | `r2_splitkey` | 拆分 15 个 `tilingKey` + `AIV_ONLY` + `DataCopyPad` 溢出修复 | `72.65 us` | PASS | — | `KEEP` |
| **R3** | 2026-11-27 | `r3_vec_stageb` | Stage B `Gather+Add/ReduceSum` 向量化 + Stage A 2D DMA | `31.95 us` | PASS | — | `KEEP` |
| **R4** | 2026-11-27 | `bc7756beb867` | `ContigAccum` 整片批处理 + `GenericHuge` `Gather+ReduceSum` | `25.79 us`（最高单例 375.8x） | PASS | `AC` / **`28.04`** (Rank 224) | `KEEP` |
| **R5** | 2026-12-01 | `56a4bd1c6133` | N-D 中心大块搬运 + 稀疏边界独立补丁 | `22.93 us`（Orig-18） | PASS / 0错 | — | `KEEP` |
| **R6** | 2026-12-01 | `r6_small_slim` | `TilingData` 576B->344B + 18 Key `ROUTE_SMALL_WHOLE` | `21.38 us`（Orig-18） | PASS / 0错 | `AC` / **`28.85`** (Rank 231) | `KEEP` |
| **R7.1** | 2026-12-01 | `r7_1_polish` | 6 ST 探测用例调优 + 5D SuperPlane (`p21` 16x) + 窄批打包 | `23.36 us`（All-24） | PASS / 0错 | `AC` / **`32.67`** (Rank 184) | `KEEP` |
| **R8** | 2026-12-02 | `r8_scalar_floor` | 验证 `__gm__` 直读 Tiling/`dcci`（**证伪负优化**，已回退） | 慢 `+3~4 us` | — | — | `REVERTED` |
| **R9** | 2026-12-02 | `r9_inplace_pp` | 恢复 `GET_TILING_DATA` + `leftPadding` 原地 2-slot Ping-Pong | PASS | PASS / 0错 | — | `KEEP` |
| **R10** | 2026-12-02 | `r10_knockout` | 去逐行 `PipeBarrier` + `ArithProgression` 向量化 SuperPlane | `21.66 us`（All-24） | PASS / 0错 | — | `KEEP` |
| **R11** | 2026-12-02 | `0ffd3e7e5e87` | `RunWholeInnerSlice` 原地边界 + 40 核循环批 + `WholeReduceSum<float>` | `20.58 us`（Orig-18）/ `21.36 us`（All-24） | 24/24 PASS / 0错 | **`TLE`** / `0.00` (Rank 548) | `HOTFIXED` |
| **R11.1** | 2026-12-02 | `b516cebebde8` | 修复 `hostCanInPlace` `> outW` 标量陷阱 + 收紧 `useCyclicBatches` + 早退守卫 | 混合 `20.09 us`（Orig-18）/ `20.87 us`（All-24） | `0/16` + 25/25 + 11/11 0错 | `AC` / **`33.79`** (Rank 173) | `KEEP` |
| **V2-A** | 2026-12-02 | `565b297c405d` | 零继承独立 `PadV3GradUltraTinyKernel<T>` + 并发 `x/paddings` MTE2 | Small(0~5) `7.07 -> 6.85 us` | 25/25 + 8/8 0错 | — | `KEEP` |
| **V2-B** | 2026-12-02 | `0992d8894e4f` | 24-Key + 独立 `TransDataTo5HD` 专核 `MiniHW` / `LargeHSmallW` | 12 用例 `-9.52%`（`m6: 22.2`, `p23: 9.06`） | 25/25 + 7/7 0错 | — | `KEEP` |
| **V2-C** | 2026-12-02 | `28b268771c3a` | 27-Key + 放宽 `!hasHostPaddings` `padSum<=2*outD` + 独立 `WPadOnly` | **25 全集 `19.3914 us`**（14.75x vs Base） | 25/25 + 13/13 0错 | `AC` / **`39.98`** (Rank 113) | `KEEP` |
| **V3-A** | 2026-12-03 | `30b24e24b2b7` | `LargeHSmallW` 1D 突发 `Gather` DMA + `MiniHW` 3D `[NC,D,H,W]` 扩展 | 7 用例 `-13.06%`（`m7: 18.38`, `m8: 21.46`） | 25/25 + 9/9 0错 | — | `KEEP` |
| **V3-B** | 2026-12-03 | `a689851ca06b` | `Duplicate+Add` 向量倍增 `GatherIdx` + 30-Key 独立 `Mini3D` + 并发 `pBuf` | 10 用例 `-17.85%`（`p20: 20.92`, `p24: 19.84`） | 25/25 + 11/11 0错 | — | `KEEP` |
| **V3-C** | 2026-12-03 | `32aef4901a63` | `TilingData` `344B -> 200B` + `PadCommon` 去重（`pad_v3_grad.h` `7,392 -> 5,140` 行） | **25 全集 `18.1516 us`**（`p20: 21.70`, `m7: 17.70`, `m11: 17.70`） | `0/16` + 25/25 + 16/16 0错 | `AC` / **`40.50`** (Rank 113) | `KEEP` |

---

## 二、 已证伪路线与踩坑黑名单（Dead-Ends & Gotchas）

### [GOTCHA-01] `.ValueDepend(OPTIONAL)` ABI 破坏与 Host `GetPlacement()` 空指针解引用
- **发现阶段**：Init 功能通关阶段（见 `VERIFY_REPORT.md`）
- **实测现象**：在 `pad_v3_grad_def.cpp` 中增加 `.ValueDepend` 会破坏 CANNJudge `const aclTensor* paddings` ABI；跳过 `GetPlacement()` 判空在部分动态图输入下触发 SIGSEGV。
- **结论**：严禁修改 `pad_v3_grad_def.cpp`（SHA256 必须锁定 `09fa153fddb3506cee01ffa2004e3895d6c4646bd2bb380455545b785c056403`）。

### [DEAD-END-01] `TQueBind<..., 2>` 1-ahead 双槽并发
- **发现阶段**：`ConcatD` P2 / 通用避坑红线
- **结论**：910B3 本地通过但 CANNJudge 评测机跨版本同步必现 `TLE`。所有双缓冲必须采用双 `TBuf` + 显式 `HardEvent` 状态机。

### [DEAD-END-02] `__gm__` 直读 `TilingData` 与 `DataCacheCleanAndInvalid` (`dcci`) 读取 GM `paddings`
- **尝试轮次**：R8（`r8_scalar_floor`）
- **原假设**：跳过 `GET_TILING_DATA_WITH_STRUCT` UB 突发搬运、直接标量解引用 GM 指针可降低小 Shape 头开销。
- **实测现象 & 根因**：40 核并发下 `GlobalTensor::GetValue` + `dcci` 产生大量非合并 GM 小读取与 Cache 失效停顿，比 MTE2 UB 突发反而慢 `+3~4 us`。**禁止重犯。**

### [DEAD-END-03] `ROUTE_SMALL_WHOLE` 对 `totalIn > 128` 使用标量累加、或对 `EDGE` 使用 `WholeReduceSum<half>`
- **尝试轮次**：R7 (`p23` 6x 退化) & R11 (`l13`/`m9` 精度告警)
- **结论**：纯标量累加仅限于 `totalIn <= 128`；`PAD_MODE_EDGE` 在 `FP16` 下长边界多元素累加会超过 `1e-3` 容差，必须 `Cast` 至 `FP32` 并于 `WholeReduceSum`/`Gather` 后调用 `ResetMask()`。

### [GOTCHA-02] R11 官网 `TLE` 根因：`hostCanInPlace` `> outW` 标量回退陷阱 + `useCyclicBatches` 越界
- **尝试轮次**：R11 (`0ffd3e7e5e87`) 线上 测试点 1~5 通过，隐藏用例 `TLE`；R11.1 修复后恢复 AC `33.79`。
- **根因**：1) Host 允许 `outW < padTotal <= 2*outW` 进 `InPlaceLeftPad` 导致超出 `foldIdx0` 容量触发 `useVecFold=false` 慢速标量循环；2) `useCyclicBatches` 未排除 `outerAllNoPad` 且缺 `totalCoreBatches == 0` 守卫存在 `uint64_t` 下溢及未消费 `SetFlag` 死锁风险。
- **结论**：保持 `REFLECT` `f < out && b < out`、其余 `f <= out && b <= out`；`!hasHostPaddings` 对 5HD 路径需校验 `padSum < 2*out - 1` / `<= 2*out` 并由 Kernel 内 `ReadGmPaddings` 兜底动态校验负/越界 padding。

### [GOTCHA-03] 小 Shape `smallNativeHalf` 路径移除导致官网 Case 2 回退（V2/V3 反证）
- **观察轮次**：V2-C (`39.98`) & V3-C (`40.50`)
- **实测现象**：R11.1 官网测试点 1~5 为 `6.77 / 4.95 / 6.74 / 6.88 / 6.22 us`；V2/V3 替换 `SmallWhole` 为 `UltraTiny` 后整体压低但移除了原生 `half` 向量快路径，导致 Case 2 从 `4.95 us` 回退至 `5.92~6.01 us`，且官网 50 题中高占比的大 2D/4D `H×W` 尚未命中 `PadV4GradPadHW`。

---

## 三、 当前瓶颈诊断与后续 V4 方向（Backlog）

- **当前定位**：官网已从 `17.28 -> 40.50`（Rank 113），本地 25 全集 Geomean 从 `534.56 us -> 18.1516 us`（**29.45x**）；按团队 ROI 策略先暂存轮转其他 9 道未专项调优算子，后续回补 `PadV3Grad` 冲 **80+** 分时重点突破：
  1. **打穿小 Shape `3.55 us` 底板**：定位并剥离纯零拷贝 `s2` 仍需 `aiv=5.01 us` / `s0` `7.01 us` 的固定开销（恢复/特化极简 `smallNativeHalf`、`TilingData` 对小 Shape 免全量拷或极简专核消除 `TPipe` 重调度）。
  2. **补齐大 `H>128 && W>128` 2D/4D 专核**：对标 `ops-math` `PadV4GradPadHW`（95%+ 内部区域走纯 32B `DataCopy`，仅左右 16 列边界走 `TransDataTo5HD` 折叠）。
  3. **回收 `m9`/`p22` 波动**：排查 V3-C 中 `p22` (`16.82 -> 21.92 us`) 与 `m9` (`17.30 -> 21.60 us`) 的局部回升。
