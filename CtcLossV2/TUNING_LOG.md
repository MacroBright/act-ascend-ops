# CtcLossV2 调优历史与避坑台账 (TUNING_LOG)

> **平台基线**：Ascend 910B3（CANN 9.0 / 9.1，40 AIV）  
> **规则**：每次只做单变量改动；无论成败必须回写本表，防止团队重复试错。

---

## 一、 版本演进与官网得分快照

| 轮次 | 日期 & 作者 | Git Commit / 7-File SHA256 | 单变量核心改动 | 代表用例实测（小 / 中 / 大 Shape） | 精度 & `memcheck` | 官网状态 & 得分 | 决策 |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| Base | 2026-11 @Bright | `149a031` | 首轮功能通关基线：24 组 dtype 混用 + 0D/1D/2D/空张量 21/21 对抗矩阵 PASS | 待补充 `msprof` 基线 | PASS / 0错 | AC / 待补录 | `BASELINE` |

---

## 二、 已证伪路线与踩坑黑名单（Dead-Ends & Gotchas）

> **后来者必读**：凡以下注明 `禁止重试` 的方案，不得在无新前置条件的情况下重复尝试。

- *(暂无记录；如遇到负优化、WA、TLE 或编译器坑，请按 `[DEAD-END-XX]` 格式追加于此。)*

---

## 三、 当前瓶颈诊断与待尝试方向（Backlog）

- **基线采样待办**：
  - [ ] 采集小 / 中 / 大 Shape 的 `msprof op` 基线（记录 `Task Duration`、主导流水线、`imbalance`）。
  - [ ] 补录当前 AC 版本的官网评测基准分到 [SCOREBOARD.md](../SCOREBOARD.md)。

---

## 四、 首轮基线（2026-12-05，@lead，接替 PReluGradUpdate）

**环境**：910B3 + CANN 9.1.0，单 case 采集（`opdev record CtcLossV2 0`）。

| 项 | 值 |
| :--- | :--- |
| kernel Task Duration | **16.18 us**（BlockDim=1，imbalance 1.0） |
| 主导流水 | **Scalar 0.52**（MTE2 0.16 / MTE3 0.08 / V 0.23） |
| 数据量 | GM→UB 2.0KB、UB→GM 2.0KB（MBU 0.08%） |
| 等待 | `wait_ib_max=5.31us`、`vec_stall_max=1.43us`、`scalar_wait_max=1.40us` |
| 官网 | AC `27.25`；可见 5 例 `14.11/10.41/10.15/12.29/12.18us`；Top `81.31`（`4.87/4.13/4.06/4.44/4.54`），TBest `3.70~4.06` |

**初步归因（待验证）**：
1. 数据量只有 2KB 却要 16us ⇒ 纯延迟/固定开销主导，和 PRelu 一样是 prologue 型问题；
2. `Init()` 内共 **43 处 `pipe_.InitBuffer`**（按 PRelu 实测 ≈0.1us/次，若小 shape 实际执行 ~25 次即 ≈2.5us）；
3. kernel 内 **10 组 SetFlag/WaitFlag**，`wait_ib_max=5.31us` 说明有长串行等待链；
4. DP 主体 T=10/S≈16，计算量极小，怀疑存在逐 cell 标量读写（`GetValue` 出现在 521/537/544 三处 helper）。

**下一轮候选（单变量，按优先级）**：
- **C1 按路径裁剪 InitBuffer**：只对本 shape 实际使用的 buffer 调 `InitBuffer`（当前 43 处很可能大量未用）。
- **C2 消除 DP 内逐 cell 标量往返**：把 alpha 递推改为整行向量化（若当前是逐列标量）。
- **C3 合并同步点**：把连续的 SetFlag/WaitFlag 对按依赖合并，减少 5.3us 的 wait。

---

## 五、 下一会话待办（2026-12-05 停机前留存）

**已完成**：基线 16.18us（`perf_records/20261204_160804_baseline`）、digest、官网/可见用例标尺。

**代码事实（读码，未改）**：
- `Init()` 在 `ROUTE_SMALL_S_UB_DP` 路径实际分配 **19 个 TBuf + 1 个 TQue**（`la3/shift2Off/idxVec/lossAux/lengthsChunk` 等），另有 `probInQue`；
- `ProcessSmallSUbDp()` 每 batch 先做一串**标量建表**：`for s<uPad { idxVec.SetValue / shift1Off.SetValue / shift2Off.SetValue }`（3×uPad 次标量写）、`targetsI32` 逐元素 `GetValue→SetValue`、`sInc/eInc` 逐元素条件写；随后 `SyncSToV()`；
- 每次 batch 还有 `SyncSToMTE2()`、`SyncMTE2ToS()` 成对出现；全 kernel 共 10 组 `SetFlag/WaitFlag` 封装；
- 官方可见 5 例 `14.11/10.41/10.15/12.29/12.18us`，Top `4.87/4.13/4.06/4.44/4.54`，TBest `3.70~4.06`（≈launch 地板）。

**下一轮单变量候选（按 ROI 排序）**：
1. **C1 标量建表 → 向量常量表**：`idxVec/shift1Off/shift2Off` 的 3×uPad 次 `SetValue` 可用 `ArithProgression`/`CreateVecIndex` 之类一次生成；`sInc/eInc` 的逐元素条件写可改为向量比较+Select。预计省 1~2us。
2. **C2 InitBuffer 裁剪**：只对当前 route/submode 实际引用的 buffer 调 `InitBuffer`（PRelu 实测 ≈0.1us/次，19 次 ≈1.9us，砍一半可省 ~1us）。
3. **C3 同步合并**：`SyncSToMTE2`/`SyncMTE2ToS` 与建表后的 `SyncSToV` 若依赖不冲突可合并；`wait_ib_max=5.31us` 是最大单项。

**注意**：CtcLossV2 与 PReluGradUpdate 同属 `activation_index_loss` 族，经验卡 ANTI-001/ANTI-003 同样适用；改前先跑 `opdev record CtcLossV2 0` 复现 16.18us 基线。

### 追加发现（2026-12-05 00:2x，读码，无需上板）

**全 kernel 有 83 处 `PipeBarrier<PIPE_V>()`，其中 DP 内层时间步循环（`ProcessSmallSUbDp` 的 `while (tCur < t_i)` 段，约 1040~1200 行）里就有 27 处**，
而且大多出现在「纯 Vector 依赖」之间，例如：

```cpp
Sub(dstA, srcA, maxAlpha, ...);   PipeBarrier<PIPE_V>();
Sub(la2, la2, maxAlpha, ...);     PipeBarrier<PIPE_V>();
Exp(dstA, dstA, ...);             PipeBarrier<PIPE_V>();
Exp(la2, la2, ...);               PipeBarrier<PIPE_V>();
Add(dstA, dstA, la2, ...);        PipeBarrier<PIPE_V>();
```

同一 pipe（V）上的指令本就顺序执行，这些 barrier 只是**把向量流水线整条排空**；T=10 步 × 每步 ~20 个 barrier
是 16.18us 里 52% scalar/wait 的最可疑来源（`wait_ib_max=5.31us` 与之吻合）。

**下一轮首选单变量（记为 C0，优先于 C1/C2/C3）**：
- 只删除「相邻两条 Vector 指令之间、且不跨 pipe/不涉及 `GetValue`/`SetValue`/`Sync`」的 `PipeBarrier<PIPE_V>()`；
- **必须保留**的：`Gather/Select/Compare` 之后若紧跟 UB 标量读（`sInc.GetValue`/`targetsI32.GetValue`）、
  以及 Vector → MTE2/MTE3/S 的跨 pipe 屏障；
- 验收：`record` 复测 case0（基线 16.18us），≥3% 才进 suite；精度必须逐用例 PASS + memcheck 0。

预期：DP 每步少排空 ~15 次流水线，T=10 时约 1~2us（6~12%）。

---

## 六、 消融与 C0 结果（2026-12-05 上午，真机）

| 实验 | 改动 | case0 Task Duration | 结论 |
| :--- | :--- | ---: | :--- |
| 基线 | — | **16.18us** | cv 0.0%（单次采集） |
| C0 | 删 DP 内层 33 处同-pipe `PipeBarrier<PIPE_V>` | **17.32 / 17.64**（两次） | **+7~9%，REVERTED**（去掉屏障反而更慢，说明这些屏障不是冗余排空） |
| A 消融 | 入口 `GET_TILING_DATA` 后直接 return | **4.30us** | **launch + tiling 地板 = 4.3us** |
| B 消融 | `Init()` 后 return | **5.22us** | **Init ≈ 0.92us**（19 个 TBuf，与 PRelu 的 0.1us/个吻合） |
| G 消融 | 两次 shift `Gather` 换 `Duplicate` | 17.02us | 无收益（Gather 不是主因） |
| T 消融 | 跳过 3×uPad 标量建表 | 16.64us | 无收益（标量建表不是主因） |
| S 消融 | 跳过每步 `sInc/eInc.GetValue` | 17.48us | 无收益（UB 标量读不是主因） |
| 1BR 消融 | 只保留 FP32/INT32 一个模板分支（缩代码体） | 17.60us | 无收益（**ICache/代码体积假设也未证实**） |

**结论**：`Process ≈ 11us`（16.18−5.22）但**四个方向的局部消融都打不动**，且单次采集噪声约 ±1us（6%）。
结合 digest 的 `wait_ib_max = 5.31us`（指令缓冲/ICache 等待），最可能的解释是**大 kernel 的 ICache 抖动**占主导：

- 6 个 dtype×idx 模板实例化在同一个 `.o` 里，热点代码路径跨多个分支；
- 与 PRelu 的 launch 地板不同，这里的 4.3us 地板之上还有 ~5us 级别的取指等待。

**下一步要动就动结构**（不是微调）：
1. 按 route 拆 tilingKey / 抽小 kernel，降低单 kernel 代码体积（对标 ConcatD 的双 tilingKey 做法）；
2. 或针对 SMALL_S 单 batch 场景写一条"专用单趟"kernel（无循环、无路由分支）；
3. 在此之前不要再做局部 barrier/标量/Gather 的微调——本表已证伪。
