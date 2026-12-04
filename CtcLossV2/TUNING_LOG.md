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
