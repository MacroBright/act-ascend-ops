# LayerNormV3 调优历史与避坑台账 (TUNING_LOG)

> **平台基线**：Ascend 910B3（CANN 9.0 / 9.1，40 AIV）  
> **规则**：每次只做单变量改动；无论成败必须回写本表，防止团队重复试错。

---

## 一、 版本演进与官网得分快照

| 轮次 | 日期 & 作者 | Git Commit / 7-File SHA256 | 单变量核心改动 | 代表用例实测（小 / 中 / 大 Shape） | 精度 & `memcheck` | 官网状态 & 得分 | 决策 |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| Base | 2026-11 @Bright | `149a031` | 首轮功能通关基线：BF16 7-bit 顺序累加对齐 + 独立可选输出 + 广义 gamma/beta 广播（88/88 PASS） | 待补充 `msprof` 基线 | PASS / 0错 | AC / 待补录 | `BASELINE` |
| R1 | 2026-11-30 @FUN-ACTION | eba4f98 / tiling SHA256: 2885b4029a736611ac40c30defc5fc1df699e0b0399d6565bb29c0fefd388086 | FP32 小内维路径在每核仅有一批时为输入、输出各用一个缓冲槽 | 原版固定小例 10.26 µs（3 次中位数）；候选真机待测 | WSL 编译通过，5 个设备 ELF 无异常可变符号；精度及 memcheck 待真机 | 未提交 | INCONCLUSIVE |

---

## 二、 已证伪路线与踩坑黑名单（Dead-Ends & Gotchas）

> **后来者必读**：凡以下注明 `禁止重试` 的方案，不得在无新前置条件的情况下重复尝试。

- *(暂无记录；如遇到负优化、WA、TLE 或编译器坑，请按 `[DEAD-END-XX]` 格式追加于此。)*

---

## 三、 当前瓶颈诊断与待尝试方向（Backlog）

- **基线采样待办**：
  - [ ] 采集小 / 中 / 大 Shape 的 `msprof op` 基线（记录 `Task Duration`、主导流水线、`imbalance`）。
  - [ ] 补录当前 AC 版本的官网评测基准分到 [SCOREBOARD.md](../SCOREBOARD.md)。

- **R1 @FUN-ACTION**：SSH 握手断开，Web IDE Bash 无输出，实例重启时 CANNLab 报资源不足。恢复后先运行冻结样例与 11 组独立 FP32 用例，复核原版及候选的 memcheck，再对固定样例和小、中、大及长行输入轮换采集。
