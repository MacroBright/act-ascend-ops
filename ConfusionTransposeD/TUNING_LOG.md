# ConfusionTransposeD 调优历史与避坑台账 (TUNING_LOG)

> **平台基线**：Ascend 910B3（CANN 9.0 / 9.1，40 AIV）  
> **规则**：每次只做单变量改动；无论成败必须回写本表，防止团队重复试错。

---

## 一、 版本演进与官网得分快照

| 轮次 | 日期 & 作者 | Git Commit / 7-File SHA256 | 单变量核心改动 | 代表用例实测（小 / 中 / 大 Shape） | 精度 & `memcheck` | 官网状态 & 得分 | 决策 |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| Base | 2026-11 @Bright | `149a031` | 首轮功能通关基线：全量 0/120 + mssanitizer 0 错 + 9/9 泛化 bit-exact PASS | 待补充 `msprof` 基线 | PASS / 0错 | AC / 待补录 | `BASELINE` |
| R1 B32 转置 | 2026-12-04 @FUN-ACTION | Kernel SHA256 `61dd8b252ebd184b5a1d3b0ca27ad92bb1307425646ad45777affd4d67efeb2d` | 32 位二维转置用 16×8 向量砖块，边缘单独处理 | 送评前 41 对，六个目标形状几何平均 4.5188×，对照最差中位回退 1.85% | 冻结样例和 21 组泛化逐位通过，14 次 memcheck 与 4 次 racecheck 无错误，11 个 ELF 无异常可变符号 | [Pass 40.98](https://cannjudge.cn/public/ictcompetition/confusiontransposed/submission/6b12ddd685ad43bbe00471b6) | KEEP |

---

## 二、 已证伪路线与踩坑黑名单（Dead-Ends & Gotchas）

> **后来者必读**：凡以下注明 `禁止重试` 的方案，不得在无新前置条件的情况下重复尝试。

- *(暂无记录；如遇到负优化、WA、TLE 或编译器坑，请按 `[DEAD-END-XX]` 格式追加于此。)*

---

## 三、 当前瓶颈诊断与待尝试方向（Backlog）

- **基线采样待办**：
  - [ ] 采集小 / 中 / 大 Shape 的 `msprof op` 基线（记录 `Task Duration`、主导流水线、`imbalance`）。
  - [ ] 补录当前 AC 版本的官网评测基准分到 [SCOREBOARD.md](../SCOREBOARD.md)。
