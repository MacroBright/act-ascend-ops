# LayerNormV3 调优历史与避坑台账 (TUNING_LOG)

> **平台基线**：Ascend 910B3（CANN 9.0 / 9.1，40 AIV）  
> **规则**：每次只做单变量改动；无论成败必须回写本表，防止团队重复试错。

---

## 一、 版本演进与官网得分快照

| 轮次 | 日期 & 作者 | Git Commit / 7-File SHA256 | 单变量核心改动 | 代表用例实测（小 / 中 / 大 Shape） | 精度 & `memcheck` | 官网状态 & 得分 | 决策 |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| Base | 2026-11 @Bright | `149a031` | 首轮功能通关基线：BF16 7-bit 顺序累加对齐 + 独立可选输出 + 广义 gamma/beta 广播（88/88 PASS） | 待补充 `msprof` 基线 | PASS / 0错 | AC / 待补录 | `BASELINE` |
| R1 | 2026-11-30 @FUN-ACTION | eba4f98 / tiling SHA256: 2885b4029a736611ac40c30defc5fc1df699e0b0399d6565bb29c0fefd388086 | FP32 小内维路径在每核仅有一批时为输入、输出各用一个缓冲槽 | 原版固定小例 10.26 µs（3 次中位数）；候选真机待测 | WSL 编译通过，5 个设备 ELF 无异常可变符号；精度及 memcheck 待真机 | 未提交 | INCONCLUSIVE |
| R1 真机复验 | 2026-11-30 @FUN-ACTION | eba4f98 | 每核只有一批时使用单队列槽 | 910B3 六组各三对，配对几何平均 0.9992×，冻结样例中位数 10.80 → 10.90 µs | 仓库样例与独立 FP32 11/11 PASS；两版 memcheck 退出 0 并复现同一寄存器告警 | 未提交 | INCONCLUSIVE |
| R3 4 KiB | 2026-11-30 @FUN-ACTION | 实验 24d5aa4 / tiling SHA256: 42fc8c3cfe32d839acd05921e28e7cd74b7bd0ee3fc337c43fc63dd63fa036ff | FP32 多行路径每核数据量下限 16 KiB → 4 KiB | 910B3 七组各 10 对，目标三组配对几何平均 1.8374×，全组 1.2996×，最差回退 0.09% | 仓库样例、FP32 18/18 与扩展 28/28 通过。memcheck 与插桩 racecheck 结构化错误均为 0。两版均复现同类寄存器告警 | 未提交 | LOCAL_BEST |

| R4 标量广播修复 | 2026-12-04 @FUN-ACTION | `ba17aea` / Kernel SHA256 `65c874c1c25da3f25108621396e99c75e94f16c68c7052677cd7b71f848d822e` | 恢复原版 16 KiB 分核下限，长行标量广播改为按块读取和向量填充 | 910B3 配对中位数 3319.74 → 14.76、22339.92 → 49.66、22856.44 → 49.36 µs | 冻结样例和 85 组回归通过，14 项 memcheck 和 4 项 racecheck 无错误，5 个 ELF 无异常可变符号 | [Pass 31.88](https://cannjudge.cn/public/ictcompetition/layernormv3/submission/6b128fea85ad43bbe0e9b22d) | KEEP |

| R5 广播搬运 | 2026-12-04 @FUN-ACTION | `eddff85` / Kernel SHA256 `8e2758edf624d615d1e05b07105a743159aaf45555a0ae51b2a5db388fa13145` | 通用参数广播按段搬运，对齐的 FP32 广播周期采用独立 DMA 入口 | 9 组各三次配对几何平均加速 4.85×，通用广播 6391.07 → 115.16 µs | 冻结样例、150 组回归、28 项 memcheck、10 项竞态检查通过 | [Pass 32.57](https://cannjudge.cn/public/ictcompetition/layernormv3/submission/6b12a4bb85ad43bbe0314f9f) | KEEP |
| R6 批量行统计 | 2026-12-04 @FUN-ACTION | Tiling SHA256 `132584659a98b9fe9462164d6e15c929f0e66a53403d5324c5c6d638360eeedf` | FP32 对齐短行用向量批统计。以实际批行数决定入口，小批保留 R5 路由 | 910B3 四组各 10 对，几何平均 1.2357×，固定样例 10.25 → 10.21 µs | 195 组通过，20 项 memcheck 无错误且两版复现一致告警，6 项插桩 racecheck 零错误 | [Pass 32.67](https://cannjudge.cn/public/ictcompetition/layernormv3/submission/6b12cc0c85ad43bbe0c2a988) | KEEP |

---

## 二、 已证伪路线与踩坑黑名单（Dead-Ends & Gotchas）

> **后来者必读**：凡以下注明 `禁止重试` 的方案，不得在无新前置条件的情况下重复尝试。

- **[DEAD-END-01] FP32 多行 4 KiB 分核与旧标量广播组合。** `5b7b464` 的 [送评 1680134](https://cannjudge.cn/public/ictcompetition/layernormv3/submission/6b0ecbd985ad43bbe0c69ebb) 前五个公开点通过，整体 TLE。真机确认旧标量广播的逐元素搬运可使合法长行耗时超过 22 ms。R4 同时恢复原分核下限并修复此访存路径，官网全通过。隐藏点触发条件未知。复用 4 KiB 路线前需要独立验证。

---

## 三、 当前瓶颈诊断与待尝试方向（Backlog）

- **基线采样待办**：
  - [ ] 采集小 / 中 / 大 Shape 的 `msprof op` 基线（记录 `Task Duration`、主导流水线、`imbalance`）。
  - [ ] 补录当前 AC 版本的官网评测基准分到 [SCOREBOARD.md](../SCOREBOARD.md)。

- **R1 @FUN-ACTION**：SSH 握手断开，Web IDE Bash 无输出，实例重启时 CANNLab 报资源不足。恢复后先运行冻结样例与 11 组独立 FP32 用例，复核原版及候选的 memcheck，再对固定样例和小、中、大及长行输入轮换采集。

- **R1 真机复验 @FUN-ACTION**：恢复官方 SSH 后完成 36 次采集。小内维的三个用例均为 Scalar 主导。当前单缓冲配置未达到性能晋升阈值。下一条待验证假设是小内维 FP32 逐行的 Vector–Scalar 同步开销。

- **R4 真机证据**：三组标量广播各三次配对，工具为 CANN 9.1 `msprof` 应用级采集。精度覆盖五种 dtype 组合，两版在对应场景复现相同的寄存器恢复告警。队伍榜单从 905.61 分、第 257 名变为 905.63 分、第 255 名。

- **R5 真机证据**：冻结样例 7 组独占配对为 10.32 → 10.46 µs，多行对照 8 组配对为 45.249 → 44.709 µs。一批同卡争用样本单独隔离。官网单题 31.88 → 32.57，队伍总分 905.63 → 906.96。
