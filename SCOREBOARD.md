# 华为 ACT 第一轮 10 道算子打榜总榜 (SCOREBOARD)

> **团队协作使用规则**：
> 1. **动手前先认领**：在准备优化某个算子前，将「当前认领人」改为自己（并建议在独立分支修改），避免多人同时修改同一算子的 7 个核心文件引发冲突。
> 2. **防重复试错**：动手前必读对应 `<Op>/TUNING_LOG.md` 的「已证伪路线与踩坑黑名单」。
> 3. **更新纪律**：刷新官网最高分后同步更新本表；所有成功/失败轮次明细写入各算子的 `TUNING_LOG.md`。

| 算子 | 算子类型 | 当前最高官网得分 | 官网状态 | 对应版本 / 备注 | 当前认领人 | 当前最优版本核心优化摘要 |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| `ConcatD` | 搬运 / 视图 | **53.99** *(PUB)* | AC | R4 本地已就绪（待提交冲榜） | 空闲 | R3: `TBuf` Ping-Pong + 328B Tiling 瘦身；R4: 双 `tilingKey` + 去栈清零/除法 + 真 1-ahead（`16MB_d1=1.70 TB/s`） |
| `PadV3Grad` | 搬运 / 反向 | **40.50** *(V3-C)* | AC | R0 `17.28` -> R7.1 `32.67` -> R11.1 `33.79` -> V2-C `39.98` -> V3-C `40.50` (Rank 113, 2026/12/03) | 空闲 | V3-C (30-Key 专核): `TransDataTo5HD` (`MiniHW`/`Mini3D`/`LargeHSmallW`+1D Gather) + `WPadOnly` + `UltraTiny` + 200B Tiling（本地 25 全集 `18.15us`；按 ROI 暂存轮转） |
| `StridedSliceGrad` | 搬运 / 反向 | **38.04** *(PUB)* | AC | 首轮已通关（待专项调优） | 空闲 | `.DataTypeForBinQuery` 折叠 240->4 个 `.o`（31.4s），13/13 对抗矩阵 bit-exact PASS |
| `ConfusionTransposeD` | 搬运 / 视图 | **40.98** *(R1)* | AC | [#1755836](https://cannjudge.cn/public/ictcompetition/confusiontransposed/submission/6b12ddd685ad43bbe00471b6)，2026-12-04 | FUN-ACTION（`perf/fun-action-confusiontransposed`） | 32 位二维与批转置 16×8 向量化，非对齐边界独立处理。 |
| `LayerNormV3` | Vector / 规约 | **31.87** *(PUB)* | AC | 首轮已通关（待专项调优） | 空闲 | BF16 7-bit 顺序累加对齐 + 独立可选输出 + 广义 `gamma/beta` 广播（88/88 PASS） |
| `SyncBatchNormGatherStats` | Vector / 规约 | **39.27** *(PUB)* | AC | 首轮已通关（待专项调优） | 空闲 | 跨核统计量二阶归约逐比特对齐 |
| `PReluGradUpdate` | Elementwise | **43.31** *(R3)* | AC | R2 本地 KEEP（+14.3%，待提交冲榜） | lead | R2: `MIN_BYTES_PER_CORE` 16KB→4KB，Route3 广播 `18.77→7.57us`、2A_C `6.42→4.93us`；suite geomean `1.1432x`，worst +0.3% |
| `QuantUpdateScatter` | Index / 量化 | **46.02** *(PUB)* | AC | 首轮已通关（待专项调优） | 空闲 | 消除 `SetDeqScale` 可变全局符号，14/14 对抗矩阵 bit-exact PASS |
| `MultilabelMarginLoss` | 复杂损失 | **27.91** *(PUB)* | AC | 首轮已通关（待专项调优） | 空闲 | FP32/FP16/BF16 × INT32/INT64 全覆盖 PASS |
| `CtcLossV2` | 动态规划 | **27.25** *(PUB)* | AC | 首轮已通关（待专项调优） | 空闲 | 24 组 dtype 混用 + 0D/1D/2D/空张量 21/21 PASS |

> **2026-12-04 补录说明**：本次 10 道官网分由 CANNJudge **公开排行榜 API** 按账号昵称 `MacroBright`（队伍 `三傻大闹Ascend`）拉取（`/api/problems/<id>/ranking?q=MacroBright`，无需登录），来源标为 `PUB`；其中 `PadV3Grad 40.50` 与历史记录一致，`ConcatD 53.99` 为榜单当前 latest 分（SCOREBOARD 原 53.45）。已由 `PadV3Grad` 12-03 04:28 提交时间与 40.50 分比对确认是本账号。
>
> 榜单口径：10 题满分 2300（raw 100 × difficulty 1/2/3 共 23 个权重单位）；当前加权总分 **905.65**，Top-1 队伍 **2063.01**；每题 raw 差距约 2x。明细见 [docs/SWARM_TUNING_PLAN.md](docs/SWARM_TUNING_PLAN.md) §1.1。
