# 华为 ACT 第一轮 10 道算子打榜总榜 (SCOREBOARD)

> **团队协作使用规则**：
> 1. **动手前先认领**：在准备优化某个算子前，将「当前认领人」改为自己（并建议在独立分支修改），避免多人同时修改同一算子的 7 个核心文件引发冲突。
> 2. **防重复试错**：动手前必读对应 `<Op>/TUNING_LOG.md` 的「已证伪路线与踩坑黑名单」。
> 3. **更新纪律**：刷新官网最高分后同步更新本表；所有成功/失败轮次明细写入各算子的 `TUNING_LOG.md`。

| 算子 | 算子类型 | 当前最高官网得分 | 官网状态 | 对应版本 / 备注 | 当前认领人 | 当前最优版本核心优化摘要 |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| `ConcatD` | 搬运 / 视图 | **53.45** *(R3)* | AC | R4 本地已就绪（待提交冲榜） | 空闲 | R3: `TBuf` Ping-Pong + 328B Tiling 瘦身；R4: 双 `tilingKey` + 去栈清零/除法 + 真 1-ahead（`16MB_d1=1.70 TB/s`） |
| `PadV3Grad` | 搬运 / 反向 | 待补录 | AC | R4 本地 18 用例 Geomean **24.23x**（待提交验证） | 空闲 | R1~R4: 40 核均衡路由 + `tilingKey` 拆分 + 批连续向量化快路径（`534.56 us -> 25.79 us`） |
| `StridedSliceGrad` | 搬运 / 反向 | 待补录 | AC | 首轮已通关（待专项调优） | 空闲 | `.DataTypeForBinQuery` 折叠 240->4 个 `.o`（31.4s），13/13 对抗矩阵 bit-exact PASS |
| `ConfusionTransposeD` | 搬运 / 视图 | 待补录 | AC | 首轮已通关（待专项调优） | 空闲 | 全量 0/120 + `mssanitizer` 0 错 + 9/9 泛化 bit-exact PASS |
| `LayerNormV3` | Vector / 规约 | **31.88** *(R4)* | AC | [#1750630](https://cannjudge.cn/public/ictcompetition/layernormv3/submission/6b128fea85ad43bbe0e9b22d)，2026-12-04 | FUN-ACTION（`perf/fun-action-layernormv3`） | R4: 恢复 16 KiB 分核下限，长行标量按块读取和向量填充。85 组回归通过。 |
| `SyncBatchNormGatherStats` | Vector / 规约 | 待补录 | AC | 首轮已通关（待专项调优） | 空闲 | 跨核统计量二阶归约逐比特对齐 |
| `PReluGradUpdate` | Elementwise | 待补录 | AC | 首轮已通关（待专项调优） | 空闲 | 广播梯度更新，192 组合 + 9/9 泛化 PASS |
| `QuantUpdateScatter` | Index / 量化 | 待补录 | AC | 首轮已通关（待专项调优） | 空闲 | 消除 `SetDeqScale` 可变全局符号，14/14 对抗矩阵 bit-exact PASS |
| `MultilabelMarginLoss` | 复杂损失 | 待补录 | AC | 首轮已通关（待专项调优） | 空闲 | FP32/FP16/BF16 × INT32/INT64 全覆盖 PASS |
| `CtcLossV2` | 动态规划 | 待补录 | AC | 首轮已通关（待专项调优） | 空闲 | 24 组 dtype 混用 + 0D/1D/2D/空张量 21/21 PASS |
