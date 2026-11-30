# 华为 ACT 算子开发大赛 — 团队协作与调优规范 (AGENTS.md)

## 1. 仓库背景与目标

本仓库包含华为 ACT 算子大赛第一轮 **10 道 Ascend C 算子**（已完成功能实现与首轮官网全通关，当前阶段目标为 **全员协同性能测试、瓶颈归因与官网打榜冲分**）：

| 算子类别 | 算子清单 |
| :--- | :--- |
| **内存搬运 / 视图变换类** | `ConcatD`、`PadV3Grad`、`StridedSliceGrad`、`ConfusionTransposeD` |
| **向量规约 / 归一化类** | `LayerNormV3`、`SyncBatchNormGatherStats` |
| **激活 / 索引量化 / 复杂损失类** | `PReluGradUpdate`、`QuantUpdateScatter`、`MultilabelMarginLoss`、`CtcLossV2` |

### 评测平台与验收红线
- **目标硬件**：Ascend 910B3（CANN 9.0 / 9.1，40 AIV / 20 AIC）。
- **精度门槛**：逻辑值比对；默认容差 `FP32 <= 1e-4`、`FP16/BF16 <= 1e-3`、`INT == 0`（单算子边界以 `<Op>/VERIFY_REPORT.md` 为准）。
- **内存与符号安全**：每次调优提交官网前，必须通过**全量功能精度用例** + **`mssanitizer` (`memcheck`) 0 报错** + **静态无可变全局符号（`.bl_uninit` 零异常全局状态）**。

---

## 2. 文件修改权限约束（不可违背边界）

任何团队成员（及本地使用的 AI 编程工具）在修改代码时，必须严格遵守以下权限分级：

| 文件类别 | 路径范围 | 权限 | 约束说明 |
| :--- | :--- | :---: | :--- |
| **唯一可提交代码**<br>*(7 核心文件)* | `<Op>/code/op_host/*_def.cpp`<br>`<Op>/code/op_host/*_infershape.cpp`<br>`<Op>/code/op_host/*_tiling.cpp`<br>`<Op>/code/op_kernel/<op>.cpp`<br>`<Op>/code/op_kernel/<op>.h`<br>`<Op>/code/op_kernel/*_tiling_data.h`<br>`<Op>/code/op_kernel/*_tiling_key.h` | **可读写** | **CANNJudge 7 文件边界**：官网提交页仅支持上传这 7 个核心文件。所有 Tiling 策略、Kernel 算法与性能优化必须完全落在这 7 个文件内。 |
| **冻结工程文件** | `<Op>/code/CMakeLists.txt`、`build.sh`<br>`<Op>/code/examples/*`<br>`<Op>/code/samples/*`<br>`<Op>/code/tests/*` | **只读禁止提交修改** | 官网评测不使用本地构建脚本与样例目录。私改 `examples/`、`samples/` 或 `CMakeLists.txt` 会导致本地“假通过”和多人 Git 冲突。如需扩充大 Shape / 泛化压测用例，请在仓库外目录（如 `/tmp`）独立编写测试程序链接 `libcust_opapi.so` 运行，严禁把魔改测试代码提交入库。 |
| **团队共享台账** | `SCOREBOARD.md`<br>`<Op>/TUNING_LOG.md` | **仅追加/同步更新** | 每次完成有效调优或拿到官网打分后必须更新台账；**禁止删除他人的历史得分与踩坑黑名单记录**。 |
| **设计/验证文档** | `<Op>/DESIGN_THOUGHTS.md`<br>`<Op>/VERIFY_REPORT.md` | **按需同步更新** | 当修改了 `TilingData` 结构、核心分派策略或新增了边界约束时，同步更新对应说明。 |

---

## 3. 调优策略选择决策树

严禁无 Profiling 盲改代码或同时叠加多个未验证改动。严格遵循 **“基线采集 $\rightarrow$ 瓶颈定界 $\rightarrow$ 单变量假设与实现 $\rightarrow$ 全量精度/`memcheck` $\rightarrow$ 同口径对比”** 闭环：

### 3.1 按 `msprof op` 主导流水线选择优化路线

1. **Scalar / I-Cache 主导（典型特征：小/中 Shape 耗时占比高、`aiv_scalar_ratio` 高）**
   - 消除 Kernel 主循环内的 64 位整数除法、取模与复杂索引算术，将预计算转移至 Host `*_tiling.cpp` 或 `Kernel::Init()`。
   - 去掉大尺寸栈数组零初始化（如 `= {}`），改为按实际有效元素/块数初始化。
   - 通过 `tilingKey` 模板化拆分冷热/对齐路径（如分离 `32B 对齐纯 DataCopy` 与 `非对齐 DataCopyPad`），减少死分支与 `I-Cache miss`。
   - 小张量场景下收敛 `blockDim`（避免多核启动与调度开销淹没计算本身）。
2. **MTE2 / MTE3 访存主导（常见于 `ConcatD`、`PadV3Grad`、`StridedSliceGrad`、`ConfusionTransposeD`）**
   - 满足 32B 地址/块长/stride 对齐时走 `DataCopy` 快路径；非对齐保护走 `DataCopyPad`（注意 `blockCount <= 4095` 硬件上限）。
   - 合并行/连续块搬运以增大单次搬运突发长度；使用基于 `TBuf` + 显式 `HardEvent` 的 1-ahead Ping-Pong 软件流水掩盖 `MTE2 ↔ MTE3` 延迟。
   - Host 侧按有效字节/工作量均衡切分 40 核，压低尾块长尾倾斜（`core_imbalance`）。
3. **Vector / 规约主导（常见于 `LayerNormV3`、`SyncBatchNormGatherStats`、`PReluGradUpdate`、`MultilabelMarginLoss`、`CtcLossV2`）**
   - `FP16`/`BF16` 累加使用 `FP32` 防精度溢出，尽量在 UB 内完成多步计算减少 GM 往返。
   - 沿最内连续维向量化，避免标量单元素读写；对多 dtype 组合使用 `.DataTypeForBinQuery(...)` 折叠 `.o` 编译体积。

### 3.2 团队通用避坑红线
- **禁止使用未经充分验证的 `TQueBind` 双槽并发**：已在 `ConcatD` 验证本地通过但 CANNJudge 评测机必现 `TLE`。
- **禁止 Kernel 内声明非常量全局/静态可变变量**：防止 `.bl_uninit` 异常导致多核或重入污染。
- **禁止单点过拟合**：优化收益必须同时在“小 Shape 延迟 + 中/大 Shape 带宽 + 边界场景（空维、非 32B 对齐、极端 stride）”上验证无严重退化。

---

## 4. 调优历史记录与防重复试错协议

### 4.1 协同规则
1. **认领锁定**：优化某个算子前，先在根目录 [SCOREBOARD.md](SCOREBOARD.md) 登记 `当前认领人` 与个人开发分支，避免两人同时改同一算子的 7 个核心文件。
2. **先读黑名单再动手**：动手前先查看 `<Op>/TUNING_LOG.md` 的 **「二、已证伪路线与踩坑黑名单」**，禁止在没有新前置条件的情况下重复尝试已被证伪或触发 `WA/TLE` 的方案。
3. **无论成败必须沉淀**：每轮验证（含负优化、官网 `WA/TLE`）都要将结论写入 `<Op>/TUNING_LOG.md`；刷新官网最高分时同步更新 [SCOREBOARD.md](SCOREBOARD.md)。
4. **禁止流水账入库**：不要把几千行 `msprof` 原始 CSV 或逐 Case 机打日志提交到 Git；只提交精炼后的汇总表、关键定量指标与根因结论。

### 4.2 `<Op>/TUNING_LOG.md` 标准三段式格式
所有算子的 `TUNING_LOG.md` 统一维持在 **100~200 行以内**，严格包含以下三节：
1. **版本演进与官网得分快照**：`轮次 | 日期 & 作者 | Commit/7-File SHA256 | 单变量核心改动 | 代表用例实测（小/中/大 Shape） | 精度 & memcheck | 官网状态 & 得分 | 决策 (KEEP/REVERTED)`
2. **已证伪路线与踩坑黑名单（Dead-Ends & Gotchas）**：每条写清 `[DEAD-END-XX] 标题`、`尝试轮次/作者`、`原假设`、`实测现象（本地 vs 官网）`、`根因与禁止重犯结论`。
3. **当前瓶颈诊断与待尝试方向（Backlog）**：记录最新 `msprof op` 瓶颈证据与待验证单变量候选方向。
