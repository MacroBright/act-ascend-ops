# PadV3Grad 调优历史与避坑台账 (TUNING_LOG)

> **平台基线**：Ascend 910B3（CANN 9.1.0，40 AIV）  
> **7 核心提交文件**：`pad_v3_grad_def.cpp`、`pad_v3_grad_infershape.cpp`、`pad_v3_grad_tiling.cpp`、`pad_v3_grad.cpp`、`pad_v3_grad.h`、`pad_v3_grad_tiling_data.h`、`pad_v3_grad_tiling_key.h`  
> *(注：本地 18 用例批量采集原始 JSON 明细归档于本地未入库的 `perf_records/suites/`，本台账仅保留可复用结论与定量对比。)*

---

## 一、 版本演进与官网得分快照

| 轮次 | 日期 & 作者 | 7-File SHA256 / Tag | 单变量核心改动 | 18 用例本地 Geomean 实测 (`msprof op`) | 精度 & `memcheck` | 官网状态 & 得分 | 决策 |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| Init | 2026-11 @Bright | — | 初始全量功能通关版本（修复 `.ValueDepend(OPTIONAL)` 与 `GetPlacement()` SIGSEGV） | — | 0/16 + 9/9 泛化 PASS / 0错 | AC / 待补录 | `BASELINE` |
| Base18 | 2026-11-27 | `b20dcda63f9c` (`baseline18`) | 18 用例性能基线 | `534.56 us`（18 用例） | — | — | `BASELINE` |
| R1 | 2026-11-27 | `r1_route40` | Host 输出形状 40 核均衡 + 6 路由拆分 (`R1_host_outshape_40core_6route`) | `75.50 us`（**7.78x** vs Base18） | — | — | `KEEP` |
| R2 | 2026-11-27 | `r2_splitkey` | 拆分 15 个 `tilingKey` 精简路径 (`R2_split_15_tilingkey_aiv_only_slim`) | `72.65 us`（**8.07x** vs Base18） | — | — | `KEEP` |
| R3 | 2026-11-27 | `r3_vec_stageb` | Stage B 整平面向量化 + Stage A 多核化 (`R3_vec_stageB_wholeplane_stageA_multicore`) | `31.95 us`（**19.51x** vs Base18） | — | — | `KEEP` |
| R4 | 2026-11-27 | `bc7756beb867` (`r4_final`) | 批连续向量化 + 超大/极小张量快路径 (`R4_batch_contig_vec_huge_small_fastpath`) | `25.79 us`（**24.23x** vs Base18；15 改善 / 2 小幅波动 ≤ +4.68%；最高单例 **375.78x**） | 待全量复验 | 待提交验证 | `KEEP` |

---

## 二、 已证伪路线与踩坑黑名单（Dead-Ends & Gotchas）

### [GOTCHA-01] `.ValueDepend(OPTIONAL)` ABI 与 Host `GetPlacement()` 空指针解引用
- **发现阶段**：功能通关阶段（见 `VERIFY_REPORT.md`）
- **实测现象**：部分可选输入/属性场景在 Host Tiling 阶段触发 SIGSEGV
- **结论**：修改 Tiling 时严禁跳过对可选 Tensor / placement 的空指针与合法性校验。

### [GOTCHA-02] 小 Shape 路由（`case_1` / `case_5`）对 `tilingKey` 分发与 Scalar 头开销敏感
- **观察轮次**：`R4`（18 用例矩阵）
- **实测现象**：中大 Shape 提速 `24x~375x`，但极小 Shape `case_1` (`10.26 us`, `+4.48%`) 与 `case_5` (`8.94 us`, `+4.68%`) 仍受限于 `Scalar` 主导开销
- **结论**：后续优化小 Shape 时注意避免为大 Shape 增加额外标量判断，应通过极小核数快路径或模板隔离处理。

---

## 三、 当前瓶颈诊断与待尝试方向（Backlog）

- **当前瓶颈分布**（来自 `r4_final` 18 用例实测）：
  - `case_0 ~ case_12`、`case_17`：`Scalar` 主导（最小 `5.16 us`，`case_12` `144.06 us`）。
  - `case_13`：`Vector` 主导（`89.52 us`）。
  - `case_14 ~ case_16`：`MTE2` 主导（`33.26 ~ 71.60 us`）。
- **下一步候选方向**：
  - [ ] 导出 R4 7 核心文件提交官网，记录真实 CANNJudge 得分到 `SCOREBOARD.md`。
  - [ ] 针对 `case_12`（`Scalar`, `144.06 us`）和 `case_13`（`Vector`, `89.52 us`）做 `msprof` 细粒度热点拆解。
