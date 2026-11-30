# ConcatD 调优历史与避坑台账 (TUNING_LOG)

> **平台基线**：Ascend 910B3（CANN 9.0 / 9.1，40 AIV @ 1800 MHz）  
> **7 核心提交文件**：`concat_d_def.cpp`、`concat_d_infershape.cpp`、`concat_d_tiling.cpp`、`concat_d.cpp`、`concat_d.h`、`concat_d_tiling_data.h`、`concat_d_tiling_key.h`

---

## 一、 版本演进与官网得分快照

| 轮次 | 日期 & 作者 | 单变量核心改动 | 代表用例实测 (`msprof op`) | 精度 & `memcheck` | 官网状态 & 得分 | 决策 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| Base | 2026-11 @Bright | 初始版本：40 核强制切分 + 循环除法 + 全走 `DataCopyPad` | `d0_large(48KB)=10.480 us`（40 核，`scalar_ratio=59.2%`） | PASS / 0错 | AC / **42.0** | `BASELINE` |
| P0 | 2026-11 @Bright | Host 预计算 + `MIN_BYTES_PER_CORE = 16KB` | `d0_large=3.240 us`（3 核，**3.23x**，skew `1.95x->1.09x`） | PASS / 0错 | 未单独提 | `KEEP` |
| P1 | 2026-11 @Bright | 32B 对齐走 `DataCopy` 快路径 | `d0_large=3.180 us`；`8MB/16MB ~35~47 us` | 21/21 PASS / 0错 | 未单独提 | `KEEP` |
| P2 | 2026-11 @Bright | `TQueBind` 1-ahead 双槽并发 | 910B3 本地正常 | 21/21 PASS / 0错 | **TLE / 0** | `REVERTED` |
| R1 | 2026-11 @Bright | `TBuf` + 显式 `HardEvent` Ping-Pong + 循环外预判对齐 | `d0_1d=3.68 us`、`-17.8%~-23.1%` vs 基线 | PASS / 0错 | 未单独提 | `KEEP` |
| R2 | 2026-11 @Bright | Host Tiling 40 核负载均衡微调 | `8MB_d0=12.960 us`、`16MB_d1=18.560 us`（1.81 TB/s） | 23/23 PASS / 0错 | 未单独提 | `KEEP` |
| R3 | 2026-11 @Bright | 修正 dtype 校验 + `ConcatDTilingData` 瘦身回 328B + `rows==1` 经典 `DataCopy` | `d0_large=2.720 us`；`8MB_d0=14.10~16.76 us`；`16MB_d1=20.08~21.26 us` | 23/23 PASS / 0错 | AC / **53.45** | `KEEP` |
| R4 | 2026-11 @Bright | 双模式 `tilingKey` (`0`/`1`) 模板化 + 去 512B 栈清零/循环除法 + 真 1-ahead + `rowsPerBatch>=3/4` | `d0_1d=3.620 us`、`d0_large=2.480 us`（icache miss 0%）、`8MB_d0=14.64~16.86 us`（1,146 GB/s）、`16MB_d1=19.70~20.80 us`（**1,703 GB/s**） | 23/23 PASS / 0错（Case 0/6/21/22） | 待提交验证 | `KEEP` |

---

## 二、 已证伪路线与踩坑黑名单（Dead-Ends & Gotchas）

### [DEAD-END-01] 使用 `TQueBind` 进行 1-ahead 双槽并发流水
- **尝试轮次 / 作者**：`P2` / `@Bright`
- **原假设**：期望通过 `TQueBind` 队列自动调度双槽并发，省去显式同步开销
- **实测现象**：910B3 本地 21 用例全部 PASS 且无 `memcheck` 报错，但提交 CANNJudge 评测机必现 **TLE（超时）**
- **根因归因与结论**：`TQueBind` 在评测机特定输入/调度场景下存在死锁或长尾挂起风险。**禁止再使用 `TQueBind` 双槽并发，统一改用 `TBuf` + 显式 `HardEvent` 状态机实现 1-ahead Ping-Pong。**

### [DEAD-END-02] 在合并后的单一模板路径中混用 `DataCopy` 与 `DataCopyPad` 分支
- **尝试轮次 / 作者**：`R3` 及之前 / `@Bright`
- **原假设**：单模板动态分支可减少二进制数量且不影响大 Shape 性能
- **实测现象**：合并路径导致小/中 Shape 出现明显 `I-Cache miss`，`d0_large` 卡在 `2.720 us`
- **根因归因与结论**：`R4` 拆分为 `ConcatD<Aligned32>`（`schMode=0` 纯 `DataCopy` / `schMode=1` 纯 `DataCopyPad`）后，`schMode=0` 的 `aiv_icache_miss_rate` 实测降为 `0.0000`，`d0_large` 降至 `2.480 us`。

---

## 三、 当前瓶颈诊断与待尝试方向（Backlog）

- **小张量 (`schMode=1`)**：实际 scalar 算术仅 `0.173 us`，主耗时在于 `DataCopyPad` 路径冷启动 `icache_miss_rate`（`13.8%~15.5%`）与单核启动下界。
- **大张量 (`Case 21 / 22`)**：`Case 22` 已接近 HBM 硬件带宽极限（`mte2_ratio=68.7%`, `L2_hit=0.19%`）；`Case 21` 受限于冷态 40 核 HBM 读争用及 `colChunk=52448 B` 非 512B 对齐。
- **后续候选方向**：
  - [ ] 提交 R4 验证官网得分是否超过 `53.45`。
  - [ ] 探索 `Case 21` `AlignUp512` 块长对齐与 `Case 22` `rowsPerBatch=8` 整除权衡。
