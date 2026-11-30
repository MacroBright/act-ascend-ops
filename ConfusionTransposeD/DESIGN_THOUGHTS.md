# ConfusionTransposeD 算子前置深度解构与架构设计思考 (DESIGN_THOUGHTS.md)

> **算子名称**：`ConfusionTransposeD`  
> **目标硬件**：Ascend 910B3 (`DAV_2201` / `dav-c220`, CANN 9.0.0)  
> **设计阶段**：`[Stage: Design]`（Gate 1 待确认基线，**严禁在本阶段修改 `op_host/` 与 `op_kernel/` 源码**）  
> **架构师**：`op-architect`

---

## 一、算子规格与接口契约 (Spec Analysis)

根据工程骨架 [`confusion_transpose_d_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/ConfusionTransposeD/code/op_host/confusion_transpose_d_def.cpp)：

### 1.1 接口定义
- **输入张量**：`x`（`REQUIRED`，`FORMAT_ND`，`AutoContiguous()`），在进入 Kernel 前由框架保证在 Global Memory (GM) 上为连续的行优先（Row-Major）排布。
- **输出张量**：`y`（`REQUIRED`，`FORMAT_ND`，`AutoContiguous()`），与输入 `x` 保持相同 `DataType`。
- **支持数据类型（11 种）**：
  - 浮点：`DT_FLOAT16` (2B)、`DT_FLOAT` (4B)、`DT_BF16` (2B)
  - 有符号整型：`DT_INT8` (1B)、`DT_INT16` (2B)、`DT_INT32` (4B)、`DT_INT64` (8B)
  - 无符号整型：`DT_UINT8` (1B)、`DT_UINT16` (2B)、`DT_UINT32` (4B)、`DT_UINT64` (8B)
- **算子属性**：
  - `perm` (`ListInt`)：维度重排索引列表。
  - `shape` (`ListInt`)：目标重塑形状列表（允许包含至多一个 `-1` 未知维度，由总元素数反推）。
  - `transpose_first` (`Bool`)：决定先执行 `Permute` 还是先执行 `Reshape`。
- **硬件目标配置**：`this->AICore().AddConfig("ascend910b")`。

---

## 二、严格数学逻辑与物理归约推导 (Mathematical Derivation)

### 2.1 两种语义模式的形状推导 (`InferShape`)

设输入张量 $X$ 的形状为 $S_X = (d_0, d_1, \dots, d_{R_{in}-1})$，总元素数为：
$$N_{total} = \prod_{i=0}^{R_{in}-1} d_i \quad (\text{标量 } R_{in}=0 \text{ 时 } N_{total}=1)$$

设属性 `shape` 为 $(s_0, s_1, \dots, s_{R_{s}-1})$，其中至多存在一个下标 $k$ 使得 $s_k = -1$。若存在 $-1$，记其余正维度乘积为 $P = \prod_{j \neq k} s_j$（若 $P = 0$ 且 $N_{total} = 0$ 则非法或置 $0$，正常情况 $P > 0$ 且 $N_{total} \bmod P = 0$），则推导出：
$$s_k = \frac{N_{total}}{P}$$
将推导后的完整 `shape` 记为 $S'_{shape} = (s'_0, s'_1, \dots, s'_{R_s-1})$，满足 $\prod s'_j = N_{total}$。

1. **当 `transpose_first == true`**：
   $$Y = \text{Reshape}\big(\text{Permute}(X, \text{perm}),\ \text{shape}\big)$$
   - `perm` 长度必须等于 $R_{in}$，且是 $\{0, 1, \dots, R_{in}-1\}$ 的一个合法排列（支持负轴正规化或严格非负校验，详见 §2.4）。
   - 中间张量形状为 $S_{mid}[i] = S_X[\text{perm}[i]]$。
   - 输出张量 $Y$ 的形状直接为推导后的 $S_Y = S'_{shape}$。

2. **当 `transpose_first == false`**：
   $$Y = \text{Permute}\big(\text{Reshape}(X, \text{shape}),\ \text{perm}\big)$$
   - 输入 $X$ 先被重塑为 $S_{mid} = S'_{shape}$（秩为 $R_s$）。
   - `perm` 长度必须等于 $R_s$，且是 $\{0, 1, \dots, R_s-1\}$ 的一个合法排列。
   - 输出张量 $Y$ 的形状为 $S_Y[i] = S'_{shape}[\text{perm}[i]]$。

### 2.2 物理零开销归约定理：统一等价为单次 `Transpose(inShape, perm)`

**定理**：由于输入 `x` 与输出 `y` 均声明了 `AutoContiguous()`，且 `Reshape` 在一维连续行优先物理内存中是**零数据搬运的逻辑视图重解释（Zero-Cost View）**，因此 `ConfusionTransposeD` 的两种执行模式在物理内存上可**无损归约**为一次纯转置操作 $\text{Transpose}(S_{eff}, \text{perm})$：
- 若 `transpose_first == true`：物理搬运前的数据逻辑形状即为 $S_{eff} = S_X$，目标物理排列由 `perm` 唯一决定，输出 GM 上的物理字节流与 $\text{Reshape}$ 无关（仅影响输出 Tensor 的 Shape 元数据）。
- 若 `transpose_first == false`：物理搬运前输入 $X$ 的字节流直接被重解释为 $S_{eff} = S'_{shape}$，随后执行 $\text{Transpose}(S'_{shape}, \text{perm})$。

**工程收益**：Kernel 侧完全无需感知 `transpose_first` 与 `shape` 属性，仅需执行等价的 $\text{Transpose}(S_{eff}, \text{perm})$！

### 2.3 Host 侧 Shape 约简（Rank Compression）与坐标跨步推导

高维张量（如 4D/5D/6D）在转置前，大量轴并未发生相对顺序翻转或长度为 1。Host 侧在 Tiling 阶段执行以下**两步无损约简**，将高维问题降维至最低等价秩 $R^*$：

1. **Step 1：剔除长度为 1 的退化轴（Squeeze 1-dims）**
   - 设某轴 $a$ 满足 $S_{eff}[a] = 1$，则该轴索引恒为 $0$，对物理地址偏移无任何贡献。
   - 从 $S_{eff}$ 中移除所有 $S_{eff}[a] = 1$ 的轴，同时从 `perm` 中移除对应值，并将剩余 `perm` 元素按原相对大小重新紧凑编号为 $0 \dots R_1-1$。
   - 若剔除后 $R_1 = 0$（全 1 张量，即 $N_{total} = 1$），直接归约为 1D 形状 `[1]`。

2. **Step 2：合并连续递增轴（Merge Contiguous Ascending Axes）**
   - 若存在连续区间 $[i, i+1]$ 满足 $\text{perm}[i+1] == \text{perm}[i] + 1$，则输入维度 $a = \text{perm}[i]$ 与 $a+1 = \text{perm}[i+1]$ 在输入布局与输出布局中**均保持紧邻且同序**。
   - 可将输入中的轴 $a$ 与 $a+1$ 合并为单轴 $S_{eff}[a] \times S_{eff}[a+1]$，并在 `perm` 中合并为单一位置，重复迭代直至无相邻递增对，得到最终约简秩 $R^*$、约简输入形状 $S^* = (D_0, D_1, \dots, D_{R^*-1})$ 与约简排列 $P^* = (p_0, p_1, \dots, p_{R^*-1})$。

3. **坐标与 Strides 映射公式**
   - 输入行优先物理跨步（以元素计）：
     $$\text{inStride}[k] = \prod_{j=k+1}^{R^*-1} D_j \quad (\text{inStride}[R^*-1] = 1)$$
   - 输出形状 $D^{out}_i = D_{p_i}$，输出行优先物理跨步（以元素计）：
     $$\text{outStride}[i] = \prod_{j=i+1}^{R^*-1} D^{out}_j \quad (\text{outStride}[R^*-1] = 1)$$
   - 针对输出线性下标 $idx_{out} \in [0, N_{total})$，分解为输出多维坐标 $(c_0, c_1, \dots, c_{R^*-1})$，其中 $c_i = \lfloor idx_{out} / \text{outStride}[i] \rfloor \bmod D^{out}_i$，则对应的输入线性下标为：
     $$idx_{in} = \sum_{i=0}^{R^*-1} c_i \cdot \text{inStride}[p_i]$$
   - 若令 $\text{permInStride}[i] = \text{inStride}[p_i]$，则 $idx_{in} = \sum_{i=0}^{R^*-1} c_i \cdot \text{permInStride}[i]$。

### 2.4 边界定理与防御性校验
- **空张量（Zero-size Dim）**：若 $N_{total} = 0$，InferShape 正常计算含 `0` 的输出形状；Tiling 直接下发 `totalNum = 0, blockDim = 1`，Kernel 首行判断 `if (totalNum == 0) return;` 安全退出。
- **负轴与非法 `perm`**：Host 校验 `perm` 元素值范围合法且无重复（全排列校验）；若非法则返回 `ge::GRAPH_FAILED`。
- **Rank 上限约束**：约简后若 $R^* > 8$（CANN 常见维度上限），支持通过编译期常量 `MAX_DIMS = 8`（或 `16`）数组传入 `TilingData`；一般实际网络经 Step 1/2 约简后 $R^* \le 6$。

---

## 三、Ascend 910B3 硬件映射与按位宽统一调度 (Hardware Mapping)

### 3.1 910B3 (`DAV_2201`) 硬件约束与平台隔离
- **严禁 950 专属特性**：官方 `ops-math` 的 `aclnnConfusionTranspose` 依赖 Ascend 950 (`arch35`) 的 SIMT / NDDMA / `DataCopyPad<PaddingMode::Compact>`，在 910B3 上会直接编译失败。本项目严格基于 **910B3 (`DAV_2201`) SIMD-Membase** 指令集实现。
- **运行时资源查询**：
  - 核数：`coreNum = ascendcPlatform.GetCoreNumAiv()`（910B3 通常为 40~48 AIV 核）。
  - UB 容量：`ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize)`（910B3 为 192 KB = 196,608 B）。**严禁硬编码 UB 大小**。

### 3.2 按比特宽度统一调度（Bit-Width Specialization）

`ConfusionTransposeD` 仅重排数据位置，不改变元素数值语义。因此 11 种数据类型可无损归约为 **4 种字节宽度模板**（通过 `TilingKey` 分发）：

| `schMode` (`TilingKey`) | 字节宽度 `elemBytes` | Kernel 承载类型 `T` | 覆盖 `DataType` | 特殊处理说明 |
| :--- | :---: | :---: | :--- | :--- |
| `SCH_MODE_1B = 0` | 1 B | `uint8_t` | `DT_INT8`, `DT_UINT8` | 32B = 32 元素；块转置需注意 910B 指令模板 |
| `SCH_MODE_2B = 1` | 2 B | `uint16_t` | `DT_FLOAT16`, `DT_BF16`, `DT_INT16`, `DT_UINT16` | **关键**：`bf16` 按 `uint16_t` 搬运，规避 910B `TransDataTo5HD` 不支持 `bfloat16_t` 模板的限制 |
| `SCH_MODE_4B = 2` | 4 B | `uint32_t` | `DT_FLOAT`, `DT_INT32`, `DT_UINT32` | 32B = 8 元素 |
| `SCH_MODE_8B = 3` | 8 B | `uint64_t` | `DT_INT64`, `DT_UINT64` | 线性/末轴连续路径按 8B 字节搬运；末轴转置路径可将 8B 视图拆分为 `[..., 2]` 个 `uint32_t` 或逐 8B UB 缓冲搬运 |

---

## 四、4 路分层路由设计与多核负载均衡 (Routing & Load Balancing)

Host 侧完成 Shape 约简后，依据约简结果 $(R^*, S^*, P^*)$ 唯一确定 `routeMode`，写入 `TilingData`；Kernel 侧通过 `switch (tilingData.routeMode)` 真实分发执行，**禁止将所有场景退化回单一 Generic 路径**。

```text
约简后 (R*, S*, P*)
  ├─ N_total == 0                              ──▶ 快速返回 (totalNum = 0)
  ├─ R* <= 1 或 P* == [0, 1, ..., R*-1]         ──▶ ROUTE_LINEAR_COPY (0)
  ├─ P*[R*-1] == R*-1 (末轴连续，R* >= 2)       ──▶ ROUTE_LAST_DIM_CONTIGUOUS (1)
  ├─ 可归约为 [Outer, M, K] -> [Outer, K, M]    ──▶ ROUTE_TRANSPOSE_2D_VEC (2)
  └─ 其余高维交错 perm                          ──▶ ROUTE_GENERIC_ND (3)
```

### 4.1 `ROUTE_LINEAR_COPY (0)`：纯线性拷贝
- **触发条件**：约简后 $R^* \le 1$ 或 $P^*$ 为恒等排列。
- **多核切分与小张量保护**：
  - 设定最小核粒度 `MIN_BYTES_PER_CORE = 16384` (16 KB)。
  - `maxUsefulCores = max(1, totalBytes / MIN_BYTES_PER_CORE)`。
  - `usedCores = min(coreNum, maxUsefulCores)`。
  - 各核按 32B 对齐切分总字节数：`baseBytesPerCore = FloorAlign(totalBytes / usedCores, 32)`（若 `totalBytes < 32`，则 `usedCores = 1`）。尾核处理剩余字节。
- **Fast / Slow 路径**：
  - 主体循环：单次搬运 `tileBytes`（32B 对齐），使用全速 `DataCopy`。
  - 尾块（非 32B 对齐或 `< 32B`）：使用 `DataCopyPad`（`blockCount = 1`, `blockLen = remBytes`）安全拷贝，严禁越界写 GM。

### 4.2 `ROUTE_LAST_DIM_CONTIGUOUS (1)`：末轴连续批量行搬运
- **触发条件**：约简后 $R^* \ge 2$ 且 $P^*[R^*-1] == R^*-1$。
- **物理视图**：末轴长度为 `innerElems` $= D_{R^*-1}$（字节数 `innerBytes = innerElems * elemBytes`），外层总行数为 `outerCount` $= N_{total} / \text{innerElems}$。每一行在输入和输出中均是连续的 `innerBytes` 字节，但行间存在跨步（由外层 `perm` 决定）。
- **多核切分**：
  - 当 `innerBytes` 较大（或 `outerCount >= usedCores`）时，优先按 `outerCount` 切分多核；若 `outerCount < usedCores` 且 `innerBytes` 足够大，可按 `(row, colChunk)` 2D 网格切分以提升多核利用率（需确保 `colChunk` 按 32B 切分且满足 `MIN_BYTES_PER_CORE`）。
- **搬运策略**：
  - 若 `innerBytes % 32 == 0` 且行在输入输出侧均连续或满足 32B stride：使用 `DataCopy` 批量搬运；
  - 若 `innerBytes` 非 32B 对齐：使用 `DataCopyPad` 按行搬入 UB（UB 侧每行 pitch 向上对齐到 32B：`ubPitchBytes = CeilAlign(innerBytes, 32)`），再用 `DataCopyPad` 写回 GM；
  - **4095 钳制**：单次 `DataCopyPad` 的 `blockCount` 严格钳制在 `<= 4095`，超出则外层循环分批。

### 4.3 `ROUTE_TRANSPOSE_2D_VEC (2)`：末轴二维块转置（`TransDataTo5HD` 加速）
- **触发条件**：约简后可无损归约为三维视图 `[Outer, M, K] -> [Outer, K, M]`：
  - `R* == 2, P* == [1, 0]`：视作 `Outer = 1, M = D_0, K = D_1`；
  - `R* == 3, P* == [0, 2, 1]`：视作 `Outer = D_0, M = D_1, K = D_2`。
  - （注：更高维的 `[..., M, K] -> [..., K, M]` 经过 §2.3 Step 2 合并前导递增轴后，会自动坍缩为此 3D 形式！）
- **核心向量化算法（基于 `TransDataTo5HD`）**：
  - 将 `[M, K]` 切分为若干 `tileM × tileK` 的二维块，在 UB 中完成块转置后写回 `[K, M]`。
  - **2B (`uint16_t`) 标准块**：`TransDataTo5HD<false>` 单次指令处理 `16 × 16` 矩阵块（每行 16 个 `uint16_t` = 32B），`repeatTimes = (tileM / 16) * (tileK / 16) <= 255`。
  - **4B (`uint32_t`) 与 1B (`uint8_t`) 适配**：
    - `4B`：910B `TransDataTo5HD` 对 32-bit 类型或可通过 `uint32_t` 原生支持（单次 `16 × 8` 或 `8 × 8` 块，需在 `Impl` 阶段做编译探针确认），若硬件指令仅对 `16-bit` 最优，也可将 `4B` 视作两列 `uint16_t` 或在 UB 内利用 `TransDataTo5HD<uint16_t>` + 邻域重排 / 向量 Gather 完成；
    - `1B`：同理，若 `uint8_t` 块转置受限于 `TransDataTo5HD` 模板（`16 × 32`），或直接采用 `Cast/Unpack` 到 `uint16_t` 转置后再 `Pack`（或小块 UB 内重排），在 `Impl` 阶段通过编译探针确定最优路径。
- **非对齐与小通道保护（Fast / Slow 路径）**：
  - **CopyIn**：使用 `DataCopyPad` 从 GM 搬入 `curM` 行、每行 `curK * elemBytes` 字节到 UB；UB 侧每行分配 `ubK = CeilAlign(curK, 16)`（且保证 `ubK * elemBytes % 32 == 0`），`curM` 不足 16 的部分在 UB 中按 `CeilAlign(curM, 16)` 留空，避免越界读 GM。
  - **Compute**：对对齐后的 `[ubM, ubK]` 执行 `TransDataTo5HD` 得到 `[ubK, ubM]`，确保 `repeatTimes <= 255`。
  - **CopyOut**：使用 `DataCopyPad` 从 UB 搬出 `curK` 行、每行 `curM * elemBytes` 字节到 GM 目标位置 `[o, kStart + 0..curK-1, mStart]`（`dstStride = (M - curM) * elemBytes` 字节，`blockCount <= 4095`）。
  - **32B 写所有权不变量**：多核按 `(o, mTile, kTile)` 逻辑网格切分，每个核独占互不相交的输出矩形块。`DataCopyPad` 写回 GM 时按字节精确截断 `blockLen = curM * elemBytes`，绝不覆盖相邻核的 32B 区域。

### 4.4 `ROUTE_GENERIC_ND (3)`：高维复杂交错 `perm` 兜底路径
- **触发条件**：约简后 $R^* \ge 3$ 且末维既未保持不变，也无法归约为 `[Outer, M, K] -> [Outer, K, M]`（例如 4D 交错 `[A, B, C, D] -> [C, A, D, B]`）。
- **核心原则：严禁逐元素写 GM！**
- **UB 聚集写回策略**：
  - **多核切分**：沿输出形状的前导维（或扁平输出索引）切分任务到 `usedCores`，确保各核输出区间严格连续且按输出末维 `D_out[R*-1]` 对齐（若输出末维太小，则按 32B 块或输出倒数第二维对齐切分）。
  - **UB 缓冲组织**：
    1. 将单核任务进一步切分为每次处理 `tileOutElems` 个输出元素（按 UB 容量预算，且为输出末维的整数倍或至少 32B 对齐）。
    2. **优化方向（按连续段批量读 + UB 内组装）**：计算输出最内层或次内层对应的输入跨步；若输入最内层有一定连续度，用 `DataCopyPad` 批量搬入输入块到 `inBuf`，在 UB 内通过预计算坐标索引组装到 `outBuf`；若输入完全离散，则按输入连续段/点读入 UB 的 `outBuf`（或直接从输入 GM 通过 `GlobalTensor::GetValue` 读入 UB 聚集后再 `DataCopyPad` 批量写回 GM，注意仅允许 UB 聚集后批量写 GM，绝不允许 `SetValue` 逐元素写 GM）。
    3. 组装满 `tileOutElems` 后，通过 `DataCopy`（32B 对齐时）或 `DataCopyPad` 一次性写回输出 GM。

---

## 五、UB 容量预算与安全同步机制 (UB Budgeting & Sync)

### 5.1 运行时 UB 预算公式
在 Host 侧读取 `ubSize`（910B3 为 196,608 B），保留安全余量 `RESERVED_UB = 16384` B（16 KB），可用预算：
$$\text{ubBudget} = \text{ubSize} - 16384 \quad (\text{910B3 上为 } 180,224\text{ B} \approx 176\text{ KB})$$

各路由 UB 分配上限：
1. **`ROUTE_LINEAR_COPY` & `ROUTE_LAST_DIM_CONTIGUOUS`**：
   - 双缓冲队列：`TQue<QuePosition::VECIN, 2>` + `TQue<QuePosition::VECOUT, 2>`（或单缓冲 `BUFFER_NUM = 1` 在大单行场景下换取更大 `tileBytes`）。
   - 单次 `tileBytes` 上限：
     $$\text{tileBytes} = \left\lfloor \frac{\text{ubBudget}}{2 \times \text{BUFFER\_NUM}} \right\rfloor_{32B}, \quad \text{上限钳制 } 64\text{ KB}$$
     （在 `BUFFER_NUM = 2`、176 KB 预算下，`tileBytes` $\approx 44$ KB；若 `CopyIn` 直接搬入 `VECIN` 后由 `DataCopy` 移至 `VECOUT` 或原地复用，可进一步优化）。
2. **`ROUTE_TRANSPOSE_2D_VEC`**：
   - 需要 `inBuf` (`VECIN`), `outBuf` (`VECOUT`), 以及可选的 `tmpBuf` (`TBuf<TPosition::VECCALC>`)。
   - 若开启 `BUFFER_NUM = 2`，共需 `4 * tileBytes_2D + tmpBytes` $\le \text{ubBudget}$；若 `tileM * tileK` 受限于双缓冲导致过小（如 `< 16 × 64`），允许 `ROUTE_TRANSPOSE_2D_VEC` 使用 `BUFFER_NUM = 1` 以换取更大的 `tileM × tileK`（减少 `DataCopyPad` 跨步次数，提升 MTE 吞吐）。
   - 硬约束：$\text{tileM} = 16 \times m_b$，$\text{tileK} = 16 \times k_b$（2B 口径），且 $m_b \times k_b \le 255$（`TransDataTo5HD` `repeatTimes` 上限）。
3. **`ROUTE_GENERIC_ND`**：
   - 使用 `BUFFER_NUM = 1` 的 `VECOUT`（`tileOutBytes <= ubBudget / 2`）+ `TBuf` 作为 `inBuf` 缓存。

### 5.2 同步与评测机安全红线
1. **严禁 `TQueBind`**：防止评测机在特定流水线交织下发生死锁或 TLE 挂起，统一使用独立的 `TQue<QuePosition::VECIN, BUFFER_NUM>` 与 `TQue<QuePosition::VECOUT, BUFFER_NUM>`（或 `TBuf`）。
2. **严禁 `PipeBarrier<PIPE_ALL>`**：禁止使用全局 `PIPE_ALL` 强制串行化 MTE2/V/MTE3，破坏硬件流水。
3. **UB 起始地址 32B 对齐**：所有 `DataCopy` / `DataCopyPad` 的 UB 端起始地址必须 32B 对齐（`AllocTensor` 天然 32B 对齐，按行偏移时行步长必须为 32B 的整数倍）。
4. **`blockCount <= 4095` 双重保护**：Host 计算每批行数上限 `<= 4095`，Kernel 内循环再次分批钳制 `min(remRows, 4095)`。

---

## 六、CANNJudge 7 文件数据结构与改造计划 (7-File Implementation Plan)

### 6.1 `ConfusionTransposeDTilingData` 字段设计
文件：[`confusion_transpose_d_tiling_data.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/ConfusionTransposeD/code/op_kernel/confusion_transpose_d_tiling_data.h)

```cpp
#ifndef _CONFUSIONTRANSPOSED_TILING_DATA_H_
#define _CONFUSIONTRANSPOSED_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t MAX_TRANSPOSE_DIMS = 8;

enum ConfusionTransposeRouteMode : uint32_t {
    ROUTE_LINEAR_COPY = 0,
    ROUTE_LAST_DIM_CONTIGUOUS = 1,
    ROUTE_TRANSPOSE_2D_VEC = 2,
    ROUTE_GENERIC_ND = 3,
};

struct ConfusionTransposeDTilingData {
    uint32_t routeMode = 0;         // 0: LinearCopy, 1: LastDimContig, 2: Trans2DVec, 3: GenericND
    uint32_t elemBytes = 0;         // 1, 2, 4, 8
    uint32_t usedCores = 1;         // 实际分配的 AIV 核数
    uint32_t rank = 0;              // 约简后的等价秩 R* (<= MAX_TRANSPOSE_DIMS)

    uint64_t totalNum = 0;          // 总元素数 (0 表示空张量)
    uint64_t ubBudgetBytes = 0;     // 单核可用 UB 字节预算 (运行时获取并扣除保留区)
    uint64_t tileBytes = 0;         // LinearCopy / LastDimContig 单次搬运字节上限

    // ROUTE_LAST_DIM_CONTIGUOUS 参数
    uint64_t innerElems = 0;        // 末轴连续元素数
    uint64_t outerCount = 0;        // 外层总行数 (totalNum / innerElems)
    uint32_t rowsPerBatch = 1;      // 单批搬运行数 (<= 4095)

    // ROUTE_TRANSPOSE_2D_VEC 参数 ([transOuter, transM, transK] -> [transOuter, transK, transM])
    uint64_t transOuter = 1;
    uint64_t transM = 0;
    uint64_t transK = 0;
    uint32_t tileM = 16;            // 2D 块转置 M 方向分块 (16 的倍数或对齐保护)
    uint32_t tileK = 16;            // 2D 块转置 K 方向分块 (16 的倍数或对齐保护)

    // 多维通用参数 (约简后)
    uint64_t outShape[MAX_TRANSPOSE_DIMS] = {0};
    uint64_t outStride[MAX_TRANSPOSE_DIMS] = {0};
    uint64_t permInStride[MAX_TRANSPOSE_DIMS] = {0}; // inStride[perm[i]]
};

#endif
```

### 6.2 `TilingKey` 模板分发设计
文件：[`confusion_transpose_d_tiling_key.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/ConfusionTransposeD/code/op_kernel/confusion_transpose_d_tiling_key.h)
- 定义 4 个 `schMode`：`0 (1B)`、`1 (2B)`、`2 (4B)`、`3 (8B)`，使用 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL` 注册。
- Kernel 入口 [`confusion_transpose_d.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/ConfusionTransposeD/code/op_kernel/confusion_transpose_d.cpp) 根据 `schMode` 分别实例化 `ConfusionTransposeD<uint8_t>`、`ConfusionTransposeD<uint16_t>`、`ConfusionTransposeD<uint32_t>`、`ConfusionTransposeD<uint64_t>`。

### 6.3 7 文件精确改造清单

| # | 文件路径（相对 `ConfusionTransposeD/code/`） | 改造核心内容 |
| :---: | :--- | :--- |
| 1 | `op_host/confusion_transpose_d_def.cpp` | 保持现有 11 种 dtype、`FORMAT_ND`、`AutoContiguous()`、`perm/shape/transpose_first` 属性及 `ascend910b` 配置不变（核验无误）。 |
| 2 | `op_host/confusion_transpose_d_infershape.cpp` | 实现完整 `InferShape`：解析 `shape`（含至多一个 `-1` 自动推导）、`perm` 与 `transpose_first`；校验维度乘积一致性与 `perm` 合法性；写入 `GetOutputShape(0)`。 |
| 3 | `op_host/confusion_transpose_d_tiling.cpp` | 实现：1) 等价 `Transpose(inShape, perm)` 归约；2) Shape 约简（剔 1 维 + 合并递增轴）；3) 运行时读取 `GetCoreNumAiv()` 与 `GetCoreMemSize(UB)`；4) 4 路路由判定与参数计算（含 `MIN_BYTES_PER_CORE = 16KB`、`4095` 钳制、`repeatTimes <= 255`）；5) 设置 `TilingKey`（按 `elemBytes` 分发）与 `SetBlockDim(usedCores)`。 |
| 4 | `op_kernel/confusion_transpose_d_tiling_data.h` | 更新为 §6.1 定义的 `ConfusionTransposeDTilingData` 结构体（含 `routeMode`、2D/ND 参数与 `MAX_TRANSPOSE_DIMS = 8` 数组）。 |
| 5 | `op_kernel/confusion_transpose_d_tiling_key.h` | 扩展 `schMode` 列表为 `0, 1, 2, 3`（对应 1B/2B/4B/8B）。 |
| 6 | `op_kernel/confusion_transpose_d.cpp` | 绑定 4 个 `schMode` 到 `uint8_t` / `uint16_t` / `uint32_t` / `uint64_t` 模板实例化。 |
| 7 | `op_kernel/confusion_transpose_d.h` | 实现 `switch (routeMode)` 4 路分发：`ProcessLinearCopy`、`ProcessLastDimContiguous`、`ProcessTranspose2DVec`（`TransDataTo5HD` + `DataCopyPad` 对齐保护）、`ProcessGenericND`（UB 缓冲聚集写回）；全程禁止 `TQueBind` 与 `PIPE_ALL`。 |

---

## 七、分步实施任务清单 (Step-by-Step Milestones, 供 Gate 1 拍板)

- [ ] **Task 1：Python 标杆与泛化用例构造 (`samples/reference.py` & `tests/`)**
  - 覆盖 `transpose_first = true/false`、`shape` 含 `-1`、空张量、11 种 dtype、4 路路由典型 Shape（1D 拷贝、末维连续、2D/3D 末轴转置含非对齐小通道、4D 交错转置）。
- [ ] **Task 2：Host 侧 `InferShape` 与 `Tiling` 实现**
  - 完成 `confusion_transpose_d_infershape.cpp`、`confusion_transpose_d_tiling.cpp`、`confusion_transpose_d_tiling_data.h`、`confusion_transpose_d_tiling_key.h`。
- [ ] **Task 3：Kernel 侧 4 路路由实现与 `TransDataTo5HD` 探针**
  - 首步验证 910B3 上 `TransDataTo5HD` 对 `uint16_t` / `uint32_t` / `uint8_t` 的模板编译行为，随后完整实现 `confusion_transpose_d.h` 与 `confusion_transpose_d.cpp`。
- [ ] **Task 4：910B3 真机编译、功能精度与 `mssanitizer` 内存安全验收**
  - 运行 `./scripts/opdev test ConfusionTransposeD` 与 `./scripts/opdev sanitize ConfusionTransposeD`，确认全量用例通过且零内存越界。

### 待人类主控确认的决策点 (Gate 1)
1. **4B / 1B / 8B 在 `ROUTE_TRANSPOSE_2D_VEC` 下的策略**：`2B (uint16_t)` 已确认可直接使用 `TransDataTo5HD` (16×16)；对于 `4B`、`1B`、`8B` 的末轴转置，建议在 `Impl` 阶段先用最小探针确认 910B3 上 `TransDataTo5HD` 的模板支持度，若 `1B`/`8B` 受限则分别采用 `uint16_t` 解包/双字重排或 UB 向量/聚集兜底，是否同意？
2. **`MAX_TRANSPOSE_DIMS = 8`**：约简后秩上限设为 8（常规网络经合轴后几乎均 $\le 6$），是否满足预期？
