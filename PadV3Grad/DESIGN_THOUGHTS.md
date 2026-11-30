# PadV3Grad 算子前置深度解构与架构设计思考 (DESIGN_THOUGHTS.md)

> **算子名称**：`PadV3Grad`  
> **所属题库**：华为 ACT 算子开发大赛第一轮（梯队 1）  
> **目标硬件**：Ascend 910B3 (`DAV_2201` / `dav-c220`, SIMD-Membase, UB 192 KiB, CANN 9.0.0)  
> **设计阶段**：`[Stage: Design]`（Gate 1 待确认基线，**严禁在本阶段修改 `PadV3Grad/code/` 下任何源码或配置文件**）  
> **架构师**：`des-padv3grad`

---

## 一、算子规格与接口契约 (Spec Analysis)

综合分析工程骨架 [`pad_v3_grad_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/op_host/pad_v3_grad_def.cpp)、[`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/samples/reference.py)、[`case.json`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/samples/case.json) 与官方 [`ops-math-master/conversion/pad_v3_grad`](file:///home/bright/win_office/Ascend%20workspace/ascend%E7%AE%97%E5%AD%90%E5%BA%93/ops-math-master/conversion/pad_v3_grad/op_host/pad_v3_grad_def.cpp)：

### 1.1 输入 / 输出 / 属性契约
- **输入张量 `x`** (`REQUIRED`, `FORMAT_ND`, `AutoContiguous()`):
  - 正向 `PadV3` 输出侧传回的上游梯度张量 $G = \text{grad\_y}$，进入 Kernel 前由框架保证 GM 上为连续行优先（Row-Major）排布。
  - 形状记作 $S_{in} = (D_0, D_1, \dots, D_{R-1})$，秩 $1 \le R \le 8$。
- **输入张量 `paddings`** (`REQUIRED`, `FORMAT_ND`, `AutoContiguous()`):
  - 数据类型支持 `ge::DT_INT32` 与 `ge::DT_INT64`，元素总数为 $2R$（常见形状 `[R, 2]`、`[2, R]` 或 `[2R]`）。
  - **关键骨架缺口与修正**：当前骨架 [`pad_v3_grad_def.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/op_host/pad_v3_grad_def.cpp#L18-L23) 未给 `paddings` 声明 `.ValueDepend(OPTIONAL)`。由于 [`op_host/CMakeLists.txt`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/op_host/CMakeLists.txt#L50-L51) 采用自动生成的 `autogen/aclnn_*.cpp`（且 CANNJudge 仅允许修改 7 核心文件），必须为 `paddings` 添加 `.ValueDepend(OPTIONAL)`，并在 `InferShape` 与 `Tiling` 中分别注册 `.InputsDataDependency({1})` 与 `.TilingInputsDataDependency({1})`，确保自动生成的 `aclnnPadV3GradGetWorkspaceSize` 将 `paddings` D2H 后供 Host 读取；同时保留 Kernel 读取 `GM_ADDR paddings` 兜底路径以应对非常量 `paddings` 或未注入 Host 数据的 UT 场景。
- **输出张量 `y`** (`REQUIRED`, `FORMAT_ND`, `AutoContiguous()`):
  - 反向梯度输出张量 $Y = \text{grad\_x}$（对应正向 `PadV3` 之前的原张量形状 $S_{out} = (O_0, O_1, \dots, O_{R-1})$），dtype 与 `x` 一致。
- **属性 `mode`** (`OPTIONAL`, `String`, 默认 `"reflect"`):
  - 依据 `reference.py` 与官方词表，共支持 6 个字符串（5 种数学模式）：`"constant"`、`"reflect"`、`"edge"` / `"replicate"`（同义）、`"symmetric"`、`"circular"`。
- **属性 `paddings_contiguous`** (`OPTIONAL`, `Bool`, 默认 `true`):
  - `true`：成对交错排布 $[f_0, b_0, f_1, b_1, \dots, f_{R-1}, b_{R-1}]$（对应 `[R, 2]` 行主序）；
  - `false`：前后半段排布 $[f_0, f_1, \dots, f_{R-1}, b_0, b_1, \dots, b_{R-1}]$（对应 `[2, R]` 行主序）。
- **数据类型（Dtype）支持与修正**：
  - 骨架 `pad_v3_grad_def.cpp` 当前仅注册了 `{ge::DT_FLOAT16, ge::DT_FLOAT}`，但骨架 [`pad_v3_grad_tiling.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/op_host/pad_v3_grad_tiling.cpp#L82) 已显式判断 `ge::DT_BF16`，`reference.py` 已实现 `bfloat16` 支持，官方 `pad_v3_grad_def.cpp` 亦注册 `{ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT}` × `{ge::DT_INT32, ge::DT_INT64}`。
  - **改造**：在 `pad_v3_grad_def.cpp` 补齐 `ge::DT_BF16`（共 6 组 `(x/y, paddings)` dtype 组合）。
- **硬件配置**：`this->AICore().AddConfig("ascend910b")`。

### 1.2 `InferShape` 校验与推导逻辑修正
骨架 [`pad_v3_grad_infershape.cpp`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/op_host/pad_v3_grad_infershape.cpp#L28-L30) 当前直接执行 `*output_shape = *in_shape`，导致输出形状错误（如 `case.json` 输入 `[1,1,8,8]`、`paddings=[[0,0],[0,0],[2,2],[2,2]]` 应推导为 `[1,1,4,4]`）。修正如下：
1. 空指针检查：`x_shape`、`y_shape` 非空；若 `IsUnknownRank(*x_shape)` 则设 `SetUnknownRank(*y_shape)` 返回 `GRAPH_SUCCESS`。
2. `rank = x_shape->GetDimNum()`，校验 `1 <= rank <= 8`（`rank == 0` 标量非法，返回 `GRAPH_FAILED`）。
3. 获取 `paddings_tensor = context->GetInputTensor(1)`：若 `paddings_tensor == nullptr` 或 `!IsConstTensor(paddings_tensor)` 或 `GetData<void>() == nullptr`，将 `y_shape` 设为 `rank` 维全 `-1`（`UNKNOWN_DIM`）并返回 `GRAPH_SUCCESS`。
4. 校验 `paddings_tensor->GetShapeSize() == 2 * rank`，根据 `paddings_dtype`（`DT_INT32` / `DT_INT64`）与 `paddings_contiguous` 解析各维 $(f_d, b_d)$。
5. 逐维计算：若 $D_d = -1$ 则 $O_d = -1$；否则 $O_d = D_d - f_d - b_d$。若 $O_d < 0$ 返回 `GRAPH_FAILED`；全部合法则写入 `y_shape->SetDim(d, O_d)`。

---

## 二、严格数学语义、坐标映射与边界条件 (Mathematical Derivation)

### 2.1 正向-反向伴随定理与可分离性质
正向 `PadV3` 是按维独立的线性映射算子。设输出张量 $Y$ 形状为 $(O_0, \dots, O_{R-1})$，正向填充后张量 $X$ 形状为 $(D_0, \dots, D_{R-1})$，其中 $D_d = O_d + f_d + b_d$。对第 $d$ 维输入位置 $j_d \in [0, D_d)$，令偏移坐标 $\tilde{j}_d = j_d - f_d \in [-f_d, O_d + b_d)$，一维前向索引映射记为 $\pi_d(\tilde{j}_d) \in [0, O_d) \cup \{\bot\}$（$\bot$ 仅在 `constant` 模式越界填常量时出现）。

由反向传播伴随关系（Adjoint / Pullback）：
$$Y[y_0, \dots, y_{R-1}] = \sum_{\substack{j_0 \in \pi_0^{-1}(y_0) \\ \dots \\ j_{R-1} \in \pi_{R-1}^{-1}(y_{R-1})}} X[j_0, \dots, j_{R-1}]$$

**可分离维度折叠定理（Separable Folding）**：由于索引映射在各维度上相互独立，多维反向累加等价于对所有带 pad 的维度依次做一维归约折叠算子 $F_d: \mathbb{R}^{\dots \times D_d \times \dots} \to \mathbb{R}^{\dots \times O_d \times \dots}$ 的复合：
$$Y = (F_0 \circ F_1 \circ \dots \circ F_{R-1})(X)$$
其中若 $f_d = 0 \land b_d = 0$，则 $F_d = \text{Id}$（恒等映射，零计算开销）。这从数学上消除了高维多轴同时 pad 时 $3^k$ 组合的复杂度爆炸，是高维分阶段 UB 累加与核间切分的理论基础。

### 2.2 五大模式一维映射 $\pi_d(\tilde{j})$ 与反向折叠公式
设某维输出长度 $n = O_d \ge 1$，输入长度 $D = n + f + b$，输入索引 $j \in [0, D)$，$\tilde{j} = j - f$：

| 模式 (`mode`) | $n = 1$ 退化语义 | $n \ge 2$ 前向映射 $\pi_d(\tilde{j})$ | 反向累加公式（支持 $f, b > n$ 多次折叠） |
| :--- | :--- | :--- | :--- |
| **`constant`** | $\pi(\tilde{j}) = 0$ (当 $\tilde{j}=0$) 否则 $\bot$ | $\tilde{j}$（若 $0 \le \tilde{j} < n$），否则 $\bot$ | $Y[y] = X[y + f]$（纯 Slice 裁剪，**零加法**） |
| **`edge` / `replicate`** | $\pi(\tilde{j}) = 0$（全归约到 $0$） | $\text{clamp}(\tilde{j}, 0, n - 1)$ | $Y[0] = \sum_{j=0}^{f} X[j]$；$Y[y] = X[y+f]\,(0<y<n-1)$；$Y[n-1] = \sum_{j=f+n-1}^{D-1} X[j]$ |
| **`reflect`** | $\pi(\tilde{j}) = 0$（防 $2(n-1)=0$ 除零！） | $P = 2(n-1),\; k = \tilde{j} \bmod P,\; \min(k, P - k)$ | 每个 $X[j]$ 累加至唯一 $Y[\pi_d(j-f)]$；单次折叠（$f,b \le n-1$）时：中心自项 $X[y+f]$ + 左镜像 $X[f-y]$（$1 \le y \le f$）+ 右镜像 $X[f+2n-2-y]$（$n-1-b \le y \le n-2$） |
| **`symmetric`** | $\pi(\tilde{j}) = 0$ | $P = 2n,\; k = \tilde{j} \bmod P,\; \min(k, P - 1 - k)$ | 每个 $X[j]$ 累加至唯一 $Y[\pi_d(j-f)]$；单次折叠（$f,b \le n$）时：中心自项 $X[y+f]$ + 左镜像 $X[f-1-y]$（$0 \le y < f$）+ 右镜像 $X[f+2n-1-y]$（$n-b \le y < n$） |
| **`circular`** | $\pi(\tilde{j}) = 0$ | $\tilde{j} \bmod n$（非负取模） | $Y[y] = \sum_{j:\, (j-f)\bmod n = y} X[j]$，即按步长 $n$ 对齐叠加各周期切片 |

> **关键推导细节（与 `reference.py` 一致）**：
> 1. 非负取模定义：$a \bmod P \triangleq ((a \bmod P) + P) \bmod P \in [0, P)$。
> 2. **多周期折叠（$f > n-1$ 或 $b > n-1$）**：[`reference.py`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/samples/reference.py#L10) 明确注明 CANN 内置允许 `front/back` 大于输出维尺寸并按周期多次折叠（而非只折一次）。因此工程实现**绝不可只用单次反射下标公式而丢弃超出部分**；必须支持周期折叠累加，同时对满足单折条件（$f, b \le n - 1 + \text{modeOffset}$）的场景走更紧凑的快速路径。

### 2.3 边界条件与数值精度保护
1. **空张量 / 零尺寸维**：
   - 若 $\exists d,\, D_d = 0$ 或 $\exists d,\, O_d = 0$（含 $D_d = f_d + b_d > 0$ 导致 $O_d = 0$），输出元素总数 $\text{totalOut} = 0$。Host 下发 `routeMode = ROUTE_EMPTY`、`usedCores = 1`，Kernel 首行检查后直接返回，不发任何 DMA。
2. **$O_d = 1$（输出维度为 1）**：
   - 对于 `reflect`，周期 $2(n-1) = 0$！必须首先判断 $O_d == 1$ 并归约整轴全部 $D_d$ 个元素到 $Y[0]$，严禁执行 `% 0` 整数除零。
3. **负 Padding（`front < 0` 或 `back < 0`）**：
   - 非 `constant` 模式下（`reflect`/`edge`/`replicate`/`symmetric`/`circular`），负 padding 无标准数学定义（参考 `PadV3` A2/A3 规范亦拒绝），Host 校验 $f_d < 0 \lor b_d < 0$ 直接返回 `GRAPH_FAILED`。
   - `constant` 模式下，标准 CANN `PadV3`/`PadV3Grad` 亦通常要求非负 padding（且 `reference.py` 未特判负切片绕回问题）；建议在 Host 统一拦截负 padding（见 Gate 1 确认项）。
4. **FP16 / BF16 精度保护**：
   - `PadV3Grad` 在 `edge`/`reflect`/`symmetric`/`circular` 模式下存在多源梯度累加（尤其 `n=1`、大 `front/back` 多周期折叠、高维全轴 pad 时单点累加项数可达数十至上千）。
   - `half`（尾数 10 bit，最大值 65504）直接累加易触发精度漂移或溢出；`bfloat16_t` 在 Ascend 910B3 上无原生 Vector `Add` 指令且尾数仅 7 bit。
   - **强制规定**：所有非 `constant` 累加路径中，**`half` 与 `bfloat16_t` 均在 UB 内 `Cast` 为 `float`（FP32）完成全部加法归约，最后 `Cast(..., RoundMode::CAST_RINT)` 回原 dtype 写回 GM**（`float` 直接原生累加；`constant` 与零 pad 模式无加法，按原 2B/4B 宽度直搬，零转换开销）。

---

## 三、Ascend 910B3 (`DAV_2201`) 架构适配与禁止清单

严格适配 **Ascend 910B3 (`DAV_2201` / `dav-c220`, SIMD-Membase, CANN 9.0.0)**，严禁混入 Ascend 950 (`arch35` / `DAV_3510`) 专属特性：

| 维度 | Ascend 910B3 (`DAV_2201`) 约束与方案 | 严禁引入的 Ascend 950 (`arch35`) 特性 |
| :--- | :--- | :--- |
| **执行模型** | 纯 SIMD-Membase (`TPipe`, `TQue`, `TBuf`, Vector API) | 严禁 SIMT (`--enable-simt` / `Simt::VF_CALL`) |
| **向量计算** | 传统 UB `LocalTensor` Vector 指令 (`Add`, `Cast`, `Copy`, `Gather`, `ReduceSum`) | 严禁 RegBase (`AscendC::MicroAPI` / `__VEC_SCOPE__`) |
| **DMA 搬运** | `DataCopy`（32B 对齐全速）+ `DataCopyPad`（非对齐字节级搬运） | 严禁 NDDMA (`MultiCopyParams`)、Loop Mode (`SetLoopModePara`)、`PaddingMode::Compact` |
| **DataCopyPad 约束** | `blockCount` 为 `uint16_t`，硬件上限 **4095**；`srcStride`/`dstStride` 为无符号 `uint32_t`（GM 侧单位字节，UB 侧单位 32B block）；UB 目的/源起始地址必须 **32B 对齐** | 严禁假设 `blockCount` 上限为 65535；严禁传入负 `srcStride` |
| **UB 容量与核数** | 运行时调用 `GetCoreMemSize(CoreMemType::UB, ubSize)`（910B3 为 192 KiB = 196,608 B）与 `GetCoreNumAiv()`（40~48 AIV 核） | 严禁硬编码 `192KB`/`216KB` 或固定核数 `8/24/40/56` |

---

## 四、分层路由策略与多核 / UB Tiling

遵循 **`patterns.md` 跨场景铁律**：**Host 做全部几何规约与路由决策，Kernel 通过 `switch (tilingData.routeMode)` 真实分发**，绝不将快路退化回单一 Generic 内核。

### 4.1 Host 侧无损轴压缩（Axis Compression）
在进入路由判定前，Host 对原始 $R$ 维形状与 `padFront`/`padBack` 做两步无损压缩，降低维数、扩大连续搬运块：
1. **无 pad 轴合并**：若相邻两维 $d, d+1$ 均满足 $f_d = b_d = f_{d+1} = b_{d+1} = 0$，由于两维均无任何映射折叠，无损合并为单维 $D'_d = D_d \times D_{d+1}$（**所有模式均合法**；注意 `constant` 下若仅 $d+1$ 无 pad 而 $d$ 有 pad 不可直接合并到 $d$，但 $d+1$ 及更内层无 pad 尾维可合并为单一 `contigElems`）。
2. **退化 1 维与常量尾维融合**：对于非 `constant` 模式，若所有维度都无 pad，全部压成 1D 连续长度；若存在 pad，合并连续无 pad 的尾维组成统一末维块 `contigElems`（仅在末维本身无 pad 时成立）。

### 4.2 6 路互斥路由决策树（按顺序先命中先返回）

```text
输入 (inShape, outShape, padFront, padBack, mode, elemBytes, ubBudgetBytes)
  │
  ├─ 1. totalOut == 0                                          ──▶ ROUTE_EMPTY (0)
  ├─ 2. ∀d: padFront[d] == 0 && padBack[d] == 0                ──▶ ROUTE_ZERO_PAD_COPY (1)  [置顶防劫持]
  ├─ 3. mode == constant                                       ──▶ ROUTE_CONST_SLICE (2)    [纯裁剪, 零加法]
  ├─ 4. padFront[R-1] == 0 && padBack[R-1] == 0                ──▶ ROUTE_LAST_DIM_CONTIG_ACCUM (3) [外维折叠 + 末维连续向量加]
  ├─ 5. padFront[R-1] > 0 || padBack[R-1] > 0 且整行可驻留 UB    ──▶ ROUTE_LAST_DIM_PAD_ACCUM (4)    [末维向量折叠 + 多行批写]
  └─ 6. 其余（超大末维单行超 UB / 超高维多轴复杂兜底）              ──▶ ROUTE_GENERIC_ND_HUGE (5)       [分段 UB 聚集写回]
```

### 4.3 各路由多核切分、32B 对齐与核心算法

#### 路由 1：`ROUTE_ZERO_PAD_COPY`（全零 Pad 恒等纯拷贝）
- **触发条件**：全维 `padFront[d] == 0 && padBack[d] == 0`（对 5 种模式语义完全等价，置顶防止恒等用例误入累加慢路）。
- **多核与防空转**：设 `totalBytes = totalOut * elemBytes`，`MIN_BYTES_PER_CORE = 16384`（16 KiB）：
  - `usedCores = min(coreNum, max(1, totalBytes / MIN_BYTES_PER_CORE))`。
  - 各核按 32B 对齐划分：`baseBytes = FloorAlign(totalBytes / usedCores, 32)`（若 `totalBytes < 32` 则 `usedCores = 1`），尾核兜底余量。
- **搬运策略**：双缓冲 `TBuf`（见第五节），主体用 32B 对齐 `DataCopy` 满载搬运（单批 `tileBytes` 上限 64 KiB），不足 32B 尾块用 `DataCopyPad`（`blockCount = 1, blockLen = remBytes`）精确写出。

#### 路由 2：`ROUTE_CONST_SLICE`（`constant` 模式纯裁剪切片）
- **数学本质**：跳过全部填充区域，直接从 `inShape` 提取中心有效区域 `[f_d, f_d + O_d)`，**不需要 `Cast` 到 FP32，不产生任何浮点累加**。
- **物理视图**：从最内维向左找最大连续无 pad 尾维块 `contigElems`（字节数 `rowBytes = contigElems * elemBytes`），外层需切片搬运次数 `outerOut = totalOut / contigElems`；输入侧步长由 `inShape` 各维 `inStride` 决定。
- **多核切分**：
  - 若 `outerOut >= usedCores_limit`（按 `totalBytes / MIN_BYTES_PER_CORE` 计算有效核上限）：按 `outerOut` 区间均匀分核；
  - 若 `outerOut < coreNum` 且 `rowBytes` 较大（如 1D/2D 大行裁剪 `[1, 1048576]`）：沿 `rowBytes` 按 32B 对齐切分 `colChunk` 与 `(outerRow, colTile)` 二维网格并行，保障 **32B 写所有权不跨核重叠**（非末核写长必为 32B 倍数）。
- **批量搬运优化**：
  - 当仅在倒数第二维或更高维存在均匀跨步、且相邻多个 `outerRow` 在 `in` 中等距（如仅末维有 pad：`srcRowStride = (inW - outW) * elemBytes` 恒定，`dstRowStride = 0`）：使用单条 2D `DataCopyPad` 一次搬入 `rowsPerBatch` 行（`rowsPerBatch = clamp(tileBytes / CeilAlign(rowBytes, 32), 1, 4095)`），再用单条 2D `DataCopyPad` 一次连续写回 GM！
  - 若外层多维同时有 pad（跨平面非等距）：用 `O(rank)` 增量游标跳到有效起始坐标，以连续内层块为单位填充双缓冲后批量搬出，绝不逐元素搬运。

#### 路由 3：`ROUTE_LAST_DIM_CONTIG_ACCUM`（非 `constant`，末维无 Pad）
- **触发条件**：经无 pad 尾维合并后，末维 `contigElems` 无 pad（`padFront[R-1] == 0 && padBack[R-1] == 0`），仅外层 $1 \dots R-1$ 轴存在 pad。
- **物理优势**：`contigElems` 段内部 1-to-1 对齐，只需把映射到同一输出段 `outOuter` 的各输入段 `inOuter_m` 做**整段向量加法**！
- **多核切分**：
  - 若 `outerOut` 足够且 `totalBytes >= MIN_BYTES_PER_CORE`：按 `outerOut` 区间切分，每核独立负责若干完整连续段；
  - 若 `outerOut < coreNum` 且 `contigBytes` 很大（如 `[1, 100, 65536]` 仅 `H` 维有 pad）：沿 `contigElems` 按 32B 对齐切列块 `colTileElems`（`colTileBytes % 32 == 0`），用 `(outOuter, colTile)` 二维网格铺满多核，同时各核写回区间天然按 32B 隔离。
- **行批 / 段处理流程**：
  - 在 Host 或 Kernel 阶段（仅外维 `rank <= 5`，`O(1)` 代价）预计算每根外层轴 $d$ 上当前输出坐标 $y_d$ 对应的映射源列表 $\pi_d^{-1}(y_d)$（对 `edge` 仅首尾含一段；对 `reflect`/`symmetric` 单折至多 2~3 个，多周期枚举；对 `circular` 等步长枚举）。
  - 对于内部段（所有外维坐标均无折叠源、映射基数 = 1，即 1-to-1 拷贝区域）：**直接走批量搬运直通（若连续则跨行 2D `DataCopy`/`DataCopyPad` 批量读写，无需进 FP32 `Cast` + `Duplicate(0)`！）**——这能把大张量核心区的耗时直接减半！
  - 对于边界折叠段（映射基数 $\ge 2$）：初始化 UB FP32 `accBuf` $\rightarrow$ 将首个源段搬入 `inQueue` 并 `Cast`/拷贝进 `accBuf` $\rightarrow$ 循环搬入后续源段并 `Cast` + `Add` 累加到 `accBuf` $\rightarrow$ `Cast` 回 `T` 放入 `outQueue` $\rightarrow$ `DataCopy`/`DataCopyPad` 写出（若 `colTileElems` 过大超 UB，则沿列再切片分批）。

#### 路由 4：`ROUTE_LAST_DIM_PAD_ACCUM`（非 `constant`，末维有 Pad 且整行入 UB）
- **准入条件**：`padFront[R-1] > 0 || padBack[R-1] > 0`，且单行输入/输出加累加缓冲可装入 UB：
  `CeilAlign(inW * 4, 32) + CeilAlign(outW * 4, 32) <= rowBudgetBytes`（910B3 上大约支持 `inW <= 16K` fp32 / `32K` fp16）。
- **核心设计（解决小末轴与多维累加瓶颈）**：
  1. **批行组织与分核**：
     - 设单核处理批行数 $B_H$（受限于 `ubBudget` 与 `4095`，当末维极窄如 `case.json` $W_{in}=8, W_{out}=4$ 时，$B_H$ 可取到上百行；外层无 pad 仅末维 pad 时，$B_H$ 跨所有行批合并）。
     - `usedCores = min(coreNum, max(1, totalOutBytes / MIN_BYTES_PER_CORE))`，按输出外层坐标（`outerOut`）切核；当仅末维 pad 且 `outerOut < coreNum` 仍足以分核时按行切分，确保小 Shape（如 `case.json` 64B）不空转、`[4, 512, 16]` 等高外层用例铺满 AIV 核。
  2. **阶段 A — 外层折叠归约到行级 FP32 缓冲 `rowAccBuf`（`[B_H, inW_aligned]`）**：
     - 若外层（$d < R-1$）全无 pad：直接用单条 2D `DataCopyPad`（`blockCount = B_H, blockLen = inW * elemBytes`）一次批量读入 $B_H$ 行，并一次性向量 `Cast` 到 `rowAccBuf`（`float`）。
     - 若外层存在 pad：对当前批的外层输出位置，批量读入主源行到 `rowAccBuf`，再按外层维逆映射枚举重叠的边界源行（如 `H` 维顶/底 pad 行）批量读入 `inBuf` 并 `Cast` + `Add` 到 `rowAccBuf` 对应行槽！**关键：若该批外层各轴均落在非 pad 内部区，与单行 `CopyIn` 一致，不额外读外层行。**
  3. **阶段 B — 末维 `W` 反向折叠向量化（按 `mode` 特化）**：
     - **`edge` / `replicate`**：
       - 若 $O_W == 1$：对每行用向量 `ReduceSum` 求整行 `inW` 和写入 `outAccBuf[r, 0]`；
       - 若 $O_W \ge 2$：
         - 中部 $[1, O_W - 2]$ 区间在 UB 内向量切片拷贝至 `outAccBuf[r, 1..O_W-2]`；
         - 左带 $[0, f_W]$ 向量 `ReduceSum` 累加进 `outAccBuf[r, 0]`；
         - 右带 $[f_W + O_W - 1, D_W - 1]$ 向量 `ReduceSum` 累加进 `outAccBuf[r, O_W - 1]`。
     - **`reflect` / `symmetric`**：
       - 单次折叠（$f_W \le O_W - 1 + \text{modeOffset} \land b_W \le O_W - 1 + \text{modeOffset}$）：
         - 将中心 $[f_W, f_W + O_W)$ 拷贝至 `outAccBuf[0..O_W-1]`；
         - 左侧折叠区 $[0, f_W)$（长度 $L = f_W$）与右侧折叠区 $[f_W + O_W, D_W)$（长度 $R = b_W$）：
           - 当 $L$ 或 $R$ 较大（如 $\ge 16$）时，在 UB 预构建一次反转偏移表 `revIdxBuf`（复用同一行批内所有 $B_H$ 行！避免逐行建表），通过 `Gather` 一次完成反序重排后用向量 `Add` 累加到 `outAccBuf` 对应偏移；
           - 当 $L, R$ 极小（如 $L, R \le 8$，如 `case.json` 中 $f_W=b_W=2$）：直接在 UB 标量累加首尾几个镜像元素（$O(f_W + b_W)$，对 `case.json` 仅 4 次标量加），避免 `Gather` 指令与建表固定开销！
       - 多次周期折叠（$f_W$ 或 $b_W$ 大于单周期）：在初始化时在 `workBuf` 构造长度 `inW` 的一维周期映射偏移表（只需构造 1 次，整核全批复用，若 $B_H$ 较大可完全摊销），或者按周期段切片对齐正/反序向量累加到 `outAccBuf`。
     - **`circular`**：
       - 按步长 $O_W$ 遍历输入行切片 $[k, \min(k + \text{len}, D_W))$，将对应模位置对齐到 `outAccBuf` 的 `[start, start + len)` 并执行向量 `Add`。
  4. **阶段 C — UB 内小末轴成批拼装 + 一次性写回 GM**：
     - 对 `outAccBuf` 中的 $B_H$ 行统一执行一次 `Cast`（若非 `float`）输出至 `outQueue`（行距 `outPitchBytes = CeilAlign(O_W * elemBytes, 32)`）；
     - 若 $O_W \times \text{elemBytes} < 32$ 且相邻输出行在 GM 连续：可通过一次 2D `DataCopyPad(dstG, outUb, {B_H, O_W * elemBytes, srcStride=(outPitchBytes - O_W*elemBytes)/32, dstStride=0, 0})` **单条 MTE3 写回全部 $B_H$ 行**（绝不逐行发 MTE3）！

#### 路由 5：`ROUTE_GENERIC_ND_HUGE`（超大末维 / 超高维兜底路径）
- **触发条件**：末维单行超 UB 预算，或 `hasHostPaddings == 0` 兜底，或 $R > 5$ 且存在复杂多轴非连续 pad。
- **算法**：
  - 沿输出末维分段 `tileW = FloorAlign(tileElems, 32 / elemBytes)`（按 32B 对齐切块，确保核间写区间不跨 32B 块冲突）；
  - 对每个输出块 `(outOuter, wOffset .. wOffset + curW)`：
    - Host/Kernel 计算各外层维映射索引组合（通过外层维折叠计数），并将末维区间 `[wOffset, wOffset + curW)` 反向映射为输入末维上的连续/反序段：
      - `edge`: 主段 +（若命中 $0$ 或 $O_W-1$ 时的左/右端段归约）；
      - `reflect` / `symmetric` / `circular`: 主段 + 最多 $O(\lceil (f_W + b_W) / O_W \rceil)$ 个正序/反序段，每段连续用 `DataCopyPad` 从 GM 读入 UB，反序段在 UB 内用 `Gather` 翻转后向量 `Add` 到 FP32 `accBuf`，最后 `Cast` 回 `T` 用 `DataCopy` / `DataCopyPad` 一次性写回输出 GM！
  - **绝对禁止逐元素写 GM**（不允许 `GlobalTensor::SetValue`）。

---

## 五、UB Buffer 规划与安全同步机制 (UB Budgeting & Sync)

### 5.1 运行时 UB 预算分配
在 Host 侧读取运行时 `ubSize`（910B3 为 196,608 B），扣除 `RESERVED_UB = 16384` B（16 KiB）安全余量：
$$\text{ubBudgetBytes} = \text{ubSize} - 16384 \quad (\text{910B3 上为 } 180,224\text{ B} \approx 176\text{ KiB})$$

各路由互斥独占 UB（峰值等于各路径最大值，不叠加）：
1. **`ROUTE_ZERO_PAD_COPY` & `ROUTE_CONST_SLICE`**：
   - 使用 2 个 `TBuf<TPosition::VECCALC> midBuf_[2]`，单缓冲容量 `tileBytes = FloorAlign(ubBudgetBytes / 2, 32)`，上限钳制 `65536` B（64 KiB），双缓冲合计占用 $\le 128$ KiB。
   - **同步协议**：严格遵循 `pad.md §4.5` 双缓冲事件流水线（MTE2 与 MTE3 充分重叠）：
     - 全局唯一固定事件 ID：`EVENT_ID0`（`MTE2_S` / `MTE2_MTE3` 用）、`EVENT_ID2` & `EVENT_ID3`（专供 `midBuf_[0/1]` 的 `MTE3_MTE2`）；
     - 仅在即将复用同一个 `midBuf_[b]` 前（`seq >= 2`）调用 `WaitFlag<HardEvent::MTE3_MTE2>(eid)`；
     - MTE2 完成后发 `SetFlag<HardEvent::MTE2_MTE3>` + `WaitFlag<HardEvent::MTE2_MTE3>`（或 `MTE2_S`），再发 MTE3 写出，写出后发 `SetFlag<HardEvent::MTE3_MTE2>(eid)`；
     - 循环结束调用 `DrainMid()` 等待所有 pending 写出完成。
2. **`ROUTE_LAST_DIM_CONTIG_ACCUM`**：
   - `TQue<QuePosition::VECIN, 2> inQueue` + `TQue<QuePosition::VECOUT, 2> outQueue` + `TBuf<TPosition::VECCALC> accBuf`（仅 `half`/`bfloat16_t` 或多源累加时分配 FP32 `accBuf`，纯 1-to-1 内部段直通 `inQueue -> Copy -> outQueue`）。
   - 设 `unitBytes = (elemBytes == 2 ? 4 : 4) + 2 * 2 * elemBytes`（每元素需 4B FP32 累加 + 双缓冲输入输出），`colTileElems` 按 `ubBudgetBytes` 向下对齐至 32B 倍数。
3. **`ROUTE_LAST_DIM_PAD_ACCUM` & `ROUTE_GENERIC_ND_HUGE`**：
   - `TQue<QuePosition::VECIN, 2> inQueue`（双缓冲读取）
   - `TQue<QuePosition::VECOUT, 1> outQueue`（深度 1，节省 UB 给批行数 $B_H$ 与 FP32 累加区）
   - `TBuf<TPosition::VECCALC> rowAccBuf`（FP32，存放 $B_H \times \text{CeilAlign}(inW, 8)$）
   - `TBuf<TPosition::VECCALC> outAccBuf`（FP32，存放 $B_H \times \text{CeilAlign}(outW, 8)$）
   - `TBuf<TPosition::VECCALC> workBuf`（存放 `Gather` 字节偏移表 / `ReduceSum` 临时区 / 反转缓冲，$\le 16$ KiB）。
   - 严格保证 `2 * inQueueBytes + outQueueBytes + rowAccBytes + outAccBytes + workBytes <= ubBudgetBytes`。

### 5.2 安全同步红线（参考 `ConcatD` 与 `pad.md` 血泪教训）
1. **严禁 `TQueBind`**：所有路径使用独立 `TQue<VECIN>` / `TQue<VECOUT>` 或 `TBuf` + 显式 `HardEvent`，防止评测机出现特定流水交织死锁 / TLE。
2. **严禁 `PipeBarrier<PIPE_ALL>()`**：禁止用 `PIPE_ALL` 序列化 MTE2/V/MTE3；同一 `TBuf` 上连续 Vector 指令间仅允许使用 `PipeBarrier<PIPE_V>()`。
3. **禁止依赖 `FetchEventID`**：手工分配全局唯一且跨 `HardEvent` 枚举互异的 `EVENT_ID0..7`，杜绝不同 pipe pair 撞车导致超时。
4. **32B 与 4095 双重保护**：所有 UB 指针（含行内偏移）必须 32B 对齐；所有 `DataCopyPad` 的 `blockCount` 在 Host 与 Kernel 双重钳制 `<= 4095`。

---

## 六、`TilingData`、`TilingKey` 设计与 CANNJudge 7 文件改造清单

### 6.1 `PadV3GradTilingData` 结构体设计
文件：[`op_kernel/pad_v3_grad_tiling_data.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/op_kernel/pad_v3_grad_tiling_data.h)

```cpp
#ifndef _PADV3GRAD_TILING_DATA_H_
#define _PADV3GRAD_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t PADV3GRAD_MAX_DIMS = 8;

enum PadV3GradMode : uint32_t {
    PAD_MODE_CONSTANT  = 0,
    PAD_MODE_REFLECT   = 1,
    PAD_MODE_EDGE      = 2, // edge / replicate
    PAD_MODE_SYMMETRIC = 3,
    PAD_MODE_CIRCULAR  = 4,
};

enum PadV3GradRouteMode : uint32_t {
    ROUTE_EMPTY                 = 0,
    ROUTE_ZERO_PAD_COPY         = 1,
    ROUTE_CONST_SLICE           = 2,
    ROUTE_LAST_DIM_CONTIG_ACCUM = 3,
    ROUTE_LAST_DIM_PAD_ACCUM    = 4,
    ROUTE_GENERIC_ND_HUGE       = 5,
};

struct PadV3GradTilingData {
    uint32_t routeMode = 0;           // PadV3GradRouteMode
    uint32_t padMode = 1;             // PadV3GradMode (默认 reflect)
    uint32_t elemBytes = 4;           // 2 (half/bf16) or 4 (float)
    uint32_t paddingsElemBytes = 4;   // 4 (int32) or 8 (int64)
    uint32_t paddingsContiguous = 1;  // 1: [f0,b0,...], 0: [f0..fn,b0..bn]
    uint32_t hasHostPaddings = 1;     // 1: Host已填入padFront/padBack; 0: Kernel从GM兜底读取
    uint32_t usedCores = 1;           // 实际调度 AIV 核数
    uint32_t rank = 0;                // 无损压缩后维度数 (<= PADV3GRAD_MAX_DIMS)
    uint32_t rawRank = 0;             // 原始输入维度数 (供 hasHostPaddings==0 时读取)
    uint32_t reserved = 0;            // 保持 8 字节自然对齐

    uint64_t totalIn = 0;             // grad_y 总元素数
    uint64_t totalOut = 0;            // grad_x 总元素数 (0 表示空输出)
    uint64_t ubBudgetBytes = 0;       // 运行时可用 UB 字节 (ubSize - 16KB)
    uint64_t tileBytes = 0;           // 单次搬运/缓冲字节上限 (32B 对齐)

    uint64_t contigElems = 1;         // 最内侧连续无 pad 尾维元素数
    uint64_t outerOutCount = 1;       // totalOut / contigElems
    uint32_t rowsPerBatch = 1;        // 每次 UB 批处理行数 (<= 4095)
    uint32_t colTileElems = 0;        // 大末轴切分列块元素数 (32B 对齐)

    uint64_t inShape[PADV3GRAD_MAX_DIMS]   = {0};
    uint64_t outShape[PADV3GRAD_MAX_DIMS]  = {0};
    uint64_t inStride[PADV3GRAD_MAX_DIMS]  = {0};
    uint64_t outStride[PADV3GRAD_MAX_DIMS] = {0};
    int64_t  padFront[PADV3GRAD_MAX_DIMS]  = {0};
    int64_t  padBack[PADV3GRAD_MAX_DIMS]   = {0};
};

#endif
```
- 结构体大小：$10 \times 4\text{B} + 6 \times 8\text{B} + 2 \times 4\text{B} + 6 \times 8 \times 8\text{B} = 480\text{ B} \ll 4096\text{ B}$，全字段自然对齐、无隐式填充。

### 6.2 `TilingKey` 设计
文件：[`op_kernel/pad_v3_grad_tiling_key.h`](file:///home/bright/win_office/ubantu_files/project/huawei_ACT_ascend/PadV3Grad/code/op_kernel/pad_v3_grad_tiling_key.h)
- 采用单一枚举轴 `schMode` 按数据类型特化（3 个编译实例，保持构建极速并兼容现有 UT `ICPU_SET_TILING_KEY(1)` 对应 `float`）：
  - `PADV3GRAD_TPL_SCH_MODE_0 = 0` $\rightarrow$ `half` (`ge::DT_FLOAT16`)
  - `PADV3GRAD_TPL_SCH_MODE_1 = 1` $\rightarrow$ `float` (`ge::DT_FLOAT`)
  - `PADV3GRAD_TPL_SCH_MODE_2 = 2` $\rightarrow$ `bfloat16_t` (`ge::DT_BF16`)
- `routeMode` 写入 `PadV3GradTilingData`，Kernel 主入口 `PadV3Grad<T>::Process()` 内通过 `switch (tilingData_.routeMode)` 真实分发到 6 条独立处理函数（零路由空洞）。

### 6.3 CANNJudge 7 文件改造清单

| # | 文件路径（相对 `PadV3Grad/code/`） | 改造核心内容 |
| :---: | :--- | :--- |
| 1 | `op_host/pad_v3_grad_def.cpp` | ① 为 `x` 与 `y` 补充 `ge::DT_BF16`；② 为 `paddings` 补充 `.ValueDepend(OPTIONAL)`；③ 保持 `mode`、`paddings_contiguous` 属性及 `ascend910b` 配置。 |
| 2 | `op_host/pad_v3_grad_infershape.cpp` | 修正占位逻辑：注册 `.InputsDataDependency({1})`；校验 `rank` 与 `paddings` 长度（$2R$）、按 `paddings_contiguous` 与 `int32/int64` 解析 $(f_d, b_d)$；计算 `y_dim = x_dim - f_d - b_d` 并拦截负数；处理未知秩/未知常量 tensor。 |
| 3 | `op_host/pad_v3_grad_tiling.cpp` | 注册 `.TilingInputsDataDependency({1})`；读取运行时 `GetCoreNumAiv()` 与 `GetCoreMemSize(UB)`；解析 `mode`、`paddings_contiguous` 与 `paddings`（若不可读置 `hasHostPaddings=0`）；校验非负 pad 与 `out_dim >= 0`；执行无损轴压缩、6 路路由判定、`MIN_BYTES_PER_CORE = 16KB` 分核、`<= 4095` 批行数计算、设置 `TilingKey(0/1/2)` 与 `SetBlockDim(usedCores)`。 |
| 4 | `op_kernel/pad_v3_grad_tiling_data.h` | 更新为 §6.1 定义的 `PadV3GradTilingData` 结构体及 `PadV3GradMode` / `PadV3GradRouteMode` 枚举。 |
| 5 | `op_kernel/pad_v3_grad_tiling_key.h` | 扩展 `schMode` 为 `0, 1, 2`（对应 `half`、`float`、`bfloat16_t`）。 |
| 6 | `op_kernel/pad_v3_grad.cpp` | 按 `schMode = 0/1/2` 分别实例化 `NsPadV3Grad::PadV3Grad<half/float/bfloat16_t>`。 |
| 7 | `op_kernel/pad_v3_grad.h` | 实现 `hasHostPaddings == 0` 兜底解析与 `switch(routeMode)` 6 路 Kernel：含双缓冲 `TBuf` 纯拷贝/常量裁剪、`Cast` FP32 累加、一维多周期折叠映射、小末轴多行批拼装写回及 `DataCopyPad` `<= 4095` 分批保护；严禁 `TQueBind` 与全局 `PIPE_ALL`。 |

---

## 七、泛化自测用例矩阵与 Gate 1 待拍板决策点

### 7.1 泛化自测用例矩阵（Impl 阶段需在 `samples/sample.py` 与 `examples/` 全量回归）

| 类别 | 用例几何 (`x` $\to$ `y`) | `mode` | `dtype` / `pad_dtype` | `paddings_contiguous` | 验证目标 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **官方首测** | `[1,1,8,8] -> [1,1,4,4]` | `reflect` | `fp32` / `int32` | `true` | `case.json` 基准、`usedCores=1` 防小 Shape 空转 |
| **零 Pad 恒等** | `[4,16,32,32] -> [4,16,32,32]` | `reflect`/`edge`/`constant` | `fp32`/`fp16`/`bf16` | `true` | `ROUTE_ZERO_PAD_COPY` 置顶拦截、双缓冲带宽 |
| **Constant 裁剪** | `[2,8,34,37] -> [2,6,30,19]` | `constant` | `fp32`/`fp16`/`bf16` | `true`/`false` | `ROUTE_CONST_SLICE` 多轴裁剪、非 32B 对齐行搬运 |
| **Edge/Replicate** | `[2,4,10,12] -> [2,4,6,8]` | `edge`, `replicate` | `fp32`/`fp16`/`bf16` | `true`/`false` | 别名等价性、非末轴/末轴边缘累加与 FP32 精度 |
| **Symmetric & Circular** | `[2,3,10,11] -> [2,3,6,5]` | `symmetric`, `circular` | `fp32`/`fp16`/`bf16` | `true` | 重复边界周期 $2n$ 与循环模 $n$ 折叠累加 |
| **多周期大 Pad** | `[2,16,15] -> [2,4,4]` | `reflect`, `symmetric`, `circular`, `edge` | `fp32`/`bf16` | `true` | $f, b > O_d$ 多次周期折叠累加正确性 + FP32 累加防精度漂移 |
| **$O_d = 1$ 退化轴** | `[4,7,9] -> [4,1,1]` | `reflect`, `edge`, `circular` | `fp32`/`fp16` | `true` | 防 `2*(n-1)==0` 除零崩溃、整轴归约求和 |
| **末维无 Pad 连续** | `[2,10,64,64] -> [2,4,60,64]` | `reflect`, `edge` | `fp16`/`bf16` | `false` | `ROUTE_LAST_DIM_CONTIG_ACCUM` + `paddings_contiguous=false` + `int64` paddings |
| **极窄行 & 超 4095 行** | `[5000,7] -> [5000,3]` | `reflect`, `constant` | `fp16` / `int64` | `true` | `blockCount <= 4095` 分批保护、UB 批拼装写出 |
| **超大末维超 UB** | `[2,65536] -> [2,65000]` | `reflect`, `edge`, `constant` | `fp32` | `true` | `ROUTE_GENERIC_ND_HUGE` 按 32B 列分块切核、防越界 |
| **空张量 / 零尺寸** | `[2,0,8] -> [2,0,4]`；`[4,4] -> [4,0]` | `reflect`, `constant` | `fp32` | `true` | `ROUTE_EMPTY` 安全零写退出 |
| **高维 & MB 级压测** | `[2,3,4,5,12,13] -> [2,3,4,3,8,9]`；`[16,64,132,132] -> [16,64,128,128]` | `reflect`, `edge`, `constant` | `fp32`/`fp16`/`bf16` | `true` | 6D 维度压缩、多核负载均衡、大 Shape 吞吐 |

### 7.2 待人类主控确认的决策点 (Gate 1)
1. **Dtype 扩展至 `DT_BF16`**：骨架 `pad_v3_grad_def.cpp` 仅注册 `DT_FLOAT16` 与 `DT_FLOAT`，但 `pad_v3_grad_tiling.cpp` 预留了 `DT_BF16` 分支且 `reference.py`、官方 `PadV3Grad` 均支持 `DT_BF16`。是否确认在 `pad_v3_grad_def.cpp` 补全 `ge::DT_BF16`？（**推荐：是**；且暂不扩展整型，与官方 `PadV3Grad` 保持一致）。
2. **`paddings` 补充 `.ValueDepend(OPTIONAL)`**：为使自动生成的 `aclnnPadV3GradGetWorkspaceSize` 在 `InferShape` / `Tiling` 阶段可直接获取 Host 侧 `paddings` 数据进行精确形状推导与多路路由，建议在 `pad_v3_grad_def.cpp` 为 `paddings` 添加 `.ValueDepend(OPTIONAL)` 并配合 `.InputsDataDependency({1})` / `.TilingInputsDataDependency({1})`（Kernel 仍保留 `hasHostPaddings==0` 读取 `GM_ADDR paddings` 兜底），是否同意？（**推荐：是**）。
3. **5 种 `mode` 全支持与负 Padding 策略**：是否按 `reference.py` 全量支持 `constant`、`reflect`、`edge`/`replicate`、`symmetric`、`circular` 以及 $f, b > O_d$ 的多周期折叠？对于负 padding（$f < 0 \lor b < 0$），是否统一在 Host 校验拒绝并返回 `GRAPH_FAILED`？（**推荐：全支持 5 种 mode + 多周期折叠，统一拒绝负 padding**）。
4. **FP16 / BF16 的 FP32 累加精度保护**：非 `constant` 累加路径中对 `float16` / `bfloat16` 统一 `Cast` 至 `float32` 累加后再 `Cast` 回原类型写出（`constant` 与零 pad 路径保持原 2B 搬运），是否同意？（**推荐：是**）。
