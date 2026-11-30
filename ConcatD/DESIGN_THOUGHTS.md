# ConcatD 算子前置深度解构与架构设计思考 (DESIGN_THOUGHTS.md)

> **算子名称**：`ConcatD`  
> **所属题库**：华为 ACT 算子开发大赛第一轮  
> **题目要求**：赛题概述
参考昇腾版本内置ConcatD算子的 TBE 实现，在昇腾 NPU 上基于 Ascend C 编程语言实现功能一致的算子, 完成算子设计、开发、测试全流程工作。

功能实现要求：
与原 TBE 算子核心功能完全对齐，支持原算子对应的所有数据类型、数据格式，并且比较方式从二进制比较改为逻辑值比较。
必须实现算子泛化功能，满足各类合法输入场景的计算需求。

测试标准：
需参考内置 TBE 算子自行设计全场景自验证用例，测试阶段将采用泛化数据进行功能、精度、性能全维度验证，所有测试用例执行通过。

精度要求：
算子计算精度需满足 CANN Judge平台对应题目精度默认阈值（float : 1e-4, half : 1e-3, int类型:0）。

问题答疑：
相关技术问题请到对应开源仓提交issue：https://gitcode.com/cann/ops-math/issues 
> **设计担当**：Architect (Claude Code & Antigravity)  
> **审核人**：人类主控 (User)  
> **目标硬件**：香橙派 AIpro 20T (Ascend 310B1, CANN 9.0.0) & 华为官方 Ascend 910 服务器  

---

## 一、算子规格与数据定义 (Spec Analysis)

根据工程骨架 `ConcatD/code/op_host/concat_d_def.cpp` 与官方用例 `samples/case.json`：

### 1. 接口契约
- **输入张量通道**：`input_values`，参数类型为 `DYNAMIC`（动态多输入张量列表，数量记为 $K$）。
- **属性**：`concat_dim`（整型 `Int`，表示沿哪一个维度轴进行拼接）。
- **输出张量通道**：`output_data`，参数类型为 `REQUIRED`（拼接后的单张量输出）。
- **内存排布约束**：注册中声明了 `AutoContiguous()`，即所有输入张量在传入算子核函数前，在全局内存（Global Memory, GM）上均已重排为连续的行优先（Row-Major）排布。
- **支持数据类型**：`DT_FLOAT16`、`DT_FLOAT` (FP32)、`DT_BF16`、`DT_INT8`、`DT_INT32` 等。

---

## 二、严格数学逻辑与内存坐标映射推导 (Mathematical Derivation)

### 2.1 张量几何维度的形式化定义
设输入包含 $K$ 个张量：
$$X^{(0)}, X^{(1)}, \dots, X^{(K-1)}$$
每一个张量的秩（维度数量）均为 $R$。设第 $k$ 个张量（$0 \le k < K$）的形状元组为：
$$\text{Shape}(X^{(k)}) = \left(S_0^{(k)}, S_1^{(k)}, \dots, S_{R-1}^{(k)}\right)$$

设属性指定的拼接轴为 $D \in [-R, R-1]$。
**第一步：负数轴正规化（Normalized Axis）**：
$$d = (D + R) \bmod R, \quad \text{其中 } d \in [0, R-1]$$

**第二步：形状守恒与兼容性定理**：
对于任意非拼接维度 $i \neq d$，所有输入张量的维度必须完全一致：
$$\forall k \in [1, K-1], \quad \forall i \in [0, R-1] \setminus \{d\}, \quad S_i^{(k)} = S_i^{(0)}$$
若存在任意 $i \neq d$ 满足 $S_i^{(k)} \neq S_i^{(0)}$，算子在数学语义上非法，Host 侧校验必须返回 `ge::GRAPH_FAILED`。

**第三步：输出张量形状推导**：
输出张量 $Y$ 的秩仍为 $R$，其各维度尺寸满足：
$$S_i^{out} = \begin{cases} 
S_i^{(0)}, & \text{if } i \neq d \\
\sum_{k=0}^{K-1} S_d^{(k)}, & \text{if } i = d 
\end{cases}$$

---

### 2.2 物理内存排布的“三元组抽象” $(Outer, Len_k, Inner)$

在物理内存（一维连续编址的 Global Memory）中，任何高维张量的拼接都可以**无损降维**为一个三维物理流视图：

```
张量维度划分:
[ 0, ..., d-1 ]      [    d    ]      [ d+1, ..., R-1 ]
   └── Outer ──┘     └── Len_k ─┘      └─── Inner ─────┘
 (外层循环总次数)    (当前张量在轴d长度)   (内层连续搬运块长度)
```

1. **外层循环总批次（Outer Count, $O$）**：
   $$O = \prod_{i=0}^{d-1} S_i^{(0)} \quad (\text{当 } d=0 \text{ 时，} O = 1)$$
2. **内层连续块元素数（Inner Count, $I$）**：
   $$I = \prod_{i=d+1}^{R-1} S_i^{(0)} \quad (\text{当 } d=R-1 \text{ 时，} I = 1)$$
3. **每个输入张量在单次 Outer 循环中的行跨度（Row Width, $W_k$）**：
   $$W_k = S_d^{(k)} \times I \quad (\text{以元素计})$$
4. **输出张量在单次 Outer 循环中的总行跨度（Output Row Width, $W_{out}$）**：
   $$W_{out} = S_d^{out} \times I = \sum_{k=0}^{K-1} W_k$$

---

### 2.3 一维物理内存扁平化寻址公式 (Offset Mapping)

设逻辑坐标为第 $o$ 个外层循环批次（$0 \le o < O$），当前正在处理第 $k$ 个输入张量（$0 \le k < K$），其内部连续偏移为 $j$（$0 \le j < W_k$）。

- **输入张量 $X^{(k)}$ 的一维物理内存偏移量 $\text{Offset}_{in}(o, k, j)$**：
  $$\text{Offset}_{in}(o, k, j) = o \cdot W_k + j$$
- **输出张量 $Y$ 的一维物理内存偏移量 $\text{Offset}_{out}(o, k, j)$**：
  $$\text{Offset}_{out}(o, k, j) = o \cdot W_{out} + \left(\sum_{m=0}^{k-1} W_m\right) + j$$

#### 两大核心特化场景的物理推论：
- **推论 1：$d=0$（最外维拼接，最重要基石）**：
  - $O = 1$，$I = \text{全部元素数} / S_0$。
  - **物理现实**：对于输入 $X^{(k)}$，偏移量就是一段**完全连续的区间**！
  - 输出中 $X^{(0)}$ 完整排布在 $[0, \text{Len}_0)$，紧接着 $X^{(1)}$ 完整排布在 $[\text{Len}_0, \text{Len}_0+\text{Len}_1)$。
  - **硬件收益**：无需任何外层循环，直接退化为对每个输入进行一次大块连续的线性 GM $\rightarrow$ UB $\rightarrow$ GM 搬运！
- **推论 2：$d > 0$（高维切片交叉拼接）**：
  - 必须进行 $O$ 次外层循环迭代，或者通过 Host 规划的步长（Strides）进行多段搬运。

---

## 三、官方权威依据与源码借鉴 (Ground Truth Alignment)

参照本地权威库 [ops-math-master/conversion/concat](file:///home/bright/win_office/Ascend%20workspace/ascend算子库/ops-math-master/conversion/concat) 的生产级实现，官方将 Concat 拆分为三大执行模式：

| 官方执行模式 | 触发判定条件 | 核心实现文件 | 搬运特征 |
| :--- | :--- | :--- | :--- |
| **Pure Copy** | $d=0$ 或 $O=1$ | `one_axis_concat_pure_copy.h` | 每个输入连续写入输出，无外层交叉，直接调用大块流水搬运 |
| **All Align** | $I \times \text{sizeof}(T)$ 是 32 字节倍数 | `one_axis_concat_all_align.h` | 每次内层搬运天然对齐 32 字节，硬件 MTE 跑满峰值带宽 |
| **No Align** | 存在未满 32 字节尾块或非对齐 | `one_axis_concat_no_align_diff_shape.h` | 采用 `DataCopyPad` 或核内局部对齐规整规避硬件错误 |

> **首战启发**：`samples/case.json` 恰好是 $d=0$（输入 0 形状 `[3]`，输入 1 形状 `[5]`）。它属于 **Pure Copy 模式**，但输入 0 为 12 字节，输入 1 为 20 字节，两者均存在**不足 32 字节的尾块**，必须处理好硬件对齐！

---

## 四、异构硬件映射与 Tiling 架构规划 (Hardware Mapping & Budgeting)

### 4.1 目标芯片硬件规格比对
- **香橙派 AIpro 20T (Ascend 310B1)**：
  - NpuArch：**DAV_3002 / dav-m300**（不是 310P 的 DAV_2002）；
  - AI Core / Vector / Cube 核数：**均为 1**（单核三合一）；
  - Unified Buffer 容量：**248 KB**（`ub_size = 253952`），设计文档旧版"192KB"作废；
  - **UB 预算禁止写死**，必须在 Host 侧 `GetCoreMemSize(CoreMemType::UB, ...)` 运行时取值；
- **官方评测机 (Ascend 910B，DAV_2201)**：
  - AI Core 数量：24 ~ 30 个 Core（AIV 口径由 `GetCoreNumAiv()` 获取）；
  - UB 容量：192 KB ~ 256 KB。

### 4.2 内存队列规划与 UB 预算
Kernel 类中定义双缓冲队列：
```cpp
constexpr int32_t BUFFER_NUM = 2; // 开启双缓冲乒乓
TPipe pipe;
TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
```
- 每次搬运需在 UB 中分配 `VECIN` 缓冲块与 `VECOUT` 缓冲块。
- **单次搬运的最大安全字节数（`tileBytes`）**（字节口径，与 dtype 无关）：
  $$\text{tileBytes} = \left\lfloor \frac{\text{UB\_SIZE} - 16\text{KB}}{2 \times \text{BUFFER\_NUM}} \right\rfloor_{32B}, \quad \text{上限 } 64\text{KB}$$
  其中 `UB_SIZE` 必须运行时从 `GetCoreMemSize(CoreMemType::UB, ...)` 取得（310B 实测 248KB，910B 192~256KB）。

### 4.3 32 字节硬件对齐铁律 (32-Byte Alignment)
昇腾 AI Core 的 MTE 引擎（`DataCopy`）强制要求：
1. **源地址与目的地址** 必须按 32 字节对齐；
2. **搬运长度** 必须是 32 字节的整数倍（以 `block` 为单位，1 block = 32 Bytes = 8 个 float32）。

#### 尾块处理策略（针对不足 32 字节的场景）：
- **情况 A：大块数据（$\ge 32$ 字节）**：先按 `FloorAlign(num, 8)` 计算出所有能被 8 整除的连续大块，用硬件全速 `DataCopy` 搬运。
- **情况 B：尾块（$< 32$ 字节，如 case 中的 3 个 float32 = 12B）**：
  - 方案 1：使用带有 `DataCopyExtParams` 的 `DataCopyPad` API，指定硬件填充 padding 搬入 UB，规整后再截断写出；
  - 方案 2：Host Tiling 将连续的多张量拼装计划传给 Kernel，Kernel 统一在 UB 内部完成内存拼板，再将凑齐的完整 32 字节大块一次性写回 GM！

---

## 五、潜在陷阱与防御性规则 (Gotcha & Invariants)

1. **动态输入数量不确定**：
   - 输入张量数量 $K$ 不是固定的 2，可能是 3 或更多。
   - **防御手段**：Host 侧必须通过 `context->GetComputeNodeInfo()->GetDynamicInputSubTensorNum(0)` 动态获取张量总数，严禁写死 `2`。
2. **负数维度属性未正规化**：
   - 用户传入 `concat_dim = -1` 时，若直接去数组中索引会发生越界。
   - **防御手段**：必须严格执行 `if (concat_dim < 0) concat_dim += rank;`。
3. **输出形状设置遗漏**：
   - 若 `InferShape` 未正确将沿轴累加后的结果写入 `context->GetOutputShape(0)`，框架将按错误尺寸分配 GM，直接导致后续 NPU 访问非法地址 Core Dump。

---

## 六、实施任务分解与执行清单 (Step-by-Step Milestones)

- [ ] **Task 1: Python 标杆数据闭环**
  - 阅读 `samples/reference.py` 与 `samples/case.json`，确保输入输出尺寸守恒。
- [ ] **Task 2: Host 侧形状推导 (`concat_d_infershape.cpp`)**
  - 读取动态输入数量与各张量 shape；
  - 正规化 `concat_dim`，校验非拼接维度的形状一致性；
  - 累加计算拼接轴尺寸，写入 `GetOutputShape(0)`。
- [ ] **Task 3: Host 侧切分算法 (`concat_d_tiling.cpp`)**
  - 考虑多核分发（`blockDim`）与单核单次 UB 处理容量（`ubFactor`）；
  - 打包生成 `ConcatDTilingData` 结构体。
- [ ] **Task 4: Kernel 侧硬件双缓冲流水线 (`concat_d.cpp` & `concat_d.h`)**
  - 实例化模板类；
  - 编写 `Init`、`CopyIn`、`Compute`、`CopyOut`、`Process` 完整流水线；
  - 确保 32 字节对齐。
- [ ] **Task 5: 香橙派 310B 真机编译与测试**
  - 运行 `./scripts/opdev test ConcatD`，核验真机运行日志与精度报告。

---

## 七、平台实证与最终 Tiling 契约 (Verified Facts & Final Contract)

> 本节是实施阶段的唯一权威契约。凡与上文冲突，以本节为准。证据来源均已落到本地文件/官方文档，不引用未验证结论。

### 7.1 已实证的平台事实

| # | 事实 | 证据 |
| :--- | :--- | :--- |
| F1 | 310B 是 **DAV_3002 / dav-m300**，UB **248KB**，AI Core / Vector / Cube 各 1 核 | `~/.claude/skills/npu-arch/references/npu-hardware-params.md:21,95-107` |
| F2 | **310B 不支持 `AscendC::ListTensorDesc`**（官方产品支持矩阵标记"Atlas 200I/500 A2 推理产品：不支持"；实现分发文件无 `__NPU_ARCH__==3002` 分支） | `asc-devkit/docs/.../ListTensorDesc.md:14-15`；`asc-devkit/impl/basic_api/kernel_operator_list_tensor_intf_impl.h:25-44` |
| F3 | 官方 `concat_d/op_kernel/arch31` 面向 **Kirin9030/X90**，不是 310B，只能借鉴算法 | `ops-math-master/conversion/concat_d/CMakeLists.txt`（`TILING_DIR arch31 arch31` ↔ `kirin9030 kirinx90`） |
| F4 | 动态输入描述符布局：`u64[0]=ptrOffset`（字节）；第 k 个数据指针 `= *(u64*)(base + ptrOffset + 8k)`；描述符区每项为 `{u32 dim, u32 index, u64 shape[dim]}` | 本工程 `tests/ut/op_kernel/test_concat_d.cpp:79`；`asc-devkit/docs/.../develop_dynamic_input_operator.md` |
| F5 | `DataCopyPad`：GM 侧 stride 单位=**字节**，UB 侧 stride 单位=**32B 块**；UB 起始地址必须 32B 对齐；`blockLen` 可为任意字节；`blockCount ≤ 4095` | `~/.claude/skills/ascendc-api-best-practices/references/api-datacopy.md:166-230,418` |

**F4 推论**：Kernel 侧只需手工读出 `ptrOffset` 与数据指针表，**不依赖 ListTensorDesc**，即可同时适配 310B 与 910B。

### 7.2 字节级统一视图（替代"按 dtype 特化"）

设秩 $R$、正规化轴 $d$、输入数 $K$、元素字节 $E$：

$$
O=\prod_{i<d} S_i,\qquad I=\prod_{i>d} S_i,\qquad W_k = S_d^{(k)}\cdot I\cdot E,\qquad W_{out}=\sum_{k=0}^{K-1}W_k,\qquad T=O\cdot W_{out}
$$

- 输入偏移（`AutoContiguous` 已保证输入连续）：`src_k + o*W_k + j`
- 输出偏移：`out + o*W_out + prefix_k + j`，其中 `prefix_k = Σ_{i<k} W_i`
- 全部以**字节**为单位 ⇒ int8 / int16 / fp16 / bf16 / fp32 / int32 / int64 共用同一份 Kernel 与 tilingKey，无需按 dtype 分支。

### 7.3 任务网格（Host 决策，Kernel 只执行）

- 任务单元 = `(输入 k, 行块 rb, 列块 cb)`，写区间互不相交；
- `rowBlocks = ceil(O / rowsPerBatch)`，`colBlocks_k = ceil(W_k / colChunk)`；
- 任务总数 `taskCount = Σ_k rowBlocks * colBlocks_k`，`blockDim = min(coreNum, taskCount)`；
- Kernel 解码：顺序扫描 K 段（`blocksPerK` 前缀），再 `rb = rem / colBlocks_k`、`cb = rem % colBlocks_k`；
- `rowsPerBatch = clamp(tileBytes / align32(maxW), 1, 4095)`；列块仅在并行度不足时启用；
- 每次 2D 搬运参数：
  - CopyIn：`blockCount=rowsThis, blockLen=chunk, srcStride=W_k-chunk 字节, dstStride=(ubPitch-chunk)/32 块`
  - CopyOut：`blockCount=rowsThis, blockLen=chunk, srcStride=(ubPitch-chunk)/32 块, dstStride=W_out-chunk 字节`

### 7.4 首战必须守住的不变量（Implement 与 Review 的检查表）

1. **I-UB**：任何时刻单队列字节数 `rowsThis * ubPitch ≤ tileBytes`，且 `tileBytes` 由运行时 UB 反推；
2. **I-ADDR**：UB 侧 `AllocTensor` 起始地址天然 32B 对齐；每行 UB pitch 必须 `align32`；
3. **I-COUNT**：`blockCount ≤ 4095`，Host 与 Kernel 双重钳制（官方 arch31 漏钳制，属已知缺陷）；
4. **I-OWN**：核间写区间按任务网格划分，不得出现两个核写同一 32B 块；
5. **I-DESC**：`ptrOffset` 与指针表必须从 GM 描述符读取，严禁假设固定偏移（K、rank 变化时偏移随之变化）；
6. **I-AXIS**：`concat_dim` 先正规化再索引；非拼接维一致性校验失败必须 `GRAPH_FAILED`，不得静默继续。

### 7.5 实施状态

| 任务 | 状态 |
| :--- | :--- |
| Task 1 Python 标杆 | ✅ `samples/reference.py` + `case.json`（`[3]+[5]` fp32） |
| Task 2 InferShape | ✅ `op_host/concat_d_infershape.cpp`（动态 K、负轴正规化、非拼接维校验、拼接维求和） |
| Task 3 Tiling | ✅ `op_host/concat_d_tiling.cpp`（运行时 UB 预算、任务网格、4095 钳制、单 tilingKey=0） |
| Task 4 Kernel | ✅ `op_kernel/concat_d.h`：描述符解析 + 任务网格解码 + 行批切分 + 2D `CopyBlock` 全部实现；310B 编译通过 |
| Task 5 真机 | ✅ 310B 全量 7 用例通过（见 §7.7）；910B 评测机与性能调优待补 |

### 7.6 TilingData 字段顺序（UT 逐 8 字节比对，禁止随意改序）

```
tensorNum, outerCount, outputRowBytes, inputRowBytes[0..31],
rowsPerBatch, rowBlockCount, colChunk, taskCount, tileBytes, blockDim   // 共 41 × int64 = 328B
```

> Host UT `expectTilingData` 按 `to_string<int64_t>` 逐字段展开（`tiling_case_executor.cpp:166-175`），
> 任何字段增删/换序都必须同步 `tests/ut/op_host/test_concat_d_tiling.cpp` 与 kernel UT fixture。

### 7.7 对抗用例矩阵与实测结果

完整 **23 个用例**定义以 `samples/sample.py:CASES` 与 `examples/test_aclnn_concat_d.cpp:Cases()` 为准（两处必须逐项一致）；`examples/run.sh` 逐 case 起独立进程执行。下表列 7 个代表用例：

| # | 用例 | 几何 | dtype | 覆盖点 | 结果 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `d0_1d_fp32` | `[3]+[5]→[8]`, dim=0 | fp32 | d=0、12B/20B 非 32B 尾块、非对齐 GM 写 | ✅ 0/8 |
| 2 | `d1_2d_fp32` | `[2,3]+[2,5]→[2,8]`, dim=1 | fp32 | d>0、2 行 2D 批量搬运 | ✅ 0/16 |
| 3 | `d2_3d_fp32` | `[2,3,4]+[2,3,6]→[2,3,10]`, dim=2 | fp32 | 3D、O=6 行、行宽 16B/24B | ✅ 0/60 |
| 4 | `d1_neg_axis_fp16` | `[4,2]+[4,6]→[4,8]`, dim=-1 | fp16 | 负轴正规化、2 字节 dtype | ✅ 0/32 |
| 5 | `d1_k3_int8` | `[2,4]+[2,6]+[2,8]→[2,18]`, dim=1 | int8 | **K=3**、1 字节 dtype、4/6/8B 极短行 | ✅ 0/36 |
| 6 | `d1_int64` | `[3,7]+[3,9]→[3,16]`, dim=1 | int64 | 8 字节 dtype、56B/72B 行 | ✅ 0/48 |
| 7 | `d0_large_fp32` | `[4096]+[8192]→[12288]`, dim=0 | fp32 | 大块连续搬运（48KB） | ✅ 0/12288 |

其余覆盖：**K=1**（`k1_fp32`）、**K=4**（`d0_k4_fp32`）、**零尺寸维**（`d0_empty_axis_fp32` / `d1_empty_row_fp32` / `d1_zero_outer_fp32`）、**rank=4/8**（`d3_rank4_fp32` / `d7_rank8_fp32`）、**其余 7 种 dtype**（bf16 / int16 / int32 / uint8 / uint16 / uint32 / uint64）以及 **MB 级稳态压测点**（`8MB_d0_fp32` / `16MB_d1_fp32`）。全部 `mismatched=0`，910B3 **23/23 `PASSED`**。

**判定口径**：`samples/sample.py verify` 逐 case **逻辑值比对**——整型精确相等；float 按 `rtol=atol=1e-4`、half/bf16 按 `1e-3`（与赛题阈值一致）。

> 工程 Gotcha：ACL 的 `aclCreateTensor/TensorList` 描述符缓冲在**同一进程内累计创建多个 case** 后会失效（实测第 5 个 case 的首输入 shape 被写成第 3 个输入 shape），因此 `examples/run.sh` 改为**每个 case 一个独立进程**；单 case 进程内 K≤4 稳定。

### 7.8 赛题合规对照（ACT ConcatD）

| 赛题要求 | 本实现 | 证据 |
| :--- | :--- | :--- |
| 与内置 TBE ConcatD 核心功能一致 | 沿 `concat_dim` 拼接；`AutoContiguous`；任意 rank/dim | 23 用例全绿 |
| 支持原算子全部数据类型 | **11/11**：fp16/fp32/bf16/int8/int16/int32/int64/uint8/uint16/uint32/uint64 | dtype 专项用例 |
| 支持原算子全部数据格式 | **ND**（官方 `concat_d_def.cpp` 非 Kirin 配置亦仅 ND） | 与官方 def 对齐 |
| 算子泛化 | K=1/2/3/4；rank=1/2/3/4/8；负轴；零尺寸维；4KB~16MB 张量 | `sample.py:CASES` |
| 逻辑值比较（非二进制） | 整型精确相等；float `1e-4`；half/bf16 `1e-3` | `sample.py verify` |
| 精度阈值 | 逐字节一致，**23/23 用例 mismatched=0** | 910B3 真机 `PASSED` |
| 性能维度 | 310B 单核可用（任务网格 + 双缓冲）；**910B 评测机性能未验证** | 待 TASK-010 |
| 代码位置 | 本地 `ConcatD/` 为权威源码 | 交付校验 |

> 说明：本项目 `op_host/concat_d_def.cpp` 采用赛题脚手架给定的 `concat_dim` 单属性契约（官方开源 def 另有可选 `N` 属性）；aclnn 接口由该 def 自动生成，与赛题脚手架保持一致。
