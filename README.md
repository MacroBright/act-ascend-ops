# 华为 ACT 算子开发大赛 — Ascend 910B3 团队协同调优仓库

本仓库用于团队协同开展华为 ACT 算子大赛第一轮 **10 道 Ascend C 算子** 的性能测试、瓶颈归因与打榜调优（目标硬件：**Ascend 910B3**，软件栈：**CANN 9.0 / 9.1**）。

> **必读入口**：
> - 协作红线、文件修改权限与调优方法论：[AGENTS.md](AGENTS.md)
> - 10 道算子认领状态与官网最高分总榜：[SCOREBOARD.md](SCOREBOARD.md)

---

## 一、 仓库目录结构

```text
act-ascend-ops/
├── AGENTS.md                 # 团队开发规范、7 文件修改边界与调优决策树
├── SCOREBOARD.md             # 全局认领锁定与官网测评得分总榜
├── .gitignore
├── ConcatD/                  # 算子目录（其余 9 个算子结构相同）
│   ├── DESIGN_THOUGHTS.md    # 数学映射、Tiling 设计与架构分析
│   ├── VERIFY_REPORT.md      # 功能、精度与内存安全验收记录
│   ├── TUNING_LOG.md         # 版本演进、官网得分快照与踩坑黑名单
│   └── code/
│       ├── build.sh          # 【冻结】算子编译与测试入口
│       ├── CMakeLists.txt    # 【冻结】
│       ├── op_host/          # ★ 含 3 个可提交文件 (*_def.cpp, *_infershape.cpp, *_tiling.cpp)
│       ├── op_kernel/        # ★ 含 4 个可提交文件 (<op>.cpp, <op>.h, *_tiling_data.h, *_tiling_key.h)
│       ├── examples/         # 【冻结】C++ aclnn 调用示例
│       ├── samples/          # 【冻结】Python 测试样例生成与比对脚本
│       └── tests/            # 【冻结】UT 测试代码
├── ConfusionTransposeD/
├── CtcLossV2/
├── LayerNormV3/
├── MultilabelMarginLoss/
├── PReluGradUpdate/
├── PadV3Grad/
├── QuantUpdateScatter/
├── StridedSliceGrad/
└── SyncBatchNormGatherStats/
```

> **重要红线**：CANNJudge 官网仅接受每个算子 `code/op_host/` 与 `code/op_kernel/` 下的 **7 个核心文件**。严禁修改并提交 `build.sh`、`CMakeLists.txt`、`examples/`、`samples/`、`tests/`。

---

## 二、 快速上手（910B3 编译、测试与 Profiling）

以下操作在已安装 **CANN 9.0.0 / 9.1.0** 且具备 **Ascend 910B3** 设备的环境中执行：

### 1. 加载 CANN 环境与编译运行全量用例
```bash
source /path/to/Ascend/ascend-toolkit/set_env.sh

cd ConcatD/code
bash build.sh -c ascend910b -j8            # 仅编译自定义算子包 (.run)
DEVICE_ID=0 bash build.sh -c ascend910b -j8 -e   # 编译并运行全量功能/精度测试用例
```

### 2. 单独运行内存安全检查（`mssanitizer`）
在已通过 `build.sh -e` 生成 `examples/build/sample` 与 `samples/build` 测试数据后执行：
```bash
cd ConcatD/code
export ASCEND_CUSTOM_OPP_PATH="$PWD/build/packages/vendors/concat_d_custom${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$PWD/build/packages/vendors/concat_d_custom/op_api/lib:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}"

# 检查第 0 号用例（替换最后的 0 为对应 case_idx）
mssanitizer --tool=memcheck -- ./examples/build/sample ./samples/build 0 0
```
*(注意将路径中的 `concat_d_custom` 替换为对应算子的 `<op_snake>_custom` 目录名。)*

### 3. 算子级性能采集（`msprof`）
```bash
# 方式 1：msprof op（推荐，采集 Default / Occupancy / Roofline）
msprof op --output=/tmp/prof_out --warm-up=5 --launch-count=1 \
  --aic-metrics=Default,Occupancy,Roofline \
  ./examples/build/sample ./samples/build 0 0

# 方式 2：若当前 CANN 版本下 msprof op 无有效数据时，使用 PipeUtilization 回退采集
msprof --output=/tmp/prof_out \
  --application="./examples/build/sample ./samples/build 0 0" \
  --aic-metrics=PipeUtilization
```

### 4. 扩充大 Shape / 泛化压测建议
如需新增大 Shape 或极端边界用例压测，请在仓库外（如 `/tmp/bench_<op>/`）编写独立测试程序，链接 `build/packages/vendors/<op>_custom/op_api/lib/libcust_opapi.so` 运行，避免污染仓库内的 `examples/` 与 `samples/`。

---

## 三、 团队协同与防重复试错流程

1. **认领**：先查看 [SCOREBOARD.md](SCOREBOARD.md)，选定空闲算子并填写「当前认领人」，建议新建个人分支开发（如 `perf/<name>-<op>`）。
2. **避坑**：动手前先读对应 `<Op>/TUNING_LOG.md` 的 **「已证伪路线与踩坑黑名单」**，避免重复踩已知负优化或 `TLE/WA` 坑。
3. **调优**：严格单变量改动 7 核心文件 $\rightarrow$ 全量 `-e` 精度回归 + `mssanitizer` 0 报错 $\rightarrow$ `msprof` 同口径对比。
4. **提交与回写**：导出 7 核心文件提交官网测评后，无论涨分、降分还是报错，均将结论补充至 `<Op>/TUNING_LOG.md`，刷新最高分时同步更新 [SCOREBOARD.md](SCOREBOARD.md) 并发起 PR / 合并。
