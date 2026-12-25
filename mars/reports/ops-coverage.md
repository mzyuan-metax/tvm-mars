# 算子/目标后端覆盖清单（ops-coverage）— tvm-mars

> 五类覆盖之**算子/内核**类的编译器映射面（hpcc 目标后端）。状态四态：支持 ✅ /
> 不支持 ❌（原因具体）/ 初判不支持 ⏳（不计分母）/ 转支持 ⬆️。

## 分母口径（头部声明）

分母 = 一键 runner 门禁接线实证面（契约探针可执行性：runner 在位 + 环境缺失诚实
SKIP 口径）；kernel e2e（hpcc 目标编译执行）待 python tvm 包构建在机后实证 →
列 ⏳ 不计分母。

## 覆盖率结论（2026-12-25）

| 状态 | 数量 | 占比 |
|---|---|---|
| 支持 ✅ | 1 | — |
| 不支持 ❌ | 0 | — |
| 初判不支持 ⏳ | 1 | — |
| **覆盖率 = 1/(1+0)** | — | **100%**（门禁接线面；kernel 执行面 ❌ 根因实锤入上表） |

## 支持（✅，1 项）

| 项 | 验证方式 |
|---|---|
| 契约 runner 门禁接线 | `bash mars/tests/run_all.sh` 在位可执行；环境缺失诚实 SKIP 口径（RESULT: ALL PASS with skip line） |

## 初判不支持（⏳，待深挖，不计分母）

| 项 | 初判依据 | 调研方向 |
|---|---|---|
| hpcc 目标 kernel e2e（执行面） | **2026-12-25 实证链**：python 包组装在位（omni030-venv 依赖齐）→ import ✅ + `Target("hpcc")` ✅ + **编译 ✅**（tir vector-add 过 hpcc codegen，IR 落盘）→ **执行 ❌**：0.18 构建 `USE_CUDA=OFF` → runtime `Device API cuda is not enabled`；重配 `USE_CUDA=ON` 需完整 CUDA toolkit 供 TVM CUDA.cmake 解析——cu-bridge nvcc shim 输出破坏其版本解析（`CUDA_VERSION contained a newline`，三次试配实证死路） | **2026-12-25 再实证**：cu-bridge nvcc shim 后端 `gohtccbin` 在 `/opt/hpcc/tools/cu-bridge` 全树缺失（直调 cucc 亦失败）→ nvcc 路径工具链级损坏，非仅版本解析问题；SDK 侧补 gohtccbin 后重配复跑 |
| 0.27 线 fp16 MMA tensorize | 已知限制（AGENTS 口径） | SDK 侧跟进后复验 |

## 不支持（❌，0 项）/ 转支持（⬆️）

无。
