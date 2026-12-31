# tvm-mars

[English](README.md)

## 1. 概述

**Apache TVM** 是端到端的张量 IR/DSL 深度学习编译栈：以统一 IR 连接模型编译、算子生成与运行时部署。本仓是 TVM 的 **Mars HTHPCC（hpcc）源码移植版**：

1. 一等 `hpcc` 目标后端：TIR/s_tir → hpcc 源码 codegen → `htcc` 设备编译 → 设备二进制 → `hc_runtime` 启动。
2. 设备 API 经独立运行库 `libtvm_runtime_hpcc.so` 注册（`USE_HPCC=ON` 构建）。
3. 已在真实 Mars GPU 上完成功能验证。

> 上游源：[apache/tvm](https://github.com/apache/tvm)（Apache-2.0）。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.27.0 | 当前线：hpcc 后端（目标解析/设备 API/codegen/launch/tile/WMMA） |
| `0.18` | 0.18.0 | 历史版本线 |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记上游版本。

## 2. 特性

**支持**：

1. `hpcc` 目标后端：`tvm.target.Target("hpcc")`，架构经 `hpccinfo` 自动探测。
2. 设备 API：`tvm.device("hpcc")` 经独立运行库 `libtvm_runtime_hpcc.so` 注册（`USE_HPCC=ON` 时构建）。
3. TIR/s_tir codegen、kernel launch、tile 原语与 WMMA/MMA tensorize（bf16 全路径）。
4. 运行时设备查询走 hc_runtime API；TVM 本体不依赖 torch。

**不支持 / 已知限制**：

1. fp16 MMA/WMMA tensorize 路径：tensorize 发射路径未置位 `half` 定义块（共 8 项后端测试受影响；bf16 全部路径与非 tensorize 的 fp16 路径不受影响，修复列为后续项，细节见 [AGENTS.md](AGENTS.md)）。
2. 漏开 `USE_HPCC` 时设备 API 不可用（`tvm.device("hpcc")` 报 "Device API hpcc is not enabled"）。

## 3. 功能

1. 以 TVM 程序（TIR/s_tir kernel）面向 `hpcc` 目标编译。
2. Mars GPU 设备表示与查询（`tvm.device("hpcc")`）。
3. 设备二进制经 `hc_runtime` 启动。
4. 编译器与语言参考：上游 TVM 文档（tvm.apache.org/docs）。

**测试覆盖**（五类覆盖、项目有什么测什么——只列涉及类别）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子（目标后端） | 1/1 = 100%（门禁接线面；kernel e2e 项以 wmma 硬件套件证据关闭，见 AGENTS.md） | [ops-coverage.md](mars/reports/ops-coverage.md) |

> hpcc 后端 pytest 套件（目标解析、设备 API、codegen、launch、tile、WMMA）：
> 126 passed；fp16 tensorize 8 项为上列已知限制（逐项数据见
> [AGENTS.md](AGENTS.md)）。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机环境安装并验证 tvm-mars，按序执行、每步报告结果、失败即止：
1. 检测运行环境：HPCC SDK（hpccinfo / htcc 在 PATH）、Python ≥ 3.10、CMake、Ninja、cython；
2. 获取源码：git clone https://github.com/mzyuan-metax/tvm-mars.git &&
   git submodule update --init --recursive --depth 1 3rdparty/tvm-ffi；
3. 编译：cmake -S . -B build -G Ninja -DUSE_HPCC=ON && cmake --build build -j$(nproc)；
4. 安装：cd python && SETUPTOOLS_SCM_PRETEND_VERSION=<version> pip wheel .
   --no-deps --no-build-isolation -w dist && pip install dist/apache_tvm-*.whl；
5. 运行 Demo 并验证：python -c "import tvm; d=tvm.device('hpcc',0); print(d.exist, d.max_threads_per_block)"
   与 hpcc 后端 pytest 套件（命令见 AGENTS.md）。
```

## 5. 编译

```bash
git submodule update --init --recursive --depth 1 3rdparty/tvm-ffi
cmake -S . -B build -G Ninja -DUSE_HPCC=ON
cmake --build build -j$(nproc)
cd python
SETUPTOOLS_SCM_PRETEND_VERSION=<version> pip wheel . --no-deps --no-build-isolation -w dist
```

> 完整构建环境、依赖与实机注意事项（含版本号派生机制）见
> [AGENTS.md](AGENTS.md)；依赖见第 8 节。

## 6. 验证

```bash
python -c "import tvm; d=tvm.device('hpcc',0); print(tvm.__version__, d.exist, d.max_threads_per_block)"
python -m pytest tests/python/contrib/test_htcc_arch.py \
  tests/python/tirx/test_hpcc_launch.py \
  tests/python/tirx/codegen/test_codegen_hpcc.py \
  tests/python/tirx/tile/hpcc/ \
  tests/python/s_tir/test_hpcc_wmma_bf16.py -q
```

> 测试条件（Mars GPU 真卡；`htcc` 须在 PATH 上；`LD_LIBRARY_PATH` 须含 SDK
> 运行库与 MPI 库路径）与逐项数据见 [AGENTS.md](AGENTS.md)；覆盖清单见
> [mars/reports/](mars/reports/)。

## 7. 运行（Demo）

```bash
python -c "import tvm; print(tvm.target.Target('hpcc')); print(tvm.device('hpcc', 0).exist)"
```

1. 使用形态：以 TVM 程序面向 `hpcc` 目标编译 TIR/s_tir kernel、经
   `tvm.device("hpcc")` 启动——kernel 级端到端示例即第 6 节的 hpcc 后端测试。
2. 编译器与语言参考：上游 TVM 文档（tvm.apache.org/docs）。
3. 暂无独立 Demo 样例（如实标注）；算子性能未开展专项基准——当前状态见
   [mars/PERF.md](mars/PERF.md) 台账。

## 8. Requirements

1. **硬件**：Mars GPU。
2. **软件门槛**：HTHPCC SDK ≥ 3.10.2.6（最低版本约束；确切构建版本见
   [AGENTS.md](AGENTS.md)）；驱动就绪；Python ≥ 3.10（实测 3.12）。
3. **关键依赖**：

| 依赖 | 版本 | 说明 |
|---|---|---|
| cython | — | python FFI 扩展构建 |
| apache-tvm-ffi | 由 `3rdparty/tvm-ffi` 子模块构建 | FFI 层（上游子模块） |
| numpy / ml_dtypes / psutil | — | 功能测试所需 |

> 依赖明细与运行栈见 [AGENTS.md](AGENTS.md)（仓内单一事实源）。

## 9. Release 情况

1. 各版本以 tag 发布（源码发布，不附预编译 wheel）；见
   [Releases](../../releases) 页。
2. 许可与引用：见 [LICENSE](LICENSE)（Apache-2.0）；若对您的研究有帮助，请引用
   原始工作（引用信息见上游仓库）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
