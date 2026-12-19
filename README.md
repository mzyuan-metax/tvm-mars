# tvm-mars

## 概述

**Apache TVM** 是端到端的张量 IR/DSL 深度学习编译栈：以统一 IR 连接模型编译、算子生成与运行时部署。本仓是 TVM 的 **Mars HTHPCC（hpcc）源码移植版**：提供 `hpcc` 目标后端（TIR/s_tir → hpcc 源码 codegen → `htcc` 设备编译 → 设备二进制 → `hc_runtime` 启动），使 TVM 能在 Mars GPU 上编译与运行，并已完成真卡功能验证。

> 上游源：[apache/tvm](https://github.com/apache/tvm)（Apache-2.0）。
> **Mars 版本**：`tvm0.27.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- `hpcc` 目标后端：`tvm.target.Target("hpcc")`，架构经 `hpccinfo` 自动探测；
- 设备 API：`tvm.device("hpcc")` 经独立运行库 `libtvm_runtime_hpcc.so` 注册（`USE_HPCC=ON` 时构建）；
- TIR/s_tir codegen、kernel launch、tile 原语与 WMMA/MMA tensorize（bf16 全路径）；
- 运行时设备查询走 hc_runtime API；TVM 本体不依赖 torch。

**不支持 / 已知限制**：
- fp16 MMA/WMMA tensorize 路径存在已知问题（发射路径 half 定义未置位，共 8 项后端测试受影响；bf16 全部路径与非 tensorize 的 fp16 路径不受影响，修复列为后续项，细节见 AGENTS.md）；
- 漏开 `USE_HPCC` 时设备 API 不可用（`tvm.device("hpcc")` 报错）。

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.27.0 | 当前线：hpcc 后端（目标解析/设备 API/codegen/launch/tile/WMMA） |
| `0.18` | 0.18 | 历史版本线 |

## 编译

前置条件：Linux x86_64 + gcc ≥ 9（C++17）+ CMake ≥ 3.18 + Ninja + Python（含开发头文件）+ cython + HPCC SDK；`USE_HPCC` 构建仅需 `3rdparty/tvm-ffi` 子模块。

```bash
git submodule update --init --recursive --depth 1 3rdparty/tvm-ffi
cmake -S . -B build -G Ninja -DUSE_HPCC=ON
cmake --build build -j$(nproc)
cd python && SETUPTOOLS_SCM_PRETEND_VERSION=<version> pip wheel . --no-deps --no-build-isolation -w dist
```

完整构建环境、依赖与实机注意事项（含版本号派生机制）见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
python -c "import tvm; d=tvm.device('hpcc',0); print(d.exist, d.max_threads_per_block)"
python -m pytest tests/python/contrib/test_htcc_arch.py \
  tests/python/tirx/test_hpcc_launch.py \
  tests/python/tirx/codegen/test_codegen_hpcc.py \
  tests/python/tirx/tile/hpcc/ \
  tests/python/s_tir/test_hpcc_wmma_bf16.py -q
```

测试条件：Mars GPU 真卡；`htcc` 须在 PATH 上、`LD_LIBRARY_PATH` 须含 SDK 运行库与 MPI 库路径（见 AGENTS.md）。hpcc 后端套件（目标解析、设备 API、codegen、launch、tile、WMMA）通过（逐项实测数据与 fp16 tensorize 已知项见 [AGENTS.md](AGENTS.md)）。

## 运行

- 使用形态：以 TVM 程序在 hpcc 目标上编译运行——`tvm.target.Target("hpcc")` 编译 TIR/s_tir kernel，`tvm.device("hpcc")` 表示设备；设备查询与后端测试入口见「验证」节。
- 编译器与语言参考：见上游 TVM 文档（tvm.apache.org/docs）。
- 算子性能：未开展专项基准（如实标注）。

## Release 情况

各版本以 tag 发布（源码发布，不附预编译 wheel）；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0）；若对您的研究有帮助，请引用原始工作（引用信息见上游仓库）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
