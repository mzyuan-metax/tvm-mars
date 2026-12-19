# tvm-mars

## 概述

**Apache TVM**（端到端张量 IR/DSL 深度学习编译栈）的 **Mars HTHPCC（hpcc）源码移植版**：
提供第一方 `hpcc` 目标后端，保持 TVM 算法与接口，完成到 hpcc 工具链（`htcc` 编译器 +
`cu-bridge` CUDA 兼容层）的适配，并已在真实 Mars GPU 上完成编译与功能验证。本分支为对应版本线存档。

> 上游源：[apache/tvm](https://github.com/apache/tvm)（Apache-2.0）。
> **Mars 版本**：`tvm0.18.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 第一方 `hpcc` 目标后端：TIR / Relay / TE → hpcc 源码 codegen → `htcc` 设备编译 → 设备二进制
- 设备 API 与模块加载（`src/runtime/hpcc/`，基于 `hc_runtime`）
- 设备编译入口（`src/target/opt/build_hpcc_on.cc`，hcrtc 运行时编译 API）
- WMMA 风格张量内建（`python/tvm/tir/tensor_intrin/hpcc.py`）
- `htcc` 编译器包装与 `hpccinfo` 架构探测（`python/tvm/contrib/htcc.py`）
- 目标架构与设备属性探测端到端可用（细节见 [AGENTS.md](AGENTS.md)）

**不支持 / 已知限制**：
- `USE_HPCC` 构建仅需 4 个子模块（dmlc-core / dlpack / rang / libbacktrace）；
  其他后端依赖（cutlass / flashinfer 等）不构建
- TVM 本体不依赖 torch；功能验证仅需 numpy / psutil
- 实机环境变量（SDK 路径 / `htcc` 入 PATH / libmpi）与验证细节见 [AGENTS.md](AGENTS.md)

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.27.0 | 当前版本线；见主分支 README 与 AGENTS.md |
| `0.18` | 0.18.0 | 版本线存档：hpcc 目标后端；自写 kernel（vadd / matmul / rowsum）真卡验证 |

## 编译

前置条件：Linux x86_64 与基础 C++/Python 构建工具链（编译器 / CMake / Ninja）；
Mars HTHPCC SDK（`htcc`）。具体版本要求与完整环境变量见 [AGENTS.md](AGENTS.md)。

```bash
git submodule update --init --depth 1 \
    3rdparty/dmlc-core 3rdparty/dlpack 3rdparty/rang 3rdparty/libbacktrace

cmake -S . -B build -G Ninja -DUSE_HPCC=ON -DUSE_LLVM=OFF
cmake --build build -j$(nproc)

cd python && pip install .        # 或：python -m build
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

Mars GPU 真卡验证通过：自写 kernel（向量加法 fp32 / fp16、matmul、row-sum 归约）经
`hpcc` 目标编译并在设备上执行，与参考实现一致；目标解析与设备属性探测端到端正常。
测试方法与逐项数据见 [AGENTS.md](AGENTS.md)。

## 运行

```python
import tvm

tgt = tvm.target.Target("hpcc")   # TVM 程序在 hpcc 目标上编译运行
```

- Demo 案例：手写 TE 向量加法 kernel 经 `hpcc` 目标编译执行（完整脚本见 [AGENTS.md](AGENTS.md)）
- 模型 / 算子性能：TVM 为编译栈，无固定模型清单；验证 kernel 见 [AGENTS.md](AGENTS.md)
- 语言与编译器参考：上游 TVM 文档 — https://tvm.apache.org/docs/

## Release 情况

该版本线以 tag 发布（源码发布，不附预编译 wheel）；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0）；若对您的研究有帮助，请引用原始工作（引用信息见上游仓库）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
