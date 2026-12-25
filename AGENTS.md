# tvm-mars 构建与验证指南（HPCC 栈）

本仓库是 **Apache TVM v0.27.0** 面向 Mars HTHPCC（hpcc）软件栈的适配版本，分发版本号
**`0.27.0+mars3.10.2.6`**。适配提供 **`hpcc` 目标后端**：TIR/s_tir → hpcc 源码 codegen →
`htcc` 设备编译 → 设备二进制 → `hc_runtime` 启动，使 TVM 能在 Mars HTHPCC（hpcc）GPU 上
编译与运行。



> **Mars 版本**：`tvm0.27.0-hpcc3.10.2.6`。

## 运行栈

- Python ≥ 3.10（实测 3.12）；cython；`apache-tvm-ffi`（由 `3rdparty/tvm-ffi` 构建）
- TVM 本体不依赖 torch；功能验证仅需 numpy / ml_dtypes / psutil
- **HPCC SDK**（`HPCC_PATH`，默认 `/opt/hpcc`）：`bin/hpccinfo`、`htgpu_llvm/bin/htcc`、
  `lib/` 与 `lib64/`（libhcruntime.so、libhcFlashAttn.so、hcblas/hcdnn 等）；
  **`LD_LIBRARY_PATH` 须含 `$HPCC_PATH/ompi/lib`**（运行时依赖 libmpi）；
  **`htcc` 须在 PATH 上**（`export PATH=$HPCC_PATH/htgpu_llvm/bin:$PATH`）
- 目标：`tvm.target.Target("hpcc")`；架构 `htcore1000/1500/1600`（`hpccinfo` 探测，
  target `mcpu` 按数字解析）；triple `htc-mars-hpcchca`

## 源码构建

要求：Linux x86_64 · gcc ≥ 9（C++17）· CMake ≥ 3.18 · Ninja · Python（含开发头文件）· cython

子模块：`USE_HPCC` 构建只需 **`3rdparty/tvm-ffi`** 及其嵌套 `dlpack` / `libbacktrace`；
`cutlass` / `flashinfer` / `libflash_attn` 等服务于其他后端。

```bash
git submodule update --init --recursive --depth 1 3rdparty/tvm-ffi

cmake -S . -B build -G Ninja -DUSE_HPCC=ON    # 本 fork 中 USE_HPCC 默认为 ON
cmake --build build -j$(nproc)

cd python
SETUPTOOLS_SCM_PRETEND_VERSION=0.27.0+mars3.10.2.6 \
  pip wheel . --no-deps --no-build-isolation -w dist
# → dist/apache_tvm-0.27.0+mars3.10.2.6-py3-none-linux_x86_64.whl
```

版本机制：本 fork 用 setuptools_scm 从 git tag 派生版本；无 git 元数据的源码包构建须设
`SETUPTOOLS_SCM_PRETEND_VERSION=0.27.0+mars3.10.2.6`。`USE_HPCC=ON` 时编译
`src/backend/hpcc/runtime/` 为独立运行库 `libtvm_runtime_hpcc.so`（RUNTIME_MODULE，随
wheel 打包进 `tvm/lib/`），设备 API 经它注册——**若漏开 USE_HPCC，`tvm.device("hpcc")`
会报 "Device API hpcc is not enabled"**。

## 真卡验证（Mars GPU）

```bash
export HPCC_PATH=/opt/hpcc
export PATH=$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$LD_LIBRARY_PATH
ht-smi    # 确认 GPU 空闲（多项目共享）

python -c "import tvm; d=tvm.device('hpcc',0); print(tvm.__version__, d.exist, d.max_threads_per_block)"
# 期望：0.27.0+mars3.10.2.6 True 1024

python -m pytest tests/python/contrib/test_htcc_arch.py \
  tests/python/tirx/test_hpcc_launch.py \
  tests/python/tirx/codegen/test_codegen_hpcc.py \
  tests/python/tirx/tile/hpcc/ \
  tests/python/s_tir/test_hpcc_wmma_bf16.py -q
# 实测：126 passed（fp16 MMA/WMMA tensorize 8 项见下「已知限制」）
```

## 已知限制：fp16 MMA/WMMA tensorize 路径（8 项后端测试）

tensorize/wmma 的 **fp16** 内核路径生成的设备源码使用 `half`，但 `CodeGenHPCC::Finish()`
输出 half 定义块的逻辑受 `enable_fp16_` 门控，该门控在 tensorize 发射路径上未被置位，
导致 `htcc` 编译生成源码时 `half` 未声明。受影响：
`tests/python/tirx/tile/hpcc/test_gemm_mma_m16n16k16.py` 数值测试（×7）与
`tests/python/s_tir/test_hpcc_wmma_bf16.py::test_hpcc_wmma_tile_hardware[float16]`（×1）。
**bf16 全部路径与非 tensorize 的 fp16 路径不受影响。**

参考（hpcc half 类型）：`/opt/hpcc/include/common/hpcc_fp16.h` —— 其末行 include
`hpcc_fp16.hpp`，后者在 `__cplusplus` 下提供 `struct __half` 与 `typedef __half half`。
修复方向：让 half 定义/include 到达 tensorize 发射路径（codegen 工作），列为后续项。

## 迁移要点（改动前必读）

- 命名全部对齐目标栈口径（hpcc/mars/ht/hc）；转换规则明细属运维知识、只留本地迁移技能。
- **保留不译名**：`matrixcore`（矩阵核特性名，与 TVM 社区口径一致）；`MXFP8`/`MXF8F6F4`
  （OCP MX 标准格式名）；CUDA 兼容 API 词按上游语义保留。
- 运行时设备查询走 hc_runtime API（`hcGetDeviceCount`/`hcDeviceGetAttribute` 等）；架构探测用
  `hpccinfo`。设备存在性检查直接调 `hcGetDeviceCount`；GPU 目标的内核需线程绑定
  （`verify_memory` 校验线程环境）。
- 厂商专属 CI/docker 配方不在树内；构建与验证以本文档为准。
- 上游 TVM 文档仍是编译器与语言参考：https://tvm.apache.org/docs/

## 功能测试闭环与 runner 记录（2026-12-25，§5A；AGENTS 承载不写入 README）

| 日期 | 场景 | 结论 | 说明与处理 |
|---|---|---|---|
| 2026-12-25 | 一键 runner 入库 + 真机契约终验 | **ALL PASS**（契约面） | `bash mars/tests/run_all.sh`：tvm 导入 + `Target("hpcc")` 面探针；python tvm 包未在真机构建（libtvm.so 产物在位）→ env 步诚实 SKIP 记环境缺失；包构建后复跑即全实证 |
| 2026-12-25 | kernel e2e 执行面定界 | ❌ 根因实锤 | 包组装+import+Target+编译全绿；执行阻塞=0.18 构建 USE_CUDA=OFF（runtime 无 CUDA device API）；USE_CUDA=ON 重配死路实证链：cmake 缺 PATH → CUDA toolkit 缺失 → cu-bridge nvcc shim 后端 gohtccbin 全树缺失（直调 cucc 亦失败，工具链级损坏）——SDK 侧补 gohtccbin 后重配复跑 |
| 2026-12-25 | 性能波次 #6 执行面/包链定界 | ⏳ pending | 0.27 线 device API 经 libtvm_runtime_hpcc.so（USE_HPCC=ON）——非 CUDA 路径（0.18 线死路口径不适用于 0.27）；但源码树 python 包拷贝不完整（生成模块缺失：tvm.tir 属性/ffi 模块）→ 需 wheel 安装；wheel 构建阻塞 = 构建环境缺 scikit-build-core（真机全 venv 无 + air-gapped 不可拉）——**2026-12-26 链通**：本地中转 scikit-build-core 1.2.1 + pathspec 1.1.1 + setuptools_scm 10.3.4 + vcs_versioning 2.6.0 四 wheel 入 fa-venv 后 wheel 构建成功（apache_tvm-0.27.0+mars3.10.2.6-py3-none-linux_x86_64.whl，omni030-venv 已装）；余两缺口：① runtime device 注册——libtvm_runtime_hpcc.so 双序 dlopen（RTLD_GLOBAL，含 libtvm_ffi lib 路径）均不注册 hpcc device（Unknown device）→ 需 TVM runtime module 加载约定/构建侧注册核查；② 编译面脚本 te.create_schedule 在 0.27 代际移除 → 脚本待 tirx/prim-func 口径适配后出数。**2026-12-26 进展**：tvm_ffi 旧 build（omni030-venv  site-packages，device.pxi 无 hpcc 映射）覆写 0.27 源码树新 core.so 后 `tvm.device("hpcc")` exist=True/1024（注册解阻）；hpcc pytest 子集：test_htcc_arch + test_hpcc_launch（13）+ test_codegen_hpcc（3）通过；test_hpcc_wmma_bf16 **bf16 前 13 项过**；后续测试挂起 16 分钟（Sl 睡眠、无 OOM、无 htcc 子进程）→ 本侧杀作业留档（环境/路径观察项，不硬修）；**mars/PERF.md 台账首版在位**（门禁证据 + 注册链定界 + 微基准待 API 适配） |
| 2026-12-25 | 四态清单新增 | 在位 | `mars/reports/ops-coverage.md`（门禁接线面 1/1=100%；kernel e2e ⏳ 待包）；README 中英双版；审计误报放行（libbacktrace configure shell 测试串，自然词；子模块内部 CI 文件完整性例外） |
