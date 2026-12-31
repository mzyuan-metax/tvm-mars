# PROMPT — tvm-mars 完整提示词

> 结构化任务文档（非技能）：覆盖环境检测、源码获取、编译、安装、验证与
> 功能测试的完整可复制提示词与约束。README「提示词」节为精简入口，本文件为完整版。

## 任务提示词（可复制）

```text
你在 Mars HTHPCC 真机环境维护 tvm-mars（Apache TVM 的 hpcc 移植版）。
遵守仓库 AGENTS.md 的构建与验证约定。完成：

1. 环境检测：确认 HPCC SDK（/opt/hpcc：bin/hpccinfo、htgpu_llvm/bin/htcc）、
   Python ≥ 3.10、gcc ≥ 9（C++17）、CMake ≥ 3.18、Ninja、cython。
2. 获取源码：git clone https://github.com/mzyuan-metax/tvm-mars.git
   并初始化子模块（USE_HPCC 构建仅需 tvm-ffi 及其嵌套 dlpack/libbacktrace）：
   git submodule update --init --recursive --depth 1 3rdparty/tvm-ffi
3. 编译（htcc 须在 PATH 上）：
   export HPCC_PATH=/opt/hpcc
   export PATH=$HPCC_PATH/htgpu_llvm/bin:$PATH
   cmake -S . -B build -G Ninja -DUSE_HPCC=ON
   cmake --build build -j$(nproc)
4. 安装（无 git 元数据的源码树必须显式设置版本）：
   cd python
   SETUPTOOLS_SCM_PRETEND_VERSION=0.27.0+mars3.10.2.6 \
     pip wheel . --no-deps --no-build-isolation -w dist
   pip install dist/apache_tvm-*.whl
5. 验证（Mars GPU 真卡；LD_LIBRARY_PATH 须含 $HPCC_PATH/ompi/lib）：
   python -c "import tvm; d=tvm.device('hpcc',0); print(tvm.__version__, d.exist, d.max_threads_per_block)"
   预期：0.27.0+mars3.10.2.6 True 1024。
6. 功能测试：hpcc 后端 pytest 套件（test_htcc_arch / test_hpcc_launch /
   test_codegen_hpcc / tile/hpcc / test_hpcc_wmma_bf16，命令见 AGENTS.md）；
   契约探针一键：bash mars/tests/run_all.sh。
7. 测试结束释放 GPU：ht-smi Process 段无本任务进程。
```

## 约束

- **USE_HPCC 门禁**：漏开 USE_HPCC 时 `tvm.device("hpcc")` 报
  "Device API hpcc is not enabled"——设备 API 经 `libtvm_runtime_hpcc.so`
  注册（`USE_HPCC=ON` 时编译 `src/backend/hpcc/runtime/`）。
- **已知限制**：fp16 MMA/WMMA tensorize 路径 `half` 未声明（8 项后端测试受
  影响；bf16 全路径与非 tensorize fp16 路径不受影响）——修复列为后续项
  （AGENTS.md「已知限制」）。
- **htcc 须在 PATH**：compile_hpcc 按裸命令调用 htcc；`LD_LIBRARY_PATH` 须含
  `$HPCC_PATH/ompi/lib`（运行时依赖 libmpi）。
- **GPU 纪律**：多项目共享真机——测试前 `ht-smi` 查空闲，测试后复核 Process
  段无残留；禁止 `pkill -f`。
- **提交规范**：Conventional Commits、无版本号/厂商标识/GPU 型号；
  构建产物不入库。
