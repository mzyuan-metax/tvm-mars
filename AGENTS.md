# tvm-mars 构建与验证指南（HPCC 栈）

本仓库是 **Apache TVM v0.18.0** 面向 Mars HTHPCC（hpcc）软件栈的适配版本，
分发版本号 **`0.18.0+mars3.10.2.6`**。适配提供 **`hpcc` 目标后端**：
TIR → hpcc 源码 codegen → `htcc` 设备编译 → 设备二进制 → `hc_runtime` 启动，
使 TVM 能在 Mars HTHPCC（hpcc）GPU 上编译与运行。

> **Mars 版本**：`tvm0.18.0-hpcc3.10.2.6`。

## 运行栈

- Python ≥ 3.8（实测 3.12）；cython（python FFI 扩展构建）
- TVM 本体不依赖 torch；功能验证仅需 numpy/psutil
- **HPCC SDK**（`HPCC_PATH`，默认 `/opt/hpcc`）：`bin/hpccinfo`、`htgpu_llvm/bin/htcc`、
  `lib/`（libhcruntime.so、libhcFlashAttn.so 等）与 `lib64/`；
  **`LD_LIBRARY_PATH` 须含 `$HPCC_PATH/ompi/lib`**（运行时依赖 libmpi）；
  **`htcc` 须在 PATH 上**（`compile_hpcc` 按裸命令调用；`export PATH=$HPCC_PATH/htgpu_llvm/bin:$PATH`）
- 目标：`tvm.target.Target("hpcc")`；架构 `htcore1000/1500/1600`（`hpccinfo` 探测，
  target `mcpu` 按数字解析）；triple `htc-mars-hpcchca`

## 源码构建

要求：Linux x86_64 · gcc ≥ 9（C++17）· CMake ≥ 3.18 · Ninja · Python（含开发头文件）

子模块：核心构建仅需 4 个——`dmlc-core`、`dlpack`、`rang`、`libbacktrace`；
`cutlass`/`flashinfer`/`libflash_attn`/`vta-hw` 等服务于 cuda 等其他后端，
`USE_HPCC` 构建不需要。

```bash
git submodule update --init --depth 1 \
  3rdparty/dmlc-core 3rdparty/dlpack 3rdparty/rang 3rdparty/libbacktrace

cmake -S . -B build -G Ninja -DUSE_HPCC=ON -DUSE_LLVM=OFF
# USE_HPCC：ON=自动探测 / OFF / 指定 SDK 路径（如 /opt/hpcc）
#   ON 时编译 src/runtime/hpcc/ 与 build_hpcc_on.cc，链接 hcruntime；
#   USE_FLASHATTN=ON（默认）另编译 flashattn contrib 并链接 hcFlashAttn
cmake --build build -j$(nproc)

cd python && pip install .        # 或 python -m build 出 wheel
```

版本号：`python/tvm/_ffi/libinfo.py` 与根 `version.py` 均为 `0.18.0+mars3.10.2.6`；
无 git 元数据的源码包构建时，打包版本回落到该值。

## 真卡验证（Mars GPU）

```bash
export HPCC_PATH=/opt/hpcc
export PATH=$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$LD_LIBRARY_PATH
ht-smi    # 确认 GPU 空闲（多项目共享）

python - <<'PY'
import tvm
from tvm import te
import numpy as np
print("tvm", tvm.__version__)

n = 4096
A = te.placeholder((n,), "float32", name="A")
B = te.placeholder((n,), "float32", name="B")
C = te.compute((n,), lambda i: A[i] + B[i], name="C")
s = te.create_schedule(C.op)
# GPU 线程绑定（blockIdx.x × threadIdx.x）；GPU 目标经 verify_memory 要求线程环境
bx, tx = s[C].split(s[C].op.axis[0], factor=256)
s[C].bind(bx, te.thread_axis("blockIdx.x"))
s[C].bind(tx, te.thread_axis("threadIdx.x"))

tgt = tvm.target.Target("hpcc")
mod = tvm.build(s, [A, B, C], target=tgt, name="vadd")

dev = tvm.device(tgt.kind.name, 0)
a = tvm.nd.array(np.random.rand(n).astype("float32"), dev)
b = tvm.nd.array(np.random.rand(n).astype("float32"), dev)
c = tvm.nd.array(np.zeros(n, "float32"), dev)
mod(a, b, c)
assert np.allclose(c.numpy(), a.numpy() + b.numpy(), rtol=1e-4)
print("hpcc vadd OK")
PY
```

设备字符串若需调整，参照 `python/tvm/runtime` 的设备类型注册；架构可用
`Target("hpcc", arch="htcore1000")` 或 target 属性 `mcpu` 指定。

## 迁移要点（改动前必读）

- 命名全部对齐目标栈口径（hpcc/mars/ht/hc）；转换规则明细属运维知识、只留本地迁移技能。
- **保留不译名**：`matrixcore`（矩阵核特性名，与 TVM 社区口径一致）；
  `MXFP8`/`MXF8F6F4`（OCP MX 标准格式名）；CUDA 兼容 API 词按上游语义保留。
- 运行时设备查询走 hc_runtime API（`hcGetDeviceCount`/`hcDeviceGetAttribute` 等）；架构探测用 `hpccinfo`。设备存在性检查直接调 `hcGetDeviceCount`；GPU 目标的内核需线程绑定（`verify_memory` 校验线程环境）。
- 厂商专属 CI/docker 配方不在树内；构建与验证以本文档为准。
- 上游 TVM 文档仍是编译器与语言参考：https://tvm.apache.org/docs/