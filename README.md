[中文版](README_CN.md)

# tvm-mars

## 1. Overview

**Apache TVM** is an end-to-end tensor IR/DSL deep-learning compiler stack that
connects model compilation, operator generation, and runtime deployment through a
unified IR. This repository is the **Mars HTHPCC (hpcc) source port** of TVM:

1. First-class `hpcc` target backend: TIR/s_tir → hpcc source codegen → `htcc`
   device compilation → device binary → launch via `hc_runtime`.
2. Device API registered through the standalone runtime library
   `libtvm_runtime_hpcc.so` (built with `USE_HPCC=ON`).
3. Functionally verified on real Mars GPU hardware.

> Upstream source: [apache/tvm](https://github.com/apache/tvm) (Apache-2.0).

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `main` | 0.27.0 | Current line: hpcc backend (target parsing / device API / codegen / launch / tile / WMMA) |
| `0.18` | 0.18.0 | Historical version line |

> Version lines and release identifiers (incl. SDK version) are recorded in
> [AGENTS.md](AGENTS.md) and tags; this section lists upstream versions only.

## 2. Features

**Supported**:

1. `hpcc` target backend: `tvm.target.Target("hpcc")`; architecture auto-detected
   via `hpccinfo`.
2. Device API: `tvm.device("hpcc")` registered through the standalone runtime
   library `libtvm_runtime_hpcc.so` (built with `USE_HPCC=ON`).
3. TIR/s_tir codegen, kernel launch, tile primitives, and WMMA/MMA tensorize
   (all bf16 paths).
4. Runtime device queries via the hc_runtime API; TVM core does not depend on
   torch.

**Not supported / known limitations**:

1. fp16 MMA/WMMA tensorize paths: the `half` definition block is not emitted on
   the tensorize launch path (8 backend tests affected; all bf16 paths and
   non-tensorize fp16 paths are unaffected — fix tracked as follow-up, details
   in [AGENTS.md](AGENTS.md)).
2. Missing `USE_HPCC`: the device API is unavailable (`tvm.device("hpcc")`
   reports "Device API hpcc is not enabled").

## 3. Functionality

1. Compile TVM programs (TIR/s_tir kernels) for the `hpcc` target.
2. Represent and query Mars GPU devices (`tvm.device("hpcc")`).
3. Launch compiled device binaries via `hc_runtime`.
4. Compiler and language reference: upstream TVM docs (tvm.apache.org/docs).

**Test coverage** (five-category coverage; test what exists — only involved
categories are listed):

| Category | Coverage | List |
|---|---|---|
| Operators (target backend) | 1/1 = 100% (gate-wiring surface; the kernel-e2e item is closed on wmma hardware-suite evidence, see AGENTS.md) | [ops-coverage.md](mars/reports/ops-coverage.md) |

> hpcc backend pytest suite (target parsing, device API, codegen, launch, tile,
> WMMA): 126 passed; the 8 fp16 tensorize items are the known limitation above
> (per-item data in [AGENTS.md](AGENTS.md)).

## 4. Prompt

Copy the following prompt to your AI agent (full version and constraints:
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Install and verify tvm-mars on a Mars HTHPCC real-machine environment; execute
in order, report each step, stop on failure:
1. Detect environment: HPCC SDK (hpccinfo / htcc on PATH), Python >= 3.10,
   CMake, Ninja, cython;
2. Get source: git clone https://github.com/mzyuan-metax/tvm-mars.git &&
   git submodule update --init --recursive --depth 1 3rdparty/tvm-ffi;
3. Build: cmake -S . -B build -G Ninja -DUSE_HPCC=ON &&
   cmake --build build -j$(nproc);
4. Install: cd python && SETUPTOOLS_SCM_PRETEND_VERSION=<version> pip wheel .
   --no-deps --no-build-isolation -w dist && pip install dist/apache_tvm-*.whl;
5. Run demo and verify: python -c "import tvm; d=tvm.device('hpcc',0);
   print(d.exist, d.max_threads_per_block)" plus the hpcc backend pytest suite
   (commands in AGENTS.md).
```

## 5. Build

```bash
git submodule update --init --recursive --depth 1 3rdparty/tvm-ffi
cmake -S . -B build -G Ninja -DUSE_HPCC=ON
cmake --build build -j$(nproc)
cd python
SETUPTOOLS_SCM_PRETEND_VERSION=<version> pip wheel . --no-deps --no-build-isolation -w dist
```

> Full build environment, dependencies, and real-machine notes (incl. version
> derivation): [AGENTS.md](AGENTS.md); dependencies in section 8.

## 6. Verify

```bash
python -c "import tvm; d=tvm.device('hpcc',0); print(tvm.__version__, d.exist, d.max_threads_per_block)"
python -m pytest tests/python/contrib/test_htcc_arch.py \
  tests/python/tirx/test_hpcc_launch.py \
  tests/python/tirx/codegen/test_codegen_hpcc.py \
  tests/python/tirx/tile/hpcc/ \
  tests/python/s_tir/test_hpcc_wmma_bf16.py -q
```

> Test conditions (real Mars GPU; `htcc` on PATH; `LD_LIBRARY_PATH` incl. SDK
> runtime and MPI libs) and per-item data: [AGENTS.md](AGENTS.md); coverage
> list: [mars/reports/](mars/reports/).

## 7. Run (Demo)

```bash
python -c "import tvm; print(tvm.target.Target('hpcc')); print(tvm.device('hpcc', 0).exist)"
```

1. Usage shape: compile TIR/s_tir kernels for the `hpcc` target and launch them
   on `tvm.device("hpcc")` — end-to-end kernel examples are the hpcc backend
   tests in section 6.
2. Compiler and language reference: upstream TVM docs (tvm.apache.org/docs).
3. No separate demo samples yet (honest note); operator performance benchmarking
   not started — current status in the [mars/PERF.md](mars/PERF.md) ledger.

## 8. Requirements

1. **Hardware**: Mars GPU.
2. **Software floor**: HTHPCC SDK ≥ 3.10.2.6 (minimum constraint; exact build
   version in [AGENTS.md](AGENTS.md)); driver ready; Python ≥ 3.10 (verified
   3.12).
3. **Key dependencies**:

| Dependency | Version | Notes |
|---|---|---|
| cython | — | python FFI extension build |
| apache-tvm-ffi | built from the `3rdparty/tvm-ffi` submodule | FFI layer (upstream submodule) |
| numpy / ml_dtypes / psutil | — | functional tests only |

> Dependency details and the runtime stack: [AGENTS.md](AGENTS.md) (single
> source of truth in-repo).

## 9. Release

1. Each version is released as a tag (source release; no prebuilt wheel
   attached); see the [Releases](../../releases) page.
2. License and citation: see [LICENSE](LICENSE) (Apache-2.0); if it helps your
   research, please cite the original work (citation info in the upstream repo).

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
