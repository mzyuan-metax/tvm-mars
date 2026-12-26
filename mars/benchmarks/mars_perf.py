#!/usr/bin/env python3
"""tvm-mars perf baseline (compiler surface, 0.27 tirx API).

0.27 removed te.create_schedule / top-level tvm.build; the canonical compile
path is `tvm.tirx.compile(IRModule, target, pipeline="tirx")` (repo test idiom).
This ledger measures the compiler surface: import cost, device registration,
target resolution, and per-kernel compile latency (the hpcc codegen path).
Kernel EXECUTION correctness is gated by the repo pytest hardware suite
(test_hpcc_launch / test_codegen_hpcc / test_hpcc_wmma_bf16).

Usage:
  python mars/benchmarks/mars_perf.py
"""
import statistics
import time

t0 = time.perf_counter()
import tvm
t_import = time.perf_counter() - t0

from tvm.script import tirx as T

t0 = time.perf_counter()
d = tvm.device("hpcc", 0)
t_device = time.perf_counter() - t0
print(f"import_s={t_import:.4f} device_s={t_device:.4f} exist={d.exist} "
      f"max_threads={d.max_threads_per_block}")

tgt = tvm.target.Target("hpcc")
print(f"target={str(tgt)!r} mcpu={getattr(tgt, 'attrs', {}).get('mcpu', '?')}")

N = 1 << 20

BLOCK = 256
GRID = N // BLOCK

@T.function
def vadd(A: T.Tensor((N,), "float32"), B: T.Tensor((N,), "float32"),
         C: T.Tensor((N,), "float32")):
    T.device_entry(launch=T.hpcc.LaunchConfig(grid=GRID, block=(BLOCK,)))
    i = T.hpcc.block_idx("x") * BLOCK + T.hpcc.thread_idx("x")
    if i < N:
        C[i] = A[i] + B[i]

ts = []
for _ in range(3):
    t0 = time.perf_counter()
    mod = tvm.tirx.compile(tvm.IRModule({"main": vadd}), target=tgt, pipeline="tirx")
    ts.append(time.perf_counter() - t0)
print(f"tirx_compile_vadd_ms median={statistics.median(ts)*1000:.1f} "
      f"(runs={[round(t*1000,1) for t in ts]})")
print("TVMDFFI27_PERF_OK")
