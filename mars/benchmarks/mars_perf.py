#!/usr/bin/env python3
"""tvm-mars perf baseline (compiler surface, compile-only).

Execution surface is blocked on this host (0.18 build USE_CUDA=OFF -> no CUDA
device API; cu-bridge gohtccbin missing), so the ledger covers the compile
path: Target("hpcc") resolution + tir->hpcc codegen/build latency, which is
the part that runs on a CPU-only host.

Usage (real machine):
  PYTHONPATH=/home/test/tvm-mars-py python mars/benchmarks/mars_perf.py
"""
import time

import tvm
from tvm import te

def main():
    t0 = time.perf_counter()
    tgt = tvm.target.Target("hpcc")
    t_target = time.perf_counter() - t0

    n = 1 << 20
    A = te.placeholder((n,), name="A")
    B = te.placeholder((n,), name="B")
    C = te.compute((n,), lambda i: A[i] + B[i], name="C")
    s = te.create_schedule(C.op)
    t0 = time.perf_counter()
    with tgt:
        mod = tvm.build(s, [A, B, C], name="vadd", target=tgt)
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    fn = mod.get_function("vadd")  # function resolution only, no launch
    t_getfn = time.perf_counter() - t0

    print("| surface | latency s |")
    print("|---|---|")
    print(f"| Target(\"hpcc\") resolve | {t_target:.4f} |")
    print(f"| tir vector-add 1M build (htcc codegen) | {t_build:.3f} |")
    print(f"| get_function resolve | {t_getfn:.4f} |")
    print("EXEC SKIPPED: device API unavailable on host (USE_CUDA=OFF build; gohtccbin missing)")
    print("PERF_COMPILE_OK")

if __name__ == "__main__":
    main()
