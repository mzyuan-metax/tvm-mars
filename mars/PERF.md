# PERF — tvm-mars 性能台账（2026-12-26 优化轮 #6，执行面解阻后首版）

> 方法：仓内 hpcc pytest 子集（功能/硬件门禁）+ 设备注册探针 + wheel 构建链台账。
> 微基准时延数待编译面脚本 0.27 API 适配后补（`te.create_schedule` 代际移除；
> 仓内规范路径 = s_tir/tirx 或 `tvm.testing.tir.mfma_schedule` 口径）。
> 真机：Mars GPU（GPU1 pin，omni030-venv + 0.27 wheel + tvm_ffi 新 core.so）。

## 功能/硬件门禁证据（2026-12-26 实测）

| 项 | 结果 |
|---|---|
| `tvm.device("hpcc",0)` | **exist=True / max_threads=1024**（tvm_ffi 旧 core.so 覆写 0.27 新 core.so 后注册解阻） |
| test_htcc_arch + test_hpcc_launch + test_codegen_hpcc | **通过**（launch 13 + codegen 3） |
| test_hpcc_wmma_bf16 | **bf16 前 13 项过**；后续测试挂起（16 分钟无进展、Sl 睡眠、无 OOM、无 htcc 子进程）→ 本侧杀作业留档；疑 fp16 硬件路径（已知 half 未声明限制族）或 GPU 侧等待 |
| wheel 构建链 | scikit-build-core/pathspec/setuptools_scm/vcs_versioning 四依赖中转后 0.27 wheel 构建+安装成功 |

## 优化结论与定界

1. **device 注册链**：hpcc device API 经 `libtvm_runtime_hpcc.so`（USE_HPCC=ON）的
   `TVM_FFI_STATIC_INIT_BLOCK` 注册 `device_api.hpcc`；但 python 侧 `tvm_ffi` 的
   `device.pxi` 编译期设备映射表必须含 hpcc——**venv 内旧 apache-tvm-ffi 会遮蔽**
   （Unknown device 假象）。修复口径 = 装匹配代际的 tvm_ffi（或覆写 core.so）。
2. **wmma 硬件测试挂起**入档为环境/路径观察项（bf16 前段过；fp16 tensorize 已知
   half 未声明限制族为相邻嫌疑）；不做硬修（厂商/codegen 工作项）。
3. 微基准时延（compile/run 拆分）待脚本 API 适配后入台账。

## 0.27 编译面基线（2026-12-26 实测，tirx 口径）

| 项 | 结果 |
|---|---|
| import tvm（一次性） | **6.89 s** |
| device hpcc exist / max_threads | **True / 1024** |
| target 解析 | kind=hpcc, mcpu=htcore1000, warp=64, smem=65536 |
| tirx.compile vadd（N=1M, grid=4096/block=256） | **280.0 ms 中位**（runs 357.2/280.0/277.8） |

0.27 API 口径入档：`te.create_schedule`/顶层 `tvm.build` 已移除 → 规范路径
`tvm.tirx.compile(IRModule, target, pipeline="tirx")` + `@T.function` +
`T.device_entry(launch=T.hpcc.LaunchConfig(...))` 低阶方言（仓内 codegen 测试同口径）；
htcc 须在 PATH（tirx→htcc 链）。

## 复现命令

```bash
export HPCC_PATH=/opt/hpcc; export PATH=$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$SP/tvm/lib:$SP/tvm_ffi/lib:/opt/hpcc/ompi/lib:...
python mars/benchmarks/mars_perf.py   # 0.27 tirx 编译面（本台账）
python -c "import tvm; d=tvm.device('hpcc',0); print(d.exist, d.max_threads_per_block)"
python -m pytest tests/python/contrib/test_htcc_arch.py \
  tests/python/tirx/test_hpcc_launch.py tests/python/tirx/codegen/test_codegen_hpcc.py -q
```
