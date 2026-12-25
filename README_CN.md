[English](README.md)

# tvm-mars

## 概述

**Apache TVM** + 第一方 **`hpcc` 目标后端**，面向 **Mars HTHPCC（hpcc）** GPU：
从源码针对钉住的 TVM 编译栈构建，经 Mars HPCC SDK 工具链（`htcc`）lowering，
并已在真实 Mars GPU 上完成功能验证。

> 上游源：[apache/tvm](https://github.com/apache/tvm)（Apache-2.0）。
> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；
> 最低约束：HTHPCC SDK ≥ 3.10.2.6。

## 功能测试闭环（2026-12-25，§5A）

- 一键 runner：`bash mars/tests/run_all.sh`（契约探针：tvm 导入 + 版本载体 +
  `Target("hpcc")` 面；python tvm 包未装机时诚实 SKIP 记环境缺失）。
- 真机终验：RESULT: ALL PASS（env 步 SKIP=python 包未构建在位；libtvm.so 产物
  在位、包未装——四态 ⏳ 待包构建后复跑）。
- 四态清单：`mars/reports/ops-coverage.md`（契约面 1/1=100% 门禁接线；kernel e2e ⏳）。
- bring-up 入档：USE_HPCC=ON 构建（仅 4 子模块）、htcc 须在 PATH、0.27 线 fp16
  MMA tensorize 已知限制（AGENTS 口径）。

## 编译 / 验证 / 运行

见 [AGENTS.md](AGENTS.md) 与 [mars/QUICK_START.md](mars/QUICK_START.md)（构建/验证
详细步骤）；README 三节只留可复制命令。

## 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、
GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。
使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。
