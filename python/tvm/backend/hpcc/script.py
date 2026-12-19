# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""HPCC TVMScript namespaces."""

from __future__ import annotations

from tvm.backend.hpcc import op as _hpcc_op
from tvm.backend.hpcc.launch import KernelAttributes as KernelAttributes
from tvm.backend.hpcc.launch import LaunchConfig as LaunchConfig
from tvm.ir import Op as _Op
from tvm.tirx import is_tensor_var
from tvm.tirx import op as _tir_op

# pylint: disable=protected-access


class HPCCNamespace:
    """The HPCC intrinsics submodule."""

    LaunchConfig = LaunchConfig
    KernelAttributes = KernelAttributes

    def __init__(self):
        self.func_call = _hpcc_op.hpcc_func_call
        self.warp_reduce = _hpcc_op.hpcc_warp_reduce
        self.warp_sum = _hpcc_op.hpcc_warp_sum
        self.warp_max = _hpcc_op.hpcc_warp_max
        self.warp_min = _hpcc_op.hpcc_warp_min
        self.cta_reduce = _hpcc_op.hpcc_cta_reduce
        self.cta_sum = _hpcc_op.hpcc_cta_sum
        self.cta_max = _hpcc_op.hpcc_cta_max
        self.cta_min = _hpcc_op.hpcc_cta_min
        self.thread_fence = _hpcc_op.hpcc_thread_fence
        self.atomic_add = _hpcc_op.hpcc_atomic_add
        self.atomic_cas = _hpcc_op.hpcc_atomic_cas
        self.ldg = _hpcc_op.hpcc_ldg
        self.warp_sync = _hpcc_op.hpcc_warp_sync
        self.cta_sync = _hpcc_op.hpcc_cta_sync
        self.copy_bytes = _hpcc_op.hpcc_copy_bytes
        self.copy_async_32b = _hpcc_op.hpcc_copy_async_32b
        self.copy_async_64b = _hpcc_op.hpcc_copy_async_64b
        self.copy_async_128b = _hpcc_op.hpcc_copy_async_128b
        self.copy_async_32b_zfill = _hpcc_op.hpcc_copy_async_32b_zfill
        self.copy_async_64b_zfill = _hpcc_op.hpcc_copy_async_64b_zfill
        self.copy_async_128b_zfill = _hpcc_op.hpcc_copy_async_128b_zfill
        self.async_wait_gvmcnt = _hpcc_op.hpcc_async_wait_gvmcnt
        self.barrier_inst = _hpcc_op.hpcc_barrier_inst
        self.mma_m16n16k16_f16_f32 = _hpcc_op.hpcc_mma_m16n16k16_f16_f32
        self.mma_m16n16k16_bf16_f32 = _hpcc_op.hpcc_mma_m16n16k16_bf16_f32
        self.mma_m16n16k16_i8_i32 = _hpcc_op.hpcc_mma_m16n16k16_i8_i32
        self.mma_m16n16k4_f32_f32 = _hpcc_op.hpcc_mma_m16n16k4_f32_f32
        self.mma_m16n16k8_tf32_f32 = _hpcc_op.hpcc_mma_m16n16k8_tf32_f32
        self.mma_m16n16k4_f64_f64 = _hpcc_op.hpcc_mma_m16n16k4_f64_f64
        self.wmma_load = _hpcc_op.hpcc_wmma_load
        self.wmma_fill = _hpcc_op.hpcc_wmma_fill
        self.wmma_sync = _hpcc_op.hpcc_wmma_sync
        self.wmma_store = _hpcc_op.hpcc_wmma_store
        self.copy_128b = _hpcc_op.hpcc_copy_128b
        self.copy_64b = _hpcc_op.hpcc_copy_64b
        self.copy_32b = _hpcc_op.hpcc_copy_32b
        self.copy_16b = _hpcc_op.hpcc_copy_16b
        self.copy_8b = _hpcc_op.hpcc_copy_8b
        setattr(self, "__activemask", self._activemask)
        setattr(self, "__shfl_xor_sync", self._shfl_xor_sync)
        setattr(self, "__shfl_sync", self._shfl_sync)
        setattr(self, "__shfl_up_sync", self._shfl_up_sync)
        setattr(self, "__shfl_down_sync", self._shfl_down_sync)
        for op_name in _Op.list_op_names():
            prefix = "tirx.hpcc."
            if not op_name.startswith(prefix):
                continue
            name = op_name[len(prefix) :]
            if "." not in name and not hasattr(self, name):
                setattr(self, name, getattr(_hpcc_op, name))

    @staticmethod
    def _activemask():
        return _tir_op.call_intrin("uint64", "tirx.hpcc.__activemask")

    @staticmethod
    def _shfl_xor_sync(mask, value, lane_mask, width):
        if is_tensor_var(value):
            value = value[0]
        return _tir_op.call_intrin(
            value.ty, "tirx.hpcc.__shfl_xor_sync", mask, value, lane_mask, width
        )

    @staticmethod
    def _shfl_sync(mask, value, lane, width):
        if is_tensor_var(value):
            value = value[0]
        return _tir_op.call_intrin(value.ty, "tirx.hpcc.__shfl_sync", mask, value, lane, width)

    @staticmethod
    def _shfl_up_sync(mask, value, delta, width):
        if is_tensor_var(value):
            value = value[0]
        return _tir_op.call_intrin(value.ty, "tirx.hpcc.__shfl_up_sync", mask, value, delta, width)

    @staticmethod
    def _shfl_down_sync(mask, value, delta, width):
        if is_tensor_var(value):
            value = value[0]
        return _tir_op.call_intrin(
            value.ty, "tirx.hpcc.__shfl_down_sync", mask, value, delta, width
        )


__all__ = ["LaunchConfig", "HPCCNamespace"]
