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
# pylint: disable=invalid-name, too-many-arguments
"""HPCC TIR intrinsic builders."""

from __future__ import annotations

from tvm import tirx
from tvm.ir import Op
from tvm.ir.op import _init_op_api
from tvm.tirx.op import call_intrin

tir = tirx

########################################################
# HPCC native builtins
########################################################


def hpcc_func_call(func_name, *args, source_code, return_type="void"):
    """TVM intrinsic to call a HPCC function. Source code is provided as a string.

    Parameters
    ----------
    func_name: str
        The name of the HPCC function.

    args: PrimExpr
        The arguments to the HPCC function.

    source_code: str
        The source code of the HPCC function.

    return_type: str
        The return type of the HPCC function.
    """
    return call_intrin(return_type, "tirx.hpcc.func_call", func_name, *args, source_code)


def hpcc_warp_reduce(value, op, width=64):
    """Reduce a scalar over a HPCC Wave64 power-of-two subgroup.

    ``width`` must be a power of two in ``[2, 64]``. The code generator
    validates this constraint and emits a full-Wave64-mask XOR butterfly.
    """
    return call_intrin(value.ty, "tirx.hpcc.warp_reduce", value, op, width)


def hpcc_warp_sum(value, width=64):
    """Reduce a scalar sum over a HPCC Wave64 subgroup."""
    return hpcc_warp_reduce(value, "sum", width)


def hpcc_warp_max(value, width=64):
    """Reduce a scalar maximum over a HPCC Wave64 subgroup."""
    return hpcc_warp_reduce(value, "max", width)


def hpcc_warp_min(value, width=64):
    """Reduce a scalar minimum over a HPCC Wave64 subgroup."""
    return hpcc_warp_reduce(value, "min", width)


def hpcc_cta_reduce(value, op, num_waves, scratch):
    """Reduce a scalar over a CTA of one to sixteen HPCC Wave64 groups."""
    return call_intrin(value.ty, "tirx.hpcc.cta_reduce", value, op, num_waves, scratch)


def hpcc_cta_sum(value, num_waves, scratch):
    """Reduce a scalar sum over HPCC waves in a CTA."""
    return hpcc_cta_reduce(value, "sum", num_waves, scratch)


def hpcc_cta_max(value, num_waves, scratch):
    """Reduce a scalar maximum over HPCC waves in a CTA."""
    return hpcc_cta_reduce(value, "max", num_waves, scratch)


def hpcc_cta_min(value, num_waves, scratch):
    """Reduce a scalar minimum over HPCC waves in a CTA."""
    return hpcc_cta_reduce(value, "min", num_waves, scratch)


def hpcc_thread_fence():
    """TVM intrinsic to call hpcc thread fence instruction

    Returns
    -------
    call : PrimExpr
        The call expression.
    """
    return call_intrin("", "tirx.hpcc.thread_fence")


def hpcc_atomic_add(address, value):
    """Atomically add ``value`` to a HPCC device-memory address."""
    value = tir.convert(value)
    return call_intrin(value.ty, "tirx.hpcc.atomic_add", address, value)


def hpcc_atomic_cas(address, compare, value):
    """Atomically compare and exchange a HPCC device-memory address."""
    compare = tir.convert(compare)
    return call_intrin(compare.ty, "tirx.hpcc.atomic_cas", address, compare, value)


def hpcc_ldg(address, dtype, *, dst=None, vec=""):
    """Load through HPCC's read-only global-memory path."""
    if dst is None:
        if vec:
            raise ValueError("vector hpcc.ldg requires dst")
        return call_intrin(dtype, "tirx.hpcc.ldg", address, dtype)
    if vec not in ("v2", "v4"):
        raise ValueError(f"hpcc.ldg expects vec in {{'v2', 'v4'}}, got {vec!r}")
    if not isinstance(dst, list | tuple):
        raise ValueError("hpcc.ldg requires tuple/list dst")
    vec_len = int(vec[1:])
    if len(dst) != vec_len:
        raise ValueError(f"hpcc.ldg dst length must match {vec}: got {len(dst)}")
    return call_intrin("", "tirx.hpcc.ldg", *dst, address, dtype, vec, vec_len)


def hpcc_warp_sync():
    """TVM intrinsic to synchronize threads within the current warp.

    This lowers to a HPCC `__syncwarp()` call.

    Returns
    -------
    call : PrimExpr
        The call expression.
    """
    return call_intrin("", "tirx.hpcc.warp_sync")


def hpcc_cta_sync():
    """TVM intrinsic to call HPCC syncthreads (block-wide barrier)

    Returns
    -------
    call : PrimExpr
        The call expression.
    """
    return call_intrin("", "tirx.hpcc.cta_sync")


def hpcc_copy_bytes(dst, src, num_bytes):
    """Copy 1, 2, 4, 8, or 16 bytes with one typed load/store pair."""
    return call_intrin("void", "tirx.hpcc.copy_bytes", dst, src, num_bytes)


def hpcc_copy_async_32b(dst, src):
    """Issue an asynchronous 32-bit global-to-shared BSM copy."""
    return call_intrin("void", "tirx.hpcc.copy_async_32b", dst, src)


def hpcc_copy_async_64b(dst, src):
    """Issue an asynchronous 64-bit global-to-shared BSM copy."""
    return call_intrin("void", "tirx.hpcc.copy_async_64b", dst, src)


def hpcc_copy_async_128b(dst, src):
    """Issue an asynchronous 128-bit global-to-shared BSM copy."""
    return call_intrin("void", "tirx.hpcc.copy_async_128b", dst, src)


def hpcc_copy_async_32b_zfill(dst, src, predicate):
    """Issue a predicated asynchronous 32-bit BSM copy with zero fill."""
    return call_intrin("void", "tirx.hpcc.copy_async_32b_zfill", dst, src, predicate)


def hpcc_copy_async_64b_zfill(dst, src, predicate):
    """Issue a predicated asynchronous 64-bit BSM copy with zero fill."""
    return call_intrin("void", "tirx.hpcc.copy_async_64b_zfill", dst, src, predicate)


def hpcc_copy_async_128b_zfill(dst, src, predicate):
    """Issue a predicated asynchronous 128-bit BSM copy with zero fill."""
    return call_intrin("void", "tirx.hpcc.copy_async_128b_zfill", dst, src, predicate)


def hpcc_async_wait_gvmcnt(count):
    """Wait for the requested number of outstanding global-memory transfers."""
    return call_intrin("void", "tirx.hpcc.async_wait_gvmcnt", count)


def hpcc_barrier_inst():
    """Issue the instruction barrier used after a GVM wait."""
    return call_intrin("void", "tirx.hpcc.barrier_inst")


def hpcc_mma_m16n16k16_f16_f32(d, a, b, c):
    """Issue a Wave64 m16n16k16 F16 MMA with F32 accumulation."""
    return call_intrin("void", "tirx.hpcc.mma_m16n16k16_f16_f32", d, a, b, c)


def hpcc_mma_m16n16k16_bf16_f32(d, a, b, c):
    """Issue a Wave64 m16n16k16 BF16 MMA with F32 accumulation."""
    return call_intrin("void", "tirx.hpcc.mma_m16n16k16_bf16_f32", d, a, b, c)


def hpcc_mma_m16n16k16_i8_i32(d, a, b, c):
    """Issue a Wave64 signed int8 m16n16k16 MMA."""
    return call_intrin("void", "tirx.hpcc.mma_m16n16k16_i8_i32", d, a, b, c)


def hpcc_mma_m16n16k4_f32_f32(d, a, b, c):
    """Issue a Wave64 m16n16k4 full-F32 MMA."""
    return call_intrin("void", "tirx.hpcc.mma_m16n16k4_f32_f32", d, a, b, c)


def hpcc_mma_m16n16k8_tf32_f32(d, a, b, c):
    """Issue m16n16k8 TF32 MMA: FP32 storage/output with FP32 accumulation."""
    return call_intrin("void", "tirx.hpcc.mma_m16n16k8_tf32_f32", d, a, b, c)


def hpcc_mma_m16n16k4_f64_f64(d, a, b, c):
    """Issue a Wave64 m16n16k4 double-precision MMA."""
    return call_intrin("void", "tirx.hpcc.mma_m16n16k4_f64_f64", d, a, b, c)


def hpcc_wmma_load(fragment, buffer_ptr, stride, layout, index=0):
    """Load one 16x16x16 HPCC WMMA fragment from shared memory."""
    return tir.tvm_load_matrix_sync(fragment, 16, 16, 16, index, buffer_ptr, stride, layout)


def hpcc_wmma_fill(fragment, index=0):
    """Zero one FP32 16x16x16 HPCC WMMA accumulator fragment."""
    return tir.tvm_fill_fragment(fragment, 16, 16, 16, index, 0.0)


def hpcc_wmma_sync(accumulator, matrix_a, matrix_b, index=0):
    """Accumulate one HPCC 16x16x16 WMMA operation."""
    return tir.tvm_mma_sync(
        accumulator,
        index,
        matrix_a,
        index,
        matrix_b,
        index,
        accumulator,
        index,
    )


def hpcc_wmma_store(fragment, buffer_ptr, stride, index=0):
    """Store one FP32 16x16x16 HPCC WMMA fragment to shared memory."""
    return tir.tvm_store_matrix_sync(fragment, 16, 16, 16, index, buffer_ptr, stride, "row_major")


def hpcc_copy_128b(dst, src):
    """Copy 128 bits from ``src`` to ``dst``."""
    return hpcc_copy_bytes(dst, src, 16)


def hpcc_copy_64b(dst, src):
    """Copy 64 bits from ``src`` to ``dst``."""
    return hpcc_copy_bytes(dst, src, 8)


def hpcc_copy_32b(dst, src):
    """Copy 32 bits from ``src`` to ``dst``."""
    return hpcc_copy_bytes(dst, src, 4)


def hpcc_copy_16b(dst, src):
    """Copy 16 bits from ``src`` to ``dst``."""
    return hpcc_copy_bytes(dst, src, 2)


def hpcc_copy_8b(dst, src):
    """Copy 8 bits from ``src`` to ``dst``."""
    return hpcc_copy_bytes(dst, src, 1)


_init_op_api("tirx.hpcc", __name__)
for _name in Op.list_op_names():
    if _name.startswith("tirx.hpcc."):
        _suffix = _name.removeprefix("tirx.hpcc.")
        if "." not in _suffix:
            globals().setdefault("hpcc_" + _suffix, globals()[_suffix])
