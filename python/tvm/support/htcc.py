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
"""Utility for HPCC backend"""

from __future__ import absolute_import as _abs

import json
import os
import re
import subprocess

import tvm_ffi

import tvm
from tvm.support import utils


def compile_htcc(code, target_format="mcbin", arch="htcore1000", options=None, path_target=None):  # pylint: disable=unused-argument
    """Compile HPCC source with HTCC.

    Parameters
    ----------
    code : str
        The HPCC source code.

    target_format : str
        The target format of htcc compiler.

    arch : str
        The HPCC architecture.

    options : str or list of str
        The additional options.

    path_target : str, optional
        Output file.

    Return
    ------
    bytearray
        The compiled device artifact.
    """
    temp = utils.tempdir()
    file_name = "tvm_kernels"
    if target_format not in ["mcbin", "mcir", "fatbin"]:
        raise ValueError("target_format must be in mcbin, mcir, fatbin")
    temp_code = temp.relpath(f"{file_name}.hpcc")
    temp_target = temp.relpath(f"{file_name}.{target_format}")

    pass_context = tvm_ffi.get_global_func("transform.GetCurrentPassContext")()
    kernels_output_dir = (
        pass_context.config["hpcc.kernels_output_dir"]
        if "hpcc.kernels_output_dir" in pass_context.config
        else None
    )
    if kernels_output_dir is not None:
        if not os.path.isdir(kernels_output_dir):
            os.makedirs(kernels_output_dir)
        temp_code = os.path.join(kernels_output_dir, f"{file_name}.hpcc")
        temp_target = os.path.join(kernels_output_dir, f"{file_name}.{target_format}")

    with open(temp_code, "w") as out_file:
        out_file.write(code)

    file_target = path_target if path_target else temp_target
    cmd = ["htcc", f"-offload-arch={arch}"]
    if target_format == "mcbin":
        cmd.append("-device-obj")
    elif target_format == "mcir":
        cmd.extend(["-emit-llvm", "-hpcc-device-only"])
    else:
        cmd.append("-fatbin")
    cmd.append("-O3")
    if kernels_output_dir is not None:
        cmd += ["-lineinfo"]

    if options:
        if isinstance(options, str):
            cmd += [options]
        elif isinstance(options, list):
            cmd += options
        else:
            raise ValueError("options must be str of list of str")

    cmd += ["-D__FAST_HALF_CVT__", "-o", file_target]
    cmd += [temp_code]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    (out, _) = proc.communicate()

    if proc.returncode != 0:
        msg = code
        msg += "\nCompilation error:\n"
        msg += out.decode("utf-8", errors="replace")
        raise RuntimeError(msg)

    with open(file_target, "rb") as f:
        data = bytearray(f.read())
        if not data:
            raise RuntimeError("Compilation error: empty result is generated")
        return data


def parse_compute_version(compute_version):
    """Parse compute capability string to divide major and minor version

    Parameters
    ----------
    compute_version : str
        compute capability of a GPU (e.g. "6.0")

    Returns
    -------
    major : int
        major version number
    minor : int
        minor version number
    """
    split_ver = compute_version.split(".")
    try:
        major = int(split_ver[0])
        minor = int(split_ver[1])
        return major, minor
    except (IndexError, ValueError) as err:
        # pylint: disable=raise-missing-from
        raise RuntimeError("Compute version parsing error: " + str(err))


@tvm_ffi.register_global_func("tvm_callback_hpcc_have_wmma")
def have_wmma(compute_version=None):
    """Either wmma support is provided in the compute capability or not

    Parameters
    ----------
    compute_version : str, optional
        compute capability of a GPU (e.g. "7.0").

    Returns
    -------
    have_wmma : bool
        True if wmma support is provided, False otherwise
    """
    if compute_version is None:
        if tvm.hpcc(0).exist:
            compute_version = tvm.hpcc(0).compute_version
        else:
            raise RuntimeError("No HPCC runtime found")
    major, _ = parse_compute_version(compute_version)
    # matrix core first introduced in 8.0
    if major >= 8:
        return True

    return False


def have_fp16(compute_version):  # pylint: disable=unused-argument
    """Whether fp16 support is provided in the specified compute capability or not."""
    return True


def have_int8(compute_version):  # pylint: disable=unused-argument
    """Whether int8 support is provided in the specified compute capability or not."""
    return True


def have_hpccgraph():
    """Either HPCC Graph support is provided"""
    return True


@tvm_ffi.register_global_func("tvm.support.htcc.supports_bf16")
def have_bf16(compute_version):  # pylint: disable=unused-argument
    """Whether bf16 support is provided in the specified compute capability or not."""
    return True


@tvm_ffi.register_global_func("tvm_callback_hpcc_get_arch")
def get_hpcc_arch(hpcc_path="/opt/hpcc"):
    """Utility function to get the mars GPU architecture

    Parameters
    ----------
    hpcc_path : str
        The path to hpcc installation directory

    Returns
    -------
    gpu_arch : str
        The mars GPU architecture
    """
    # Check HPCC_ARCH environment variable first
    gpu_arch = os.environ.get("HPCC_ARCH")
    if gpu_arch:
        return gpu_arch.lower()

    gpu_arch = "htcore1000"
    # resolve hpcc path from parameter or environment variable
    hpcc_path = hpcc_path or os.environ.get("HPCC_PATH", "/opt/hpcc")
    # check if hpcc is installed
    if not os.path.exists(hpcc_path):
        print("HPCC not detected, using default htcore1000")
        return gpu_arch
    try:
        # Execute hpccinfo command
        hpccinfo_output = subprocess.check_output([f"{hpcc_path}/bin/hpccinfo"]).decode("utf-8")

        # Use regex to match the "Name" field
        match = re.search(r"Name:\s+(HTCORE\d+[a-zA-Z]*)", hpccinfo_output)
        if match:
            gpu_arch = match.group(1)
        return gpu_arch.lower()
    except (subprocess.CalledProcessError, OSError):
        print(
            f"Unable to execute hpccinfo command, \
                please ensure HPCC is installed and you have an mars GPU on your system.\
                    using default {gpu_arch}."
        )
        return gpu_arch


def find_hpcc_path():
    """Utility function to find HPCC path

    Returns
    -------
    path : str
        Path to HPCC root.
    """
    if "HPCC_PATH" in os.environ:
        return os.environ["HPCC_PATH"]
    cmd = ["which", "htcc"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (out, _) = proc.communicate()
    out = out.decode("utf-8").strip()
    if proc.returncode == 0:
        return os.path.realpath(os.path.join(out, "../../.."))
    hpcc_path = "/opt/hpcc"
    if os.path.exists(os.path.join(hpcc_path, "htgpu_llvm/bin/htcc")):
        return hpcc_path
    raise RuntimeError("Cannot find HPCC path")


@tvm_ffi.register_global_func
def tvm_callback_hpcc_compile(code, config_json):
    """Compile HPCC source using its serialized backend configuration."""
    from tvm.backend.config import copy_backend_config
    from tvm.backend.hpcc.compiler import compile_source

    if config_json:
        try:
            config = json.loads(config_json)
        except json.JSONDecodeError:
            # Older fallback modules serialized only the mcpu string.
            config = {"hpcc": {"arch": config_json}}
    else:
        config = {}
    result = compile_source(code, copy_backend_config(config))
    return result.binary


@tvm_ffi.register_global_func("tvm.support.htcc.get_compute_version")
def get_target_compute_version(target=None):
    """Utility function to get compute capability of compilation target.

    Looks for the target arch in three different places, first in the target input, then the
    Target.current() scope, and finally the GPU device (if it exists).

    Parameters
    ----------
    target : tvm.target.Target, optional
        The compilation target

    Returns
    -------
    compute_version : str
        compute capability of a GPU (e.g. "10.0" of htcore1000)
    """
    # 1. input target object
    # 2. Target.current()
    target = target or tvm.target.Target.current()
    if target and target.mcpu:
        # mcpu is shaped like "htcore1000": extract the numeric part and
        # render the compute version (1000 -> "10.0"). Prefix-length robust.
        m = re.search(r"\d+", str(target.mcpu))
        if m:
            ver = int(m.group())
            return f"{ver // 100}.{ver % 100}"

    # 3. GPU compute version
    if tvm.hpcc(0).exist:
        return tvm.hpcc(0).compute_version

    raise ValueError(
        "No HPCC architecture was specified or GPU detected."
        "Try specifying it by adding '-arch=htcorexxxx' to your target."
    )


@tvm_ffi.register_global_func("tvm.support.htcc.supports_fp8")
def have_fp8(compute_version):  # pylint: disable=unused-argument
    """Whether fp8 support is provided in the specified compute capability or not

    Parameters
    ----------
    compute_version : str
        GPU capability
    """
    # HPCC exposes native FP8 storage types and conversions from
    # ``hpcc_fp8.h``.  Keep FP8 values in the TIR so the HPCC code generator
    # can emit those native types instead of lowering their storage to bytes.
    return True
