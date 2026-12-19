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
"""HPCC-owned backend hooks."""

from importlib import import_module
from pathlib import Path

from tvm_ffi.libinfo import load_lib_ctypes

from tvm.base import _LOADED_LIBS

from .backend_config import BackendConfig

_LAZY_SUBMODULES = {"intrinsics", "launch", "op", "script", "tile"}


def _detect_target_from_device(dev):
    from tvm.target import Target  # pylint: disable=import-outside-toplevel

    return Target(
        {
            "kind": "hpcc",
            "max_shared_memory_per_block": dev.max_shared_memory_per_block,
            "max_threads_per_block": dev.max_threads_per_block,
            "thread_warp_size": dev.warp_size,
            "mcpu": "htcore" + dev.compute_version.replace(".", ""),
            "mtriple": "htc-mars-hpcchca",
        }
    )


def register_backend():
    """Register HPCC-owned Python semantics."""
    from tvm.target.detect_target import register_device_target_detector
    from tvm.tirx.script.ir_builder import (
        op as builder_op,  # pylint: disable=import-outside-toplevel
    )

    from . import exec_scope

    exec_scope.register()
    runtime_dir = Path(_LOADED_LIBS["tvm_runtime"]._name).resolve().parent
    try:
        _LOADED_LIBS["tvm_runtime_hpcc"] = load_lib_ctypes(
            package="tvm",
            target_name="tvm_runtime_hpcc",
            extra_lib_paths=[runtime_dir],
            mode="RTLD_LOCAL",
        )
    except (OSError, FileNotFoundError, RuntimeError):
        pass

    register_device_target_detector("hpcc", _detect_target_from_device)
    for name, namespace in script_namespaces().items():
        builder_op.register_script_namespace(name, namespace)

    import_module(f"{__name__}.intrinsics")


def script_namespaces(**_):
    """Return HPCC-owned TVMScript namespaces."""
    from .script import (  # pylint: disable=import-outside-toplevel
        HPCCNamespace,
    )
    from .tile.instructions import make_namespace  # pylint: disable=import-outside-toplevel

    hpcc = HPCCNamespace()
    hpcc.tile = make_namespace()
    return {
        "hpcc": hpcc,
    }


def script_namespace(**kwargs):
    """Return the HPCC TVMScript namespace object."""
    return script_namespaces(**kwargs)["hpcc"]


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BackendConfig",
    "intrinsics",
    "launch",
    "op",
    "register_backend",
    "script",
    "script_namespace",
    "script_namespaces",
    "tile",
]
