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
"""Tests for HPCC architecture detection"""

import os
import subprocess
import unittest
from unittest.mock import patch

import pytest

import tvm
from tvm.support import htcc


class TestHpccArchDetection(unittest.TestCase):
    """Test cases for get_hpcc_arch function"""

    def test_env_hpcc_arch(self):
        """Test HPCC_ARCH environment variable is used when set"""
        with patch.dict(os.environ, {"HPCC_ARCH": "htcore2000"}):
            arch = htcc.get_hpcc_arch()
            self.assertEqual(arch, "htcore2000")

    def test_env_hpcc_arch_overrides_hpcc_path(self):
        """Test HPCC_ARCH takes priority even when hpcc_path is given"""
        with patch.dict(os.environ, {"HPCC_ARCH": "htcore3000"}):
            arch = htcc.get_hpcc_arch("/nonexistent")
            self.assertEqual(arch, "htcore3000")

    def test_hpcc_not_installed_default(self):
        """Test default arch is returned when HPCC is not installed"""
        with patch.dict(os.environ, {}, clear=True):
            with patch("os.path.exists", return_value=False):
                arch = htcc.get_hpcc_arch("/nonexistent")
                self.assertEqual(arch, "htcore1000")

    def test_hpcc_path_env_var(self):
        """Test HPCC_PATH environment variable is used as fallback path"""
        with patch.dict(os.environ, {"HPCC_PATH": "/custom/hpcc"}, clear=True):
            with patch("os.path.exists", return_value=True):
                with patch(
                    "subprocess.check_output",
                    return_value=b"Name: HTCORE1800\n",
                ):
                    arch = htcc.get_hpcc_arch()
                    self.assertEqual(arch, "htcore1800")

    def test_oserror_is_caught(self):
        """Test OSError (e.g. missing binary) is caught gracefully"""
        with patch.dict(os.environ, {}, clear=True):
            with patch("os.path.exists", return_value=True):
                with patch(
                    "subprocess.check_output",
                    side_effect=OSError("hpccinfo binary not found"),
                ):
                    arch = htcc.get_hpcc_arch("/valid/path")
                    self.assertEqual(arch, "htcore1000")


def test_hpcc_compile_callback_uses_backend_config_arch():
    config = '{"hpcc":{"compiler":"htcc","arch":"htcore1000","htcc":["-O1"]}}'
    with patch("tvm.support.htcc.subprocess.Popen", side_effect=RuntimeError("captured")) as popen:
        with pytest.raises(RuntimeError, match="captured"):
            htcc.tvm_callback_hpcc_compile("__global__ void kernel() {}", config)

    command = popen.call_args.args[0]
    assert "-offload-arch=htcore1000" in command
    assert "-O1" in command


def test_hpcc_backend_config_validation():
    from tvm.backend.config import copy_backend_config, parse_backend_config

    config = {"hpcc": {"compiler": "htcc", "htcc": ["-O1"]}}
    assert parse_backend_config('{"hpcc":{"compiler":"htcc","htcc":["-O1"]}}') == config
    assert copy_backend_config(config) == config
    target_config = tvm.target.Target({"kind": "hpcc", "backend_config": config}).attrs[
        "backend_config"
    ]
    assert copy_backend_config(target_config) == config

    with pytest.raises(ValueError, match="compiler must be 'htcc'"):
        copy_backend_config({"hpcc": {"compiler": "nvrtc"}})


def test_hpcc_compile_source_returns_compilation_result(monkeypatch):
    from tvm.backend.hpcc.compiler import CompilationResult, compile_source

    calls = []

    def compile_htcc(code, target_format, arch, options):
        calls.append((code, target_format, arch, options))
        return bytearray(b"artifact")

    monkeypatch.setattr(htcc, "compile_htcc", compile_htcc)
    result = compile_source(
        "kernel source",
        {"hpcc": {"compiler": "htcc", "arch": "htcore2000", "htcc": ["-O2"]}},
    )

    assert isinstance(result, CompilationResult)
    assert result.binary == b"artifact"
    assert result.target_format == "mcbin"
    assert result.config == {"hpcc": {"compiler": "htcc", "arch": "htcore2000", "htcc": ["-O2"]}}
    assert calls == [("kernel source", "mcbin", "htcore2000", ["-O2"])]


def test_hpcc_target_backend_config_reaches_compiler(monkeypatch):
    from tvm.backend.config import parse_backend_config
    from tvm.script import tirx as T

    calls = []

    def compile_htcc(code, target_format, arch, options):
        calls.append((target_format, arch, options))
        return bytearray(b"compiled")

    monkeypatch.setattr(htcc, "compile_htcc", compile_htcc)

    @T.function
    def kernel(A: T.Tensor((1,), "float32")):
        with T.launch_thread("threadIdx.x", 1) as tx:
            A[tx] = T.float32(1)

    target = {
        "kind": "hpcc",
        "mcpu": "htcore1000",
        "backend_config": {"hpcc": {"compiler": "htcc", "htcc": ["-O1"]}},
    }
    result = tvm.tirx.compile(kernel, target=target)
    assert parse_backend_config(result.mod.imports[0].inspect_source("backend_config")) == {
        "hpcc": {"arch": "htcore1000", "compiler": "htcc", "htcc": ["-O1"]}
    }
    assert calls == [("mcbin", "htcore1000", ["-O1"])]


def test_hpcc_get_arch_calledprocesserror_is_caught():
    with patch.dict(os.environ, {}, clear=True):
        with patch("os.path.exists", return_value=True):
            with patch(
                "subprocess.check_output", side_effect=subprocess.CalledProcessError(1, "hpccinfo")
            ):
                assert htcc.get_hpcc_arch("/valid/path") == "htcore1000"


def test_hpcc_get_arch_hpccinfo_parsing():
    with patch.dict(os.environ, {}, clear=True):
        with patch("os.path.exists", return_value=True):
            with patch("subprocess.check_output", return_value=b"Name: HTCORE2000\n"):
                assert htcc.get_hpcc_arch("/valid/path") == "htcore2000"


def test_hpcc_get_arch_hpccinfo_parsing_no_match():
    with patch.dict(os.environ, {}, clear=True):
        with patch("os.path.exists", return_value=True):
            with patch("subprocess.check_output", return_value=b"Name: UNKNOWN_DEVICE\n"):
                assert htcc.get_hpcc_arch("/valid/path") == "htcore1000"


if __name__ == "__main__":
    unittest.main()
