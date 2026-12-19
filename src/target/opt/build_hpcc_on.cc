/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 *  Build hpcc modules from source.
 *  requires hpcc to be available.
 *
 * \file build_hpcc.cc
 */
#if defined(__linux__)
#include <sys/stat.h>
#endif
#include <hcr/hc_runtime.h>
#include <hcr/hcrtc.h>

#include <cstdlib>

#include "../../runtime/hpcc/hpcc_common.h"
#include "../../runtime/hpcc/hpcc_module.h"
#include "../build_common.h"
#include "../source/codegen_hpcc.h"

namespace tvm {
namespace codegen {
using namespace hpcc;
#define HCRTC_CALL(x)                                                                        \
  {                                                                                          \
    hcrtcResult result = x;                                                                  \
    if (result != HCRTC_SUCCESS) {                                                           \
      LOG(FATAL) << "McrtcError: " #x " failed with error: " << hcrtcGetErrorString(result); \
    }                                                                                        \
  }

std::string FindHPCCIncludePath() {
#if defined(_WIN32)
  const std::string delimiter = "\\";
#else
  const std::string delimiter = "/";
#endif
  std::string hpcc_include_path;
  const char* hpcc_path_env = std::getenv("HPCC_PATH");
  if (hpcc_path_env != nullptr) {
    hpcc_include_path += hpcc_path_env;
    hpcc_include_path += delimiter + "include";
    return hpcc_include_path;
  }

#if defined(__linux__)
  struct stat st;
  hpcc_include_path = "/opt/hpcc/include";
  if (stat(hpcc_include_path.c_str(), &st) == 0) {
    return hpcc_include_path;
  }
#endif
  LOG(FATAL) << "Cannot find HPCC include path."
             << "HPCC_PATH is not set or HPCC is not installed in the default installation path."
             << "In other than linux, it is necessary to set HPCC_PATH.";
  return hpcc_include_path;
}

std::string FindCubridgeIncludePath() {
#if defined(_WIN32)
  const std::string delimiter = "\\";
#else
  const std::string delimiter = "/";
#endif
  std::string cubridge_include_path;
  const char* hpcc_path_env = std::getenv("HPCC_PATH");
  if (hpcc_path_env != nullptr) {
    cubridge_include_path += hpcc_path_env;
    cubridge_include_path += delimiter + "tools";
    cubridge_include_path += delimiter + "cu-bridge";
    cubridge_include_path += delimiter + "include";
    return cubridge_include_path;
  }

#if defined(__linux__)
  struct stat st;
  cubridge_include_path = "/opt/hpcc/tools/cu-bridge/include";
  if (stat(cubridge_include_path.c_str(), &st) == 0) {
    return cubridge_include_path;
  }
#endif
  LOG(FATAL) << "Cannot find cu-bridge include path."
             << "HPCC_PATH is not set or HPCC is not installed in the default installation path."
             << "In other than linux, it is necessary to set HPCC_PATH.";
  return cubridge_include_path;
}

std::string HCRTCCompile(const std::string& code, bool include_path = false) {
  std::vector<std::string> compile_params;
  std::vector<const char*> param_cstrings{};
  hcrtcProgram prog;
  std::string cc = "30";
  int major, minor;
  hcError_t e1 = hcDeviceGetAttribute(&major, hcDeviceAttributeComputeCapabilityMajor, 0);
  hcError_t e2 = hcDeviceGetAttribute(&minor, hcDeviceAttributeComputeCapabilityMinor, 0);

  if (e1 == hcSuccess && e2 == hcSuccess) {
    cc = std::to_string(major) + std::to_string(minor);
  } else {
    LOG(WARNING) << "cannot detect compute capability from your device, "
                 << "fall back to compute_30.";
  }
  // FIXME:
  compile_params.push_back("-arch=compute_" + cc);

  if (include_path) {
    std::string include_option = "--include-path=" + FindHPCCIncludePath();
    std::string include_cubridge_option = "--include-path=" + FindCubridgeIncludePath();

    compile_params.push_back(include_option);
    compile_params.push_back(include_cubridge_option);
  }

  for (const auto& string : compile_params) {
    param_cstrings.push_back(string.c_str());
  }
  HCRTC_CALL(hcrtcCreateProgram(&prog, code.c_str(), nullptr, 0, nullptr, nullptr));
  hcrtcResult compile_res = hcrtcCompileProgram(prog, param_cstrings.size(), param_cstrings.data());

  size_t log_size;
  HCRTC_CALL(hcrtcGetProgramLogSize(prog, &log_size));
  std::string log;
  log.resize(log_size);
  HCRTC_CALL(hcrtcGetProgramLog(prog, &log[0]));
  ICHECK_EQ(compile_res, HCRTC_SUCCESS) << log;
  size_t bitcode_size;
  HCRTC_CALL(hcrtcGetBitcodeSize(prog, &bitcode_size));

  std::string bitcode;
  bitcode.resize(bitcode_size);
  HCRTC_CALL(hcrtcGetBitcode(prog, &bitcode[0]));
  HCRTC_CALL(hcrtcDestroyProgram(&prog));

  return bitcode;
}

runtime::Module BuildHPCC(IRModule mod, Target target) {
  using tvm::runtime::Registry;
  bool output_ssa = false;
  CodeGenHPCC cg;
  cg.Init(output_ssa);

  Map<GlobalVar, PrimFunc> functions;
  for (auto [gvar, base_func] : mod->functions) {
    ICHECK(base_func->IsInstance<PrimFuncNode>()) << "CodeGenHPCC: Can only take PrimFunc";
    auto prim_func = Downcast<PrimFunc>(base_func);
    auto calling_conv = prim_func->GetAttr<Integer>(tvm::attr::kCallingConv);
    ICHECK(calling_conv == CallingConv::kDeviceKernelLaunch)
        << "CodeGenHPCC: expect calling_conv equals CallingConv::kDeviceKernelLaunch";
    functions.Set(gvar, prim_func);
  }

  for (auto [gvar, prim_func] : functions) {
    cg.DeclareFunction(gvar, prim_func);
  }
  for (auto [gvar, prim_func] : functions) {
    cg.AddFunction(gvar, prim_func);
  }

  std::string code = cg.Finish();

  if (const auto* f = Registry::Get("tvm_callback_hpcc_postproc")) {
    code = (*f)(code, target).operator std::string();
  }
  std::string fmt = "mcir";
  std::string mcir;
  const auto* f_enter = Registry::Get("target.TargetEnterScope");
  (*f_enter)(target);
  if (const auto* f = Registry::Get("tvm_callback_hpcc_compile")) {
    mcir = (*f)(code, target).operator std::string();
    // Dirty matching to check mcir vs mcbin.
    // TODO(tqchen) more reliable checks
    if (mcir[0] != '/') fmt = "mcbin";
  } else {
    mcir = HCRTCCompile(code, cg.need_include_path());
  }
  const auto* f_exit = Registry::Get("target.TargetExitScope");
  (*f_exit)(target);
  return HPCCModuleCreate(mcir, fmt, ExtractFuncInfo(mod), code);
}

TVM_REGISTER_GLOBAL("target.build.hpcc").set_body_typed(BuildHPCC);
TVM_REGISTER_PASS_CONFIG_OPTION("hpcc.kernels_output_dir", String);
}  // namespace codegen
}  // namespace tvm
