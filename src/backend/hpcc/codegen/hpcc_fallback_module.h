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
 * \file hpcc_fallback_module.h
 * \brief Codegen-facing HPCC module factory.
 */
#ifndef TVM_BACKEND_HPCC_CODEGEN_HPCC_FALLBACK_MODULE_H_
#define TVM_BACKEND_HPCC_CODEGEN_HPCC_FALLBACK_MODULE_H_

#include <tvm/ffi/container/map.h>
#include <tvm/ffi/extra/json.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/support/env.h>
#include <tvm/target/target.h>

#include <utility>

#include "../../../runtime/metadata.h"

namespace tvm {
namespace target {

ffi::Module HPCCFallbackModuleCreate(ffi::Bytes data, ffi::String fmt,
                                     ffi::Map<ffi::String, runtime::FunctionInfo> fmap,
                                     ffi::String hpcc_source, ffi::String backend_config);

inline ffi::String HPCCBackendConfig(const Target& target) {
  namespace json = tvm::ffi::json;
  json::Object hpcc_config;
  auto backend_config = target->GetAttr<ffi::Map<ffi::String, ffi::Any>>("backend_config");
  if (backend_config.has_value()) {
    auto hpcc = backend_config.value().Get("hpcc");
    if (hpcc.has_value()) {
      auto hpcc_settings = hpcc.value().cast<ffi::Map<ffi::String, ffi::Any>>();
      for (const auto& [key, value] : hpcc_settings) {
        hpcc_config.Set(key, value);
      }
    }
  }
  if (!hpcc_config.count("arch")) {
    hpcc_config.Set("arch", target->GetAttr<ffi::String>("mcpu").value_or(ffi::String()));
  }
  json::Object config;
  config.Set("hpcc", std::move(hpcc_config));
  return ffi::String(json::Stringify(config));
}

inline ffi::Module HPCCModuleCreateWithFallback(ffi::Bytes source, const Target& target,
                                                ffi::Map<ffi::String, runtime::FunctionInfo> fmap) {
  ffi::String source_text(source.data(), source.size());
  ffi::String config = HPCCBackendConfig(target);
  if (tvm::support::GetEnv<bool>("TVM_COMPILE_FORCE_FALLBACK", false)) {
    return HPCCFallbackModuleCreate(std::move(source), "hpcc", std::move(fmap),
                                    std::move(source_text), std::move(config));
  }
  auto fcreate = ffi::Function::GetGlobal("ffi.Module.create.hpcc");
  if (!fcreate.has_value()) {
    return HPCCFallbackModuleCreate(std::move(source), "hpcc", std::move(fmap),
                                    std::move(source_text), std::move(config));
  }

  return (*fcreate)(std::move(source), "hpcc", std::move(fmap), std::move(source_text),
                    std::move(config))
      .cast<ffi::Module>();
}

}  // namespace target
}  // namespace tvm

#endif  // TVM_BACKEND_HPCC_CODEGEN_HPCC_FALLBACK_MODULE_H_
