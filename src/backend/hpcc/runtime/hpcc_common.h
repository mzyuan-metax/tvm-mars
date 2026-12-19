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
 * \file hpcc_common.h
 * \brief Common utilities for HPCC
 */
#ifndef TVM_BACKEND_HPCC_RUNTIME_HPCC_COMMON_H_
#define TVM_BACKEND_HPCC_RUNTIME_HPCC_COMMON_H_

#include <hcr/hc_runtime_api.h>
// #include <hcr/mc_version.h>
#include <tvm/ffi/function.h>

#include <string>

#include "../../../runtime/workspace_pool.h"

namespace tvm {
namespace runtime {

#define HPCC_DRIVER_CALL(x)                                                        \
  {                                                                                \
    hcError_t result = x;                                                          \
    if (result != hcSuccess && result != hcErrorDeinitialized) {                   \
      TVM_FFI_THROW(InternalError)                                                 \
          << "HPCC Error: " #x " failed with error: " << hcGetErrorString(result); \
    }                                                                              \
  }

#define HPCC_CALL(func)                                                \
  {                                                                    \
    hcError_t e = (func);                                              \
    TVM_FFI_ICHECK(e == hcSuccess) << "HPCC: " << hcGetErrorString(e); \
  }

/*! \brief Thread local workspace */
class HPCCThreadEntry {
 public:
  /*! \brief The hpcc stream */
  hcStream_t stream{nullptr};
  /*! \brief thread local pool*/
  WorkspacePool pool;
  /*! \brief constructor */
  HPCCThreadEntry();
  // get the threadlocal workspace
  static HPCCThreadEntry* ThreadLocal();
};

/*!
 * \brief RAII guard that preserves the current HPCC device.
 *
 * Switches to the requested device during the guard's lifetime and restores
 * the previous device when it goes out of scope.
 */
class HPCCDeviceGuard {
 public:
  explicit HPCCDeviceGuard(int device_id) : previous_device_(-1), changed_(false) {
    if (hcGetDevice(&previous_device_) != hcSuccess) {
      return;
    }

    if (previous_device_ != device_id) {
      if (hcSetDevice(device_id) == hcSuccess) {
        changed_ = true;
      }
    }
  }

  ~HPCCDeviceGuard() noexcept {
    if (changed_) {
      (void)hcSetDevice(previous_device_);
    }
  }

 private:
  int previous_device_;
  bool changed_;
};

}  // namespace runtime
}  // namespace tvm
#endif  // TVM_BACKEND_HPCC_RUNTIME_HPCC_COMMON_H_
