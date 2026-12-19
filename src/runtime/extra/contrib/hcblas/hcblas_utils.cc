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
 * \file Use external hcblas utils function
 */
#include "hcblas_utils.h"

#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include "../../../../backend/hpcc/runtime/hpcc_common.h"

namespace tvm {
namespace contrib {

McBlasThreadEntry::McBlasThreadEntry() { CHECK_HCBLAS_ERROR(hcblasCreate(&handle)); }

McBlasThreadEntry::~McBlasThreadEntry() {
  if (handle) {
    hcblasDestroy(handle);
    handle = nullptr;
  }
}

McBlasThreadEntry* McBlasThreadEntry::ThreadLocal(DLDevice curr_device) {
  static thread_local McBlasThreadEntry inst;
  McBlasThreadEntry* retval = &inst;
  hcStream_t stream =
      static_cast<hcStream_t>(TVMFFIEnvGetStream(curr_device.device_type, curr_device.device_id));
  CHECK_HCBLAS_ERROR(hcblasSetStream(retval->handle, stream));
  return retval;
}

McBlasLtThreadEntry::McBlasLtThreadEntry() {
  CHECK_HCBLAS_ERROR(hcblasLtCreate(&handle));
  CHECK_HCBLAS_ERROR(hcblasLtMatmulPreferenceCreate(&matmul_pref_desc));
  HPCC_CALL(hcMalloc(&workspace_ptr, workspace_size));
}

McBlasLtThreadEntry::~McBlasLtThreadEntry() {
  if (handle) {
    hcblasLtDestroy(handle);
    handle = nullptr;
  }
  if (matmul_pref_desc) {
    hcblasLtMatmulPreferenceDestroy(matmul_pref_desc);
    matmul_pref_desc = nullptr;
  }
  if (workspace_ptr != nullptr) {
    hcFree(workspace_ptr);
    workspace_ptr = nullptr;
  }
}

McBlasLtThreadEntry* McBlasLtThreadEntry::ThreadLocal(DLDevice curr_device) {
  static thread_local McBlasLtThreadEntry inst;
  return &inst;
}

}  // namespace contrib
}  // namespace tvm
