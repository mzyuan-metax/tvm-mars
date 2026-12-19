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

#ifndef TVM_RUNTIME_CONTRIB_HCBLAS_HCBLAS_UTILS_H_
#define TVM_RUNTIME_CONTRIB_HCBLAS_HCBLAS_UTILS_H_

#include <dlpack/dlpack.h>
#include <hcblas/hcblas.h>
#include <hcblas/hcblasLt.h>
#include <hcr/hc_runtime.h>
#include <hcr/hc_runtime_api.h>
#include <tvm/ffi/error.h>

#include <optional>

namespace tvm {
namespace contrib {

inline const char* GetMcblasErrorString(int error) {
  switch (error) {
    case HCBLAS_STATUS_NOT_INITIALIZED:
      return "HCBLAS_STATUS_NOT_INITIALIZED";
    case HCBLAS_STATUS_ALLOC_FAILED:
      return "HCBLAS_STATUS_ALLOC_FAILED";
    case HCBLAS_STATUS_INVALID_VALUE:
      return "HCBLAS_STATUS_INVALID_VALUE";
    case HCBLAS_STATUS_ARCH_MISMATCH:
      return "HCBLAS_STATUS_ARCH_MISMATCH";
    case HCBLAS_STATUS_MAPPING_ERROR:
      return "HCBLAS_STATUS_MAPPING_ERROR";
    case HCBLAS_STATUS_EXECUTION_FAILED:
      return "HCBLAS_STATUS_EXECUTION_FAILED";
    case HCBLAS_STATUS_INTERNAL_ERROR:
      return "HCBLAS_STATUS_INTERNAL_ERROR";
    case HCBLAS_STATUS_NOT_SUPPORTED:
      return "HCBLAS_STATUS_NOT_SUPPORTED";
    case HCBLAS_STATUS_LICENSE_ERROR:
      return "HCBLAS_STATUS_LICENSE_ERROR";
  }
  return "Unrecognized error";
}

#ifndef CHECK_HCBLAS_ERROR
#define CHECK_HCBLAS_ERROR(fn)                                                                    \
  do {                                                                                            \
    int error = static_cast<int>(fn);                                                             \
    TVM_FFI_ICHECK_EQ(error, HCBLAS_STATUS_SUCCESS) << "HCBLAS: " << GetMcblasErrorString(error); \
  } while (0)  // ; intentionally left off.
#endif  // CHECK_HCBLAS_ERROR

struct McBlasThreadEntry {
  McBlasThreadEntry();
  ~McBlasThreadEntry();
  hcblasHandle_t handle{nullptr};
  static McBlasThreadEntry* ThreadLocal(DLDevice curr_device);
};  // McBlasThreadEntry

struct McBlasLtThreadEntry {
  McBlasLtThreadEntry();
  ~McBlasLtThreadEntry();

  hcblasLtHandle_t handle{nullptr};
  hcblasLtMatmulPreference_t matmul_pref_desc{nullptr};
  void* workspace_ptr{nullptr};
  static constexpr const size_t workspace_size = 33554432;

  static McBlasLtThreadEntry* ThreadLocal(DLDevice curr_device);
};  // McBlasLtThreadEntry

inline hpccDataType_t GetHpccDataType(DLDataType type) {
  if (type.code == kDLInt) {
    switch (type.bits) {
      case 8:
        return HPCC_R_8I;
      case 32:
        return HPCC_R_32I;
    }
  } else if (type.code == kDLUInt) {
    switch (type.bits) {
      case 8:
        return HPCC_R_8U;
      case 32:
        return HPCC_R_32U;
    }
  } else if (type.code == kDLFloat) {
    switch (type.bits) {
      case 16:
        return HPCC_R_16F;
      case 32:
        return HPCC_R_32F;
      case 64:
        return HPCC_R_64F;
    }
  } else if (type.code == kDLBfloat) {
    switch (type.bits) {
      case 16:
        return HPCC_R_16BF;
    }
  }
  TVM_FFI_THROW(InternalError) << "Unsupported HPCC type";
}

/*! \brief Execute matrix multiply followed by the specified epilogue, using hcBLASLt. */
void CallMcblasLt(hcblasLtHandle_t hdl, hcStream_t stream,
                  hcblasLtMatmulPreference_t matmul_pref_desc, const DLTensor* A, const DLTensor* B,
                  const DLTensor* bias, const DLTensor* scaleA, const DLTensor* scaleB,
                  const DLTensor* C, bool transa, bool transb, void* workspace_ptr,
                  size_t workspace_size, hcblasLtEpilogue_t epilogue = HCBLASLT_EPILOGUE_DEFAULT,
                  std::optional<float> dq_scale = std::nullopt);

}  // namespace contrib
}  // namespace tvm

#endif  // TVM_RUNTIME_CONTRIB_HCBLAS_HCBLAS_UTILS_H_
