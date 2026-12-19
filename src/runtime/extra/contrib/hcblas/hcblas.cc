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
 * \file Use external hcblas library call.
 */
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>

#include "../../../../../3rdparty/compiler-rt/builtin_fp16.h"
#include "../cblas/gemm_common.h"
#include "hcblas_utils.h"

namespace tvm {
namespace contrib {

inline hcblasOperation_t HCBLASBooleanToTranspose(bool item) {
  return item ? HCBLAS_OP_T : HCBLAS_OP_N;
}

// @FIXME:
inline void HCBLASTryEnableTensorCore(hcblasHandle_t hdl) {
  // TensorCores are only supported in hcblas 9.0 or higher
  int version;
  CHECK_HCBLAS_ERROR(hcblasGetVersion(hdl, &version));
  if (version >= 9000) CHECK_HCBLAS_ERROR(hcblasSetMathMode(hdl, HCBLAS_DEFAULT_MATH));
}

struct McblasHgemmOp {
  typedef half TDatatype;
  hcblasHandle_t handle;
  explicit McblasHgemmOp(hcblasHandle_t hdl) : handle(hdl) {}

  void operator()(bool ta, bool tb, int M, int N, int K, half alpha, half* A, int lda, half* B,
                  int ldb, half beta, half* C, int ldc) {
    CHECK_HCBLAS_ERROR(hcblasHgemm(handle, HCBLASBooleanToTranspose(ta),
                                   HCBLASBooleanToTranspose(tb), M, N, K, &alpha, A, lda, B, ldb,
                                   &beta, C, ldc));
  }
};

struct McblasSgemmOp {
  typedef float TDatatype;
  hcblasHandle_t handle;
  explicit McblasSgemmOp(hcblasHandle_t hdl) : handle(hdl) {}

  void operator()(bool ta, bool tb, int M, int N, int K, float alpha, float* A, int lda, float* B,
                  int ldb, float beta, float* C, int ldc) {
    CHECK_HCBLAS_ERROR(hcblasSgemm(handle, HCBLASBooleanToTranspose(ta),
                                   HCBLASBooleanToTranspose(tb), M, N, K, &alpha, A, lda, B, ldb,
                                   &beta, C, ldc));
  }
};

struct McblasDgemmOp {
  typedef double TDatatype;
  hcblasHandle_t handle;
  explicit McblasDgemmOp(hcblasHandle_t hdl) : handle(hdl) {}
  void operator()(bool ta, bool tb, int M, int N, int K, double alpha, double* A, int lda,
                  double* B, int ldb, double beta, double* C, int ldc) {
    CHECK_HCBLAS_ERROR(hcblasDgemm(handle, HCBLASBooleanToTranspose(ta),
                                   HCBLASBooleanToTranspose(tb), M, N, K, &alpha, A, lda, B, ldb,
                                   &beta, C, ldc));
  }
};

struct McblasHgemmBatchOp {
  typedef half TDatatype;
  hcblasHandle_t handle;
  explicit McblasHgemmBatchOp(hcblasHandle_t hdl) : handle(hdl) {}
  void operator()(int batch_size, bool ta, bool tb, int M, int N, int K, half alpha, half* A,
                  int a_stride, int lda, half* B, int b_stride, int ldb, half beta, half* C,
                  int c_stride, int ldc) {
    CHECK_HCBLAS_ERROR(hcblasHgemmStridedBatched(
        handle, HCBLASBooleanToTranspose(ta), HCBLASBooleanToTranspose(tb), M, N, K, &alpha, A, lda,
        a_stride, B, ldb, b_stride, &beta, C, ldc, c_stride, batch_size));
  }
};

struct McblasSgemmBatchOp {
  typedef float TDatatype;
  hcblasHandle_t handle;
  explicit McblasSgemmBatchOp(hcblasHandle_t hdl) : handle(hdl) {}
  void operator()(int batch_size, bool ta, bool tb, int M, int N, int K, float alpha, float* A,
                  int a_stride, int lda, float* B, int b_stride, int ldb, float beta, float* C,
                  int c_stride, int ldc) {
    CHECK_HCBLAS_ERROR(hcblasSgemmStridedBatched(
        handle, HCBLASBooleanToTranspose(ta), HCBLASBooleanToTranspose(tb), M, N, K, &alpha, A, lda,
        a_stride, B, ldb, b_stride, &beta, C, ldc, c_stride, batch_size));
  }
};

struct McblasDgemmBatchOp {
  typedef double TDatatype;
  hcblasHandle_t handle;
  explicit McblasDgemmBatchOp(hcblasHandle_t hdl) : handle(hdl) {}
  void operator()(int batch_size, bool ta, bool tb, int M, int N, int K, double alpha, double* A,
                  int a_stride, int lda, double* B, int b_stride, int ldb, double beta, double* C,
                  int c_stride, int ldc) {
    CHECK_HCBLAS_ERROR(hcblasDgemmStridedBatched(
        handle, HCBLASBooleanToTranspose(ta), HCBLASBooleanToTranspose(tb), M, N, K, &alpha, A, lda,
        a_stride, B, ldb, b_stride, &beta, C, ldc, c_stride, batch_size));
  }
};

// Check hcblas supported mix-precision computation type and return computeType
bool CheckMixPrecisionType(DLDataType in_dtype, DLDataType out_dtype, bool int_support = true) {
  if (int_support && out_dtype == DLDataType{kDLInt, 32, 1}) {
    return in_dtype == DLDataType{kDLInt, 8, 1};
  } else if (out_dtype == DLDataType{kDLFloat, 32, 1}) {
    return in_dtype == DLDataType{kDLInt, 8, 1} || in_dtype == DLDataType{kDLFloat, 16, 1} ||
           in_dtype == DLDataType{kDLBfloat, 16, 1};
  } else {
    return false;
  }
}

int roundoff(int v, int d) { return (v + d - 1) / d * d; }

void CallMcblasLt(hcblasLtHandle_t hdl, hcStream_t stream,
                  hcblasLtMatmulPreference_t matmul_pref_desc, const DLTensor* A, const DLTensor* B,
                  const DLTensor* bias, const DLTensor* scaleA, const DLTensor* scaleB,
                  const DLTensor* C, bool transa, bool transb, void* workspace_ptr,
                  size_t workspace_size, hcblasLtEpilogue_t epilogue,
                  std::optional<float> dq_scale) {
  TVM_FFI_ICHECK(A->dtype == B->dtype);
  // Reversed strides indicates an in-place transpose operation.
  transa = IsInPlaceTransposed(A) ? !transa : transa;
  transb = IsInPlaceTransposed(B) ? !transb : transb;

  auto compute_type = HCBLAS_COMPUTE_32F;
  auto scale_type = HPCC_R_32F;
  hpccDataType_t ab_type = HPCC_R_32F;
  hpccDataType_t c_type = HPCC_R_32F;
  float one_fp32 = 1.0;
  float zero_fp32 = 0.0;
  int32_t one_i32 = 1;
  int32_t zero_i32 = 0;
  // Pass dequantization scale through the "alpha" parameter. If there is no dequantization after
  // matmul, then alpha == 1.0
  float alpha_value = dq_scale.value_or(one_fp32);
  void* alpha = &alpha_value;
  void* beta = &zero_fp32;

  if (A->dtype == DLDataType{kDLFloat, 16, 1}) {
    ab_type = HPCC_R_16F;
  } else if (A->dtype == DLDataType{kDLBfloat, 16, 1}) {
    ab_type = HPCC_R_16BF;
  } else if (A->dtype == DLDataType{kDLInt, 8, 1}) {
    ab_type = HPCC_R_8I;
  } else if (A->dtype == DLDataType{kDLFloat8_e4m3fn, 8, 1}) {
    TVM_FFI_ICHECK((B->dtype == DLDataType{kDLFloat8_e4m3fn, 8, 1}));
    ab_type = HPCC_R_8F_E4M3;
  }

  if (C->dtype == DLDataType{kDLFloat, 16, 1}) {
    c_type = HPCC_R_16F;
  } else if (C->dtype == DLDataType{kDLBfloat, 16, 1}) {
    c_type = HPCC_R_16BF;
  } else if (C->dtype == DLDataType{kDLInt, 32, 1}) {
    c_type = HPCC_R_32I;
    compute_type = HCBLAS_COMPUTE_32I;
    scale_type = HPCC_R_32I;
    alpha = &one_i32;
    beta = &zero_i32;
  }

  hcblasLtMatmulDesc_t op_desc;
  hcblasOperation_t op_transa = HCBLASBooleanToTranspose(transa);
  hcblasOperation_t op_transb = HCBLASBooleanToTranspose(transb);

  CHECK_HCBLAS_ERROR(hcblasLtMatmulDescCreate(&op_desc, compute_type, scale_type));
  CHECK_HCBLAS_ERROR(hcblasLtMatmulDescSetAttribute(op_desc, HCBLASLT_MATMUL_DESC_TRANSA,
                                                    &op_transb, sizeof(op_transb)));
  CHECK_HCBLAS_ERROR(hcblasLtMatmulDescSetAttribute(op_desc, HCBLASLT_MATMUL_DESC_TRANSB,
                                                    &op_transa, sizeof(op_transa)));

  if (bias != nullptr) {
    CHECK_HCBLAS_ERROR(hcblasLtMatmulDescSetAttribute(op_desc, HCBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                      &bias->data, sizeof(float*)));
  }

  if (scaleA != nullptr) {
    auto scaleA_data = static_cast<char*>(scaleA->data) + scaleA->byte_offset;
    CHECK_HCBLAS_ERROR(hcblasLtMatmulDescSetAttribute(op_desc, HCBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                      &scaleA_data, sizeof(float*)));
  }
  if (scaleB != nullptr) {
    auto scaleB_data = static_cast<char*>(scaleB->data) + scaleB->byte_offset;
    CHECK_HCBLAS_ERROR(hcblasLtMatmulDescSetAttribute(op_desc, HCBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                      &scaleB_data, sizeof(float*)));
  }

  if (epilogue != HCBLASLT_EPILOGUE_DEFAULT) {
    CHECK_HCBLAS_ERROR(hcblasLtMatmulDescSetAttribute(op_desc, HCBLASLT_MATMUL_DESC_EPILOGUE,
                                                      &epilogue, sizeof(epilogue)));
  }

  int batch_offset_A = A->ndim - 2;
  int batch_offset_B = B->ndim - 2;

  int M = ColumnCount(B, transb, batch_offset_B);
  int N = RowCount(A, transa, batch_offset_A);
  int K = ColumnCount(A, transa, batch_offset_A);
  bool use_batched_gemm = A->ndim > 2 || B->ndim > 2;
  // If A is batched but B is not, flatten all non-reduction axes of A to use the regular GEMM.
  // This trick is only applicable if batch axes and the other spatial axis (M or N) are
  // adjacent in both the input and the output matrix. In particular, if A is of shape (M, K)
  // and B matrix is of shape (Batch, N, K) with transb = true, the output shape
  // is (Batch, M, N). Since the Batch and the N axes are not adjacent in the output, we cannot
  // use the regular GEMM if only B is batched.
  if (A->ndim > 2 && B->ndim == 2 && transa == false) {
    N = 1;
    for (int i = 0; i < A->ndim - 1; ++i) {
      N *= A->shape[i];
    }
    use_batched_gemm = false;
  }

  int lda = transb ? K : M;
  int ldb = transa ? N : K;
  int ldc = M;

  hcblasLtMatrixLayout_t A_desc, B_desc, C_desc;
  CHECK_HCBLAS_ERROR(
      hcblasLtMatrixLayoutCreate(&A_desc, ab_type, !transb ? M : K, !transb ? K : M, lda));
  CHECK_HCBLAS_ERROR(
      hcblasLtMatrixLayoutCreate(&B_desc, ab_type, !transa ? K : N, !transa ? N : K, ldb));
  CHECK_HCBLAS_ERROR(hcblasLtMatrixLayoutCreate(&C_desc, c_type, M, N, ldc));

  if (use_batched_gemm) {
    auto get_batch_count = [](int64_t* shape, int batch_offset) {
      int64_t count = 1;
      for (int i = 0; i < batch_offset; ++i) {
        count *= shape[i];
      }
      return count;
    };
    auto set_batch = [](hcblasLtMatrixLayout_t mat_desc, int batch_count, int64_t batch_stride) {
      CHECK_HCBLAS_ERROR(hcblasLtMatrixLayoutSetAttribute(
          mat_desc, HCBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
      CHECK_HCBLAS_ERROR(
          hcblasLtMatrixLayoutSetAttribute(mat_desc, HCBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                           &batch_stride, sizeof(batch_stride)));
    };

    int batch_count_A = get_batch_count(A->shape, batch_offset_A);
    int batch_count_B = get_batch_count(B->shape, batch_offset_B);
    int batch_count_C = get_batch_count(C->shape, C->ndim - 2);
    int64_t batch_stride_A = M * K;
    int64_t batch_stride_B = K * N;
    int64_t batch_stride_C = M * N;

    // hcBLASLt does not seem to support batched GEMM with one of matrices having
    // one batch (with batch_stride 0).
    TVM_FFI_ICHECK_EQ(batch_count_A, batch_count_B);

    set_batch(A_desc, batch_count_A, batch_stride_A);
    set_batch(B_desc, batch_count_B, batch_stride_B);
    set_batch(C_desc, batch_count_C, batch_stride_C);
  }

  auto A_data = static_cast<char*>(A->data) + A->byte_offset;
  auto B_data = static_cast<char*>(B->data) + B->byte_offset;
  auto C_data = static_cast<char*>(C->data) + C->byte_offset;

  hcblasLtMatmulPreferenceSetAttribute(matmul_pref_desc, HCBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                       &workspace_size, sizeof(size_t));

  hcblasLtMatmulHeuristicResult_t heuristic_result = {};
  int returned_result = 0;
  CHECK_HCBLAS_ERROR(hcblasLtMatmulAlgoGetHeuristic(hdl, op_desc, A_desc, B_desc, C_desc, C_desc,
                                                    matmul_pref_desc, 1, &heuristic_result,
                                                    &returned_result));
  if (returned_result == 0) {
    CHECK_HCBLAS_ERROR(HCBLAS_STATUS_NOT_SUPPORTED);
  }

  CHECK_HCBLAS_ERROR(hcblasLtMatmul(hdl, op_desc, alpha, B_data, A_desc, A_data, B_desc, beta,
                                    C_data, C_desc, C_data, C_desc, &heuristic_result.algo,
                                    workspace_ptr, workspace_size, stream));

  hcblasLtMatmulDescDestroy(op_desc);
  hcblasLtMatrixLayoutDestroy(A_desc);
  hcblasLtMatrixLayoutDestroy(B_desc);
  hcblasLtMatrixLayoutDestroy(C_desc);
}

inline void CallLtIgemm(ffi::PackedArgs args, ffi::Any* ret, hcblasLtHandle_t hdl,
                        hcStream_t stream) {
  auto A = args[0].cast<DLTensor*>();
  auto B = args[1].cast<DLTensor*>();
  auto C = args[2].cast<DLTensor*>();
  bool transa = args[3].cast<bool>();
  bool transb = args[4].cast<bool>();
  // Reversed strides indicates an in-place transpose operation.
  transa = IsInPlaceTransposed(A) ? !transa : transa;
  transb = IsInPlaceTransposed(B) ? !transb : transb;
  int M = ColumnCount(B, transb);
  int N = RowCount(A, transa);
  int K = ColumnCount(A, transa);
  int N_out = ColumnCount(C, false);
  int m = M;
  int n = m;
  int k = m;
  int lda = M * K / (roundoff(K, 32) / 32);
  int ldb = K * N / (roundoff(K, 32) / 32);
  int ldc = M * N_out / (roundoff(N_out, 32) / 32);
  TVM_FFI_ICHECK_EQ(A->ndim, 2);
  TVM_FFI_ICHECK_EQ(B->ndim, 2);
  TVM_FFI_ICHECK_EQ(C->ndim, 2);

  TVM_FFI_ICHECK_EQ(ElementStride(A), 1);
  TVM_FFI_ICHECK_EQ(ElementStride(B), 1);
  TVM_FFI_ICHECK_EQ(ElementStride(C), 1);

  TVM_FFI_ICHECK(A->dtype == B->dtype);
  TVM_FFI_ICHECK((A->dtype == DLDataType{kDLInt, 8, 1}));
  TVM_FFI_ICHECK((C->dtype == DLDataType{kDLInt, 32, 1}));

  TVM_FFI_ICHECK(CheckMixPrecisionType(A->dtype, C->dtype)) << "Unsupported data type";
  int32_t alpha = args.size() > 5 ? args[5].cast<int32_t>() : 1;
  int32_t beta = args.size() > 6 ? args[6].cast<int32_t>() : 0;
  hcblasLtMatrixLayout_t Adesc = nullptr, Bdesc = nullptr, Cdesc = nullptr;
  auto A_data = reinterpret_cast<void*>(static_cast<char*>(A->data) + A->byte_offset);
  auto B_data = reinterpret_cast<void*>(static_cast<char*>(B->data) + B->byte_offset);
  auto C_data = reinterpret_cast<void*>(static_cast<char*>(C->data) + C->byte_offset);

  hcblasLtOrder_t order_COL32 = HCBLASLT_ORDER_COL32;
  hcblasLtOrder_t order_COL4_4R2_8C = HCBLASLT_ORDER_COL4_4R2_8C;
  hcblasLtMatmulDesc_t operationDesc = nullptr;
  CHECK_HCBLAS_ERROR(hcblasLtMatmulDescCreate(&operationDesc, HCBLAS_COMPUTE_32I, HPCC_R_32I));
  hcblasOperation_t opTransA = HCBLASBooleanToTranspose(transa);
  hcblasOperation_t opTransB = HCBLASBooleanToTranspose(transb);
  CHECK_HCBLAS_ERROR(hcblasLtMatmulDescSetAttribute(operationDesc, HCBLASLT_MATMUL_DESC_TRANSA,
                                                    &opTransA, sizeof(opTransA)));
  CHECK_HCBLAS_ERROR(hcblasLtMatmulDescSetAttribute(operationDesc, HCBLASLT_MATMUL_DESC_TRANSB,
                                                    &opTransB, sizeof(opTransB)));
  // Create descriptors for the original matrices
  CHECK_HCBLAS_ERROR(hcblasLtMatrixLayoutCreate(&Adesc, HPCC_R_8I, opTransA == HCBLAS_OP_N ? m : k,
                                                opTransA == HCBLAS_OP_N ? k : m, lda));
  CHECK_HCBLAS_ERROR(hcblasLtMatrixLayoutCreate(&Bdesc, HPCC_R_8I, opTransB == HCBLAS_OP_N ? k : n,
                                                opTransB == HCBLAS_OP_N ? n : k, ldb));
  CHECK_HCBLAS_ERROR(hcblasLtMatrixLayoutCreate(&Cdesc, HPCC_R_32I, m, n, ldc));

  CHECK_HCBLAS_ERROR(hcblasLtMatrixLayoutSetAttribute(Adesc, HCBLASLT_MATRIX_LAYOUT_ORDER,
                                                      &order_COL32, sizeof(order_COL32)));
  CHECK_HCBLAS_ERROR(hcblasLtMatrixLayoutSetAttribute(
      Bdesc, HCBLASLT_MATRIX_LAYOUT_ORDER, &order_COL4_4R2_8C, sizeof(order_COL4_4R2_8C)));
  CHECK_HCBLAS_ERROR(hcblasLtMatrixLayoutSetAttribute(Cdesc, HCBLASLT_MATRIX_LAYOUT_ORDER,
                                                      &order_COL32, sizeof(order_COL32)));

  CHECK_HCBLAS_ERROR(hcblasLtMatmul(hdl, operationDesc, &alpha, B_data, Adesc, A_data, Bdesc, &beta,
                                    C_data, Cdesc, C_data, Cdesc, nullptr, nullptr, 0, stream));
}

inline void CallGemmEx(ffi::PackedArgs args, ffi::Any* ret, hcblasHandle_t hdl) {
  auto A = args[0].cast<DLTensor*>();
  auto B = args[1].cast<DLTensor*>();
  auto C = args[2].cast<DLTensor*>();
  bool transa = args[3].cast<bool>();
  bool transb = args[4].cast<bool>();
  TVM_FFI_ICHECK_EQ(A->ndim, 2);
  TVM_FFI_ICHECK_EQ(B->ndim, 2);
  TVM_FFI_ICHECK_EQ(C->ndim, 2);

  TVM_FFI_ICHECK_EQ(ElementStride(A), 1);
  TVM_FFI_ICHECK_EQ(ElementStride(B), 1);
  TVM_FFI_ICHECK_EQ(ElementStride(C), 1);

  TVM_FFI_ICHECK(A->dtype == B->dtype);

  // C can never be transposed.
  TVM_FFI_ICHECK(!IsInPlaceTransposed(C));

  // Reversed strides indicates an in-place transpose operation.
  transa = IsInPlaceTransposed(A) ? !transa : transa;
  transb = IsInPlaceTransposed(B) ? !transb : transb;

  TVM_FFI_ICHECK(CheckMixPrecisionType(A->dtype, C->dtype)) << "Unsupported data type";
  TVM_FFI_ICHECK((!(A->dtype == DLDataType{kDLInt, 8, 1}) || ColumnStride(A) % 4 == 0))
      << "leading dimension must divide 4 for int8 gemm";
  TVM_FFI_ICHECK((!(B->dtype == DLDataType{kDLInt, 8, 1}) || ColumnStride(B) % 4 == 0))
      << "leading dimension must divide 4 for int8 gemm";
  double alpha = args.size() > 5 ? args[5].cast<double>() : 1.0;
  double beta = args.size() > 6 ? args[6].cast<double>() : 0.0;

  hpccDataType_t hpcc_in_type = GetHpccDataType(A->dtype);
  hpccDataType_t hpcc_out_type = GetHpccDataType(C->dtype);
  hcblasGemmAlgo_t algo = HCBLAS_GEMM_DEFAULT;
  void *alpha_ptr = nullptr, *beta_ptr = nullptr;
  auto alpha_int = static_cast<int32_t>(alpha);
  auto beta_int = static_cast<int32_t>(beta);
  auto alpha_float = static_cast<float>(alpha);
  auto beta_float = static_cast<float>(beta);
  if (C->dtype.code == kDLInt) {
    alpha_ptr = &alpha_int;
    beta_ptr = &beta_int;
  } else if (C->dtype.code == kDLFloat) {
    alpha_ptr = &alpha_float;
    beta_ptr = &beta_float;
  }

  auto A_data = reinterpret_cast<void*>(static_cast<char*>(A->data) + A->byte_offset);
  auto B_data = reinterpret_cast<void*>(static_cast<char*>(B->data) + B->byte_offset);
  auto C_data = reinterpret_cast<void*>(static_cast<char*>(C->data) + C->byte_offset);

  CHECK_HCBLAS_ERROR(
      hcblasGemmEx(hdl, HCBLASBooleanToTranspose(transb), HCBLASBooleanToTranspose(transa),
                   ColumnCount(B, transb), RowCount(A, transa), ColumnCount(A, transa), alpha_ptr,
                   B_data, hpcc_in_type, ColumnStride(B), A_data, hpcc_in_type, ColumnStride(A),
                   beta_ptr, C_data, hpcc_out_type, ColumnStride(C), hpcc_out_type, algo));
}

inline void CallBatchGemmEx(ffi::PackedArgs args, ffi::Any* ret, hcblasHandle_t hdl) {
  auto A = args[0].cast<DLTensor*>();
  auto B = args[1].cast<DLTensor*>();
  auto C = args[2].cast<DLTensor*>();
  bool transa = args[3].cast<bool>();
  bool transb = args[4].cast<bool>();
  TVM_FFI_ICHECK_EQ(A->ndim, 3);
  TVM_FFI_ICHECK_EQ(B->ndim, 3);
  TVM_FFI_ICHECK_EQ(C->ndim, 3);

  int batch_size = BatchCount3D(C);
  TVM_FFI_ICHECK_EQ(ElementStride3D(A), 1);
  TVM_FFI_ICHECK_EQ(ElementStride3D(B), 1);
  TVM_FFI_ICHECK_EQ(ElementStride3D(C), 1);

  TVM_FFI_ICHECK(A->dtype == B->dtype);

  // C can never be transposed.
  TVM_FFI_ICHECK(!IsInPlaceTransposed3D(C));

  // Reversed strides indicates an in-place transpose operation.
  transa = IsInPlaceTransposed3D(A) ? !transa : transa;
  transb = IsInPlaceTransposed3D(B) ? !transb : transb;

  TVM_FFI_ICHECK(CheckMixPrecisionType(A->dtype, C->dtype, true)) << "Unsupported data type";
  TVM_FFI_ICHECK((!(A->dtype == DLDataType{kDLInt, 8, 1}) || ColumnStride3D(A) % 4 == 0))
      << "leading dimension must divide 4 for int8 gemm";
  TVM_FFI_ICHECK((!(B->dtype == DLDataType{kDLInt, 8, 1}) || ColumnStride3D(B) % 4 == 0))
      << "leading dimension must divide 4 for int8 gemm";
  double alpha = args.size() > 5 ? args[5].cast<double>() : 1.0;
  double beta = args.size() > 6 ? args[6].cast<double>() : 0.0;

  int A_stride = A->shape[1] * A->shape[2];
  int B_stride = B->shape[1] * B->shape[2];
  int C_stride = C->shape[1] * C->shape[2];

  // Broadcast A or B by changing its stride.
  int batch_size_a = BatchCount3D(A);
  int batch_size_b = BatchCount3D(B);
  if (batch_size_a != batch_size_b) {
    if (batch_size_a == 1) {
      A_stride = 0;
    } else if (batch_size_b == 1) {
      B_stride = 0;
    }
  } else {
    TVM_FFI_ICHECK_EQ(batch_size_a, batch_size);
    TVM_FFI_ICHECK_EQ(batch_size_b, batch_size);
  }

  hpccDataType_t hpcc_in_type = GetHpccDataType(A->dtype);
  hpccDataType_t hpcc_out_type = GetHpccDataType(C->dtype);
  hcblasGemmAlgo_t algo = HCBLAS_GEMM_DEFAULT;
  void *alpha_ptr = nullptr, *beta_ptr = nullptr;
  auto alpha_int = static_cast<int32_t>(alpha);
  auto beta_int = static_cast<int32_t>(beta);
  auto alpha_float = static_cast<float>(alpha);
  auto beta_float = static_cast<float>(beta);
  if (C->dtype.code == kDLInt) {
    alpha_ptr = &alpha_int;
    beta_ptr = &beta_int;
  } else if (C->dtype.code == kDLFloat) {
    alpha_ptr = &alpha_float;
    beta_ptr = &beta_float;
  }

  auto A_data = reinterpret_cast<void*>(static_cast<char*>(A->data) + A->byte_offset);
  auto B_data = reinterpret_cast<void*>(static_cast<char*>(B->data) + B->byte_offset);
  auto C_data = reinterpret_cast<void*>(static_cast<char*>(C->data) + C->byte_offset);
  CHECK_HCBLAS_ERROR(hcblasGemmStridedBatchedEx(
      hdl, HCBLASBooleanToTranspose(transb), HCBLASBooleanToTranspose(transa),
      ColumnCount3D(B, transb), RowCount3D(A, transa), ColumnCount3D(A, transa), alpha_ptr, B_data,
      hpcc_in_type, ColumnStride3D(B), B_stride, A_data, hpcc_in_type, ColumnStride3D(A), A_stride,
      beta_ptr, C_data, hpcc_out_type, ColumnStride3D(C), C_stride, batch_size, hpcc_out_type,
      algo));
}

// matrix multiplication for row major
TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def_packed(
      "tvm.contrib.hcblas.matmul", [](ffi::PackedArgs args, ffi::Any* ret) {
        auto A = args[0].cast<DLTensor*>();
        auto C = args[2].cast<DLTensor*>();

        McBlasThreadEntry* entry_ptr = McBlasThreadEntry::ThreadLocal(A->device);

        HCBLASTryEnableTensorCore(entry_ptr->handle);

        if (A->dtype == C->dtype) {
          TVM_FFI_ICHECK((A->dtype == DLDataType{kDLFloat, 16, 1} ||
                          A->dtype == DLDataType{kDLFloat, 32, 1} ||
                          A->dtype == DLDataType{kDLFloat, 64, 1}));

          if (A->dtype == DLDataType{kDLFloat, 16, 1})
            CallGemm(args, ret, McblasHgemmOp(entry_ptr->handle));
          else if (A->dtype == DLDataType{kDLFloat, 32, 1})
            CallGemm(args, ret, McblasSgemmOp(entry_ptr->handle));
          else
            CallGemm(args, ret, McblasDgemmOp(entry_ptr->handle));
        } else {
          CallGemmEx(args, ret, entry_ptr->handle);
        }
      });
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def_packed("tvm.contrib.hcblaslt.matmul", [](ffi::PackedArgs args,
                                                                 ffi::Any* ret) {
    auto A = args[0].cast<DLTensor*>();

    McBlasThreadEntry* entry_ptr = McBlasThreadEntry::ThreadLocal(A->device);

    HCBLASTryEnableTensorCore(entry_ptr->handle);

    TVM_FFI_ICHECK((A->dtype == DLDataType{kDLInt, 8, 1})) << "Expects dtype to be int8\n";
    hcblasLtHandle_t ltHandle;
    CHECK_HCBLAS_ERROR(hcblasLtCreate(&ltHandle));
    hcStream_t stream = static_cast<hcStream_t>(TVMFFIEnvGetStream(kDLHPCC, A->device.device_id));
    CallLtIgemm(args, ret, ltHandle, stream);
    CHECK_HCBLAS_ERROR(hcblasLtDestroy(ltHandle));
  });
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def_packed(
      "tvm.contrib.hcblas.batch_matmul", [](ffi::PackedArgs args, ffi::Any* ret) {
        auto A = args[0].cast<DLTensor*>();
        auto C = args[2].cast<DLTensor*>();

        McBlasThreadEntry* entry_ptr = McBlasThreadEntry::ThreadLocal(A->device);

        HCBLASTryEnableTensorCore(entry_ptr->handle);
        if (A->dtype == C->dtype) {
          TVM_FFI_ICHECK((A->dtype == DLDataType{kDLFloat, 16, 1} ||
                          A->dtype == DLDataType{kDLFloat, 32, 1} ||
                          A->dtype == DLDataType{kDLFloat, 64, 1}));

          if (A->dtype == DLDataType{kDLFloat, 16, 1})
            CallBatchGemm(args, ret, McblasHgemmBatchOp(entry_ptr->handle));
          else if (A->dtype == DLDataType{kDLFloat, 32, 1})
            CallBatchGemm(args, ret, McblasSgemmBatchOp(entry_ptr->handle));
          else
            CallBatchGemm(args, ret, McblasDgemmBatchOp(entry_ptr->handle));
        } else {
          CallBatchGemmEx(args, ret, entry_ptr->handle);
        }
      });
}

}  // namespace contrib
}  // namespace tvm
