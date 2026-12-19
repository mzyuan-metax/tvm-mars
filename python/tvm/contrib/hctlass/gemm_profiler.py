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
# pylint: disable=import-outside-toplevel, invalid-name
"""Instantiate a C++ source for profiling HCTLASS kernels."""


class GemmProfilerEmitter:
    """Emit a C++ source for profiling HCTLASS kernels."""

    def __init__(self):
        from jinja2 import Template

        self.template = Template(
            """
#include <iostream>
#include <sstream>
#include <vector>
#include <chrono>

#include "hcr/hc_runtime.h"
#include "hctlass/gemm/device/gemm.h"

#define HCTLASS_CHECK(status)                                                                    \\
  {                                                                                              \\
    hctlass::Status error = status;                                                              \\
    if (error != hctlass::Status::kSuccess) {                                                    \\
      std::cerr << "Got hctlass error: " << hctlassGetStatusString(error) << " at: " << __LINE__ \\
                << std::endl;                                                                    \\
      exit(EXIT_FAILURE);                                                                        \\
    }                                                                                            \\
  }

#define HPCC_CHECK(status)                                              \\
  {                                                                     \\
    hcError_t error = status;                                         \\
    if (error != hcSuccess) {                                         \\
      std::cerr << "Got bad HPCC status: " << hcGetErrorString(error) \\
                << " at line: " << __LINE__ << std::endl;               \\
      exit(EXIT_FAILURE);                                               \\
    }                                                                   \\
  }

template<typename DTypeA, typename DTypeB, typename DTypeC>
hcError_t HctlassGemm(
    int M,
    int N,
    int K,
    DTypeC alpha,
    DTypeA const *A,
    int lda,
    DTypeB const *B,
    int ldb,
    DTypeC beta,
    DTypeC *C,
    int ldc) {
  using namespace std::chrono;
  {{OperatorDef}}
  Operation_{{OperatorName}} gemm_operator;
  Operation_{{OperatorName}}::Arguments args({M, N, K},
                              {A, lda},
                              {B, ldb},
                              {C, ldc},
                              {C, ldc},
                              {alpha, beta});
  hctlass::Status status = gemm_operator(args);
  HCTLASS_CHECK(status)

  high_resolution_clock::time_point t1 = high_resolution_clock::now();
  for (int i = 0; i < 100; ++i) {
    status = gemm_operator(args);
  }
  hcDeviceSynchronize();
  high_resolution_clock::time_point t2 = high_resolution_clock::now();
  duration<double> time_span = duration_cast<duration<double>>(t2 - t1);
  std::cout << time_span.count() << std::endl;
  return hcSuccess;
}


template<typename DType>
hcError_t AllocateMatrix(DType **matrix, int ldm, int rows, int columns, int seed = 0) {
  hcError_t result;

  size_t sizeof_matrix = sizeof(DType) * rows * columns;

  // Allocate device memory.
  result = hcMalloc(reinterpret_cast<void **>(matrix), sizeof_matrix);

  if (result != hcSuccess) {
    std::cerr << "Failed to allocate matrix: "
      << hcGetErrorString(result) << std::endl;
    return result;
  }

  // Clear the allocation.
  result = hcMemset(*matrix, 0, sizeof_matrix);

  if (result != hcSuccess) {
    std::cerr << "Failed to clear matrix device memory: "
      << hcGetErrorString(result) << std::endl;
    return result;
  }

  if (result != hcSuccess) {
    std::cerr << "Failed to initialize matrix: "
      << hcGetErrorString(result) << std::endl;
    return result;
  }

  return result;
}

template<typename DTypeA, typename DTypeB, typename DTypeC>
hcError_t TestHctlassGemm(int M, int N, int K, DTypeC alpha, DTypeC beta) {
  hcError_t result;

  {{LeadingDim}}
  // size_t sizeof_C = sizeof(DTypeC) * ldc * N;
  DTypeA *A;
  DTypeB *B;
  DTypeC *C_hctlass;
  result = AllocateMatrix<DTypeA>(&A, lda, M, K, 0);
  if (result !=  hcSuccess) {
    return result;
  }
  result = AllocateMatrix<DTypeB>(&B, ldb, K, N, 17);
  if (result !=  hcSuccess) {
    hcFree(A);
    return result;
  }
  result = AllocateMatrix<DTypeC>(&C_hctlass, ldc, M, N, 101);
  if (result != hcSuccess) {
    hcFree(A);
    hcFree(B);
    return result;
  }
  result = HctlassGemm<DTypeA, DTypeB, DTypeC>(M, N, K, alpha, A, lda, B, ldb,
                                                  beta, C_hctlass, ldc);
  if (result != hcSuccess) {
    std::cerr << "HCTLASS GEMM kernel failed: "
      << hcGetErrorString(result) << std::endl;
    hcFree(C_hctlass);
    hcFree(B);
    hcFree(A);

    return result;
  }
  hcFree(C_hctlass);
  hcFree(B);
  hcFree(A);
  return hcSuccess;
}

int main(int argc, const char *arg[]) {
  int problem[3] = { 4096, 4096, 4096 };
  for (int i = 1; i < argc && i < 4; ++i) {
    std::stringstream ss(arg[i]);
    ss >> problem[i - 1];
  }
  float scalars[2] = { 1, 0 };
  hcError_t result = TestHctlassGemm< {{DTypeA}}, {{DTypeB}}, {{DTypeC}}>(
    problem[0],     // GEMM M dimension
    problem[1],     // GEMM N dimension
    problem[2],     // GEMM K dimension
    static_cast<{{DTypeC}}>(scalars[0]),     // alpha
    static_cast<{{DTypeC}}>(scalars[1])      // beta
  );
  return result == hcSuccess ? 0 : -1;
}
"""
        )

    def emit(self, op_name, op_def, dtype_a, dtype_b, dtype_c, ld):
        src = self.template.render(
            OperatorName=op_name,
            OperatorDef=op_def,
            DTypeA=dtype_a,
            DTypeB=dtype_b,
            DTypeC=dtype_c,
            LeadingDim=ld,
        )
        return src
