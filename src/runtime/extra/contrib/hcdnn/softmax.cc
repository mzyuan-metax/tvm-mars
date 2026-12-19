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
 * \file src/runtime/contrib/hcdnn/softmax.cc
 * \brief Use external hcdnn softmax function
 */
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/device_api.h>

#include "../../../../backend/hpcc/runtime/hpcc_common.h"
#include "hcdnn_utils.h"

namespace tvm {
namespace contrib {

void softmax_impl(hcdnnSoftmaxAlgorithm_t alg, ffi::PackedArgs args, ffi::Any* ret) {
  auto x = args[0].cast<DLTensor*>();
  auto y = args[1].cast<DLTensor*>();
  int axis = args[2].cast<int>();
  int ndim = x->ndim;
  int64_t* shape = x->shape;
  if (axis < 0) axis += ndim;
  TVM_FFI_ICHECK(axis >= 0 && axis < ndim);
  int device_id;
  HPCC_CALL(hcGetDevice(&device_id));
  McDNNThreadEntry* entry_ptr = McDNNThreadEntry::ThreadLocal(DLDevice{kDLHPCC, device_id});
  entry_ptr->softmax_entry.data_type = McDNNDataType::DLTypeToMcDNNType(x->dtype);

  // Set mode and shape descriptor
  if (axis == ndim - 1) {
    int64_t N = 1;
    for (int i = 0; i < ndim - 1; ++i) {
      N *= shape[i];
    }
    entry_ptr->softmax_entry.mode = HCDNN_SOFTMAX_MODE_INSTANCE;
    HCDNN_CALL(hcdnnSetTensor4dDescriptor(entry_ptr->softmax_entry.shape_desc, HCDNN_TENSOR_NCHW,
                                          entry_ptr->softmax_entry.data_type, static_cast<int>(N),
                                          static_cast<int>(shape[ndim - 1]), 1, 1));
  } else {
    int64_t pre_axis_dim = 1;
    int64_t post_axis_dim = 1;
    for (int i = 0; i < ndim; ++i) {
      if (i < axis) {
        pre_axis_dim *= shape[i];
      } else if (i > axis) {
        post_axis_dim *= shape[i];
      }
    }
    entry_ptr->softmax_entry.mode = HCDNN_SOFTMAX_MODE_CHANNEL;
    HCDNN_CALL(hcdnnSetTensor4dDescriptor(
        entry_ptr->softmax_entry.shape_desc, HCDNN_TENSOR_NCHW, entry_ptr->softmax_entry.data_type,
        static_cast<int>(pre_axis_dim), static_cast<int>(shape[axis]),
        static_cast<int>(post_axis_dim), 1));
  }

  auto alpha = McDNNDataType::GetConst<1>(entry_ptr->softmax_entry.data_type);
  auto beta = McDNNDataType::GetConst<0>(entry_ptr->softmax_entry.data_type);
  HCDNN_CALL(hcdnnSoftmaxForward(entry_ptr->handle, alg, entry_ptr->softmax_entry.mode, alpha,
                                 entry_ptr->softmax_entry.shape_desc, x->data, beta,
                                 entry_ptr->softmax_entry.shape_desc, y->data));
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def_packed("tvm.contrib.hcdnn.softmax.forward",
                  [](ffi::PackedArgs args, ffi::Any* ret) {
                    softmax_impl(HCDNN_SOFTMAX_ACCURATE, args, ret);
                  })
      .def_packed("tvm.contrib.hcdnn.log_softmax.forward", [](ffi::PackedArgs args, ffi::Any* ret) {
        softmax_impl(HCDNN_SOFTMAX_LOG, args, ret);
      });
}

}  // namespace contrib
}  // namespace tvm
