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
 * \file Use external hcdnn utils function
 */

#include "hcdnn_utils.h"

#include <tvm/ffi/dtype.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>

#include <string>
#include <vector>

#include "../../../../backend/hpcc/runtime/hpcc_common.h"

namespace tvm {
namespace contrib {

// McDNN Data Type
hcdnnDataType_t McDNNDataType::DLTypeToMcDNNType(const DLDataType& dtype) {
  switch (dtype.code) {
    case kDLInt:
      if (dtype.bits == 8 && dtype.lanes == 1)
        return HCDNN_DATA_INT8;
      else if (dtype.bits == 32 && dtype.lanes == 1)
        return HCDNN_DATA_INT32;
      else if (dtype.bits == 8 && dtype.lanes == 4)
        return HCDNN_DATA_INT8x4;
      else
        TVM_FFI_THROW(InternalError) << "Unsupported type";
      break;
    case kDLUInt:
      TVM_FFI_THROW(InternalError) << "Unsupported type";
      break;
    case kDLFloat:
      if (dtype.bits == 32 && dtype.lanes == 1)
        return HCDNN_DATA_FLOAT;
      else if (dtype.bits == 64 && dtype.lanes == 1)
        return HCDNN_DATA_DOUBLE;
      else if (dtype.bits == 16 && dtype.lanes == 1)
        return HCDNN_DATA_HALF;
      else
        TVM_FFI_THROW(InternalError) << "Unsupported type";
      break;
  }
  return HCDNN_DATA_FLOAT;
}

template <>
const void* McDNNDataType::GetConst<0>(hcdnnDataType_t type) {
  static const int int_v = 0;
  static const float float_v = 0;
  static const double double_v = 0;
  if (type == HCDNN_DATA_FLOAT || type == HCDNN_DATA_HALF) {
    return static_cast<const void*>(&float_v);
  }
  if (type == HCDNN_DATA_DOUBLE) {
    return static_cast<const void*>(&double_v);
  }
  if (type == HCDNN_DATA_INT8 || type == HCDNN_DATA_INT32 || type == HCDNN_DATA_INT8x4) {
    return static_cast<const void*>(&int_v);
  }
  return nullptr;
}

template <>
const void* McDNNDataType::GetConst<1>(hcdnnDataType_t type) {
  static const int int_v = 1;
  static const float float_v = 1.f;
  static const double double_v = 1.f;
  if (type == HCDNN_DATA_FLOAT || type == HCDNN_DATA_HALF) {
    return static_cast<const void*>(&float_v);
  }
  if (type == HCDNN_DATA_DOUBLE) {
    return static_cast<const void*>(&double_v);
  }
  if (type == HCDNN_DATA_INT8 || type == HCDNN_DATA_INT32 || type == HCDNN_DATA_INT8x4) {
    return static_cast<const void*>(&int_v);
  }
  return nullptr;
}

// McDNNThreadEntry

McDNNThreadEntry::McDNNThreadEntry() {
  auto func = tvm::ffi::Function::GetGlobalRequired("device_api.hpcc");
  void* ret = func().cast<void*>();
  hpcc_api = static_cast<runtime::DeviceAPI*>(ret);

  // If no McDNN-capable device is present, allow the McDNNThreadEntry
  // object to be created.  This is needed for
  // McDNNThreadEntry::exists.
  {
    hcdnnStatus_t create_res = hcdnnCreate(&handle);
    if (create_res == HCDNN_STATUS_NOT_INITIALIZED) {
      return;
    }
    HCDNN_CALL(create_res);
  }
  conv_entry.hpcc_api = hpcc_api;
}

McDNNThreadEntry::~McDNNThreadEntry() {}

McDNNThreadEntry* McDNNThreadEntry::ThreadLocal(Device curr_device, bool check_exists) {
  static thread_local McDNNThreadEntry inst;
  auto* res = &inst;
  if (check_exists) {
    TVM_FFI_ICHECK(res->exists()) << "HCDNN_STATUS_NOT_INITIALIZED";
  }

  hcStream_t stream =
      static_cast<hcStream_t>(TVMFFIEnvGetStream(curr_device.device_type, curr_device.device_id));
  HCDNN_CALL(hcdnnSetStream(res->handle, stream));
  return res;
}

// ConvEntry

ConvEntry::ConvEntry() {
  HCDNN_CALL(hcdnnCreateConvolutionDescriptor(&conv_desc));
  HCDNN_CALL(hcdnnCreateFilterDescriptor(&filter_desc));
  HCDNN_CALL(hcdnnCreateTensorDescriptor(&input_desc));
  HCDNN_CALL(hcdnnCreateTensorDescriptor(&output_desc));
  HCDNN_CALL(hcdnnCreateTensorDescriptor(&bias_desc));
  HCDNN_CALL(hcdnnCreateActivationDescriptor(&activation_desc));
}

ConvEntry::~ConvEntry() {
  HCDNN_CALL(hcdnnDestroyFilterDescriptor(filter_desc));
  HCDNN_CALL(hcdnnDestroyConvolutionDescriptor(conv_desc));
  HCDNN_CALL(hcdnnDestroyTensorDescriptor(input_desc));
  HCDNN_CALL(hcdnnDestroyTensorDescriptor(output_desc));
  HCDNN_CALL(hcdnnDestroyTensorDescriptor(bias_desc));
  HCDNN_CALL(hcdnnDestroyActivationDescriptor(activation_desc));
  CleanWorkspace();
}

void ConvEntry::UpdateWorkspace(const size_t wsize) {
  if (workspace_size < wsize) {
    if (workspace != nullptr) {
      CleanWorkspace();
    }
    workspace_size = wsize;
    workspace = hpcc_api->AllocWorkspace(device, workspace_size);
  }
}

void ConvEntry::CleanWorkspace() {
  if (workspace) hpcc_api->FreeWorkspace(device, workspace);
  workspace_size = 0;
}

void SetConvDescriptors(McDNNThreadEntry* entry_ptr, int format, int dims, int groups,
                        const int pad[], const int stride[], const int dilation[], int64_t x_dim[],
                        int64_t w_dim[], int64_t y_dim[], DLDataType data_dtype,
                        const std::string& conv_dtype) {
  // Set Format
  entry_ptr->conv_entry.tensor_format = static_cast<hcdnnTensorFormat_t>(format);
  // Set Data Type
  entry_ptr->conv_entry.data_type =
      McDNNDataType::DLTypeToMcDNNType(ffi::StringToDLDataType(conv_dtype));

  hcdnnDataType_t hcdnn_data_type = McDNNDataType::DLTypeToMcDNNType(data_dtype);

  // Dims includes N and C
  int full_dims = dims + 2;

  std::vector<int> dim(full_dims);
  std::vector<int> tensor_stride(full_dims);

  // Note: For 2D tenor, using ND setters causes HCDNN_STATUS_NOT_SUPPORTED error
  // in following hcdnnGetConvolutionForwardWorkspaceSize() when data type is fp16, int

  HCDNN_CALL(hcdnnSetConvolutionGroupCount(entry_ptr->conv_entry.conv_desc, groups));
  if (dims == 2) {
    // Set Desc
    HCDNN_CALL(hcdnnSetConvolution2dDescriptor(
        entry_ptr->conv_entry.conv_desc, pad[0], pad[1], stride[0], stride[1], dilation[0],
        dilation[1], entry_ptr->conv_entry.mode, entry_ptr->conv_entry.data_type));
    int ni, ci, hi, wi;
    if (entry_ptr->conv_entry.tensor_format == HCDNN_TENSOR_NHWC) {
      ni = 0;
      ci = 3;
      hi = 1;
      wi = 2;
    } else {
      ni = 0;
      ci = 1;
      hi = 2;
      wi = 3;
    }

    // Set Input
    HCDNN_CALL(hcdnnSetTensor4dDescriptor(
        entry_ptr->conv_entry.input_desc, entry_ptr->conv_entry.tensor_format, hcdnn_data_type,
        static_cast<int>(x_dim[ni]), static_cast<int>(x_dim[ci]), static_cast<int>(x_dim[hi]),
        static_cast<int>(x_dim[wi])));
    // Set Filter
    HCDNN_CALL(hcdnnSetFilter4dDescriptor(
        entry_ptr->conv_entry.filter_desc, hcdnn_data_type, entry_ptr->conv_entry.tensor_format,
        static_cast<int>(w_dim[ni]), static_cast<int>(w_dim[ci]), static_cast<int>(w_dim[hi]),
        static_cast<int>(w_dim[wi])));
    // Set Output
    HCDNN_CALL(hcdnnSetTensor4dDescriptor(
        entry_ptr->conv_entry.output_desc, entry_ptr->conv_entry.tensor_format, hcdnn_data_type,
        static_cast<int>(y_dim[ni]), static_cast<int>(y_dim[ci]), static_cast<int>(y_dim[hi]),
        static_cast<int>(y_dim[wi])));
  } else {
    TVM_FFI_ICHECK_EQ(format, 0)
        << "Use of layout HCDNN_TENSOR_NHWC is supported only for 4-D tensors.";

    HCDNN_CALL(hcdnnSetConvolutionNdDescriptor(entry_ptr->conv_entry.conv_desc, dims, pad, stride,
                                               dilation, entry_ptr->conv_entry.mode,
                                               entry_ptr->conv_entry.data_type));

    // Set Filter
    for (int i = 0; i < full_dims; i++) {
      dim[i] = static_cast<int>(w_dim[i]);
    }
    HCDNN_CALL(hcdnnSetFilterNdDescriptor(entry_ptr->conv_entry.filter_desc, hcdnn_data_type,
                                          entry_ptr->conv_entry.tensor_format, full_dims,
                                          dim.data()));
    // Set Input
    for (int i = 0; i < full_dims; i++) {
      dim[i] = static_cast<int>(x_dim[i]);
    }
    GetMcdnnStride(full_dims, dim.data(), tensor_stride.data());
    HCDNN_CALL(hcdnnSetTensorNdDescriptor(entry_ptr->conv_entry.input_desc, hcdnn_data_type,
                                          full_dims, dim.data(), tensor_stride.data()));
    // Set Output
    for (int i = 0; i < full_dims; i++) {
      dim[i] = static_cast<int>(y_dim[i]);
    }
    GetMcdnnStride(full_dims, dim.data(), tensor_stride.data());
    HCDNN_CALL(hcdnnSetTensorNdDescriptor(entry_ptr->conv_entry.output_desc, hcdnn_data_type,
                                          full_dims, dim.data(), tensor_stride.data()));
  }

  HCDNN_CALL(hcdnnSetConvolutionMathType(entry_ptr->conv_entry.conv_desc, HCDNN_TENSOR_OP_MATH))
}

// SoftmaxEntry

SoftmaxEntry::SoftmaxEntry() { HCDNN_CALL(hcdnnCreateTensorDescriptor(&shape_desc)); }

SoftmaxEntry::~SoftmaxEntry() { HCDNN_CALL(hcdnnDestroyTensorDescriptor(shape_desc)); }

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tvm.contrib.hcdnn.exists", []() -> bool {
    int device_id;
    HPCC_CALL(hcGetDevice(&device_id));
    return McDNNThreadEntry::ThreadLocal(DLDevice{kDLHPCC, device_id}, false)->exists();
  });
}

}  // namespace contrib
}  // namespace tvm
