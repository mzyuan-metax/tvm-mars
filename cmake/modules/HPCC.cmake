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

# update 3rdparty/tvm-ffi for adding kDLHPCC/kDLHPCCHost
set(dlpack_header "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/tvm-ffi/3rdparty/dlpack/include/dlpack/dlpack.h")
file(READ "${dlpack_header}" FILE_CONTENTS)
if(NOT FILE_CONTENTS MATCHES ".*kDLHPCC.*")
  string(REPLACE "} DLDeviceType;" "  /*! \\brief mars HPCC GPU */\n  kDLHPCC = 22,\n  /*! \\brief Pinned mars HPCC host memory */\n  kDLHPCCHost = 23,\n} DLDeviceType;" NEW_CONTENTS "${FILE_CONTENTS}")
  file(WRITE "${dlpack_header}" "${NEW_CONTENTS}")
endif()
set(ffi_core_pyi "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/tvm-ffi/python/tvm_ffi/core.pyi")
file(READ "${ffi_core_pyi}" FILE_CONTENTS)
if(NOT FILE_CONTENTS MATCHES ".*kDLHPCC.*")
  string(REPLACE "kDLTrn = 17" "kDLTrn = 17\n    kDLHPCC = 22\n    kDLHPCCHost = 23" NEW_CONTENTS "${FILE_CONTENTS}")
  file(WRITE "${ffi_core_pyi}" "${NEW_CONTENTS}")
endif()
set(ffi_container_tensor "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/tvm-ffi/include/tvm/ffi/container/tensor.h")
file(READ "${ffi_container_tensor}" FILE_CONTENTS)
if(NOT FILE_CONTENTS MATCHES ".*kDLHPCC.*")
  string(REPLACE "device.device_type == kDLROCMHost;" "device.device_type == kDLROCMHost ||\n         device.device_type == kDLHPCC || device.device_type == kDLHPCCHost;" NEW_CONTENTS "${FILE_CONTENTS}")
  file(WRITE "${ffi_container_tensor}" "${NEW_CONTENTS}")
endif()
set(ffi_cython_base_pxi "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/tvm-ffi/python/tvm_ffi/cython/base.pxi")
file(READ "${ffi_cython_base_pxi}" FILE_CONTENTS)
if(NOT FILE_CONTENTS MATCHES ".*kDLHPCC.*")
  string(REPLACE "kDLTrn = 18" "kDLTrn = 18\n        kDLHPCC = 22\n        kDLHPCCHost = 23" NEW_CONTENTS "${FILE_CONTENTS}")
  file(WRITE "${ffi_cython_base_pxi}" "${NEW_CONTENTS}")
endif()
set(ffi_cython_device_pxi "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/tvm-ffi/python/tvm_ffi/cython/device.pxi")
file(READ "${ffi_cython_device_pxi}" FILE_CONTENTS)
if(NOT FILE_CONTENTS MATCHES ".*kDLHPCC.*")
  string(REPLACE "kDLTrn = 18" "kDLTrn = 18\n    kDLHPCC = 22\n    kDLHPCCHost = 23" NEW_CONTENTS "${FILE_CONTENTS}")
  string(REPLACE "DLDeviceType.kDLTrn: \"trn\"," "DLDeviceType.kDLTrn: \"trn\",\n      DLDeviceType.kDLHPCC: \"hpcc\",\n      DLDeviceType.kDLHPCCHost: \"hpcc_host\"," NEW_CONTENTS "${NEW_CONTENTS}")
  string(REPLACE "\"trn\": DLDeviceType.kDLTrn," "\"trn\": DLDeviceType.kDLTrn,\n        \"hpcc\": DLDeviceType.kDLHPCC," NEW_CONTENTS "${NEW_CONTENTS}")
  file(WRITE "${ffi_cython_device_pxi}" "${NEW_CONTENTS}")
endif()
set(ffi_cython_tensor_pxi "${CMAKE_SOURCE_DIR}/3rdparty/tvm-ffi/python/tvm_ffi/cython/tensor.pxi")
file(READ "${ffi_cython_tensor_pxi}" FILE_CONTENTS)
if(NOT FILE_CONTENTS MATCHES ".*kDLHPCC.*")
  string(REPLACE "    if TVMFFITensorFromDLPackVersioned(\n" "    if temp_managed_tensor.dl_tensor.device.device_type == kDLCUDA:\n        temp_managed_tensor.dl_tensor.device.device_type = kDLHPCC\n    if TVMFFITensorFromDLPackVersioned(\n" FILE_CONTENTS "${FILE_CONTENTS}")
  string(REPLACE "        return (device_type, device_id)" "        if device_type == kDLHPCC:\n            device_type = kDLCUDA\n        return (device_type, device_id)" FILE_CONTENTS "${FILE_CONTENTS}")
  string(REPLACE "        c_api_ret_code = TVMFFITensorToDLPack(self.chandle, &dltensor)" "        c_api_ret_code = TVMFFITensorToDLPack(self.chandle, &dltensor)\n        if dltensor.dl_tensor.device.device_type == kDLHPCC:\n            dltensor.dl_tensor.device.device_type = kDLCUDA" FILE_CONTENTS "${FILE_CONTENTS}")
  string(REPLACE "        c_api_ret_code = TVMFFITensorToDLPackVersioned(self.chandle, &dltensor)" "        c_api_ret_code = TVMFFITensorToDLPackVersioned(self.chandle, &dltensor)\n        if dltensor.dl_tensor.device.device_type == kDLHPCC:\n            dltensor.dl_tensor.device.device_type = kDLCUDA" FILE_CONTENTS "${FILE_CONTENTS}")
  file(WRITE "${ffi_cython_tensor_pxi}" "${FILE_CONTENTS}")
endif()

# HPCC Module
find_hpcc(${USE_HPCC})

if(HPCC_FOUND)
  # always set the includedir
  # avoid global retrigger of cmake
  include_directories(SYSTEM ${HPCC_INCLUDE_DIRS})
  #add_definitions(-D__MC_PLATFORM_HCC__=1)
endif(HPCC_FOUND)


if(USE_HPCC)
  if(NOT HPCC_FOUND)
    message(FATAL_ERROR "Cannot find HPCC, USE_HPCC=" ${USE_HPCC})
  endif()
  message(STATUS "Build with HPCC support")
  tvm_file_glob(GLOB RUNTIME_HPCC_SRCS src/backend/hpcc/runtime/*.cc)
  tvm_file_glob(GLOB VM_HPCC_BUILTIN_SRC_CC src/runtime/vm/hpcc/*.cc)
  set(_hpcc_libs ${HPCC_HPCCMCC_LIBRARY})
  if (HPCC_HCA_LIBRARY)
    list(APPEND _hpcc_libs ${HPCC_HCA_LIBRARY})
  endif()

  add_library(tvm_runtime_hpcc_objs OBJECT ${RUNTIME_HPCC_SRCS} ${VM_HPCC_BUILTIN_SRC_CC})
  target_link_libraries(tvm_runtime_hpcc_objs PUBLIC tvm_ffi_header)
  target_compile_definitions(tvm_runtime_hpcc_objs PRIVATE TVM_RUNTIME_EXPORTS TVM_FFI_EXPORTS)
  set_target_properties(tvm_runtime_hpcc_objs PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(TVM_VISIBILITY_FLAG)
    target_compile_options(tvm_runtime_hpcc_objs PRIVATE "${TVM_VISIBILITY_FLAG}")
  endif()
  add_library(tvm_runtime_hpcc SHARED $<TARGET_OBJECTS:tvm_runtime_hpcc_objs>)
  list(APPEND TVM_RUNTIME_BACKEND_LIBS tvm_runtime_hpcc)
  target_link_libraries(tvm_runtime_hpcc PUBLIC tvm_runtime ${_hpcc_libs})
  tvm_configure_target_library(tvm_runtime_hpcc RUNTIME_MODULE)

  if(USE_FLASHATTN)
    message(STATUS "Build with FlashAttn support")
    tvm_file_glob(GLOB FLASHATTN_RELAY_CONTRIB_SRC src/relay/backend/contrib/flashattn/*.cc)
    list(APPEND COMPILER_SRCS ${FLASHATTN_RELAY_CONTRIB_SRC})
    tvm_file_glob(GLOB CONTRIB_FLASHATTN_SRCS src/runtime/contrib/flashattn/*.cc)
    list(APPEND RUNTIME_SRCS ${CONTRIB_FLASHATTN_SRCS})
    list(APPEND TVM_RUNTIME_LINKER_LIBS ${HPCC_FLASHATTN_LIBRARY})
  endif(USE_FLASHATTN)
endif(USE_HPCC)

if(USE_HPCC AND USE_HCBLAS)
  message(STATUS "Build with hcBLAS support")
  tvm_file_glob(GLOB HCBLAS_CONTRIB_SRC src/relax/backend/contrib/hcblas/*.cc)
  list(APPEND COMPILER_SRCS ${HCBLAS_CONTRIB_SRC})
  tvm_file_glob(GLOB CONTRIB_HCBLAS_SRCS src/runtime/extra/contrib/hcblas/*.cc)
  add_library(tvm_hcblas_objs OBJECT ${CONTRIB_HCBLAS_SRCS})
  target_link_libraries(tvm_hcblas_objs PRIVATE tvm_runtime_extra_defs)
  target_link_libraries(tvm_runtime_extra PRIVATE tvm_hcblas_objs ${HPCC_HCBLAS_LIBRARY})
  if(NOT HPCC_HCBLASLT_LIBRARY STREQUAL "HPCC_HCBLASLT_LIBRARY-NOTFOUND")
    target_link_libraries(tvm_runtime_extra PRIVATE ${HPCC_HCBLASLT_LIBRARY})
  endif()
endif(USE_HPCC AND USE_HCBLAS)

if(USE_HPCC AND USE_HCDNN)
  message(STATUS "Build with hcDNN support")
  tvm_file_glob(GLOB HCDNN_RELAX_CONTRIB_SRC src/relax/backend/contrib/hcdnn/*.cc)
  list(APPEND COMPILER_SRCS ${HCDNN_RELAX_CONTRIB_SRC})
  tvm_file_glob(GLOB CONTRIB_HCDNN_SRCS src/runtime/extra/contrib/hcdnn/*.cc)
  add_library(tvm_hcdnn_objs OBJECT ${CONTRIB_HCDNN_SRCS})
  target_link_libraries(tvm_hcdnn_objs PRIVATE tvm_runtime_extra_defs)
  target_link_libraries(tvm_runtime_extra PRIVATE tvm_hcdnn_objs ${HPCC_HCDNN_LIBRARY})
endif(USE_HPCC AND USE_HCDNN)
