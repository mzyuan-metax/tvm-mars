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

#######################################################
# Enhanced version of find hpcc.
#
# Usage:
#   find_hpcc(${USE_HPCC})
#
# - When USE_HPCC=ON, use auto search
# - When USE_HPCC=/path/to/hpcc-sdk-path, use the sdk
#
# Provide variables:
#
# - HPCC_FOUND
# - HPCC_INCLUDE_DIRS
# - HPCC_HPCCMCC_LIBRARY

macro(find_hpcc use_hpcc)
  set(__use_hpcc ${use_hpcc})
  if(IS_DIRECTORY ${__use_hpcc})
    set(__hpcc_sdk ${__use_hpcc})
    message(STATUS "Custom HPCC SDK PATH=" ${__use_hpcc})
  elseif(IS_DIRECTORY $ENV{HPCC_PATH})
    set(__hpcc_sdk $ENV{HPCC_PATH})
  elseif(IS_DIRECTORY /opt/hpcc)
    set(__hpcc_sdk /opt/hpcc)
  else()
    set(__hpcc_sdk "")
  endif()

  if(__hpcc_sdk)
    set(HPCC_INCLUDE_DIRS ${__hpcc_sdk}/include)
    find_library(HPCC_HPCCMCC_LIBRARY hcruntime ${__hpcc_sdk}/lib ${__hpcc_sdk}/lib64)
    find_library(HPCC_HCA_LIBRARY hcruntime ${__hpcc_sdk}/lib ${__hpcc_sdk}/lib64)
    find_library(HPCC_FLASHATTN_LIBRARY hcFlashAttn ${__hpcc_sdk}/lib ${__hpcc_sdk}/lib64)

    if(HPCC_HPCCMCC_LIBRARY)
      set(HPCC_FOUND TRUE)
    endif()
  endif(__hpcc_sdk)
  if(HPCC_FOUND)
    message(STATUS "Found HPCC_INCLUDE_DIRS=" ${HPCC_INCLUDE_DIRS})
    message(STATUS "Found HPCC_HPCCMCC_LIBRARY=" ${HPCC_HPCCMCC_LIBRARY})
    message(STATUS "Found HPCC_FLASHATTN_LIBRARY=" ${HPCC_FLASHATTN_LIBRARY})
  endif(HPCC_FOUND)
endmacro(find_hpcc)

function(add_hpcc_defination_of_dlpack)
  # update 3rdparty/dlpack/include/dlpack/dlpack.h
  set(dlpack_header "${CMAKE_SOURCE_DIR}/3rdparty/dlpack/include/dlpack/dlpack.h")
  file(READ "${dlpack_header}" FILE_CONTENTS)

  # if exists then return
  if(FILE_CONTENTS MATCHES ".*kDLHPCC.*")
      message(STATUS "HPCC defination already exists in ${dlpack_header}, skipping insertion.")
      return()
  endif()

  # add hpcc
  string(REPLACE "} DLDeviceType;" "  kDLHPCC,\n  kDLHPCCHost,\n} DLDeviceType;" NEW_CONTENTS "${FILE_CONTENTS}")
  if(NOT NEW_CONTENTS MATCHES ".*kDLHPCC.*")
      message(FATAL_ERROR "inserting HPCC defination failed, \"} DLDeviceType;\" may not found")
      return()
  endif()
  file(WRITE "${dlpack_header}" "${NEW_CONTENTS}")
endfunction()
