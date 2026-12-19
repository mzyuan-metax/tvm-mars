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
 * \file hpcc_device_api.cc
 * \brief GPU specific API
 */
#include <dmlc/thread_local.h>
#include <hcr/hc_runtime_api.h>
#include <htc/htc.h>
#include <tvm/runtime/device_api.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/profiling.h>
#include <tvm/runtime/registry.h>

#include "hpcc_common.h"

namespace tvm {
namespace runtime {

class HPCCDeviceAPI final : public DeviceAPI {
 public:
  void SetDevice(Device dev) final { HPCC_CALL(hcSetDevice(dev.device_id)); }
  void GetAttr(Device device, DeviceAttrKind kind, TVMRetValue* rv) final {
    int value = 0;
    switch (kind) {
      case kExist: {
        int count;
        auto err = hcGetDeviceCount(&count);
        value = (err == hcSuccess && static_cast<int>(count > device.device_id));
        break;
      }
      case kMaxThreadsPerBlock: {
        HPCC_CALL(
            hcDeviceGetAttribute(&value, hcDeviceAttributeMaxThreadsPerBlock, device.device_id));
        break;
      }
      case kWarpSize: {
        HPCC_CALL(hcDeviceGetAttribute(&value, hcDeviceAttributeWarpSize, device.device_id));
        break;
      }
      case kMaxSharedMemoryPerBlock: {
        HPCC_CALL(hcDeviceGetAttribute(&value, hcDeviceAttributeMaxSharedMemoryPerBlock,
                                       device.device_id));
        break;
      }
      case kComputeVersion: {
        std::ostringstream os;
        HPCC_CALL(hcDeviceGetAttribute(&value, hcDeviceAttributeComputeCapabilityMajor,
                                       device.device_id));
        os << value << ".";
        HPCC_CALL(hcDeviceGetAttribute(&value, hcDeviceAttributeComputeCapabilityMinor,
                                       device.device_id));
        os << value;
        *rv = os.str();
        return;
      }
      case kDeviceName: {
        std::string name(256, 0);
        HPCC_CALL(hcDeviceGetName(&name[0], name.size(), device.device_id));
        name.resize(strlen(name.c_str()));
        *rv = std::move(name);
        return;
      }
      case kMaxClockRate: {
        HPCC_CALL(hcDeviceGetAttribute(&value, hcDeviceAttributeClockRate, device.device_id));
        break;
      }
      case kMultiProcessorCount: {
        HPCC_CALL(
            hcDeviceGetAttribute(&value, hcDeviceAttributeMultiProcessorCount, device.device_id));
        break;
      }
      case kMaxThreadDimensions: {
        int dims[3];
        HPCC_CALL(hcDeviceGetAttribute(&dims[0], hcDeviceAttributeMaxBlockDimX, device.device_id));
        HPCC_CALL(hcDeviceGetAttribute(&dims[1], hcDeviceAttributeMaxBlockDimY, device.device_id));
        HPCC_CALL(hcDeviceGetAttribute(&dims[2], hcDeviceAttributeMaxBlockDimZ, device.device_id));

        std::stringstream ss;
        ss << "[" << dims[0] << ", " << dims[1] << ", " << dims[2] << "]";
        *rv = ss.str();
        return;
      }
      case kMaxRegistersPerBlock:
        HPCC_CALL(
            hcDeviceGetAttribute(&value, hcDeviceAttributeMaxRegistersPerBlock, device.device_id));
        break;
      case kMxcArch: {
        hcDeviceProp_t prop;
        HPCC_CALL(hcGetDeviceProperties(&prop, device.device_id));
        *rv = prop.htArchName;
        return;
      }
      case kApiVersion: {
        //*rv = HPCC_VERSION;
        return;
      }
      case kDriverVersion:
        return;
      case kL2CacheSizeBytes: {
        // Get size of device l2 cache size in bytes.
        int l2_size;
        HPCC_CALL(hcDeviceGetAttribute(&l2_size, hcDeviceAttributeL2CacheSize, device.device_id));
        *rv = l2_size;
        return;
      }
      case kTotalGlobalMemory: {
        hcDeviceProp_t prop;
        HPCC_CALL(hcGetDeviceProperties(&prop, device.device_id));
        int64_t total_global_memory = prop.totalGlobalMem;
        *rv = total_global_memory;
        return;
      }
      case kAvailableGlobalMemory: {
        size_t free_mem, total_mem;
        HPCC_CALL(hcMemGetInfo(&free_mem, &total_mem));
        *rv = static_cast<int64_t>(free_mem);
        return;
      }
    }
    *rv = value;
  }
  void* AllocDataSpace(Device dev, size_t nbytes, size_t alignment, DLDataType type_hint) final {
    ICHECK_EQ(256 % alignment, 0U) << "HPCC space is aligned at 256 bytes";
    void* ret;
    if (dev.device_type == kDLHPCCHost) {
      VLOG(1) << "allocating " << nbytes << "bytes on host";
      HPCC_CALL(hcMallocHost(&ret, nbytes));
    } else {
      HPCC_CALL(hcSetDevice(dev.device_id));
      VLOG(1) << "allocating " << nbytes << " bytes on device";
      HPCC_CALL(hcMalloc(&ret, nbytes));
    }
    return ret;
  }

  void FreeDataSpace(Device dev, void* ptr) final {
    if (dev.device_type == kDLHPCCHost) {
      HPCC_CALL(hcFreeHost(ptr));
    } else {
      HPCC_DRIVER_CALL(hcSetDevice(dev.device_id));
      HPCC_DRIVER_CALL(hcFree(ptr));
    }
  }

  void CopyDataFromTo(const void* from, size_t from_offset, void* to, size_t to_offset, size_t size,
                      Device dev_from, Device dev_to, DLDataType type_hint,
                      TVMStreamHandle stream) final {
    hcStream_t hpcc_stream = static_cast<hcStream_t>(stream);
    from = static_cast<const char*>(from) + from_offset;
    to = static_cast<char*>(to) + to_offset;
    if (dev_from.device_type == kDLHPCCHost) {
      dev_from.device_type = kDLCPU;
    }
    if (dev_to.device_type == kDLHPCCHost) {
      dev_to.device_type = kDLCPU;
    }

    if (dev_from.device_type == kDLHPCC && dev_to.device_type == kDLHPCC) {
      HPCC_CALL(hcSetDevice(dev_from.device_id));
      if (dev_from.device_id == dev_to.device_id) {
        GPUCopy(from, to, size, hcMemcpyDeviceToDevice, hpcc_stream);
      } else {
        HPCC_CALL(
            hcMemcpyPeerAsync(to, dev_to.device_id, from, dev_from.device_id, size, hpcc_stream));
      }
    } else if (dev_from.device_type == kDLHPCC && dev_to.device_type == kDLCPU) {
      HPCC_CALL(hcSetDevice(dev_from.device_id));
      GPUCopy(from, to, size, hcMemcpyDeviceToHost, hpcc_stream);
    } else if (dev_from.device_type == kDLCPU && dev_to.device_type == kDLHPCC) {
      HPCC_CALL(hcSetDevice(dev_to.device_id));
      GPUCopy(from, to, size, hcMemcpyHostToDevice, hpcc_stream);
    } else {
      LOG(FATAL) << "expect copy from/to GPU or between GPU";
    }
  }

  void StreamSync(Device dev, TVMStreamHandle stream) final {
    HPCC_CALL(hcSetDevice(dev.device_id));
    HPCC_CALL(hcStreamSynchronize(static_cast<hcStream_t>(stream)));
  }

  void SetStream(Device dev, TVMStreamHandle stream) final {
    HPCCThreadEntry::ThreadLocal()->stream = static_cast<hcStream_t>(stream);
  }

  void* AllocWorkspace(Device dev, size_t size, DLDataType type_hint) final {
    return HPCCThreadEntry::ThreadLocal()->pool.AllocWorkspace(dev, size);
  }

  void FreeWorkspace(Device dev, void* data) final {
    HPCCThreadEntry::ThreadLocal()->pool.FreeWorkspace(dev, data);
  }

  static HPCCDeviceAPI* Global() {
    static HPCCDeviceAPI* inst = new HPCCDeviceAPI();
    return inst;
  }

 private:
  static void GPUCopy(const void* from, void* to, size_t size, hcMemcpyKind kind,
                      hcStream_t stream) {
    if (stream != 0) {
      HPCC_CALL(hcMemcpyAsync(to, from, size, kind, stream));
    } else {
      HPCC_CALL(hcMemcpy(to, from, size, kind));
    }
  }
};

typedef dmlc::ThreadLocalStore<HPCCThreadEntry> HPCCThreadStore;

HPCCThreadEntry::HPCCThreadEntry() : pool(kDLHPCC, HPCCDeviceAPI::Global()) {}

HPCCThreadEntry* HPCCThreadEntry::ThreadLocal() { return HPCCThreadStore::Get(); }

TVM_REGISTER_GLOBAL("device_api.hpcc").set_body([](TVMArgs args, TVMRetValue* rv) {
  DeviceAPI* ptr = HPCCDeviceAPI::Global();
  *rv = static_cast<void*>(ptr);
});

TVM_REGISTER_GLOBAL("device_api.hpcc_host").set_body([](TVMArgs args, TVMRetValue* rv) {
  DeviceAPI* ptr = HPCCDeviceAPI::Global();
  *rv = static_cast<void*>(ptr);
});

class HPCCTimerNode : public TimerNode {
 public:
  virtual void Start() { HPCC_CALL(hcEventRecord(start_, HPCCThreadEntry::ThreadLocal()->stream)); }
  virtual void Stop() { HPCC_CALL(hcEventRecord(stop_, HPCCThreadEntry::ThreadLocal()->stream)); }
  virtual int64_t SyncAndGetElapsedNanos() {
    HPCC_CALL(hcEventSynchronize(stop_));
    float milliseconds = 0;
    HPCC_CALL(hcEventElapsedTime(&milliseconds, start_, stop_));
    return milliseconds * 1e6;
  }
  virtual ~HPCCTimerNode() {
    HPCC_CALL(hcEventDestroy(start_));
    HPCC_CALL(hcEventDestroy(stop_));
  }
  HPCCTimerNode() {
    HPCC_CALL(hcEventCreate(&start_));
    HPCC_CALL(hcEventCreate(&stop_));
  }

  static constexpr const char* _type_key = "HPCCTimerNode";
  TVM_DECLARE_FINAL_OBJECT_INFO(HPCCTimerNode, TimerNode);

 private:
  hcEvent_t start_;
  hcEvent_t stop_;
};

TVM_REGISTER_OBJECT_TYPE(HPCCTimerNode);

TVM_REGISTER_GLOBAL("profiling.timer.hpcc").set_body_typed([](Device dev) {
  return Timer(make_object<HPCCTimerNode>());
});

}  // namespace runtime
}  // namespace tvm
