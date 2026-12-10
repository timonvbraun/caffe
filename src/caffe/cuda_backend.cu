#include "caffe/backend.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace caffe {
namespace {

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

class CudaBackend final : public Backend {
 public:
  BackendCapabilities capabilities() const override {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess) {
      (void)cudaGetLastError();
      return {"cuda", false, {}};
    }

    std::vector<Device> devices;
    devices.reserve(static_cast<std::size_t>(device_count));
    for (int ordinal = 0; ordinal < device_count; ++ordinal) {
      devices.push_back(
          {DeviceType::kCuda, static_cast<std::int32_t>(ordinal)});
    }
    return {"cuda", !devices.empty(), std::move(devices)};
  }

  void* allocate(Device device, std::uint64_t byte_size) override {
    select_cuda_device(device);
    if (byte_size == 0) {
      return nullptr;
    }
    require_addressable(byte_size);
    void* pointer = nullptr;
    check_cuda(cudaMalloc(&pointer, static_cast<std::size_t>(byte_size)),
               "cudaMalloc");
    return pointer;
  }

  void deallocate(Device device, void* pointer) override {
    select_cuda_device(device);
    check_cuda(cudaFree(pointer), "cudaFree");
  }

  void copy(void* destination, Device destination_device, const void* source,
            Device source_device, std::uint64_t byte_size) override {
    const cudaMemcpyKind kind = copy_kind(destination_device, source_device);
    const Device selected = destination_device.type == DeviceType::kCuda
                                ? destination_device
                                : source_device;
    select_cuda_device(selected);
    if (byte_size == 0) {
      return;
    }
    if (destination == nullptr || source == nullptr) {
      throw std::invalid_argument("CUDA copy pointers must not be null");
    }
    require_addressable(byte_size);
    check_cuda(cudaMemcpy(destination, source,
                          static_cast<std::size_t>(byte_size), kind),
               "cudaMemcpy");
  }

  void synchronize(Device device) override {
    select_cuda_device(device);
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  }

 private:
  static void require_addressable(std::uint64_t byte_size) {
    if (byte_size > std::numeric_limits<std::size_t>::max()) {
      throw std::overflow_error("CUDA byte size exceeds address space");
    }
  }

  static void select_cuda_device(Device device) {
    if (device.type != DeviceType::kCuda || device.ordinal < 0) {
      throw std::invalid_argument("CUDA backend requires a CUDA device");
    }
    int device_count = 0;
    check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (device.ordinal >= device_count) {
      throw std::invalid_argument("CUDA device ordinal is unavailable");
    }
    check_cuda(cudaSetDevice(device.ordinal), "cudaSetDevice");
  }

  static cudaMemcpyKind copy_kind(Device destination, Device source) {
    const Device cpu{DeviceType::kCpu, 0};
    const bool destination_cpu = destination == cpu;
    const bool source_cpu = source == cpu;
    if (destination_cpu && source.type == DeviceType::kCuda) {
      return cudaMemcpyDeviceToHost;
    }
    if (destination.type == DeviceType::kCuda && source_cpu) {
      return cudaMemcpyHostToDevice;
    }
    if (destination.type == DeviceType::kCuda &&
        source.type == DeviceType::kCuda && destination == source) {
      return cudaMemcpyDeviceToDevice;
    }
    throw std::invalid_argument(
        "CUDA copy requires cpu:0 and/or one matching CUDA device");
  }
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend() {
  return std::make_unique<CudaBackend>();
}

}  // namespace caffe
