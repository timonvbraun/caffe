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

__global__ void add_f32_kernel(const float* left, const float* right,
                               float* output, std::uint64_t count) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    output[index] = left[index] + right[index];
  }
}

class CudaAddKernel final : public PreparedKernel {
 public:
  explicit CudaAddKernel(KernelRequest request) : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    if (workspace != nullptr || inputs.size() != 2 || outputs.size() != 1 ||
        inputs[0] == nullptr || inputs[1] == nullptr || outputs[0] == nullptr) {
      throw std::invalid_argument("Add v1 received invalid execution arguments");
    }
    for (const Blob* input : inputs) {
      require_blob(*input);
    }
    require_blob(*outputs[0]);
    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    const std::uint64_t count = outputs[0]->element_count();
    if (count == 0) {
      return;
    }
    constexpr unsigned int threads = 256;
    const std::uint64_t block_count = (count + threads - 1) / threads;
    if (block_count > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error("Add v1 CUDA launch exceeds grid limit");
    }
    add_f32_kernel<<<static_cast<unsigned int>(block_count), threads>>>(
        static_cast<const float*>(inputs[0]->data(request_.device)),
        static_cast<const float*>(inputs[1]->data(request_.device)),
        static_cast<float*>(outputs[0]->mutable_data(request_.device)), count);
    check_cuda(cudaGetLastError(), "Add v1 CUDA launch");
  }

 private:
  void require_blob(const Blob& blob) const {
    if (blob.dtype() != request_.dtype || blob.shape() != request_.shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument("Add v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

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

  std::unique_ptr<PreparedKernel> prepare(
      const KernelRequest& request) override {
    select_cuda_device(request.device);
    if (request.operation != "Add" || request.version != 1 ||
        request.dtype != DType::kFloat32 || !request.deterministic) {
      throw std::invalid_argument("CUDA backend does not support kernel request");
    }
    return std::make_unique<CudaAddKernel>(request);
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
