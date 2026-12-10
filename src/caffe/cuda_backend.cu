#include "caffe/backend.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace caffe {
namespace {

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
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend() {
  return std::make_unique<CudaBackend>();
}

}  // namespace caffe
