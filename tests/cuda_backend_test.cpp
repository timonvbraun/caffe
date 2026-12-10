#include "caffe/backend.hpp"

#include <array>
#include <cstdlib>
#include <stdexcept>
#include <vector>

int main() {
  caffe::BackendRegistry registry;
  registry.register_backend(caffe::make_cuda_backend());

  const caffe::BackendCapabilities capabilities =
      registry.require("cuda").capabilities();
  if (capabilities.name != "cuda" || !capabilities.available ||
      capabilities.devices.empty()) {
    return EXIT_FAILURE;
  }

  for (std::size_t index = 0; index < capabilities.devices.size(); ++index) {
    const caffe::Device expected{caffe::DeviceType::kCuda,
                                 static_cast<std::int32_t>(index)};
    if (capabilities.devices[index] != expected) {
      return EXIT_FAILURE;
    }
  }

  caffe::Backend& cuda = registry.require("cuda");
  const caffe::Device gpu = capabilities.devices.front();
  const caffe::Device cpu{caffe::DeviceType::kCpu, 0};
  const std::array<std::uint8_t, 4> source = {2, 7, 1, 8};
  std::array<std::uint8_t, 4> destination = {};
  void* first = cuda.allocate(gpu, source.size());
  void* second = cuda.allocate(gpu, source.size());
  cuda.copy(first, gpu, source.data(), cpu, source.size());
  cuda.copy(second, gpu, first, gpu, source.size());
  cuda.copy(destination.data(), cpu, second, gpu, destination.size());
  cuda.synchronize(gpu);
  cuda.deallocate(gpu, second);
  cuda.deallocate(gpu, first);
  if (destination != source || cuda.allocate(gpu, 0) != nullptr) {
    return EXIT_FAILURE;
  }
  cuda.copy(nullptr, gpu, nullptr, cpu, 0);

  try {
    const caffe::Device invalid_gpu{caffe::DeviceType::kCuda, -1};
    cuda.copy(nullptr, invalid_gpu, nullptr, cpu, 0);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)cuda.allocate(cpu, 1);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  return EXIT_SUCCESS;
}
