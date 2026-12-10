#include "caffe/backend.hpp"

#include <cstdlib>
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

  return EXIT_SUCCESS;
}
