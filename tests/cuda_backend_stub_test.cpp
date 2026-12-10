#include "caffe/backend.hpp"

#include <cstdlib>

int main() {
  const caffe::BackendCapabilities capabilities =
      caffe::make_cuda_backend()->capabilities();
  if (capabilities.name != "cuda" || capabilities.available ||
      !capabilities.devices.empty()) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
