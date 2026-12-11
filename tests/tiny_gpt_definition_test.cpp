#include "caffe/models/tiny_gpt.hpp"

#include <cmath>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<float> host_values(const caffe::Blob& blob) {
  caffe::Blob host =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, blob.shape());
  host.copy_from(blob);
  const auto* values = static_cast<const float*>(host.cpu_data());
  return {values, values + host.element_count()};
}

bool all_equal(const std::vector<float>& values, float expected) {
  for (float value : values) {
    if (value != expected) {
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const bool use_cuda = argc == 2 && std::string(argv[1]) == "--cuda";
  if (argc > 2 || (argc == 2 && !use_cuda)) {
    return EXIT_FAILURE;
  }
  const std::vector<caffe::TinyGptConfig> invalid{
      {0, 3, 4, 2, 8, 6},
      {4, 0, 4, 2, 8, 6},
      {4, 3, 0, 2, 8, 6},
      {4, 3, 4, 0, 8, 6},
      {4, 3, 4, 2, 0, 6},
      {4, 3, 4, 2, 8, 0},
      {4, 3, 3, 2, 8, 6},
      {4, 3, 16777217, 16777217, 8, 6},
  };
  for (const caffe::TinyGptConfig& config : invalid) {
    try {
      (void)caffe::make_tiny_gpt_definition(config);
    } catch (const std::invalid_argument&) {
      continue;
    }
    return EXIT_FAILURE;
  }

  const caffe::TinyGptDefinition model =
      caffe::make_tiny_gpt_definition({11, 5, 6, 2, 9, 2});
  auto backend = std::shared_ptr<caffe::Backend>(
      use_cuda ? caffe::make_cuda_backend() : caffe::make_cpu_backend());
  const caffe::Device device{use_cuda ? caffe::DeviceType::kCuda
                                      : caffe::DeviceType::kCpu,
                             0};
  const caffe::ExecutionContext context(backend, device);
  const std::map<std::string, caffe::Blob> first =
      caffe::initialize_tiny_gpt_parameters(model, context, 1729);
  const std::map<std::string, caffe::Blob> repeated =
      caffe::initialize_tiny_gpt_parameters(model, context, 1729);
  const std::map<std::string, caffe::Blob> other =
      caffe::initialize_tiny_gpt_parameters(model, context, 1730);
  if (first.size() != model.parameter_shapes.size()) {
    return EXIT_FAILURE;
  }
  bool seed_changed_weight = false;
  for (const auto& parameter : model.parameter_shapes) {
    const caffe::Blob& value = first.at(parameter.first);
    const std::vector<float> initialized = host_values(value);
    if (value.dtype() != caffe::DType::kFloat32 ||
        value.shape() != parameter.second || value.device() != device ||
        initialized != host_values(repeated.at(parameter.first))) {
      return EXIT_FAILURE;
    }
    if (parameter.first.find(".scale") != std::string::npos) {
      if (!all_equal(initialized, 1.0F)) {
        return EXIT_FAILURE;
      }
    } else if (parameter.first.find(".bias") != std::string::npos) {
      if (!all_equal(initialized, 0.0F)) {
        return EXIT_FAILURE;
      }
    } else {
      for (float value_element : initialized) {
        if (!std::isfinite(value_element) || value_element < -0.02F ||
            value_element > 0.02F) {
          return EXIT_FAILURE;
        }
      }
      seed_changed_weight =
          seed_changed_weight || initialized != host_values(other.at(parameter.first));
    }
  }
  if (!seed_changed_weight) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
