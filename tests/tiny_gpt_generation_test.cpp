#include "caffe/models/tiny_gpt.hpp"

#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void fill(caffe::Blob& blob, float value) {
  caffe::Blob host = caffe::Blob::allocate_cpu(caffe::DType::kFloat32,
                                                blob.shape());
  auto* values = static_cast<float*>(host.mutable_cpu_data());
  for (std::uint64_t index = 0; index < host.element_count(); ++index) {
    values[index] = value;
  }
  blob.copy_from(host);
}

void make_identity(caffe::Blob& blob) {
  caffe::Blob host = caffe::Blob::allocate_cpu(caffe::DType::kFloat32,
                                                blob.shape());
  auto* values = static_cast<float*>(host.mutable_cpu_data());
  for (std::uint64_t index = 0; index < host.element_count(); ++index) {
    values[index] = index % 5 == 0 ? 1.0F : 0.0F;
  }
  blob.copy_from(host);
}

}  // namespace

int main(int argc, char** argv) {
  const bool use_cuda = argc == 2 && std::string(argv[1]) == "--cuda";
  if (argc > 2 || (argc == 2 && !use_cuda)) {
    return EXIT_FAILURE;
  }

  auto backend = std::shared_ptr<caffe::Backend>(
      use_cuda ? caffe::make_cuda_backend() : caffe::make_cpu_backend());
  const caffe::Device device{use_cuda ? caffe::DeviceType::kCuda
                                      : caffe::DeviceType::kCpu,
                             0};
  const caffe::ExecutionContext context(backend, device);
  const caffe::TinyGptDefinition model =
      caffe::make_tiny_gpt_definition({4, 5, 4, 2, 8, 1});
  std::map<std::string, caffe::Blob> parameters =
      caffe::initialize_tiny_gpt_parameters(model, context, 1729);
  for (auto& parameter : parameters) {
    fill(parameter.second,
         parameter.first.size() >= 6 &&
                 parameter.first.compare(parameter.first.size() - 6, 6,
                                         ".scale") == 0
             ? 1.0F
             : 0.0F);
  }
  make_identity(parameters.at("token_embedding.weight"));

  const std::vector<std::int64_t> generated = caffe::generate_tiny_gpt_greedy(
      model, context, parameters, {1, 2}, 3);
  if (generated != std::vector<std::int64_t>({1, 2, 2, 2, 2})) {
    return EXIT_FAILURE;
  }

  try {
    (void)caffe::generate_tiny_gpt_greedy(model, context, parameters, {}, 1);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  try {
    (void)caffe::generate_tiny_gpt_greedy(model, context, parameters, {4}, 1);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  try {
    (void)caffe::generate_tiny_gpt_greedy(model, context, parameters, {0, 1},
                                          4);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  return EXIT_SUCCESS;
}
