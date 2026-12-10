#include "caffe/layer.hpp"

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

int main() {
  auto backend = std::shared_ptr<caffe::Backend>(caffe::make_cpu_backend());
  caffe::ExecutionContext context(backend, {caffe::DeviceType::kCpu, 0});

  const caffe::KernelRequest training_request{
      "Linear", 1, caffe::DType::kFloat32, {{2, 3}, {2, 3}}, {{2, 2}},
      {caffe::DeviceType::kCpu, 0}, caffe::ExecutionMode::kTraining, true};
  try {
    (void)backend->prepare(training_request);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  const caffe::KernelRequest negative_extent_request{
      "Add", 1, caffe::DType::kFloat32, {{-1}, {-1}}, {{-1}},
      {caffe::DeviceType::kCpu, 0}, caffe::ExecutionMode::kInference, true};
  try {
    (void)backend->prepare(negative_extent_request);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  const caffe::KernelRequest vector_request{
      "Linear", 1, caffe::DType::kFloat32, {{3}, {2, 3}}, {{2}},
      {caffe::DeviceType::kCpu, 0}, caffe::ExecutionMode::kInference, true};
  std::unique_ptr<caffe::PreparedKernel> vector_kernel =
      backend->prepare(vector_request);
  caffe::Blob input_output_owner =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {5});
  caffe::Blob aliased_input = input_output_owner.slice({0}, {3});
  caffe::Blob aliased_output = input_output_owner.slice({2}, {2});
  caffe::Blob vector_weight =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {2, 3});
  try {
    vector_kernel->execute({&aliased_input, &vector_weight}, {&aliased_output},
                           nullptr);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  const caffe::KernelRequest matrix_request{
      "Linear", 1, caffe::DType::kFloat32, {{1, 3}, {2, 3}}, {{1, 2}},
      {caffe::DeviceType::kCpu, 0}, caffe::ExecutionMode::kInference, true};
  std::unique_ptr<caffe::PreparedKernel> matrix_kernel =
      backend->prepare(matrix_request);
  caffe::Blob matrix_input =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {1, 3});
  caffe::Blob weight_output_owner =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {2, 3});
  caffe::Blob aliased_weight =
      weight_output_owner.slice({0, 0}, {2, 3});
  caffe::Blob weight_aliased_output =
      weight_output_owner.slice({1, 0}, {1, 2});
  try {
    matrix_kernel->execute({&matrix_input, &aliased_weight},
                           {&weight_aliased_output}, nullptr);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  caffe::Blob input =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {2, 3});
  caffe::Blob weight =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {2, 3});
  auto* input_data = static_cast<float*>(input.mutable_cpu_data());
  auto* weight_data = static_cast<float*>(weight.mutable_cpu_data());
  const float input_values[] = {1.0F, 2.0F, 3.0F, -1.0F, 0.5F, 2.0F};
  const float weight_values[] = {2.0F, 0.0F, -1.0F, 1.0F, 3.0F, 2.0F};
  for (int index = 0; index < 6; ++index) {
    input_data[index] = input_values[index];
    weight_data[index] = weight_values[index];
  }

  caffe::Blob output = caffe::LinearLayer().forward(context, input, weight);
  if (output.dtype() != caffe::DType::kFloat32 ||
      output.shape() != std::vector<std::int64_t>({2, 2}) ||
      output.device() != caffe::Device{caffe::DeviceType::kCpu, 0}) {
    return EXIT_FAILURE;
  }
  const auto* output_data = static_cast<const float*>(output.cpu_data());
  const float expected[] = {-1.0F, 13.0F, -4.0F, 4.5F};
  for (int index = 0; index < 4; ++index) {
    if (output_data[index] != expected[index]) {
      return EXIT_FAILURE;
    }
  }

  return EXIT_SUCCESS;
}
