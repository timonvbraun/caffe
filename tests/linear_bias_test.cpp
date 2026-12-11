#include "caffe/layer.hpp"

#include <cmath>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

caffe::Blob make_blob(const std::shared_ptr<caffe::Backend>& backend,
                      caffe::Device device,
                      const std::vector<std::int64_t>& shape,
                      const std::vector<float>& values) {
  caffe::Blob host = caffe::Blob::allocate_cpu(caffe::DType::kFloat32, shape);
  if (host.element_count() != values.size()) {
    throw std::invalid_argument("test values do not match shape");
  }
  auto* data = static_cast<float*>(host.mutable_cpu_data());
  for (std::size_t index = 0; index < values.size(); ++index) {
    data[index] = values[index];
  }
  if (device.type == caffe::DeviceType::kCpu) {
    return host;
  }
  caffe::Blob result = caffe::Blob::allocate(
      backend, device, caffe::DType::kFloat32, shape);
  result.copy_from(host);
  return result;
}

bool matches(const caffe::Blob& blob, const std::vector<float>& expected) {
  if (blob.element_count() != expected.size()) {
    return false;
  }
  caffe::Blob host =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, blob.shape());
  host.copy_from(blob);
  const auto* values = static_cast<const float*>(host.cpu_data());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    if (std::fabs(values[index] - expected[index]) > 1.0e-6F) {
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

  auto backend = std::shared_ptr<caffe::Backend>(
      use_cuda ? caffe::make_cuda_backend() : caffe::make_cpu_backend());
  const caffe::Device device{use_cuda ? caffe::DeviceType::kCuda
                                      : caffe::DeviceType::kCpu,
                             0};
  const caffe::ExecutionContext context(backend, device);
  const caffe::Blob input = make_blob(
      backend, device, {2, 3}, {1.0F, 2.0F, 3.0F, -1.0F, 0.5F, 2.0F});
  const caffe::Blob weight = make_blob(
      backend, device, {2, 3}, {2.0F, 0.0F, -1.0F, 1.0F, 3.0F, 2.0F});
  const caffe::Blob bias = make_blob(backend, device, {2}, {0.25F, -0.5F});
  const caffe::Blob output_gradient =
      make_blob(backend, device, {2, 2}, {0.5F, -1.0F, 2.0F, 0.25F});

  const caffe::LinearLayer layer;
  const caffe::Blob output = layer.forward(context, input, weight, bias);
  const caffe::LinearGradients gradients =
      layer.backward(context, input, weight, bias, output_gradient);
  if (output.shape() != std::vector<std::int64_t>({2, 2}) ||
      !matches(output, {-0.75F, 12.5F, -3.75F, 4.0F}) ||
      !matches(gradients.input,
               {0.0F, -3.0F, -2.5F, 4.25F, 0.75F, -1.5F}) ||
      !matches(gradients.weight,
               {-1.5F, 2.0F, 5.5F, -1.25F, -1.875F, -2.5F}) ||
      !matches(gradients.bias, {2.5F, -0.75F})) {
    return EXIT_FAILURE;
  }

  const caffe::Blob empty_input = make_blob(backend, device, {2, 0}, {});
  const caffe::Blob empty_weight = make_blob(backend, device, {3, 0}, {});
  const caffe::Blob empty_bias =
      make_blob(backend, device, {3}, {0.5F, 1.0F, 1.5F});
  const caffe::Blob empty_output_gradient = make_blob(
      backend, device, {2, 3}, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});
  const caffe::Blob empty_output =
      layer.forward(context, empty_input, empty_weight, empty_bias);
  const caffe::LinearGradients empty_gradients = layer.backward(
      context, empty_input, empty_weight, empty_bias, empty_output_gradient);
  if (!matches(empty_output, {0.5F, 1.0F, 1.5F, 0.5F, 1.0F, 1.5F}) ||
      !matches(empty_gradients.bias, {5.0F, 7.0F, 9.0F})) {
    return EXIT_FAILURE;
  }

  const caffe::Blob no_output_input = make_blob(
      backend, device, {2, 3}, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});
  const caffe::Blob no_output_weight = make_blob(backend, device, {0, 3}, {});
  const caffe::Blob no_output_bias = make_blob(backend, device, {0}, {});
  const caffe::Blob no_output_gradient =
      make_blob(backend, device, {2, 0}, {});
  caffe::Blob no_output_input_gradient = make_blob(
      backend, device, {2, 3}, {7.0F, 7.0F, 7.0F, 7.0F, 7.0F, 7.0F});
  caffe::Blob no_output_weight_gradient =
      make_blob(backend, device, {0, 3}, {});
  caffe::Blob no_output_bias_gradient = make_blob(backend, device, {0}, {});
  const caffe::KernelRequest no_output_request{
      "LinearBackward",
      1,
      caffe::DType::kFloat32,
      {no_output_input.shape(), no_output_weight.shape(), no_output_bias.shape(),
       no_output_gradient.shape()},
      {no_output_input.shape(), no_output_weight.shape(), no_output_bias.shape()},
      device,
      caffe::ExecutionMode::kTraining,
      true};
  context.execute(no_output_request,
                  {&no_output_input, &no_output_weight, &no_output_bias,
                   &no_output_gradient},
                  {&no_output_input_gradient, &no_output_weight_gradient,
                   &no_output_bias_gradient});
  if (!matches(no_output_input_gradient,
               {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F}) ||
      !matches(no_output_weight_gradient, {}) ||
      !matches(no_output_bias_gradient, {})) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
