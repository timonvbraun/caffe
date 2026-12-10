#include "caffe/layer.hpp"

#include <cmath>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

caffe::Blob make_f32_blob(const std::shared_ptr<caffe::Backend>& backend,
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
  caffe::Blob result =
      caffe::Blob::allocate(backend, device, caffe::DType::kFloat32, shape);
  result.copy_from(host);
  return result;
}

caffe::Blob make_i64_blob(const std::shared_ptr<caffe::Backend>& backend,
                          caffe::Device device,
                          const std::vector<std::int64_t>& shape,
                          const std::vector<std::int64_t>& values) {
  caffe::Blob host = caffe::Blob::allocate_cpu(caffe::DType::kInt64, shape);
  if (host.element_count() != values.size()) {
    throw std::invalid_argument("test values do not match shape");
  }
  auto* data = static_cast<std::int64_t*>(host.mutable_cpu_data());
  for (std::size_t index = 0; index < values.size(); ++index) {
    data[index] = values[index];
  }
  if (device.type == caffe::DeviceType::kCpu) {
    return host;
  }
  caffe::Blob result =
      caffe::Blob::allocate(backend, device, caffe::DType::kInt64, shape);
  result.copy_from(host);
  return result;
}

bool matches(const caffe::Blob& blob, const std::vector<float>& expected) {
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
  const caffe::Blob indices =
      make_i64_blob(backend, device, {2, 2}, {2, 0, 1, 2});
  const caffe::Blob weight = make_f32_blob(
      backend, device, {3, 2}, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});

  const caffe::Blob output =
      caffe::EmbeddingLayer().forward(context, indices, weight);
  if (output.shape() != std::vector<std::int64_t>({2, 2, 2}) ||
      output.device() != device ||
      !matches(output, {5.0F, 6.0F, 1.0F, 2.0F,
                        3.0F, 4.0F, 5.0F, 6.0F})) {
    return EXIT_FAILURE;
  }

  try {
    (void)caffe::EmbeddingLayer().forward(
        context, make_i64_blob(backend, device, {1}, {3}),
        make_f32_blob(backend, device, {3, 0}, {}));
    return EXIT_FAILURE;
  } catch (const std::out_of_range&) {
  }

  const caffe::Blob output_gradient = make_f32_blob(
      backend, device, {2, 2, 2},
      {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F});
  const caffe::Blob weight_gradient = caffe::EmbeddingLayer().backward(
      context, indices, weight, output_gradient);
  if (weight_gradient.shape() != weight.shape() ||
      weight_gradient.device() != device ||
      !matches(weight_gradient,
               {3.0F, 4.0F, 5.0F, 6.0F, 8.0F, 10.0F})) {
    return EXIT_FAILURE;
  }

  try {
    (void)caffe::EmbeddingLayer().backward(
        context, make_i64_blob(backend, device, {1}, {-1}),
        make_f32_blob(backend, device, {3, 0}, {}),
        make_f32_blob(backend, device, {1, 0}, {}));
    return EXIT_FAILURE;
  } catch (const std::out_of_range&) {
  }

  return EXIT_SUCCESS;
}
