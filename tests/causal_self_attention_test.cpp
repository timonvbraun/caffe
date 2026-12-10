#include "caffe/layer.hpp"

#include <cmath>
#include <cstdint>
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
  caffe::Blob result =
      caffe::Blob::allocate(backend, device, caffe::DType::kFloat32, shape);
  result.copy_from(host);
  return result;
}

bool matches(const caffe::Blob& blob, const std::vector<float>& expected,
             float tolerance = 1.0e-5F) {
  if (blob.element_count() != expected.size()) {
    return false;
  }
  caffe::Blob host =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, blob.shape());
  host.copy_from(blob);
  const auto* values = static_cast<const float*>(host.cpu_data());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    if (!std::isfinite(values[index]) ||
        std::fabs(values[index] - expected[index]) > tolerance) {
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
  const caffe::Blob query = make_blob(
      backend, device, {1, 1, 3, 2}, {1.0F, 0.0F, 0.0F, 1.0F, 1.0F, 1.0F});
  const caffe::Blob key = make_blob(
      backend, device, {1, 1, 3, 2}, {1.0F, 0.0F, 0.0F, 1.0F, 1.0F, -1.0F});
  const caffe::Blob value = make_blob(
      backend, device, {1, 1, 3, 2}, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});

  const caffe::CausalSelfAttentionLayer layer;
  const caffe::Blob output = layer.forward(context, query, key, value);
  if (output.shape() != query.shape() || output.device() != device ||
      !matches(output, {1.0F, 2.0F, 2.339523099F, 3.339523099F,
                        2.593327444F, 3.593327444F})) {
    return EXIT_FAILURE;
  }

  const caffe::Blob changed_future = make_blob(
      backend, device, {1, 1, 3, 2}, {1.0F, 2.0F, 3.0F, 4.0F, 500.0F, 600.0F});
  const caffe::Blob masked = layer.forward(context, query, key, changed_future);
  caffe::Blob host_masked =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, masked.shape());
  host_masked.copy_from(masked);
  const auto* masked_values = static_cast<const float*>(host_masked.cpu_data());
  if (masked_values[0] != 1.0F || masked_values[1] != 2.0F ||
      std::fabs(masked_values[2] - 2.339523099F) > 1.0e-5F ||
      std::fabs(masked_values[3] - 3.339523099F) > 1.0e-5F) {
    return EXIT_FAILURE;
  }

  const caffe::Blob output_gradient = make_blob(
      backend, device, {1, 1, 3, 2},
      {1.0F, -1.0F, 0.5F, 0.25F, -0.75F, 1.25F});
  const caffe::CausalSelfAttentionGradients gradients =
      layer.backward(context, query, key, value, output_gradient);
  if (!matches(gradients.query,
               {0.0F, 0.0F, -0.234597895F, 0.234597895F,
                -0.057672082F, -0.110612836F}) ||
      !matches(gradients.key,
               {-0.225956999F, -0.460554894F, 0.057672082F, 0.292269976F,
                0.168284918F, 0.168284918F}) ||
      !matches(gradients.value,
               {0.864285156F, -0.416050271F, 0.034046705F, 0.668830503F,
                -0.148331861F, 0.247219768F})) {
    return EXIT_FAILURE;
  }

  try {
    const caffe::Blob invalid = make_blob(backend, device, {1, 3, 2},
                                          {1, 2, 3, 4, 5, 6});
    (void)layer.forward(context, invalid, invalid, invalid);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  return EXIT_SUCCESS;
}
