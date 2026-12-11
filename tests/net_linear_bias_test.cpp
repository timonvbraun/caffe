#include "caffe/net.hpp"

#include <cmath>
#include <cstdlib>
#include <map>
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
  const caffe::Net net({"affine", {"input", "weight", "bias"},
                        {{"project", "Linear", {"input", "weight", "bias"},
                          {"output"}}},
                        {"output"}});
  const std::map<std::string, caffe::Blob> inputs{
      {"input", make_blob(backend, device, {2, 3},
                          {1.0F, 2.0F, 3.0F, -1.0F, 0.5F, 2.0F})},
      {"weight", make_blob(backend, device, {2, 3},
                           {2.0F, 0.0F, -1.0F, 1.0F, 3.0F, 2.0F})},
      {"bias", make_blob(backend, device, {2}, {0.25F, -0.5F})}};
  const caffe::Blob output_gradient =
      make_blob(backend, device, {2, 2}, {0.5F, -1.0F, 2.0F, 0.25F});

  const auto outputs = net.forward(context, inputs);
  const auto gradients =
      net.backward(context, inputs, {{"output", output_gradient}});
  if (!matches(outputs.at("output"), {-0.75F, 12.5F, -3.75F, 4.0F}) ||
      !matches(gradients.at("input"),
               {0.0F, -3.0F, -2.5F, 4.25F, 0.75F, -1.5F}) ||
      !matches(gradients.at("weight"),
               {-1.5F, 2.0F, 5.5F, -1.25F, -1.875F, -2.5F}) ||
      !matches(gradients.at("bias"), {2.5F, -0.75F})) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
