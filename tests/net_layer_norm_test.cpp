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
  caffe::Blob result =
      caffe::Blob::allocate(backend, device, caffe::DType::kFloat32, shape);
  result.copy_from(host);
  return result;
}

bool matches(const caffe::Blob& blob, const std::vector<float>& expected,
             float tolerance = 2.0e-5F) {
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
  const caffe::Net net = caffe::Net::from_json(R"json(
    {
      "schema_version": 1,
      "name": "layer_norm_net",
      "inputs": {
        "input": {"dtype": "f32", "shape": [2, 3]},
        "scale": {"dtype": "f32", "shape": [3]},
        "bias": {"dtype": "f32", "shape": [3]}
      },
      "layers": [{
        "name": "normalize",
        "type": "LayerNorm",
        "bottom": ["input", "scale", "bias"],
        "top": ["output"],
        "attrs": {"epsilon": 1e-5}
      }],
      "outputs": ["output"]
    }
  )json");
  const caffe::Blob input = make_blob(
      backend, device, {2, 3}, {1.0F, 2.0F, 3.0F, 2.0F, 4.0F, 4.0F});
  const caffe::Blob scale =
      make_blob(backend, device, {3}, {1.0F, 2.0F, 0.5F});
  const caffe::Blob bias =
      make_blob(backend, device, {3}, {0.5F, -1.0F, 2.0F});
  const std::map<std::string, caffe::Blob> inputs{
      {"input", input}, {"scale", scale}, {"bias", bias}};

  const auto output = net.forward(context, inputs);
  if (output.size() != 1 || output.count("output") != 1 ||
      !matches(output.at("output"),
               {-0.72473569F, -1.0F, 2.61236784F, -0.91420561F,
                0.41420561F, 2.35355140F})) {
    return EXIT_FAILURE;
  }

  const caffe::Blob output_gradient = make_blob(
      backend, device, {2, 3}, {1.0F, -2.0F, 0.5F, 3.0F, -1.0F, 2.0F});
  const auto gradients =
      net.backward(context, inputs, {{"output", output_gradient}});
  if (gradients.size() != 3 ||
      !matches(gradients.at("input"),
               {1.88814107F, -3.77626836F, 1.88812729F, 0.00002784F,
                -1.59099523F, 1.59096739F}) ||
      !matches(gradients.at("scale"),
               {-5.46735251F, -0.70710280F, 2.02657345F}) ||
      !matches(gradients.at("bias"), {4.0F, -3.0F, 2.5F})) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
