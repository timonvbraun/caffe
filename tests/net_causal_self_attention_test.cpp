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
  const caffe::Net net = caffe::Net::from_json(R"json(
    {
      "schema_version": 1,
      "name": "causal_attention_net",
      "inputs": {
        "query": {"dtype": "f32", "shape": [1, 1, 3, 2]},
        "key": {"dtype": "f32", "shape": [1, 1, 3, 2]},
        "value": {"dtype": "f32", "shape": [1, 1, 3, 2]}
      },
      "layers": [{
        "name": "attention",
        "type": "CausalSelfAttention",
        "bottom": ["query", "key", "value"],
        "top": ["output"],
        "attrs": {}
      }],
      "outputs": ["output"]
    }
  )json");
  const caffe::Blob query = make_blob(
      backend, device, {1, 1, 3, 2}, {1.0F, 0.0F, 0.0F, 1.0F, 1.0F, 1.0F});
  const caffe::Blob key = make_blob(
      backend, device, {1, 1, 3, 2}, {1.0F, 0.0F, 0.0F, 1.0F, 1.0F, -1.0F});
  const caffe::Blob value = make_blob(
      backend, device, {1, 1, 3, 2}, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});
  const std::map<std::string, caffe::Blob> inputs{
      {"query", query}, {"key", key}, {"value", value}};

  const auto output = net.forward(context, inputs);
  if (output.size() != 1 || output.count("output") != 1 ||
      !matches(output.at("output"),
               {1.0F, 2.0F, 2.339523099F, 3.339523099F,
                2.593327444F, 3.593327444F})) {
    return EXIT_FAILURE;
  }

  const caffe::Blob output_gradient = make_blob(
      backend, device, {1, 1, 3, 2},
      {1.0F, -1.0F, 0.5F, 0.25F, -0.75F, 1.25F});
  const auto gradients =
      net.backward(context, inputs, {{"output", output_gradient}});
  if (gradients.size() != 3 ||
      !matches(gradients.at("query"),
               {0.0F, 0.0F, -0.234597895F, 0.234597895F,
                -0.057672082F, -0.110612836F}) ||
      !matches(gradients.at("key"),
               {-0.225956999F, -0.460554894F, 0.057672082F, 0.292269976F,
                0.168284918F, 0.168284918F}) ||
      !matches(gradients.at("value"),
               {0.864285156F, -0.416050271F, 0.034046705F, 0.668830503F,
                -0.148331861F, 0.247219768F})) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
