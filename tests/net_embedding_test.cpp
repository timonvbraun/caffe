#include "caffe/net.hpp"

#include <cmath>
#include <cstdlib>
#include <map>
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
  if (blob.element_count() != expected.size()) {
    return false;
  }
  caffe::Blob host =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, blob.shape());
  host.copy_from(blob);
  const auto* values = static_cast<const float*>(host.cpu_data());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    if (!std::isfinite(values[index]) ||
        std::fabs(values[index] - expected[index]) > 1.0e-6F) {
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
      "name": "embedding_net",
      "inputs": {
        "indices": {"dtype": "i64", "shape": [2, 2]},
        "weight": {"dtype": "f32", "shape": [3, 2]}
      },
      "layers": [{
        "name": "token_embedding",
        "type": "Embedding",
        "bottom": ["indices", "weight"],
        "top": ["output"],
        "attrs": {}
      }],
      "outputs": ["output"]
    }
  )json");
  const caffe::Blob indices =
      make_i64_blob(backend, device, {2, 2}, {2, 0, 1, 2});
  const caffe::Blob weight = make_f32_blob(
      backend, device, {3, 2}, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});
  const std::map<std::string, caffe::Blob> inputs{
      {"indices", indices}, {"weight", weight}};

  const auto output = net.forward(context, inputs);
  if (output.size() != 1 || output.count("output") != 1 ||
      output.at("output").shape() != std::vector<std::int64_t>({2, 2, 2}) ||
      !matches(output.at("output"),
               {5.0F, 6.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F})) {
    return EXIT_FAILURE;
  }

  const caffe::Blob output_gradient = make_f32_blob(
      backend, device, {2, 2, 2},
      {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F});
  const auto gradients =
      net.backward(context, inputs, {{"output", output_gradient}});
  if (gradients.size() != 1 || gradients.count("indices") != 0 ||
      gradients.count("weight") != 1 ||
      !matches(gradients.at("weight"),
               {3.0F, 4.0F, 5.0F, 6.0F, 8.0F, 10.0F})) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
