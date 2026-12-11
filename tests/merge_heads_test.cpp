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

bool matches(const caffe::Blob& blob, const std::vector<float>& expected) {
  if (blob.element_count() != expected.size()) {
    return false;
  }
  caffe::Blob host =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, blob.shape());
  host.copy_from(blob);
  const auto* values = static_cast<const float*>(host.cpu_data());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    if (!std::isfinite(values[index]) || values[index] != expected[index]) {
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
      "name": "merge_attention_heads",
      "inputs": {
        "input": {"dtype": "f32", "shape": [2, 2, 3, 2]}
      },
      "layers": [{
        "name": "merge",
        "type": "MergeHeads",
        "bottom": ["input"],
        "top": ["output"],
        "attrs": {}
      }],
      "outputs": ["output"]
    }
  )json");
  const caffe::Blob input = make_blob(
      backend, device, {2, 2, 3, 2},
      {0.0F, 1.0F, 4.0F, 5.0F, 8.0F, 9.0F,
       2.0F, 3.0F, 6.0F, 7.0F, 10.0F, 11.0F,
       12.0F, 13.0F, 16.0F, 17.0F, 20.0F, 21.0F,
       14.0F, 15.0F, 18.0F, 19.0F, 22.0F, 23.0F});
  const auto output = net.forward(context, {{"input", input}});
  if (output.at("output").shape() !=
          std::vector<std::int64_t>({2, 3, 4}) ||
      !matches(output.at("output"),
               {0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F,
                6.0F, 7.0F, 8.0F, 9.0F, 10.0F, 11.0F,
                12.0F, 13.0F, 14.0F, 15.0F, 16.0F, 17.0F,
                18.0F, 19.0F, 20.0F, 21.0F, 22.0F, 23.0F})) {
    return EXIT_FAILURE;
  }

  const caffe::Blob output_gradient = make_blob(
      backend, device, {2, 3, 4},
      {100.0F, 101.0F, 102.0F, 103.0F, 104.0F, 105.0F,
       106.0F, 107.0F, 108.0F, 109.0F, 110.0F, 111.0F,
       112.0F, 113.0F, 114.0F, 115.0F, 116.0F, 117.0F,
       118.0F, 119.0F, 120.0F, 121.0F, 122.0F, 123.0F});
  const auto gradients =
      net.backward(context, {{"input", input}}, {{"output", output_gradient}});
  if (gradients.size() != 1 ||
      gradients.at("input").shape() != std::vector<std::int64_t>({2, 2, 3, 2}) ||
      !matches(gradients.at("input"),
               {100.0F, 101.0F, 104.0F, 105.0F, 108.0F, 109.0F,
                102.0F, 103.0F, 106.0F, 107.0F, 110.0F, 111.0F,
                112.0F, 113.0F, 116.0F, 117.0F, 120.0F, 121.0F,
                114.0F, 115.0F, 118.0F, 119.0F, 122.0F, 123.0F})) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
