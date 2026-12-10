#include "caffe/net.hpp"

#include <cmath>
#include <cstdlib>
#include <limits>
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

bool rejects_heads_json(const std::string& heads,
                        const std::string& expected_message) {
  const std::string json =
      "{\"schema_version\":1,\"name\":\"invalid_split_heads\","
      "\"inputs\":{\"input\":{\"dtype\":\"f32\",\"shape\":[1,1,4]}},"
      "\"layers\":[{\"name\":\"split\",\"type\":\"SplitHeads\","
      "\"bottom\":[\"input\"],\"top\":[\"output\"],\"attrs\":{\"heads\":" +
      heads + "}}],\"outputs\":[\"output\"]}";
  try {
    (void)caffe::Net::from_json(json);
  } catch (const std::invalid_argument& error) {
    return std::string(error.what()).find(expected_message) != std::string::npos;
  }
  return false;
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
      "name": "split_attention_heads",
      "inputs": {
        "input": {"dtype": "f32", "shape": [1, 2, 4]}
      },
      "layers": [{
        "name": "split",
        "type": "SplitHeads",
        "bottom": ["input"],
        "top": ["output"],
        "attrs": {"heads": 2}
      }],
      "outputs": ["output"]
    }
  )json");
  const caffe::Blob input = make_blob(
      backend, device, {1, 2, 4},
      {0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F});
  const auto output = net.forward(context, {{"input", input}});
  if (output.at("output").shape() !=
          std::vector<std::int64_t>({1, 2, 2, 2}) ||
      !matches(output.at("output"),
               {0.0F, 1.0F, 4.0F, 5.0F, 2.0F, 3.0F, 6.0F, 7.0F})) {
    return EXIT_FAILURE;
  }

  const caffe::Blob output_gradient = make_blob(
      backend, device, {1, 2, 2, 2},
      {10.0F, 11.0F, 12.0F, 13.0F, 14.0F, 15.0F, 16.0F, 17.0F});
  const auto gradients =
      net.backward(context, {{"input", input}}, {{"output", output_gradient}});
  if (gradients.size() != 1 ||
      !matches(gradients.at("input"),
               {10.0F, 11.0F, 14.0F, 15.0F,
                12.0F, 13.0F, 16.0F, 17.0F})) {
    return EXIT_FAILURE;
  }

  try {
    (void)caffe::SplitHeadsLayer(3).forward(context, input);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  if (!rejects_heads_json("1.5", "must be an integer") ||
      !rejects_heads_json("9223372036854775808", "outside int64 range") ||
      !rejects_heads_json("16777217", "cannot be represented exactly")) {
    return EXIT_FAILURE;
  }

  const std::int64_t overflowing_heads =
      std::numeric_limits<std::int64_t>::max() / 2 + 1;
  const caffe::KernelRequest overflowing_request{
      "SplitHeadsBackward",
      1,
      caffe::DType::kFloat32,
      {{1, overflowing_heads, 1, 5}},
      {{1, 1, overflowing_heads}},
      device,
      caffe::ExecutionMode::kTraining,
      true,
      {{"heads", static_cast<double>(overflowing_heads)}}};
  try {
    (void)backend->prepare(overflowing_request);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  return EXIT_SUCCESS;
}
