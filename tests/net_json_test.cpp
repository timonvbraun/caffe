#include "caffe/net.hpp"

#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr const char* kAddGraph = R"json({
  "schema_version": 1,
  "name": "json_sum",
  "inputs": {
    "left": {"dtype": "f32", "shape": [3]},
    "right": {"dtype": "f32", "shape": [3]}
  },
  "layers": [
    {
      "name": "sum_values",
      "type": "Add",
      "bottom": ["left", "right"],
      "top": ["total"],
      "attrs": {}
    }
  ],
  "outputs": ["total"]
})json";

constexpr const char* kLinearGraph = R"json({
  "schema_version": 1,
  "name": "json_projection",
  "inputs": {
    "input": {"dtype": "f32", "shape": [2, 3]},
    "weight": {"dtype": "f32", "shape": [2, 3]}
  },
  "layers": [
    {
      "name": "project",
      "type": "Linear",
      "bottom": ["input", "weight"],
      "top": ["output"],
      "attrs": {}
    }
  ],
  "outputs": ["output"]
})json";

constexpr const char* kMeanSquaredErrorGraph = R"json({
  "schema_version": 1,
  "name": "json_loss",
  "inputs": {
    "prediction": {"dtype": "f32", "shape": [2, 2]},
    "target": {"dtype": "f32", "shape": [2, 2]}
  },
  "layers": [
    {
      "name": "loss",
      "type": "MeanSquaredError",
      "bottom": ["prediction", "target"],
      "top": ["value"],
      "attrs": {}
    }
  ],
  "outputs": ["value"]
})json";

caffe::Blob make_input(const std::shared_ptr<caffe::Backend>& backend,
                       caffe::Device device,
                       const std::vector<float>& values,
                       std::vector<std::int64_t> shape = {}) {
  if (shape.empty()) {
    shape = {static_cast<std::int64_t>(values.size())};
  }
  caffe::Blob host = caffe::Blob::allocate_cpu(
      caffe::DType::kFloat32, shape);
  if (host.element_count() != values.size()) {
    throw std::invalid_argument("make_input shape does not match values");
  }
  auto* host_data = static_cast<float*>(host.mutable_cpu_data());
  for (std::size_t index = 0; index < values.size(); ++index) {
    host_data[index] = values[index];
  }
  if (device.type == caffe::DeviceType::kCpu) {
    return host;
  }
  caffe::Blob device_blob = caffe::Blob::allocate(
      backend, device, caffe::DType::kFloat32, shape);
  device_blob.copy_from(host);
  return device_blob;
}

bool rejects_json(const std::string& json, const std::string& expected) {
  try {
    (void)caffe::Net::from_json(json);
  } catch (const std::invalid_argument& error) {
    return std::string(error.what()).find(expected) != std::string::npos;
  }
  return false;
}

std::string graph_with_name(const std::string& name) {
  std::string graph = kAddGraph;
  graph.replace(graph.find("json_sum"), std::string("json_sum").size(), name);
  return graph;
}

std::string graph_with_shape(std::size_t dimensions) {
  std::string shape = "[";
  for (std::size_t index = 0; index < dimensions; ++index) {
    if (index != 0) shape += ',';
    shape += '1';
  }
  shape += ']';
  return "{\"schema_version\":1,\"name\":\"dimensions\",\"inputs\":{"
         "\"value\":{\"dtype\":\"f32\",\"shape\":" + shape +
         "}},\"layers\":[],\"outputs\":[\"value\"]}";
}

std::string graph_with_layers(std::size_t layer_count) {
  std::string layers = "[";
  for (std::size_t index = 0; index < layer_count; ++index) {
    if (index != 0) layers += ',';
    const std::string bottom =
        index == 0 ? "value" : "blob" + std::to_string(index - 1);
    layers += "{\"name\":\"layer" + std::to_string(index) +
              "\",\"type\":\"Add\",\"bottom\":[\"" + bottom + "\",\"" +
              bottom + "\"],\"top\":[\"blob" + std::to_string(index) +
              "\"],\"attrs\":{}}";
  }
  layers += ']';
  const std::string output =
      layer_count == 0 ? "value" : "blob" + std::to_string(layer_count - 1);
  return "{\"schema_version\":1,\"name\":\"layers\",\"inputs\":{"
         "\"value\":{\"dtype\":\"f32\",\"shape\":[1]}},\"layers\":" +
         layers + ",\"outputs\":[\"" + output + "\"]}";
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
  const caffe::Net net = caffe::Net::from_json(kAddGraph);

  const caffe::Blob left = make_input(backend, device, {1.0F, 2.0F, 3.0F});
  const caffe::Blob right = make_input(backend, device, {0.5F, 1.5F, -1.0F});
  const std::map<std::string, caffe::Blob> outputs =
      net.forward(context, {{"left", left}, {"right", right}});

  caffe::Blob host_output = caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {3});
  host_output.copy_from(outputs.at("total"));
  const auto* values = static_cast<const float*>(host_output.cpu_data());
  const float expected[] = {1.5F, 3.5F, 2.0F};
  for (int index = 0; index < 3; ++index) {
    if (values[index] != expected[index]) {
      return EXIT_FAILURE;
    }
  }

  const caffe::Net linear_net = caffe::Net::from_json(kLinearGraph);
  const caffe::Blob input = make_input(
      backend, device, {1.0F, 2.0F, 3.0F, -1.0F, 0.5F, 2.0F}, {2, 3});
  const caffe::Blob weight = make_input(
      backend, device, {2.0F, 0.0F, -1.0F, 1.0F, 3.0F, 2.0F}, {2, 3});
  const auto linear_outputs = linear_net.forward(
      context, {{"input", input}, {"weight", weight}});
  caffe::Blob host_projection =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {2, 2});
  host_projection.copy_from(linear_outputs.at("output"));
  const auto* projected =
      static_cast<const float*>(host_projection.cpu_data());
  const float expected_projection[] = {-1.0F, 13.0F, -4.0F, 4.5F};
  for (int index = 0; index < 4; ++index) {
    if (projected[index] != expected_projection[index]) {
      return EXIT_FAILURE;
    }
  }

  const caffe::Net loss_net = caffe::Net::from_json(kMeanSquaredErrorGraph);
  const caffe::Blob prediction = make_input(
      backend, device, {1.0F, 2.0F, 4.0F, -1.0F}, {2, 2});
  const caffe::Blob target = make_input(
      backend, device, {0.0F, 2.0F, 1.0F, 1.0F}, {2, 2});
  const auto loss_outputs = loss_net.forward(
      context, {{"prediction", prediction}, {"target", target}});
  caffe::Blob host_loss = caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {});
  host_loss.copy_from(loss_outputs.at("value"));
  if (static_cast<const float*>(host_loss.cpu_data())[0] != 3.5F) {
    return EXIT_FAILURE;
  }

  const caffe::Blob wrong_shape = make_input(backend, device, {1.0F, 2.0F});
  try {
    (void)net.forward(context, {{"left", wrong_shape}, {"right", right}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument& error) {
    if (std::string(error.what()) !=
        "Net input left does not match its declared dtype and shape") {
      return EXIT_FAILURE;
    }
  }

  constexpr const char* kNegativeShape = R"json({
    "schema_version": 1,
    "name": "invalid_shape",
    "inputs": {"value": {"dtype": "f32", "shape": [-1]}},
    "layers": [],
    "outputs": ["value"]
  })json";
  try {
    (void)caffe::Net::from_json(kNegativeShape);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument& error) {
    if (std::string(error.what()) != "Blob dimensions must be nonnegative") {
      return EXIT_FAILURE;
    }
  }

  // Raw non-ASCII text is accepted only when it is well-formed UTF-8.
  try {
    (void)caffe::Net::from_json(
        graph_with_name("caf\xC3\xA9-\xF0\x9F\x98\x80-\xF4\x8F\xBF\xBF"));
  } catch (const std::invalid_argument&) {
    return EXIT_FAILURE;
  }
  const std::vector<std::string> invalid_utf8 = {
      std::string("bad") + static_cast<char>(0x80),
      std::string("bad") + static_cast<char>(0xc2),
      std::string("bad") + static_cast<char>(0xc0) + static_cast<char>(0xaf),
      std::string("bad") + static_cast<char>(0xe0) + static_cast<char>(0x80) +
          static_cast<char>(0x80),
      std::string("bad") + static_cast<char>(0xf0) + static_cast<char>(0x80) +
          static_cast<char>(0x80) + static_cast<char>(0x80),
      std::string("bad") + static_cast<char>(0xed) + static_cast<char>(0xa0) +
          static_cast<char>(0x80),
      std::string("bad") + static_cast<char>(0xf4) + static_cast<char>(0x90) +
          static_cast<char>(0x80) + static_cast<char>(0x80)};
  for (const std::string& name : invalid_utf8) {
    if (!rejects_json(graph_with_name(name), "invalid UTF-8 in string")) {
      return EXIT_FAILURE;
    }
  }

  if (!rejects_json(graph_with_shape(33), "dimensions exceed 32")) {
    return EXIT_FAILURE;
  }
  if (!rejects_json(graph_with_layers(1025), "layers exceed 1024")) {
    return EXIT_FAILURE;
  }

  std::string oversized_array = "[";
  for (std::size_t index = 0; index < 16385; ++index) {
    if (index != 0) oversized_array += ',';
    oversized_array += "null";
  }
  oversized_array += ']';
  if (!rejects_json(oversized_array, "array elements exceed 16384")) {
    return EXIT_FAILURE;
  }

  std::string oversized_object = "{";
  for (std::size_t index = 0; index < 4097; ++index) {
    if (index != 0) oversized_object += ',';
    oversized_object += "\"k" + std::to_string(index) + "\":null";
  }
  oversized_object += '}';
  if (!rejects_json(oversized_object, "object members exceed 4096")) {
    return EXIT_FAILURE;
  }

  std::string oversized_node_tree = "[";
  for (std::size_t array_index = 0; array_index < 16384; ++array_index) {
    if (array_index != 0) oversized_node_tree += ',';
    oversized_node_tree += "[null,null,null,null,null,null]";
  }
  oversized_node_tree += ']';
  if (!rejects_json(oversized_node_tree, "parsed nodes exceed 100000")) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
