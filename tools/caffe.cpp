#include "caffe/net.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::streamoff kMaxGraphBytes = 16 * 1024 * 1024;

std::string read_graph(const char* path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    throw std::runtime_error(std::string("cannot open graph: ") + path);
  }
  const std::streamoff size = input.tellg();
  if (size < 0) {
    throw std::runtime_error(std::string("cannot determine graph size: ") + path);
  }
  if (size > kMaxGraphBytes) {
    throw std::runtime_error("graph exceeds 16 MiB");
  }
  std::string graph(static_cast<std::size_t>(size), '\0');
  input.seekg(0);
  if (size != 0 && !input.read(graph.data(), size)) {
    throw std::runtime_error(std::string("cannot read graph: ") + path);
  }
  return graph;
}

void print_names(std::string_view label, const std::vector<std::string>& names) {
  std::cout << label;
  for (const std::string& name : names) {
    std::cout << ' ' << name;
  }
  std::cout << '\n';
}

void inspect_graph(const char* path) {
  const caffe::Net net = caffe::Net::from_json(read_graph(path));
  const caffe::NetDefinition& definition = net.definition();
  std::cout << "net " << definition.name << '\n';
  print_names("inputs", definition.inputs);
  for (const caffe::LayerDefinition& layer : definition.layers) {
    std::cout << "layer " << layer.name << ' ' << layer.type;
    for (const std::string& bottom : layer.bottom) {
      std::cout << ' ' << bottom;
    }
    std::cout << " ->";
    for (const std::string& top : layer.top) {
      std::cout << ' ' << top;
    }
    std::cout << '\n';
  }
  print_names("outputs", definition.outputs);
}

std::vector<float> parse_values(std::string_view text) {
  if (text.empty()) {
    throw std::invalid_argument("input values must not be empty");
  }
  std::vector<float> values;
  while (true) {
    const std::size_t separator = text.find(',');
    const std::string_view token = text.substr(0, separator);
    float value = 0.0F;
    const auto parsed =
        std::from_chars(token.data(), token.data() + token.size(), value);
    if (token.empty() || parsed.ec != std::errc{} ||
        parsed.ptr != token.data() + token.size() || !std::isfinite(value)) {
      throw std::invalid_argument("input contains an invalid finite f32 value");
    }
    values.push_back(value);
    if (separator == std::string_view::npos) {
      return values;
    }
    text.remove_prefix(separator + 1U);
  }
}

void print_shape(const std::vector<std::int64_t>& shape) {
  std::cout << '[';
  for (std::size_t index = 0; index < shape.size(); ++index) {
    if (index != 0) std::cout << ',';
    std::cout << shape[index];
  }
  std::cout << ']';
}

void run_graph(int argc, char** argv) {
  std::string backend_name = "cpu";
  std::map<std::string, std::vector<float>> values;
  std::vector<std::string> inspected_names;
  for (int index = 3; index < argc; index += 2) {
    if (index + 1 == argc) {
      throw std::invalid_argument("run options require a value");
    }
    const std::string_view option(argv[index]);
    const std::string_view argument(argv[index + 1]);
    if (option == "--backend") {
      backend_name = argument;
      continue;
    }
    if (option == "--input") {
      const std::size_t equals = argument.find('=');
      if (equals == 0 || equals == std::string_view::npos) {
        throw std::invalid_argument("input must use NAME=VALUE,... syntax");
      }
      const std::string name(argument.substr(0, equals));
      if (!values.emplace(name, parse_values(argument.substr(equals + 1U))).second) {
        throw std::invalid_argument("input was provided more than once: " + name);
      }
      continue;
    }
    if (option == "--inspect") {
      if (argument.empty()) {
        throw std::invalid_argument("inspected blob name must not be empty");
      }
      inspected_names.emplace_back(argument);
      continue;
    }
    throw std::invalid_argument("unknown run option: " + std::string(option));
  }

  std::shared_ptr<caffe::Backend> backend;
  caffe::Device device;
  if (backend_name == "cpu") {
    backend = caffe::make_cpu_backend();
    device = {caffe::DeviceType::kCpu, 0};
  } else if (backend_name == "cuda") {
    backend = caffe::make_cuda_backend();
    device = {caffe::DeviceType::kCuda, 0};
  } else {
    throw std::invalid_argument("backend must be cpu or cuda");
  }

  const caffe::Net net = caffe::Net::from_json(read_graph(argv[2]));
  std::map<std::string, caffe::Blob> inputs;
  for (const auto& declaration : net.input_definitions()) {
    if (declaration.second.dtype != caffe::DType::kFloat32) {
      throw std::invalid_argument("run currently accepts only f32 inputs");
    }
    const auto found = values.find(declaration.first);
    if (found == values.end()) {
      throw std::invalid_argument("missing input: " + declaration.first);
    }
    caffe::Blob host = caffe::Blob::allocate_cpu(
        declaration.second.dtype, declaration.second.shape);
    if (host.element_count() != found->second.size()) {
      throw std::invalid_argument("input value count does not match shape: " +
                                  declaration.first);
    }
    auto* destination = static_cast<float*>(host.mutable_cpu_data());
    std::copy(found->second.begin(), found->second.end(), destination);
    if (device.type == caffe::DeviceType::kCpu) {
      inputs.emplace(declaration.first, std::move(host));
    } else {
      caffe::Blob input = caffe::Blob::allocate(
          backend, device, declaration.second.dtype, declaration.second.shape);
      input.copy_from(host);
      inputs.emplace(declaration.first, std::move(input));
    }
  }
  if (values.size() != inputs.size()) {
    throw std::invalid_argument("an input name is not declared by the graph");
  }

  const caffe::ExecutionContext context(backend, device);
  const auto outputs = inspected_names.empty()
                           ? net.forward(context, inputs)
                           : net.inspect(context, inputs, inspected_names);
  const std::vector<std::string>& printed_names =
      inspected_names.empty() ? net.definition().outputs : inspected_names;
  for (const std::string& name : printed_names) {
    const caffe::Blob& output = outputs.at(name);
    if (output.dtype() != caffe::DType::kFloat32) {
      throw std::runtime_error("run currently prints only f32 outputs");
    }
    caffe::Blob host =
        caffe::Blob::allocate_cpu(output.dtype(), output.shape());
    host.copy_from(output);
    std::cout << name << " f32 ";
    print_shape(output.shape());
    std::cout << " =";
    const auto* output_values = static_cast<const float*>(host.cpu_data());
    for (std::uint64_t index = 0; index < host.element_count(); ++index) {
      std::cout << ' ' << output_values[index];
    }
    std::cout << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--version") {
    std::cout << "caffe " << CAFFE_VERSION << '\n';
    return 0;
  }

  if (argc == 3 && std::string_view(argv[1]) == "inspect") {
    try {
      inspect_graph(argv[2]);
      return 0;
    } catch (const std::exception& error) {
      std::cerr << "caffe inspect: " << error.what() << '\n';
      return 1;
    }
  }

  if (argc >= 3 && std::string_view(argv[1]) == "run") {
    try {
      run_graph(argc, argv);
      return 0;
    } catch (const std::exception& error) {
      std::cerr << "caffe run: " << error.what() << '\n';
      return 1;
    }
  }

  std::cerr << "usage: caffe --version\n"
               "       caffe inspect GRAPH.json\n"
               "       caffe run GRAPH.json [--backend cpu|cuda] "
               "--input NAME=VALUE,... [--inspect BLOB]\n";
  return 2;
}
