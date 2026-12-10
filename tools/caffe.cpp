#include "caffe/net.hpp"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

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

  std::cerr << "usage: caffe --version\n"
               "       caffe inspect GRAPH.json\n";
  return 2;
}
