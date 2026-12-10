#include "caffe/net.hpp"

#include <set>
#include <stdexcept>
#include <utility>

namespace caffe {

Net::Net(NetDefinition definition) : definition_(std::move(definition)) {
  if (definition_.name.empty()) {
    throw std::invalid_argument("Net name must not be empty");
  }
  for (const std::string& input : definition_.inputs) {
    if (input.empty()) {
      throw std::invalid_argument("Net input names must not be empty");
    }
  }
  std::set<std::string> available(definition_.inputs.begin(),
                                  definition_.inputs.end());
  if (available.size() != definition_.inputs.size()) {
    throw std::invalid_argument("Net input names must be unique");
  }
  std::set<std::string> layer_names;
  for (const LayerDefinition& layer : definition_.layers) {
    if (layer.name.empty()) {
      throw std::invalid_argument("Net layer names must not be empty");
    }
    if (!layer_names.insert(layer.name).second) {
      throw std::invalid_argument("Net layer names must be unique: " +
                                  layer.name);
    }
    if (layer.type != "Add" && layer.type != "Linear" &&
        layer.type != "MeanSquaredError") {
      throw std::invalid_argument("Net does not support layer type: " +
                                  layer.type);
    }
    if (layer.bottom.size() != 2) {
      throw std::invalid_argument("Net layers require exactly two inputs");
    }
    if (layer.top.size() != 1) {
      throw std::invalid_argument("Net layers require exactly one output");
    }
    for (const std::string& bottom : layer.bottom) {
      if (available.count(bottom) == 0) {
        throw std::invalid_argument("Net layer references an unknown bottom: " +
                                    bottom);
      }
    }
    for (const std::string& top : layer.top) {
      if (top.empty()) {
        throw std::invalid_argument("Net layer output names must not be empty");
      }
      if (!available.insert(top).second) {
        throw std::invalid_argument("Net blob has more than one producer: " +
                                    top);
      }
    }
  }
  std::set<std::string> outputs;
  if (definition_.outputs.empty()) {
    throw std::invalid_argument("Net must have at least one output");
  }
  for (const std::string& output : definition_.outputs) {
    if (!outputs.insert(output).second) {
      throw std::invalid_argument("Net output names must be unique");
    }
    if (available.count(output) == 0) {
      throw std::invalid_argument("Net references an unknown output: " + output);
    }
  }
}

std::map<std::string, Blob> Net::forward(
    const ExecutionContext& context,
    const std::map<std::string, Blob>& inputs) const {
  if (inputs.size() != definition_.inputs.size()) {
    throw std::invalid_argument("Net inputs do not match its definition");
  }
  for (const std::string& name : definition_.inputs) {
    if (inputs.count(name) == 0) {
      throw std::invalid_argument("Net is missing required input: " + name);
    }
  }

  std::map<std::string, Blob> blobs = inputs;
  for (const LayerDefinition& layer : definition_.layers) {
    Blob output = [&]() {
      if (layer.type == "Add") {
        return AddLayer().forward(context, blobs.at(layer.bottom[0]),
                                  blobs.at(layer.bottom[1]));
      }
      if (layer.type == "Linear") {
        return LinearLayer().forward(context, blobs.at(layer.bottom[0]),
                                     blobs.at(layer.bottom[1]));
      }
      if (layer.type == "MeanSquaredError") {
        return MeanSquaredErrorLayer().forward(
            context, blobs.at(layer.bottom[0]), blobs.at(layer.bottom[1]));
      }
      throw std::invalid_argument("Net does not support layer type: " +
                                  layer.type);
    }();
    blobs.insert_or_assign(layer.top[0], std::move(output));
  }

  std::map<std::string, Blob> outputs;
  for (const std::string& name : definition_.outputs) {
    outputs.emplace(name, blobs.at(name));
  }
  return outputs;
}

}  // namespace caffe
