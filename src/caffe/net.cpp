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
  std::set<std::string> input_names(definition_.inputs.begin(),
                                    definition_.inputs.end());
  if (input_names.size() != definition_.inputs.size()) {
    throw std::invalid_argument("Net input names must be unique");
  }

  std::set<std::string> layer_names;
  std::set<std::string> blob_names = input_names;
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
    for (const std::string& top : layer.top) {
      if (top.empty()) {
        throw std::invalid_argument("Net layer output names must not be empty");
      }
      if (!blob_names.insert(top).second) {
        throw std::invalid_argument("Net blob has more than one producer: " +
                                    top);
      }
    }
  }
  for (const LayerDefinition& layer : definition_.layers) {
    for (const std::string& bottom : layer.bottom) {
      if (blob_names.count(bottom) == 0) {
        throw std::invalid_argument("Net layer references an unknown bottom: " +
                                    bottom);
      }
    }
  }

  std::vector<LayerDefinition> remaining = definition_.layers;
  std::vector<LayerDefinition> ordered;
  ordered.reserve(remaining.size());
  std::set<std::string> available = input_names;
  while (!remaining.empty()) {
    bool made_progress = false;
    for (auto layer = remaining.begin(); layer != remaining.end();) {
      bool ready = true;
      for (const std::string& bottom : layer->bottom) {
        ready = ready && available.count(bottom) != 0;
      }
      if (!ready) {
        ++layer;
        continue;
      }
      available.insert(layer->top.begin(), layer->top.end());
      ordered.push_back(std::move(*layer));
      layer = remaining.erase(layer);
      made_progress = true;
    }
    if (!made_progress) {
      throw std::invalid_argument("Net layers contain a dependency cycle");
    }
  }
  definition_.layers = std::move(ordered);
  std::set<std::string> outputs;
  if (definition_.outputs.empty()) {
    throw std::invalid_argument("Net must have at least one output");
  }
  for (const std::string& output : definition_.outputs) {
    if (output.empty()) {
      throw std::invalid_argument("Net output names must not be empty");
    }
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
  const std::map<std::string, Blob> blobs = execute(context, inputs);
  std::map<std::string, Blob> outputs;
  for (const std::string& name : definition_.outputs) {
    outputs.emplace(name, blobs.at(name));
  }
  return outputs;
}

std::map<std::string, Blob> Net::inspect(
    const ExecutionContext& context,
    const std::map<std::string, Blob>& inputs,
    const std::vector<std::string>& blob_names) const {
  if (blob_names.empty()) {
    throw std::invalid_argument("Net inspection requires at least one blob name");
  }
  const std::set<std::string> unique_names(blob_names.begin(), blob_names.end());
  if (unique_names.size() != blob_names.size()) {
    throw std::invalid_argument("Net inspection blob names must be unique");
  }
  std::set<std::string> known_names(definition_.inputs.begin(),
                                    definition_.inputs.end());
  for (const LayerDefinition& layer : definition_.layers) {
    known_names.insert(layer.top.begin(), layer.top.end());
  }
  for (const std::string& name : blob_names) {
    if (known_names.count(name) == 0) {
      throw std::invalid_argument("Net cannot inspect unknown blob: " + name);
    }
  }
  const std::map<std::string, Blob> blobs = execute(context, inputs);
  std::map<std::string, Blob> inspected;
  for (const std::string& name : blob_names) {
    inspected.emplace(name, blobs.at(name));
  }
  return inspected;
}

std::map<std::string, Blob> Net::execute(
    const ExecutionContext& context,
    const std::map<std::string, Blob>& inputs) const {
  if (inputs.size() != definition_.inputs.size()) {
    throw std::invalid_argument("Net inputs do not match its definition");
  }
  for (const std::string& name : definition_.inputs) {
    if (inputs.count(name) == 0) {
      throw std::invalid_argument("Net is missing required input: " + name);
    }
    const auto declaration = input_definitions_.find(name);
    if (declaration != input_definitions_.end() &&
        (inputs.at(name).dtype() != declaration->second.first ||
         inputs.at(name).shape() != declaration->second.second)) {
      throw std::invalid_argument(
          "Net input " + name +
          " does not match its declared dtype and shape");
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
  return blobs;
}

}  // namespace caffe
