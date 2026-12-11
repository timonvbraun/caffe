#include "caffe/net.hpp"

#include <cmath>
#include <limits>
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
        layer.type != "Embedding" && layer.type != "LayerNorm" &&
        layer.type != "CausalSelfAttention" &&
        layer.type != "CrossEntropyLoss" && layer.type != "SplitHeads" &&
        layer.type != "MergeHeads" && layer.type != "MeanSquaredError" &&
        layer.type != "GELU") {
      throw std::invalid_argument("Net does not support layer type: " +
                                  layer.type);
    }
    const std::size_t required_inputs =
        (layer.type == "GELU" || layer.type == "SplitHeads" ||
         layer.type == "MergeHeads")
            ? 1
            : ((layer.type == "LayerNorm" ||
                layer.type == "CausalSelfAttention")
                   ? 3
                   : 2);
    const bool valid_input_count =
        layer.bottom.size() == required_inputs ||
        (layer.type == "Linear" && layer.bottom.size() == 3);
    if (layer.type == "LayerNorm") {
      if (layer.attrs.size() != 1 || layer.attrs.count("epsilon") == 0) {
        throw std::invalid_argument(
            "LayerNorm requires exactly one epsilon attribute");
      }
      (void)LayerNormLayer(layer.attrs.at("epsilon"));
    } else if (layer.type == "SplitHeads") {
      if (layer.attrs.size() != 1 || layer.attrs.count("heads") == 0 ||
          !std::isfinite(layer.attrs.at("heads")) ||
          layer.attrs.at("heads") >=
              static_cast<float>(std::numeric_limits<std::int64_t>::max()) ||
          std::floor(layer.attrs.at("heads")) != layer.attrs.at("heads")) {
        throw std::invalid_argument(
            "SplitHeads requires exactly one integral heads attribute");
      }
      (void)SplitHeadsLayer(
          static_cast<std::int64_t>(layer.attrs.at("heads")));
    } else if (!layer.attrs.empty()) {
      throw std::invalid_argument("Net layer type does not accept attributes: " +
                                  layer.type);
    }
    if (!valid_input_count) {
      throw std::invalid_argument("Net layer has the wrong number of inputs: " +
                                  layer.name);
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

std::map<std::string, Blob> Net::backward(
    const ExecutionContext& context,
    const std::map<std::string, Blob>& inputs,
    const std::map<std::string, Blob>& output_gradients) const {
  if (output_gradients.size() != definition_.outputs.size()) {
    throw std::invalid_argument(
        "Net output gradients do not match its definition");
  }
  for (const std::string& name : definition_.outputs) {
    if (output_gradients.count(name) == 0) {
      throw std::invalid_argument("Net is missing required output gradient: " +
                                  name);
    }
  }

  const std::map<std::string, Blob> blobs = execute(context, inputs);
  for (const auto& output_gradient : output_gradients) {
    const Blob& output = blobs.at(output_gradient.first);
    const Blob& gradient = output_gradient.second;
    if (gradient.dtype() != output.dtype() ||
        gradient.shape() != output.shape() ||
        gradient.device() != output.device() || !gradient.is_contiguous()) {
      throw std::invalid_argument(
          "Net output gradient does not match output: " +
          output_gradient.first);
    }
  }
  std::map<std::string, Blob> gradients = output_gradients;
  const auto accumulate = [&](const std::string& name, Blob gradient) {
    const auto existing = gradients.find(name);
    if (existing == gradients.end()) {
      gradients.emplace(name, std::move(gradient));
      return;
    }
    existing->second =
        AddLayer().forward(context, existing->second, gradient);
  };
  for (auto layer = definition_.layers.rbegin();
       layer != definition_.layers.rend(); ++layer) {
    const auto output_gradient = gradients.find(layer->top[0]);
    if (output_gradient == gradients.end()) {
      continue;
    }

    if (layer->type == "GELU") {
      accumulate(layer->bottom[0],
                 GeluLayer().backward(context, blobs.at(layer->bottom[0]),
                                      output_gradient->second));
      continue;
    }
    if (layer->type == "SplitHeads") {
      accumulate(layer->bottom[0],
                 SplitHeadsLayer(static_cast<std::int64_t>(
                                     layer->attrs.at("heads")))
                     .backward(context, output_gradient->second));
      continue;
    }
    if (layer->type == "MergeHeads") {
      accumulate(layer->bottom[0],
                 MergeHeadsLayer().backward(context,
                                            blobs.at(layer->bottom[0]),
                                            output_gradient->second));
      continue;
    }
    if (layer->type == "Embedding") {
      accumulate(layer->bottom[1],
                 EmbeddingLayer().backward(
                     context, blobs.at(layer->bottom[0]),
                     blobs.at(layer->bottom[1]), output_gradient->second));
      continue;
    }
    if (layer->type == "LayerNorm") {
      LayerNormGradients input_gradients =
          LayerNormLayer(layer->attrs.at("epsilon"))
              .backward(context, blobs.at(layer->bottom[0]),
                        blobs.at(layer->bottom[1]), output_gradient->second);
      accumulate(layer->bottom[0], std::move(input_gradients.input));
      accumulate(layer->bottom[1], std::move(input_gradients.scale));
      accumulate(layer->bottom[2], std::move(input_gradients.bias));
      continue;
    }
    if (layer->type == "CausalSelfAttention") {
      CausalSelfAttentionGradients input_gradients =
          CausalSelfAttentionLayer().backward(
              context, blobs.at(layer->bottom[0]), blobs.at(layer->bottom[1]),
              blobs.at(layer->bottom[2]), output_gradient->second);
      accumulate(layer->bottom[0], std::move(input_gradients.query));
      accumulate(layer->bottom[1], std::move(input_gradients.key));
      accumulate(layer->bottom[2], std::move(input_gradients.value));
      continue;
    }
    if (layer->type == "CrossEntropyLoss") {
      accumulate(layer->bottom[0],
                 CrossEntropyLossLayer().backward(
                     context, blobs.at(layer->bottom[0]),
                     blobs.at(layer->bottom[1]), output_gradient->second));
      continue;
    }
    if (layer->type == "Linear" && layer->bottom.size() == 3) {
      LinearGradients input_gradients = LinearLayer().backward(
          context, blobs.at(layer->bottom[0]), blobs.at(layer->bottom[1]),
          blobs.at(layer->bottom[2]), output_gradient->second);
      accumulate(layer->bottom[0], std::move(input_gradients.input));
      accumulate(layer->bottom[1], std::move(input_gradients.weight));
      accumulate(layer->bottom[2], std::move(input_gradients.bias));
      continue;
    }

    std::pair<Blob, Blob> input_gradients = [&]() {
      if (layer->type == "Add") {
        return AddLayer().backward(output_gradient->second);
      }
      if (layer->type == "Linear") {
        return LinearLayer().backward(
            context, blobs.at(layer->bottom[0]), blobs.at(layer->bottom[1]),
            output_gradient->second);
      }
      if (layer->type == "MeanSquaredError") {
        return MeanSquaredErrorLayer().backward(
            context, blobs.at(layer->bottom[0]), blobs.at(layer->bottom[1]),
            output_gradient->second);
      }
      throw std::invalid_argument("Net cannot differentiate layer type: " +
                                  layer->type);
    }();
    accumulate(layer->bottom[0], std::move(input_gradients.first));
    accumulate(layer->bottom[1], std::move(input_gradients.second));
  }

  std::map<std::string, Blob> input_gradients;
  for (const std::string& name : definition_.inputs) {
    const auto gradient = gradients.find(name);
    if (gradient != gradients.end()) {
      input_gradients.emplace(name, gradient->second);
    }
  }
  return input_gradients;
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
        (inputs.at(name).dtype() != declaration->second.dtype ||
         inputs.at(name).shape() != declaration->second.shape)) {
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
        if (layer.bottom.size() == 3) {
          return LinearLayer().forward(context, blobs.at(layer.bottom[0]),
                                       blobs.at(layer.bottom[1]),
                                       blobs.at(layer.bottom[2]));
        }
        return LinearLayer().forward(context, blobs.at(layer.bottom[0]),
                                     blobs.at(layer.bottom[1]));
      }
      if (layer.type == "Embedding") {
        return EmbeddingLayer().forward(context, blobs.at(layer.bottom[0]),
                                        blobs.at(layer.bottom[1]));
      }
      if (layer.type == "GELU") {
        return GeluLayer().forward(context, blobs.at(layer.bottom[0]));
      }
      if (layer.type == "SplitHeads") {
        return SplitHeadsLayer(
                   static_cast<std::int64_t>(layer.attrs.at("heads")))
            .forward(context, blobs.at(layer.bottom[0]));
      }
      if (layer.type == "MergeHeads") {
        return MergeHeadsLayer().forward(context, blobs.at(layer.bottom[0]));
      }
      if (layer.type == "LayerNorm") {
        return LayerNormLayer(layer.attrs.at("epsilon"))
            .forward(context, blobs.at(layer.bottom[0]),
                     blobs.at(layer.bottom[1]), blobs.at(layer.bottom[2]));
      }
      if (layer.type == "CausalSelfAttention") {
        return CausalSelfAttentionLayer().forward(
            context, blobs.at(layer.bottom[0]), blobs.at(layer.bottom[1]),
            blobs.at(layer.bottom[2]));
      }
      if (layer.type == "CrossEntropyLoss") {
        return CrossEntropyLossLayer().forward(
            context, blobs.at(layer.bottom[0]), blobs.at(layer.bottom[1]));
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
