#include "caffe/models/tiny_gpt.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace caffe {
namespace {

void add_parameter(TinyGptDefinition& model, std::string name,
                   std::vector<std::int64_t> shape) {
  model.net.inputs.push_back(name);
  model.parameter_shapes.emplace(std::move(name), std::move(shape));
}

void add_layer(NetDefinition& net, std::string name, std::string type,
               std::vector<std::string> bottom, std::string top,
               std::map<std::string, float> attrs = {}) {
  net.layers.push_back({std::move(name), std::move(type), std::move(bottom),
                        {std::move(top)}, std::move(attrs)});
}

bool has_suffix(const std::string& value, const std::string& suffix) {
  return value.size() >= suffix.size() &&
         value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::uint64_t splitmix64(std::uint64_t& state) {
  state += UINT64_C(0x9e3779b97f4a7c15);
  std::uint64_t value = state;
  value = (value ^ (value >> 30U)) * UINT64_C(0xbf58476d1ce4e5b9);
  value = (value ^ (value >> 27U)) * UINT64_C(0x94d049bb133111eb);
  return value ^ (value >> 31U);
}

}  // namespace

TinyGptDefinition make_tiny_gpt_definition(const TinyGptConfig& config) {
  if (config.vocabulary_size <= 0 || config.context_length <= 0 ||
      config.width <= 0 || config.heads <= 0 || config.mlp_width <= 0 ||
      config.blocks <= 0 || config.width % config.heads != 0 ||
      config.heads > 16777216) {
    throw std::invalid_argument(
        "Tiny GPT dimensions must be positive, exactly representable, and "
        "width divisible by heads");
  }
  TinyGptDefinition model;
  model.net.name = "tiny_gpt";
  model.net.inputs = {"tokens", "positions", "targets"};
  add_parameter(model, "token_embedding.weight",
                {config.vocabulary_size, config.width});
  add_parameter(model, "position_embedding.weight",
                {config.context_length, config.width});
  add_layer(model.net, "token_embedding", "Embedding",
            {"tokens", "token_embedding.weight"}, "token_states");
  add_layer(model.net, "position_embedding", "Embedding",
            {"positions", "position_embedding.weight"}, "position_states");
  add_layer(model.net, "embedding_sum", "Add",
            {"token_states", "position_states"}, "block.0.input");

  for (std::int64_t block = 0; block < config.blocks; ++block) {
    const std::string prefix = "block." + std::to_string(block);
    const std::string input = prefix + ".input";
    add_parameter(model, prefix + ".ln1.scale", {config.width});
    add_parameter(model, prefix + ".ln1.bias", {config.width});
    add_parameter(model, prefix + ".query.weight",
                  {config.width, config.width});
    add_parameter(model, prefix + ".key.weight", {config.width, config.width});
    add_parameter(model, prefix + ".value.weight",
                  {config.width, config.width});
    add_parameter(model, prefix + ".attention_output.weight",
                  {config.width, config.width});
    add_parameter(model, prefix + ".ln2.scale", {config.width});
    add_parameter(model, prefix + ".ln2.bias", {config.width});
    add_parameter(model, prefix + ".up.weight",
                  {config.mlp_width, config.width});
    add_parameter(model, prefix + ".up.bias", {config.mlp_width});
    add_parameter(model, prefix + ".down.weight",
                  {config.width, config.mlp_width});
    add_parameter(model, prefix + ".down.bias", {config.width});

    add_layer(model.net, prefix + ".ln1", "LayerNorm",
              {input, prefix + ".ln1.scale", prefix + ".ln1.bias"},
              prefix + ".normalized1", {{"epsilon", 1.0e-5F}});
    add_layer(model.net, prefix + ".query", "Linear",
              {prefix + ".normalized1", prefix + ".query.weight"},
              prefix + ".query_projection");
    add_layer(model.net, prefix + ".key", "Linear",
              {prefix + ".normalized1", prefix + ".key.weight"},
              prefix + ".key_projection");
    add_layer(model.net, prefix + ".value", "Linear",
              {prefix + ".normalized1", prefix + ".value.weight"},
              prefix + ".value_projection");
    add_layer(model.net, prefix + ".split_query", "SplitHeads",
              {prefix + ".query_projection"}, prefix + ".query_heads",
              {{"heads", static_cast<float>(config.heads)}});
    add_layer(model.net, prefix + ".split_key", "SplitHeads",
              {prefix + ".key_projection"}, prefix + ".key_heads",
              {{"heads", static_cast<float>(config.heads)}});
    add_layer(model.net, prefix + ".split_value", "SplitHeads",
              {prefix + ".value_projection"}, prefix + ".value_heads",
              {{"heads", static_cast<float>(config.heads)}});
    add_layer(model.net, prefix + ".attention", "CausalSelfAttention",
              {prefix + ".query_heads", prefix + ".key_heads",
               prefix + ".value_heads"},
              prefix + ".attended");
    add_layer(model.net, prefix + ".merge", "MergeHeads",
              {prefix + ".attended"}, prefix + ".merged");
    add_layer(model.net, prefix + ".attention_output", "Linear",
              {prefix + ".merged", prefix + ".attention_output.weight"},
              prefix + ".attention_projection");
    add_layer(model.net, prefix + ".attention_residual", "Add",
              {input, prefix + ".attention_projection"},
              prefix + ".attention_result");
    add_layer(model.net, prefix + ".ln2", "LayerNorm",
              {prefix + ".attention_result", prefix + ".ln2.scale",
               prefix + ".ln2.bias"},
              prefix + ".normalized2", {{"epsilon", 1.0e-5F}});
    add_layer(model.net, prefix + ".up", "Linear",
              {prefix + ".normalized2", prefix + ".up.weight",
               prefix + ".up.bias"},
              prefix + ".expanded");
    add_layer(model.net, prefix + ".activation", "GELU",
              {prefix + ".expanded"}, prefix + ".activated");
    add_layer(model.net, prefix + ".down", "Linear",
              {prefix + ".activated", prefix + ".down.weight",
               prefix + ".down.bias"},
              prefix + ".contracted");
    const std::string output = block + 1 == config.blocks
                                   ? "decoder_output"
                                   : "block." + std::to_string(block + 1) +
                                         ".input";
    add_layer(model.net, prefix + ".mlp_residual", "Add",
              {prefix + ".attention_result", prefix + ".contracted"}, output);
  }

  add_parameter(model, "final_ln.scale", {config.width});
  add_parameter(model, "final_ln.bias", {config.width});
  add_layer(model.net, "final_ln", "LayerNorm",
            {"decoder_output", "final_ln.scale", "final_ln.bias"},
            "normalized", {{"epsilon", 1.0e-5F}});
  add_layer(model.net, "lm_head", "Linear",
            {"normalized", "token_embedding.weight"}, "logits");
  add_layer(model.net, "loss", "CrossEntropyLoss", {"logits", "targets"},
            "loss");
  model.net.outputs = {"loss"};
  return model;
}

std::map<std::string, Blob> initialize_tiny_gpt_parameters(
    const TinyGptDefinition& model, const ExecutionContext& context,
    std::uint64_t seed) {
  std::map<std::string, Blob> parameters;
  std::uint64_t random_state = seed;
  for (const auto& parameter : model.parameter_shapes) {
    Blob host = Blob::allocate_cpu(DType::kFloat32, parameter.second);
    auto* values = static_cast<float*>(host.mutable_cpu_data());
    const std::size_t count = static_cast<std::size_t>(host.element_count());
    if (has_suffix(parameter.first, ".scale")) {
      std::fill(values, values + count, 1.0F);
    } else if (has_suffix(parameter.first, ".bias")) {
      std::fill(values, values + count, 0.0F);
    } else {
      for (std::size_t index = 0; index < count; ++index) {
        const std::uint32_t random_bits =
            static_cast<std::uint32_t>(splitmix64(random_state) >> 40U);
        const float unit =
            static_cast<float>(random_bits) * (1.0F / 16777216.0F);
        values[index] = unit * 0.04F - 0.02F;
      }
    }
    Blob initialized = Blob::allocate(context.backend(), context.device(),
                                      DType::kFloat32, parameter.second);
    initialized.copy_from(host);
    parameters.emplace(parameter.first, std::move(initialized));
  }
  return parameters;
}

}  // namespace caffe
