#include "caffe/models/tiny_gpt.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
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

TinyGptByteBatcher::TinyGptByteBatcher(std::vector<std::uint8_t> corpus,
                                       std::string corpus_id,
                                       std::int64_t batch_size,
                                       std::int64_t context_length,
                                       std::uint64_t seed)
    : corpus_(std::move(corpus)),
      corpus_id_(std::move(corpus_id)),
      batch_size_(batch_size),
      context_length_(context_length),
      random_state_(seed) {
  const bool valid_id = corpus_id_.size() == 64 &&
                        std::all_of(corpus_id_.begin(), corpus_id_.end(),
                                    [](char value) {
                                      return (value >= '0' && value <= '9') ||
                                             (value >= 'a' && value <= 'f');
                                    });
  if (!valid_id) {
    throw std::invalid_argument(
        "Tiny GPT corpus identity must be a lowercase SHA-256");
  }
  if (batch_size_ <= 0 || context_length_ <= 0) {
    throw std::invalid_argument(
        "Tiny GPT batch and context dimensions must be positive");
  }
  if (static_cast<std::uint64_t>(context_length_) >= corpus_.size()) {
    throw std::invalid_argument(
        "Tiny GPT corpus must contain more bytes than the context length");
  }
  Blob(DType::kInt64, {batch_size_, context_length_});
}

std::map<std::string, Blob> TinyGptByteBatcher::next(
    const ExecutionContext& context) {
  if (batches_emitted_ == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("Tiny GPT batch count overflow");
  }
  const std::vector<std::int64_t> shape{batch_size_, context_length_};
  Blob host_tokens = Blob::allocate_cpu(DType::kInt64, shape);
  Blob host_positions = Blob::allocate_cpu(DType::kInt64, shape);
  Blob host_targets = Blob::allocate_cpu(DType::kInt64, shape);
  auto* tokens = static_cast<std::int64_t*>(host_tokens.mutable_cpu_data());
  auto* positions =
      static_cast<std::int64_t*>(host_positions.mutable_cpu_data());
  auto* targets = static_cast<std::int64_t*>(host_targets.mutable_cpu_data());
  std::uint64_t prospective_random_state = random_state_;
  const std::uint64_t window_count =
      static_cast<std::uint64_t>(corpus_.size()) -
      static_cast<std::uint64_t>(context_length_);
  const std::uint64_t rejection_threshold = (0 - window_count) % window_count;
  for (std::int64_t batch = 0; batch < batch_size_; ++batch) {
    std::uint64_t random = 0;
    do {
      random = splitmix64(prospective_random_state);
    } while (random < rejection_threshold);
    const std::uint64_t start = random % window_count;
    for (std::int64_t position = 0; position < context_length_; ++position) {
      const std::uint64_t output =
          static_cast<std::uint64_t>(batch) *
              static_cast<std::uint64_t>(context_length_) +
          static_cast<std::uint64_t>(position);
      const std::uint64_t source = start + static_cast<std::uint64_t>(position);
      tokens[output] = corpus_[source];
      positions[output] = position;
      targets[output] = corpus_[source + 1];
    }
  }

  Blob device_tokens = Blob::allocate(context.backend(), context.device(),
                                      DType::kInt64, shape);
  Blob device_positions = Blob::allocate(context.backend(), context.device(),
                                         DType::kInt64, shape);
  Blob device_targets = Blob::allocate(context.backend(), context.device(),
                                       DType::kInt64, shape);
  device_tokens.copy_from(host_tokens);
  device_positions.copy_from(host_positions);
  device_targets.copy_from(host_targets);
  std::map<std::string, Blob> result;
  result.emplace("tokens", std::move(device_tokens));
  result.emplace("positions", std::move(device_positions));
  result.emplace("targets", std::move(device_targets));
  random_state_ = prospective_random_state;
  ++batches_emitted_;
  return result;
}

TinyGptByteBatcherState TinyGptByteBatcher::state() const {
  return {corpus_id_, static_cast<std::uint64_t>(corpus_.size()), batch_size_,
          context_length_, random_state_, batches_emitted_};
}

void TinyGptByteBatcher::load_state(const TinyGptByteBatcherState& state) {
  if (state.corpus_id != corpus_id_ || state.corpus_size != corpus_.size() ||
      state.batch_size != batch_size_ ||
      state.context_length != context_length_) {
    throw std::invalid_argument(
        "Tiny GPT batcher state does not match its corpus or dimensions");
  }
  random_state_ = state.random_state;
  batches_emitted_ = state.batches_emitted;
}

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

std::vector<std::int64_t> generate_tiny_gpt_greedy(
    const TinyGptDefinition& model, const ExecutionContext& context,
    const std::map<std::string, Blob>& parameters,
    const std::vector<std::int64_t>& prompt, std::uint64_t max_new_tokens) {
  const auto token_shape = model.parameter_shapes.find("token_embedding.weight");
  const auto position_shape =
      model.parameter_shapes.find("position_embedding.weight");
  if (token_shape == model.parameter_shapes.end() ||
      position_shape == model.parameter_shapes.end() ||
      token_shape->second.size() != 2 || position_shape->second.size() != 2 ||
      token_shape->second[1] != position_shape->second[1]) {
    throw std::invalid_argument("Tiny GPT embedding shapes are invalid");
  }
  const std::int64_t vocabulary_size = token_shape->second[0];
  const std::int64_t context_length = position_shape->second[0];
  if (prompt.empty()) {
    throw std::invalid_argument("Tiny GPT generation requires a prompt");
  }
  if (prompt.size() > static_cast<std::size_t>(context_length) ||
      max_new_tokens > static_cast<std::uint64_t>(context_length) -
                           static_cast<std::uint64_t>(prompt.size())) {
    throw std::invalid_argument("Tiny GPT generation exceeds its context length");
  }
  for (std::int64_t token : prompt) {
    if (token < 0 || token >= vocabulary_size) {
      throw std::invalid_argument("Tiny GPT prompt token is out of range");
    }
  }
  if (parameters.size() != model.parameter_shapes.size()) {
    throw std::invalid_argument("Tiny GPT generation parameters do not match model");
  }
  for (const auto& expected : model.parameter_shapes) {
    const auto parameter = parameters.find(expected.first);
    if (parameter == parameters.end() ||
        parameter->second.dtype() != DType::kFloat32 ||
        parameter->second.shape() != expected.second ||
        parameter->second.device() != context.device() ||
        !parameter->second.is_contiguous()) {
      throw std::invalid_argument(
          "Tiny GPT generation parameter does not match model: " +
          expected.first);
    }
  }

  NetDefinition inference = model.net;
  if (inference.layers.empty() || inference.layers.back().type != "CrossEntropyLoss" ||
      inference.layers.back().top != std::vector<std::string>{"loss"}) {
    throw std::invalid_argument("Tiny GPT training graph has no terminal loss");
  }
  inference.layers.pop_back();
  const auto targets =
      std::find(inference.inputs.begin(), inference.inputs.end(), "targets");
  if (targets == inference.inputs.end()) {
    throw std::invalid_argument("Tiny GPT training graph has no targets input");
  }
  inference.inputs.erase(targets);
  inference.outputs = {"logits"};
  Net net(std::move(inference));

  std::vector<std::int64_t> tokens = prompt;
  for (std::uint64_t generated = 0; generated < max_new_tokens; ++generated) {
    const std::vector<std::int64_t> shape{
        1, static_cast<std::int64_t>(tokens.size())};
    Blob host_tokens = Blob::allocate_cpu(DType::kInt64, shape);
    Blob host_positions = Blob::allocate_cpu(DType::kInt64, shape);
    auto* token_data = static_cast<std::int64_t*>(host_tokens.mutable_cpu_data());
    auto* position_data =
        static_cast<std::int64_t*>(host_positions.mutable_cpu_data());
    for (std::size_t index = 0; index < tokens.size(); ++index) {
      token_data[index] = tokens[index];
      position_data[index] = static_cast<std::int64_t>(index);
    }
    Blob device_tokens = Blob::allocate(context.backend(), context.device(),
                                        DType::kInt64, shape);
    Blob device_positions = Blob::allocate(context.backend(), context.device(),
                                           DType::kInt64, shape);
    device_tokens.copy_from(host_tokens);
    device_positions.copy_from(host_positions);
    std::map<std::string, Blob> inputs = parameters;
    inputs.emplace("tokens", std::move(device_tokens));
    inputs.emplace("positions", std::move(device_positions));
    Blob logits = net.forward(context, inputs).at("logits");
    const std::vector<std::int64_t> expected_shape{
        1, static_cast<std::int64_t>(tokens.size()), vocabulary_size};
    if (logits.dtype() != DType::kFloat32 || logits.shape() != expected_shape ||
        !logits.is_contiguous()) {
      throw std::runtime_error("Tiny GPT logits have an invalid shape or type");
    }
    Blob host_logits = Blob::allocate_cpu(DType::kFloat32, logits.shape());
    host_logits.copy_from(logits);
    const auto* values = static_cast<const float*>(host_logits.cpu_data());
    const std::size_t offset =
        (tokens.size() - 1) * static_cast<std::size_t>(vocabulary_size);
    std::int64_t next_token = 0;
    float best = -std::numeric_limits<float>::infinity();
    for (std::int64_t token = 0; token < vocabulary_size; ++token) {
      const float value = values[offset + static_cast<std::size_t>(token)];
      if (!std::isfinite(value)) {
        throw std::runtime_error("Tiny GPT logits are not finite");
      }
      if (value > best) {
        best = value;
        next_token = token;
      }
    }
    tokens.push_back(next_token);
  }
  return tokens;
}

}  // namespace caffe
