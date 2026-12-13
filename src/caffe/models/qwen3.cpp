#include "caffe/models/qwen3.hpp"
#include "../json.hpp"
#include "../sha256.hpp"

#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>

namespace caffe {
namespace {
using detail::Kind;
using detail::Value;
[[noreturn]] void invalid(const std::string& message) {
  throw std::invalid_argument("Invalid Qwen3 bundle: " + message);
}
const Value& member(const Value& value, const std::string& name) {
  if (value.kind != Kind::kObject) invalid("expected object for " + name);
  const auto found = value.object.find(name);
  if (found == value.object.end()) invalid("missing " + name);
  return found->second;
}
std::string text(const Value& value) {
  if (value.kind != Kind::kString) invalid("expected string");
  return value.text;
}

void keys(const Value& value, std::initializer_list<std::string> names) {
  if (value.kind != Kind::kObject) invalid("expected object");
  const std::set<std::string> expected(names);
  for (const auto& entry : value.object)
    if (!expected.count(entry.first)) invalid("unknown field " + entry.first);
  for (const auto& name : expected) member(value, name);
}
std::int64_t integer(const Value& value) {
  if (value.kind != Kind::kNumber) invalid("expected integer");
  std::int64_t result = 0;
  auto parsed = std::from_chars(value.text.data(), value.text.data() + value.text.size(), result);
  if (parsed.ec != std::errc{} || parsed.ptr != value.text.data() + value.text.size() || result < 0)
    invalid("integer outside nonnegative int64 range");
  return result;
}
double number(const Value& value) {
  if (value.kind != Kind::kNumber) invalid("expected number");
  double result = 0;
  auto parsed = std::from_chars(value.text.data(), value.text.data() + value.text.size(), result);
  if (parsed.ec != std::errc{} || parsed.ptr != value.text.data() + value.text.size() || !std::isfinite(result))
    invalid("non-finite number");
  return result;
}
void boolean(const Value& value, bool expected) {
  if (value.kind != Kind::kBoolean || value.boolean != expected) invalid("unsupported boolean");
}
void validate_model(const Value& model) {
  keys(model, {"architecture", "config", "schema_version"});
  if (integer(member(model, "schema_version")) != 1 ||
      text(member(model, "architecture")) != "Qwen3ForCausalLM") invalid("unsupported model schema/architecture");
  const auto& c = member(model, "config");
  keys(c, {"architectures", "attention_bias", "attention_dropout", "bos_token_id",
      "eos_token_id", "head_dim", "hidden_act", "hidden_size", "initializer_range",
      "intermediate_size", "max_position_embeddings", "max_window_layers", "model_type",
      "num_attention_heads", "num_hidden_layers", "num_key_value_heads", "rms_norm_eps",
      "rope_scaling", "rope_theta", "sliding_window", "tie_word_embeddings", "torch_dtype",
      "transformers_version", "use_cache", "use_sliding_window", "vocab_size"});
  const auto& architectures = member(c, "architectures");
  if (architectures.kind != Kind::kArray || architectures.array.size() != 1 ||
      text(architectures.array[0]) != "Qwen3ForCausalLM") invalid("unsupported architectures");
  for (const auto& pair : {std::make_pair("hidden_act", "silu"),
                          std::make_pair("model_type", "qwen3"),
                          std::make_pair("torch_dtype", "bfloat16")})
    if (text(member(c, pair.first)) != pair.second) invalid(std::string("unsupported ") + pair.first);
  for (auto name : {"attention_bias", "use_sliding_window"}) boolean(member(c, name), false);
  for (auto name : {"use_cache", "tie_word_embeddings"}) boolean(member(c, name), true);
  if (number(member(c, "attention_dropout")) != 0) invalid("unsupported attention dropout");
  for (auto name : {"rope_scaling", "sliding_window"})
    if (member(c, name).kind != Kind::kNull) invalid(std::string("unsupported ") + name);
  for (auto name : {"head_dim", "hidden_size", "intermediate_size", "max_position_embeddings",
                    "num_attention_heads", "num_hidden_layers", "num_key_value_heads", "vocab_size"})
    if (integer(member(c, name)) == 0) invalid(std::string("zero ") + name);
  auto n = [&](const char* name) { return integer(member(c, name)); };
  if (n("num_hidden_layers") > (4095 - 3) / 11) invalid("too many layers");
  if (n("max_window_layers") != n("num_hidden_layers")) invalid("max_window_layers mismatch");
  if (n("num_attention_heads") % n("num_key_value_heads")) invalid("invalid GQA head ratio");
  for (auto name : {"bos_token_id", "eos_token_id"})
    if (n(name) >= n("vocab_size")) invalid("token outside vocabulary");
  for (auto name : {"initializer_range", "rms_norm_eps", "rope_theta"})
    if (number(member(c, name)) <= 0) invalid(std::string("nonpositive ") + name);
  if (text(member(c, "transformers_version")).empty()) invalid("empty transformers version");
}
using Shapes = std::map<std::string, std::vector<std::int64_t>>;
Shapes expected_shapes(const Value& config) {
  auto n = [&](const char* name) { return integer(member(config, name)); };
  auto product = [](std::int64_t a, std::int64_t b) {
    if (a > std::numeric_limits<std::int64_t>::max() / b) invalid("projection width overflow");
    return a * b;
  };
  const auto hidden = n("hidden_size"), intermediate = n("intermediate_size");
  const auto head = n("head_dim"), query = product(head, n("num_attention_heads"));
  const auto kv = product(head, n("num_key_value_heads"));
  Shapes shapes{{"lm_head.weight", {n("vocab_size"), hidden}},
                {"model.embed_tokens.weight", {n("vocab_size"), hidden}},
                {"model.norm.weight", {hidden}}};
  for (std::int64_t layer = 0; layer < n("num_hidden_layers"); ++layer) {
    const auto prefix = "model.layers." + std::to_string(layer) + ".";
    shapes.emplace(prefix + "input_layernorm.weight", std::vector<std::int64_t>{hidden});
    shapes.emplace(prefix + "post_attention_layernorm.weight", std::vector<std::int64_t>{hidden});
    shapes.emplace(prefix + "self_attn.q_norm.weight", std::vector<std::int64_t>{head});
    shapes.emplace(prefix + "self_attn.k_norm.weight", std::vector<std::int64_t>{head});
    shapes.emplace(prefix + "self_attn.q_proj.weight", std::vector<std::int64_t>{query, hidden});
    shapes.emplace(prefix + "self_attn.k_proj.weight", std::vector<std::int64_t>{kv, hidden});
    shapes.emplace(prefix + "self_attn.v_proj.weight", std::vector<std::int64_t>{kv, hidden});
    shapes.emplace(prefix + "self_attn.o_proj.weight", std::vector<std::int64_t>{hidden, query});
    shapes.emplace(prefix + "mlp.gate_proj.weight", std::vector<std::int64_t>{intermediate, hidden});
    shapes.emplace(prefix + "mlp.up_proj.weight", std::vector<std::int64_t>{intermediate, hidden});
    shapes.emplace(prefix + "mlp.down_proj.weight", std::vector<std::int64_t>{hidden, intermediate});
  }
  return shapes;
}
void shard_name(const std::string& name) {
  // Only flat regular shard files belong to converter-v1 bundles.
  if (name.empty() || name == "." || name == ".." ||
      name.find_first_of("/\\\0", 0, 3) != std::string::npos ||
      name.size() < 12 || name.substr(name.size() - 12) != ".safetensors")
    invalid("invalid shard filename");
}
std::string digest(const Value& value) {
  auto hash = text(value);
  if (hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != std::string::npos)
    invalid("invalid SHA-256 encoding");
  return hash;
}
void validate_manifest(const Value& manifest, const Shapes& shapes) {
  keys(manifest, {"aliases", "converter", "outputs", "schema_version", "source", "tensors", "transforms"});
  if (integer(member(manifest, "schema_version")) != 1) invalid("unsupported manifest schema");
  const auto& converter = member(manifest, "converter");
  keys(converter, {"name", "version"});
  if (text(member(converter, "name")) != "caffe-qwen3-converter" ||
      integer(member(converter, "version")) != 1) invalid("unsupported converter format");
  for (auto name : {"aliases", "transforms"}) {
    const auto& value = member(manifest, name);
    if (value.kind != Kind::kArray || !value.array.empty()) invalid(std::string("unsupported ") + name);
  }
  const auto& source = member(manifest, "source");
  keys(source, {"config", "weights", "declared_repository", "declared_revision", "identity_verification"});
  for (auto name : {"declared_repository", "declared_revision"}) text(member(source, name));
  if (text(member(source, "identity_verification")) != "caller-provided-weight-sha256")
    invalid("unsupported provenance format");
  for (auto name : {"config", "weights"}) {
    const auto& record = member(source, name);
    keys(record, {"sha256", "size"});
    digest(member(record, "sha256"));
    integer(member(record, "size"));
  }
  const auto& tensors = member(manifest, "tensors");
  if (tensors.kind != Kind::kArray || tensors.array.size() != shapes.size())
    invalid("manifest tensor inventory mismatch");
  std::set<std::string> seen;
  for (const auto& tensor : tensors.array) {
    keys(tensor, {"dtype", "layout", "name", "shape", "transform"});
    const auto name = text(member(tensor, "name"));
    const auto found = shapes.find(name);
    if (found == shapes.end() || !seen.insert(name).second) invalid("manifest name mismatch: " + name);
    if (text(member(tensor, "dtype")) != "BF16" || text(member(tensor, "layout")) != "row-major" ||
        text(member(tensor, "transform")) != "identity") invalid("unsupported manifest tensor: " + name);
    const auto& shape = member(tensor, "shape");
    if (shape.kind != Kind::kArray || shape.array.size() != found->second.size())
      invalid("manifest rank mismatch: " + name);
    for (std::size_t i = 0; i < shape.array.size(); ++i)
      if (integer(shape.array[i]) != found->second[i]) invalid("manifest shape mismatch: " + name);
  }
}
}  // namespace

struct Qwen3Bundle::State {
  std::vector<SafetensorInfo> tensors;
  std::map<std::string, SafetensorsFile> shards;
  std::map<std::string, std::string> weight_map;
  std::map<std::string, Blob> cache;
  std::mutex mutex;
};
Qwen3Bundle::Qwen3Bundle(std::shared_ptr<State> state) : state_(std::move(state)) {}
Qwen3Bundle Qwen3Bundle::open(const std::string& directory) {
  auto state = std::make_shared<State>();
  const auto model_bytes = detail::read_json_bytes(directory + "/model.json");
  const auto index_bytes = detail::read_json_bytes(directory + "/weights.index.json");
  const auto manifest = detail::parse_json(detail::read_json_bytes(directory + "/manifest.json"));
  const auto model = detail::parse_json(model_bytes);
  validate_model(model);
  const auto index = detail::parse_json(index_bytes);
  keys(index, {"metadata", "weight_map"});
  keys(member(index, "metadata"), {"total_size"});
  const auto shapes = expected_shapes(member(model, "config"));
  validate_manifest(manifest, shapes);
  const auto& weights = member(index, "weight_map");
  if (weights.kind != Kind::kObject || weights.object.size() != shapes.size())
    invalid("weight_map inventory mismatch");
  for (const auto& entry : weights.object) {
    if (!shapes.count(entry.first)) invalid("unexpected index tensor " + entry.first);
    auto shard = text(entry.second);
    shard_name(shard);
    state->weight_map.emplace(entry.first, shard);
    if (!state->shards.count(shard))
      state->shards.emplace(shard, SafetensorsFile::open(directory + "/" + shard));
  }
  std::set<std::string> seen;
  std::uint64_t total_size = 0;
  for (const auto& shard : state->shards) {
    for (const auto& tensor : shard.second.tensors()) {
      const auto expected = shapes.find(tensor.name);
      if (expected == shapes.end() || !seen.insert(tensor.name).second ||
          state->weight_map.at(tensor.name) != shard.first) invalid("shard inventory mismatch: " + tensor.name);
      if (tensor.dtype != DType::kBFloat16 || tensor.shape != expected->second)
        invalid("tensor dtype/shape mismatch: " + tensor.name);
      if (total_size > std::numeric_limits<std::uint64_t>::max() - tensor.byte_size)
        invalid("total_size overflow");
      total_size += tensor.byte_size;
      state->tensors.push_back(tensor);
    }
  }
  if (seen.size() != shapes.size() ||
      total_size != static_cast<std::uint64_t>(integer(member(member(index, "metadata"), "total_size"))))
    invalid("incomplete inventory or total_size mismatch");
  const auto& outputs = member(manifest, "outputs");
  if (outputs.kind != Kind::kArray || outputs.array.size() != state->shards.size() + 2)
    invalid("output inventory mismatch");
  std::set<std::string> output_names;
  for (const auto& output : outputs.array) {
    keys(output, {"name", "sha256", "size"});
    const auto name = text(member(output, "name"));
    const auto hash = digest(member(output, "sha256"));
    const auto size = static_cast<std::uint64_t>(integer(member(output, "size")));
    if (!output_names.insert(name).second) invalid("duplicate output " + name);
    if (name == "model.json" || name == "weights.index.json") {
      const auto& bytes = name == "model.json" ? model_bytes : index_bytes;
      if (size != bytes.size() || hash != detail::sha256(bytes.size(),
          [&](std::uint64_t offset, std::uint8_t* data, std::size_t count) {
            std::memcpy(data, bytes.data() + offset, count);
          })) invalid("output hash/size mismatch: " + name);
    } else {
      const auto shard = state->shards.find(name);
      if (shard == state->shards.end()) invalid("unexpected output " + name);
      shard->second.verify_integrity(size, hash);
    }
  }
  const auto& embedding = state->shards.at(state->weight_map.at("model.embed_tokens.weight"));
  const auto& head = state->shards.at(state->weight_map.at("lm_head.weight"));
  if (!embedding.equal_payload("model.embed_tokens.weight", head, "lm_head.weight"))
    invalid("tied embedding payloads differ");
  return Qwen3Bundle(std::move(state));
}
const std::vector<SafetensorInfo>& Qwen3Bundle::tensors() const noexcept {
  return state_->tensors;
}
Blob Qwen3Bundle::load_f32_cpu(std::string_view name) const {
  std::string key(name);
  if (!state_->weight_map.count(key)) throw std::out_of_range("Unknown Qwen3 tensor: " + key);
  if (key == "lm_head.weight") key = "model.embed_tokens.weight";
  std::lock_guard<std::mutex> lock(state_->mutex);
  auto found = state_->cache.find(key);
  if (found == state_->cache.end()) {
    auto blob = state_->shards.at(state_->weight_map.at(key)).load_f32_cpu(key);
    found = state_->cache.emplace(key, std::move(blob)).first;
  }
  return found->second;
}
}  // namespace caffe
