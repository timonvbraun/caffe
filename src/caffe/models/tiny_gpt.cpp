#include "caffe/models/tiny_gpt.hpp"
#include "../sha256.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include <unistd.h>

namespace caffe {
namespace {

constexpr std::size_t kMaxTinyGptCorpusBytes = 16U * 1024U * 1024U;
constexpr std::uintmax_t kMaxTinyGptCheckpointMetadataBytes = 4096;

struct TinyGptCheckpointManifest {
  std::string generation;
  TinyGptByteBatcherState batcher;
};

bool valid_checkpoint_generation(const std::string& generation) {
  return generation.size() == 6 &&
         std::all_of(generation.begin(), generation.end(), [](unsigned char c) {
           return std::isalnum(c) != 0;
         });
}

TinyGptCheckpointManifest read_tiny_gpt_checkpoint_manifest(
    const std::string& path) {
  std::error_code error;
  const std::uintmax_t size = std::filesystem::file_size(path, error);
  if (error) {
    throw std::runtime_error("Could not open Tiny GPT checkpoint metadata");
  }
  if (size > kMaxTinyGptCheckpointMetadataBytes) {
    throw std::runtime_error(
        "Tiny GPT checkpoint metadata exceeds its size limit");
  }
  std::ifstream input(path, std::ios::binary);
  std::string bytes(static_cast<std::size_t>(size), '\0');
  if (!input || (size != 0 &&
                 !input.read(bytes.data(), static_cast<std::streamsize>(size)))) {
    throw std::runtime_error("Could not read Tiny GPT checkpoint metadata");
  }
  std::istringstream fields(bytes);
  std::string magic;
  TinyGptCheckpointManifest manifest;
  if (!std::getline(fields, magic) ||
      magic != "CAFFE_TINY_GPT_CHECKPOINT_V2" ||
      !std::getline(fields, manifest.generation) ||
      !valid_checkpoint_generation(manifest.generation) ||
      !std::getline(fields, manifest.batcher.corpus_id) ||
      manifest.batcher.corpus_id.size() != 64 ||
      !std::all_of(manifest.batcher.corpus_id.begin(),
                   manifest.batcher.corpus_id.end(), [](unsigned char c) {
                     return std::isxdigit(c) != 0;
                   }) ||
      !(fields >> manifest.batcher.corpus_size) ||
      !(fields >> manifest.batcher.batch_size) ||
      !(fields >> manifest.batcher.context_length) ||
      !(fields >> manifest.batcher.random_state) ||
      !(fields >> manifest.batcher.batches_emitted)) {
    throw std::runtime_error("Tiny GPT checkpoint metadata is invalid");
  }
  fields >> std::ws;
  if (!fields.eof()) {
    throw std::runtime_error("Tiny GPT checkpoint metadata has trailing data");
  }
  return manifest;
}

void write_all(int descriptor, const std::string& content) {
  std::size_t offset = 0;
  while (offset < content.size()) {
    const ssize_t written =
        ::write(descriptor, content.data() + offset, content.size() - offset);
    if (written < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("Could not write Tiny GPT checkpoint metadata");
    }
    if (written == 0) {
      throw std::runtime_error("Could not write Tiny GPT checkpoint metadata");
    }
    offset += static_cast<std::size_t>(written);
  }
  if (::fsync(descriptor) != 0) {
    throw std::runtime_error("Could not sync Tiny GPT checkpoint metadata");
  }
}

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

std::uint32_t rotate_right(std::uint32_t value, unsigned int count) {
  return (value >> count) | (value << (32U - count));
}

}  // namespace

std::string detail::sha256(std::uint64_t size, const HashReader& read) {
  constexpr std::uint32_t constants[64] = {
      0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
      0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
      0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
      0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
      0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
      0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
      0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
      0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
      0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
      0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
      0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
      0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
      0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
      0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
      0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
      0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};
  std::uint32_t hash[8] = {
      0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
      0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
  if (size > std::numeric_limits<std::uint64_t>::max() / 8U) {
    throw std::length_error("Input is too large to hash");
  }
  const std::uint64_t bit_length = size * 8U;
  const std::uint64_t full_block_count = size / 64U;
  const std::size_t tail_size = size % 64U;
  const std::size_t padding_block_count = tail_size <= 55U ? 1U : 2U;
  const std::uint64_t block_count = full_block_count + padding_block_count;
  // Raw fixed arrays keep the compression loop efficient even in an
  // unoptimized native build; std::array indexing otherwise adds calls in
  // every SHA round. Storage and algorithm are unchanged.
  constexpr std::size_t buffer_size = 65536;
  std::uint8_t buffer[buffer_size]{};
  for (std::uint64_t block = 0; block < block_count; ++block) {
    const auto position = block * 64U;
    if (position % buffer_size == 0 && position < size)
      read(position, buffer, static_cast<std::size_t>(
          std::min<std::uint64_t>(buffer_size, size - position)));
    std::uint32_t words[64]{};
    for (std::size_t offset = 0; offset < 64; ++offset) {
      std::uint8_t byte = 0;
      if (block < full_block_count) {
        byte = buffer[(block * 64U + offset) % buffer_size];
      } else {
        const std::size_t padding_block = block - full_block_count;
        if (padding_block == 0 && offset < tail_size) {
          byte = buffer[(full_block_count * 64U + offset) % buffer_size];
        } else if (padding_block == 0 && offset == tail_size) {
          byte = 0x80U;
        } else if (padding_block + 1U == padding_block_count &&
                   offset >= 56U) {
          const unsigned int shift =
              static_cast<unsigned int>((63U - offset) * 8U);
          byte = static_cast<std::uint8_t>(bit_length >> shift);
        }
      }
      words[offset / 4U] |=
          static_cast<std::uint32_t>(byte) << ((3U - offset % 4U) * 8U);
    }
    for (std::size_t index = 16; index < 64; ++index) {
      const std::uint32_t s0 = rotate_right(words[index - 15], 7U) ^
                               rotate_right(words[index - 15], 18U) ^
                               (words[index - 15] >> 3U);
      const std::uint32_t s1 = rotate_right(words[index - 2], 17U) ^
                               rotate_right(words[index - 2], 19U) ^
                               (words[index - 2] >> 10U);
      words[index] = words[index - 16] + s0 + words[index - 7] + s1;
    }
    std::uint32_t work[8];
    std::copy_n(hash, 8, work);
    for (std::size_t index = 0; index < 64; ++index) {
      const std::uint32_t s1 = rotate_right(work[4], 6U) ^
                               rotate_right(work[4], 11U) ^
                               rotate_right(work[4], 25U);
      const std::uint32_t choice =
          (work[4] & work[5]) ^ (~work[4] & work[6]);
      const std::uint32_t temporary1 =
          work[7] + s1 + choice + constants[index] + words[index];
      const std::uint32_t s0 = rotate_right(work[0], 2U) ^
                               rotate_right(work[0], 13U) ^
                               rotate_right(work[0], 22U);
      const std::uint32_t majority =
          (work[0] & work[1]) ^ (work[0] & work[2]) ^
          (work[1] & work[2]);
      const std::uint32_t temporary2 = s0 + majority;
      for (std::size_t position = 7; position > 0; --position) {
        work[position] = work[position - 1];
      }
      work[4] += temporary1;
      work[0] = temporary1 + temporary2;
    }
    for (std::size_t index = 0; index < 8; ++index) {
      hash[index] += work[index];
    }
  }
  constexpr char hex[] = "0123456789abcdef";
  std::string result(64, '0');
  for (std::size_t word = 0; word < 8; ++word) {
    for (std::size_t nibble = 0; nibble < 8; ++nibble) {
      result[word * 8U + nibble] =
          hex[(hash[word] >> ((7U - nibble) * 4U)) & 0xfU];
    }
  }
  return result;
}

namespace {
std::string sha256(const std::vector<std::uint8_t>& bytes) {
  return detail::sha256(bytes.size(), [&](std::uint64_t offset, std::uint8_t* data,
                                         std::size_t count) {
    std::copy_n(bytes.data() + offset, count, data);
  });
}

}  // namespace

std::string TinyGptCorpusSpec::url() const {
  return "https://raw.githubusercontent.com/" + repository + "/" + revision +
         "/" + path;
}

const TinyGptCorpusSpec& canonical_tiny_gpt_corpus_spec() {
  static const TinyGptCorpusSpec corpus{
      "karpathy/char-rnn",
      "370cbcd448eb7daf32f21a6be560b70e0b33c4e3",
      "data/tinyshakespeare/input.txt",
      1115394U,
      "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"};
  return corpus;
}

TinyGptCorpus load_canonical_tiny_gpt_corpus(const std::string& path) {
  const TinyGptCorpusSpec& specification = canonical_tiny_gpt_corpus_spec();
  TinyGptCorpus corpus = load_tiny_gpt_corpus(path, specification.sha256);
  if (corpus.bytes.size() != specification.byte_size) {
    throw std::runtime_error("Canonical Tiny GPT corpus size does not match");
  }
  return corpus;
}

TinyGptCorpusSplit split_tiny_gpt_corpus(
    const std::vector<std::uint8_t>& corpus) {
  if (corpus.size() < 2) {
    throw std::invalid_argument(
        "Tiny GPT corpus must contain training and validation bytes");
  }
  const std::size_t training_size =
      (corpus.size() / 10U) * 9U + (corpus.size() % 10U) * 9U / 10U;
  if (training_size == 0 || training_size == corpus.size()) {
    throw std::invalid_argument(
        "Tiny GPT corpus must contain training and validation bytes");
  }
  TinyGptCorpusSplit split;
  split.training.bytes.assign(corpus.begin(), corpus.begin() + training_size);
  split.validation.bytes.assign(corpus.begin() + training_size, corpus.end());
  split.training.corpus_id = sha256(split.training.bytes);
  split.validation.corpus_id = sha256(split.validation.bytes);
  return split;
}

TinyGptCorpus load_tiny_gpt_corpus(const std::string& path,
                                   const std::string& expected_sha256) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Could not open Tiny GPT corpus: " + path);
  }

  std::vector<std::uint8_t> bytes(kMaxTinyGptCorpusBytes + 1U);
  input.read(reinterpret_cast<char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
  const std::streamsize bytes_read = input.gcount();
  if (input.bad() || (input.fail() && !input.eof())) {
    throw std::runtime_error("Could not read Tiny GPT corpus: " + path);
  }
  bytes.resize(static_cast<std::size_t>(bytes_read));
  if (bytes.size() > kMaxTinyGptCorpusBytes) {
    throw std::runtime_error("Tiny GPT corpus exceeds 16 MiB");
  }
  const std::string actual_sha256 = sha256(bytes);
  if (actual_sha256 != expected_sha256) {
    throw std::runtime_error("Tiny GPT corpus SHA-256 does not match");
  }
  return {std::move(bytes), actual_sha256};
}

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
  if (sha256(corpus_) != corpus_id_) {
    throw std::invalid_argument(
        "Tiny GPT corpus does not match its SHA-256 identity");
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

TinyGptTrainingState capture_tiny_gpt_training_state(
    const Solver& solver, const TinyGptByteBatcher& batcher) {
  return {solver.state(), batcher.state()};
}

void restore_tiny_gpt_training_state(
    Solver& solver, TinyGptByteBatcher& batcher,
    const TinyGptTrainingState& state) {
  const TinyGptByteBatcherState expected = batcher.state();
  if (state.batcher.corpus_id != expected.corpus_id ||
      state.batcher.corpus_size != expected.corpus_size ||
      state.batcher.batch_size != expected.batch_size ||
      state.batcher.context_length != expected.context_length) {
    throw std::invalid_argument(
        "Tiny GPT training state does not match its corpus or dimensions");
  }
  solver.load_state(state.solver);
  batcher.load_state(state.batcher);
}

void save_tiny_gpt_checkpoint(const Solver& solver,
                              const TinyGptByteBatcher& batcher,
                              const std::string& path) {
  if (path.empty()) {
    throw std::invalid_argument("Tiny GPT checkpoint path must not be empty");
  }
  std::string old_generation;
  try {
    old_generation = read_tiny_gpt_checkpoint_manifest(path).generation;
  } catch (const std::exception&) {
  }

  std::string temporary = path + ".manifest.XXXXXX";
  std::vector<char> template_bytes(temporary.begin(), temporary.end());
  template_bytes.push_back('\0');
  int descriptor = ::mkstemp(template_bytes.data());
  if (descriptor < 0) {
    throw std::runtime_error("Could not create Tiny GPT checkpoint metadata");
  }
  temporary = template_bytes.data();
  const std::string generation = temporary.substr(temporary.size() - 6);
  const std::string solver_path = path + ".solver." + generation;
  try {
    solver.save_checkpoint(solver_path);
    const TinyGptByteBatcherState state = batcher.state();
    std::ostringstream content;
    content << "CAFFE_TINY_GPT_CHECKPOINT_V2\n"
            << generation << '\n'
            << state.corpus_id << '\n'
            << state.corpus_size << '\n'
            << state.batch_size << '\n'
            << state.context_length << '\n'
            << state.random_state << '\n'
            << state.batches_emitted << '\n';
    write_all(descriptor, content.str());
    if (::close(descriptor) != 0) {
      descriptor = -1;
      throw std::runtime_error("Could not close Tiny GPT checkpoint metadata");
    }
    descriptor = -1;
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    if (error) {
      throw std::runtime_error(
          "Could not publish Tiny GPT checkpoint metadata: " +
          error.message());
    }
  } catch (...) {
    if (descriptor >= 0) ::close(descriptor);
    std::filesystem::remove(temporary);
    std::filesystem::remove(solver_path);
    throw;
  }
  if (!old_generation.empty() && old_generation != generation) {
    std::filesystem::remove(path + ".solver." + old_generation);
  }
}

void load_tiny_gpt_checkpoint(Solver& solver, TinyGptByteBatcher& batcher,
                              const std::string& path) {
  const TinyGptCheckpointManifest manifest =
      read_tiny_gpt_checkpoint_manifest(path);
  const TinyGptByteBatcherState expected = batcher.state();
  if (manifest.batcher.corpus_id != expected.corpus_id ||
      manifest.batcher.corpus_size != expected.corpus_size ||
      manifest.batcher.batch_size != expected.batch_size ||
      manifest.batcher.context_length != expected.context_length) {
    throw std::invalid_argument(
        "Tiny GPT checkpoint does not match its corpus or dimensions");
  }
  solver.load_checkpoint(path + ".solver." + manifest.generation);
  batcher.load_state(manifest.batcher);
}

float evaluate_tiny_gpt_loss(Solver& solver, TinyGptByteBatcher& batcher,
                             const ExecutionContext& context,
                             std::uint64_t batch_count) {
  if (batch_count == 0) {
    throw std::invalid_argument(
        "Tiny GPT evaluation requires at least one batch");
  }
  double mean = 0.0;
  for (std::uint64_t batch = 0; batch < batch_count; ++batch) {
    const Blob loss = solver.evaluate(batcher.next(context));
    Blob host = Blob::allocate_cpu(DType::kFloat32, {});
    host.copy_from(loss);
    const float value = *static_cast<const float*>(host.cpu_data());
    if (!std::isfinite(value)) {
      throw std::runtime_error("Tiny GPT evaluation loss is not finite");
    }
    mean += (static_cast<double>(value) - mean) /
            static_cast<double>(batch + 1);
  }
  return static_cast<float>(mean);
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

TinyGptDefinition make_canonical_tiny_gpt_definition() {
  return make_tiny_gpt_definition({256, 256, 384, 6, 1536, 6});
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
