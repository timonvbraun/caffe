#ifndef CAFFE_MODELS_TINY_GPT_HPP_
#define CAFFE_MODELS_TINY_GPT_HPP_

#include "caffe/net.hpp"
#include "caffe/solver.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace caffe {

struct TinyGptConfig {
  std::int64_t vocabulary_size;
  std::int64_t context_length;
  std::int64_t width;
  std::int64_t heads;
  std::int64_t mlp_width;
  std::int64_t blocks;
};

struct TinyGptDefinition {
  NetDefinition net;
  std::map<std::string, std::vector<std::int64_t>> parameter_shapes;
};

struct TinyGptCorpus {
  std::vector<std::uint8_t> bytes;
  std::string corpus_id;
};

struct TinyGptCorpusSpec {
  std::string repository;
  std::string revision;
  std::string path;
  std::uint64_t byte_size;
  std::string sha256;

  std::string url() const;
};

struct TinyGptCorpusSplit {
  TinyGptCorpus training;
  TinyGptCorpus validation;
};

struct TinyGptByteBatcherState {
  std::string corpus_id;
  std::uint64_t corpus_size = 0;
  std::int64_t batch_size = 0;
  std::int64_t context_length = 0;
  std::uint64_t random_state = 0;
  std::uint64_t batches_emitted = 0;
};

class TinyGptByteBatcher {
 public:
  TinyGptByteBatcher(std::vector<std::uint8_t> corpus, std::string corpus_id,
                     std::int64_t batch_size, std::int64_t context_length,
                     std::uint64_t seed);

  std::map<std::string, Blob> next(const ExecutionContext& context);
  TinyGptByteBatcherState state() const;
  void load_state(const TinyGptByteBatcherState& state);

 private:
  std::vector<std::uint8_t> corpus_;
  std::string corpus_id_;
  std::int64_t batch_size_;
  std::int64_t context_length_;
  std::uint64_t random_state_;
  std::uint64_t batches_emitted_ = 0;
};

struct TinyGptTrainingState {
  SolverState solver;
  TinyGptByteBatcherState batcher;
};

TinyGptTrainingState capture_tiny_gpt_training_state(
    const Solver& solver, const TinyGptByteBatcher& batcher);
void restore_tiny_gpt_training_state(
    Solver& solver, TinyGptByteBatcher& batcher,
    const TinyGptTrainingState& state);
void save_tiny_gpt_checkpoint(const Solver& solver,
                              const TinyGptByteBatcher& batcher,
                              const std::string& path);
void load_tiny_gpt_checkpoint(Solver& solver, TinyGptByteBatcher& batcher,
                              const std::string& path);
float evaluate_tiny_gpt_loss(Solver& solver, TinyGptByteBatcher& batcher,
                             const ExecutionContext& context,
                             std::uint64_t batch_count);

TinyGptCorpusSplit split_tiny_gpt_corpus(
    const std::vector<std::uint8_t>& corpus);
TinyGptCorpus load_tiny_gpt_corpus(const std::string& path,
                                   const std::string& expected_sha256);
const TinyGptCorpusSpec& canonical_tiny_gpt_corpus_spec();
TinyGptCorpus load_canonical_tiny_gpt_corpus(const std::string& path);
TinyGptDefinition make_tiny_gpt_definition(const TinyGptConfig& config);
TinyGptDefinition make_canonical_tiny_gpt_definition();
std::map<std::string, Blob> initialize_tiny_gpt_parameters(
    const TinyGptDefinition& model, const ExecutionContext& context,
    std::uint64_t seed);
std::vector<std::int64_t> generate_tiny_gpt_greedy(
    const TinyGptDefinition& model, const ExecutionContext& context,
    const std::map<std::string, Blob>& parameters,
    const std::vector<std::int64_t>& prompt, std::uint64_t max_new_tokens);

}  // namespace caffe

#endif  // CAFFE_MODELS_TINY_GPT_HPP_
