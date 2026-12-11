#ifndef CAFFE_MODELS_TINY_GPT_HPP_
#define CAFFE_MODELS_TINY_GPT_HPP_

#include "caffe/net.hpp"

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

TinyGptDefinition make_tiny_gpt_definition(const TinyGptConfig& config);
std::map<std::string, Blob> initialize_tiny_gpt_parameters(
    const TinyGptDefinition& model, const ExecutionContext& context,
    std::uint64_t seed);
std::vector<std::int64_t> generate_tiny_gpt_greedy(
    const TinyGptDefinition& model, const ExecutionContext& context,
    const std::map<std::string, Blob>& parameters,
    const std::vector<std::int64_t>& prompt, std::uint64_t max_new_tokens);

}  // namespace caffe

#endif  // CAFFE_MODELS_TINY_GPT_HPP_
