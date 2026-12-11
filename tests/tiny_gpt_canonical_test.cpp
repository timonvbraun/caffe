#include "caffe/models/tiny_gpt.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>

int main() {
  const caffe::TinyGptDefinition model =
      caffe::make_canonical_tiny_gpt_definition();

  std::uint64_t parameter_count = 0;
  for (const auto& parameter : model.parameter_shapes) {
    std::uint64_t count = 1;
    for (std::int64_t dimension : parameter.second) {
      if (dimension <= 0 ||
          count > std::numeric_limits<std::uint64_t>::max() /
                      static_cast<std::uint64_t>(dimension)) {
        return EXIT_FAILURE;
      }
      count *= static_cast<std::uint64_t>(dimension);
    }
    if (parameter_count >
        std::numeric_limits<std::uint64_t>::max() - count) {
      return EXIT_FAILURE;
    }
    parameter_count += count;
  }

  if (model.net.name != "tiny_gpt" || parameter_count != 10834944U ||
      model.parameter_shapes.at("token_embedding.weight") !=
          std::vector<std::int64_t>({256, 384}) ||
      model.parameter_shapes.at("position_embedding.weight") !=
          std::vector<std::int64_t>({256, 384})) {
    std::cerr << "canonical tiny GPT does not match the acceptance architecture\n";
    return EXIT_FAILURE;
  }

  std::size_t attention_layers = 0;
  for (const caffe::LayerDefinition& layer : model.net.layers) {
    attention_layers += layer.type == "CausalSelfAttention";
  }
  if (attention_layers != 6) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
