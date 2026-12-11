#include "caffe/models/tiny_gpt.hpp"

#include <cstdlib>
#include <stdexcept>
#include <vector>

int main() {
  const std::vector<caffe::TinyGptConfig> invalid{
      {0, 3, 4, 2, 8, 6},
      {4, 0, 4, 2, 8, 6},
      {4, 3, 0, 2, 8, 6},
      {4, 3, 4, 0, 8, 6},
      {4, 3, 4, 2, 0, 6},
      {4, 3, 4, 2, 8, 0},
      {4, 3, 3, 2, 8, 6},
      {4, 3, 16777217, 16777217, 8, 6},
  };
  for (const caffe::TinyGptConfig& config : invalid) {
    try {
      (void)caffe::make_tiny_gpt_definition(config);
    } catch (const std::invalid_argument&) {
      continue;
    }
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
