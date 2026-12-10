#include "caffe/modern/blob.hpp"

#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

int main() {
  const caffe::modern::Blob blob(caffe::modern::DType::kFloat32, {2, 3, 4});

  if (blob.dtype() != caffe::modern::DType::kFloat32) {
    return EXIT_FAILURE;
  }
  if (blob.shape() != std::vector<std::int64_t>({2, 3, 4})) {
    return EXIT_FAILURE;
  }
  if (blob.element_count() != 24 || blob.byte_size() != 96) {
    return EXIT_FAILURE;
  }
  if (blob.strides() != std::vector<std::uint64_t>({12, 4, 1})) {
    return EXIT_FAILURE;
  }
  if (blob.offset({1, 2, 3}) != 23) {
    return EXIT_FAILURE;
  }

  try {
    (void)blob.offset({1, 2});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)blob.offset({1, 3, 0});
    return EXIT_FAILURE;
  } catch (const std::out_of_range&) {
  }

  try {
    (void)blob.offset({-1, 0, 0});
    return EXIT_FAILURE;
  } catch (const std::out_of_range&) {
  }

  const caffe::modern::Blob zero_after_overflowing_extents(
      caffe::modern::DType::kFloat32,
      {std::numeric_limits<std::int64_t>::max(), 3, 0});
  if (zero_after_overflowing_extents.element_count() != 0 ||
      zero_after_overflowing_extents.byte_size() != 0) {
    return EXIT_FAILURE;
  }

  const std::vector<std::pair<caffe::modern::DType, std::uint64_t>> widths = {
      {caffe::modern::DType::kFloat16, 2},
      {caffe::modern::DType::kBFloat16, 2},
      {caffe::modern::DType::kInt32, 4},
      {caffe::modern::DType::kInt64, 8},
      {caffe::modern::DType::kUInt8, 1},
      {caffe::modern::DType::kFloat64, 8},
  };
  for (const auto& [dtype, width] : widths) {
    if (caffe::modern::Blob(dtype, {3}).byte_size() != 3 * width) {
      return EXIT_FAILURE;
    }
  }

  try {
    const caffe::modern::Blob invalid(caffe::modern::DType::kFloat32, {2, -1});
    (void)invalid;
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    const caffe::modern::Blob too_large(
        caffe::modern::DType::kFloat32,
        {std::numeric_limits<std::int64_t>::max(), 3});
    (void)too_large;
    return EXIT_FAILURE;
  } catch (const std::overflow_error&) {
  }

  try {
    const caffe::modern::Blob bytes_too_large(
        caffe::modern::DType::kFloat32,
        {std::numeric_limits<std::int64_t>::max()});
    (void)bytes_too_large;
    return EXIT_FAILURE;
  } catch (const std::overflow_error&) {
  }

  return EXIT_SUCCESS;
}
