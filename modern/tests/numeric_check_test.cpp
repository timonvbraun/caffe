#include "caffe/modern/numeric_check.hpp"

#include <cmath>
#include <cstdlib>
#include <limits>

int main() {
  const float expected[4] = {1.0F, 2.0F, 3.0F, 4.0F};
  const float finite[4] = {1.0F, 2.0F, 3.0F, 4.0005F};
  if (!caffe::modern::matrix_is_close(finite, expected, 4, 1.0e-3F)) {
    return EXIT_FAILURE;
  }

  const float nan_result[4] = {
      1.0F, 2.0F, std::numeric_limits<float>::quiet_NaN(), 4.0F};
  if (caffe::modern::matrix_is_close(nan_result, expected, 4, 1.0e-3F)) {
    return EXIT_FAILURE;
  }

  const float infinity_result[4] = {
      1.0F, 2.0F, std::numeric_limits<float>::infinity(), 4.0F};
  if (caffe::modern::matrix_is_close(infinity_result, expected, 4, 1.0e-3F)) {
    return EXIT_FAILURE;
  }

  const float non_finite_expected[4] = {
      1.0F, 2.0F, std::numeric_limits<float>::quiet_NaN(), 4.0F};
  if (caffe::modern::matrix_is_close(finite, non_finite_expected, 4,
                                     1.0e-3F)) {
    return EXIT_FAILURE;
  }

  if (caffe::modern::matrix_is_close(
          finite, expected, 4, std::numeric_limits<float>::quiet_NaN())) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
