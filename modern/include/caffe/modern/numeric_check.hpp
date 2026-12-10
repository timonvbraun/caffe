#ifndef CAFFE_MODERN_NUMERIC_CHECK_HPP_
#define CAFFE_MODERN_NUMERIC_CHECK_HPP_

#include <cmath>
#include <cstddef>

namespace caffe::modern {

inline bool matrix_is_close(const float* actual, const float* expected,
                            std::size_t count, float tolerance) {
  if (actual == nullptr || expected == nullptr || !std::isfinite(tolerance) ||
      tolerance < 0.0F) {
    return false;
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
        std::abs(actual[i] - expected[i]) > tolerance) {
      return false;
    }
  }
  return true;
}

}  // namespace caffe::modern

#endif  // CAFFE_MODERN_NUMERIC_CHECK_HPP_
