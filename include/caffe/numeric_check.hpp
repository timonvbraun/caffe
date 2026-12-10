#ifndef CAFFE_NUMERIC_CHECK_HPP_
#define CAFFE_NUMERIC_CHECK_HPP_

#include <cmath>
#include <cstddef>

namespace caffe {

bool matrix_is_close(const float* actual, const float* expected,
                     std::size_t count, float tolerance);

}  // namespace caffe

#endif  // CAFFE_NUMERIC_CHECK_HPP_
