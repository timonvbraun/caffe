#ifndef CAFFE_SOLVER_HPP_
#define CAFFE_SOLVER_HPP_

#include "caffe/layer.hpp"

#include <cstdint>
#include <optional>

namespace caffe {

struct AdamWOptions {
  float learning_rate;
  float beta1;
  float beta2;
  float epsilon;
  float weight_decay;
};

class AdamW {
 public:
  explicit AdamW(AdamWOptions options);
  AdamW(const AdamW&) = delete;
  AdamW& operator=(const AdamW&) = delete;

  void step(const ExecutionContext& context, Blob& parameter,
            const Blob& gradient);
  std::uint64_t step_count() const noexcept { return step_count_; }

 private:
  AdamWOptions options_;
  std::uint64_t step_count_ = 0;
  std::optional<Blob> first_moment_;
  std::optional<Blob> second_moment_;
  std::optional<Blob> parameter_storage_;
};

}  // namespace caffe

#endif  // CAFFE_SOLVER_HPP_
