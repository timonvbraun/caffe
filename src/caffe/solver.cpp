#include "caffe/solver.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace caffe {

AdamW::AdamW(AdamWOptions options) : options_(options) {
  if (!std::isfinite(options_.learning_rate) ||
      options_.learning_rate <= 0.0F || !std::isfinite(options_.beta1) ||
      options_.beta1 < 0.0F || options_.beta1 >= 1.0F ||
      !std::isfinite(options_.beta2) || options_.beta2 < 0.0F ||
      options_.beta2 >= 1.0F || !std::isfinite(options_.epsilon) ||
      options_.epsilon <= 0.0F || !std::isfinite(options_.weight_decay) ||
      options_.weight_decay < 0.0F) {
    throw std::invalid_argument("AdamW options are outside their valid ranges");
  }
}

void AdamW::step(const ExecutionContext& context, Blob& parameter,
                 const Blob& gradient) {
  if (parameter.dtype() != DType::kFloat32 ||
      gradient.dtype() != DType::kFloat32 ||
      parameter.shape() != gradient.shape() ||
      parameter.device() != context.device() ||
      gradient.device() != context.device() || !parameter.is_contiguous() ||
      !gradient.is_contiguous()) {
    throw std::invalid_argument(
        "AdamW parameter and gradient must be contiguous matching f32 Blobs");
  }
  if (parameter_storage_ &&
      (!parameter.shares_storage_with(*parameter_storage_) ||
       parameter.storage_offset() != parameter_storage_->storage_offset() ||
       parameter.byte_size() != parameter_storage_->byte_size())) {
    throw std::invalid_argument(
        "AdamW cannot change parameter storage after its first step");
  }
  if (!first_moment_) {
    Blob zeros = Blob::allocate_cpu(DType::kFloat32, parameter.shape());
    if (zeros.byte_size() != 0) {
      std::memset(zeros.mutable_cpu_data(), 0,
                  static_cast<std::size_t>(zeros.byte_size()));
    }
    Blob first_moment = Blob::allocate(context.backend(), context.device(),
                                       DType::kFloat32, parameter.shape());
    Blob second_moment = Blob::allocate(context.backend(), context.device(),
                                        DType::kFloat32, parameter.shape());
    first_moment.copy_from(zeros);
    second_moment.copy_from(zeros);
    first_moment_.emplace(std::move(first_moment));
    second_moment_.emplace(std::move(second_moment));
  } else if (first_moment_->shape() != parameter.shape() ||
             first_moment_->device() != parameter.device()) {
    throw std::invalid_argument(
        "AdamW cannot change parameter shape or device after its first step");
  }
  if (step_count_ == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("AdamW step count overflow");
  }

  const std::uint64_t next_step = step_count_ + 1;
  const KernelRequest request{
      "AdamW",
      1,
      DType::kFloat32,
      {gradient.shape()},
      {parameter.shape(), parameter.shape(), parameter.shape()},
      context.device(),
      ExecutionMode::kTraining,
      true,
      {{"learning_rate", options_.learning_rate},
       {"beta1", options_.beta1},
       {"beta2", options_.beta2},
       {"epsilon", options_.epsilon},
       {"weight_decay", options_.weight_decay},
       {"step", static_cast<double>(next_step)}}};
  context.execute(request, {&gradient},
                  {&parameter, &*first_moment_, &*second_moment_});
  step_count_ = next_step;
  parameter_storage_ = parameter;
}

}  // namespace caffe
