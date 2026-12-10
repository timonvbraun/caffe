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

Solver::Solver(Net net, ExecutionContext context,
               std::map<std::string, Blob> parameters, SolverOptions options)
    : net_(std::move(net)),
      context_(std::move(context)),
      parameters_(std::move(parameters)),
      loss_blob_(std::move(options.loss_blob)) {
  if (parameters_.size() != 1) {
    throw std::invalid_argument(
        "Solver currently requires exactly one parameter");
  }
  const auto& definition = net_.definition();
  if (definition.outputs.size() != 1 || definition.outputs[0] != loss_blob_) {
    throw std::invalid_argument("Solver loss must be the Net's sole output");
  }
  for (auto parameter = parameters_.begin(); parameter != parameters_.end();
       ++parameter) {
    bool is_input = false;
    for (const std::string& input : definition.inputs) {
      is_input = is_input || input == parameter->first;
    }
    if (!is_input) {
      throw std::invalid_argument("Solver parameter is not a Net input: " +
                                  parameter->first);
    }
    if (parameter->second.dtype() != DType::kFloat32 ||
        parameter->second.device() != context_.device() ||
        !parameter->second.is_contiguous()) {
      throw std::invalid_argument(
          "Solver parameters must be contiguous f32 Blobs on its device");
    }
    for (auto previous = parameters_.begin(); previous != parameter;
         ++previous) {
      if (parameter->second.shares_storage_with(previous->second)) {
        throw std::invalid_argument(
            "Solver parameters must not share storage");
      }
    }
    optimizers_.emplace(parameter->first,
                        std::make_unique<AdamW>(options.optimizer));
  }
}

Blob Solver::step(const std::map<std::string, Blob>& batch) {
  if (iteration_ == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("Solver iteration overflow");
  }
  std::map<std::string, Blob> inputs = batch;
  for (const auto& parameter : parameters_) {
    if (!inputs.emplace(parameter.first, parameter.second).second) {
      throw std::invalid_argument(
          "Solver batch must not provide a trainable parameter: " +
          parameter.first);
    }
  }

  std::map<std::string, Blob> outputs = net_.forward(context_, inputs);
  Blob loss = outputs.at(loss_blob_);
  if (loss.dtype() != DType::kFloat32 || !loss.shape().empty() ||
      loss.device() != context_.device() || !loss.is_contiguous()) {
    throw std::invalid_argument("Solver loss must be a contiguous scalar f32 Blob");
  }

  Blob host_seed = Blob::allocate_cpu(DType::kFloat32, {});
  *static_cast<float*>(host_seed.mutable_cpu_data()) = 1.0F;
  Blob loss_seed = Blob::allocate(context_.backend(), context_.device(),
                                  DType::kFloat32, {});
  loss_seed.copy_from(host_seed);
  const std::map<std::string, Blob> gradients =
      net_.backward(context_, inputs, {{loss_blob_, loss_seed}});
  for (const auto& parameter : parameters_) {
    const auto gradient = gradients.find(parameter.first);
    if (gradient == gradients.end() ||
        gradient->second.dtype() != DType::kFloat32 ||
        gradient->second.shape() != parameter.second.shape() ||
        gradient->second.device() != context_.device() ||
        !gradient->second.is_contiguous()) {
      throw std::invalid_argument(
          "Solver parameter is missing a matching gradient: " +
          parameter.first);
    }
  }
  for (auto& parameter : parameters_) {
    optimizers_.at(parameter.first)
        ->step(context_, parameter.second, gradients.at(parameter.first));
  }
  ++iteration_;
  return loss;
}

const Blob& Solver::parameter(std::string_view name) const {
  const auto found = parameters_.find(std::string(name));
  if (found == parameters_.end()) {
    throw std::out_of_range("Solver has no parameter named: " +
                            std::string(name));
  }
  return found->second;
}

}  // namespace caffe
