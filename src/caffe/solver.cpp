#include "caffe/solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace caffe {
namespace {

float learning_rate_for_update(
    const AdamWOptions& optimizer,
    const std::optional<LinearWarmupDecaySchedule>& schedule,
    std::uint64_t update) {
  if (!schedule) {
    return optimizer.learning_rate;
  }
  double learning_rate = 0.0;
  if (schedule->warmup_updates != 0 && update <= schedule->warmup_updates) {
    learning_rate = static_cast<double>(optimizer.learning_rate) *
                    static_cast<double>(update) /
                    static_cast<double>(schedule->warmup_updates);
  } else if (update >= schedule->total_updates) {
    learning_rate = schedule->final_learning_rate;
  } else {
    const double progress =
        static_cast<double>(update - schedule->warmup_updates) /
        static_cast<double>(schedule->total_updates -
                            schedule->warmup_updates);
    learning_rate =
        static_cast<double>(optimizer.learning_rate) +
        (static_cast<double>(schedule->final_learning_rate) -
         static_cast<double>(optimizer.learning_rate)) *
            progress;
  }
  const float result = static_cast<float>(learning_rate);
  return result == 0.0F ? std::numeric_limits<float>::denorm_min() : result;
}

bool schedules_equal(
    const std::optional<LinearWarmupDecaySchedule>& left,
    const std::optional<LinearWarmupDecaySchedule>& right) {
  if (left.has_value() != right.has_value()) {
    return false;
  }
  return !left ||
         (left->warmup_updates == right->warmup_updates &&
          left->total_updates == right->total_updates &&
          left->final_learning_rate == right->final_learning_rate);
}

}  // namespace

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
                 const Blob& gradient, std::optional<float> learning_rate) {
  const float step_learning_rate = learning_rate.value_or(options_.learning_rate);
  if (!std::isfinite(step_learning_rate) || step_learning_rate <= 0.0F) {
    throw std::invalid_argument(
        "AdamW step learning rate must be finite and positive");
  }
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
    Blob initial_first = Blob::allocate_cpu(DType::kFloat32, parameter.shape());
    Blob initial_second = Blob::allocate_cpu(DType::kFloat32, parameter.shape());
    if (loaded_state_) {
      if (loaded_state_->shape != parameter.shape()) {
        throw std::invalid_argument(
            "AdamW loaded state shape does not match parameter");
      }
      if (initial_first.byte_size() != 0) {
        std::memcpy(initial_first.mutable_cpu_data(),
                    loaded_state_->first_moment.data(),
                    static_cast<std::size_t>(initial_first.byte_size()));
        std::memcpy(initial_second.mutable_cpu_data(),
                    loaded_state_->second_moment.data(),
                    static_cast<std::size_t>(initial_second.byte_size()));
      }
    } else if (initial_first.byte_size() != 0) {
      std::memset(initial_first.mutable_cpu_data(), 0,
                  static_cast<std::size_t>(initial_first.byte_size()));
      std::memset(initial_second.mutable_cpu_data(), 0,
                  static_cast<std::size_t>(initial_second.byte_size()));
    }
    Blob first_moment = Blob::allocate(context.backend(), context.device(),
                                       DType::kFloat32, parameter.shape());
    Blob second_moment = Blob::allocate(context.backend(), context.device(),
                                        DType::kFloat32, parameter.shape());
    first_moment.copy_from(initial_first);
    second_moment.copy_from(initial_second);
    first_moment_.emplace(std::move(first_moment));
    second_moment_.emplace(std::move(second_moment));
    loaded_state_.reset();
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
      {{"learning_rate", step_learning_rate},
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

AdamWState AdamW::state() const {
  if (loaded_state_) {
    return *loaded_state_;
  }
  if (!first_moment_) {
    return {};
  }
  AdamWState result;
  result.step_count = step_count_;
  result.shape = first_moment_->shape();
  result.first_moment.resize(
      static_cast<std::size_t>(first_moment_->element_count()));
  result.second_moment.resize(
      static_cast<std::size_t>(second_moment_->element_count()));
  Blob first_host = Blob::allocate_cpu(DType::kFloat32, result.shape);
  Blob second_host = Blob::allocate_cpu(DType::kFloat32, result.shape);
  first_host.copy_from(*first_moment_);
  second_host.copy_from(*second_moment_);
  if (first_host.byte_size() != 0) {
    std::memcpy(result.first_moment.data(), first_host.cpu_data(),
                static_cast<std::size_t>(first_host.byte_size()));
    std::memcpy(result.second_moment.data(), second_host.cpu_data(),
                static_cast<std::size_t>(second_host.byte_size()));
  }
  return result;
}

void AdamW::load_state(const AdamWState& state) {
  if (step_count_ != 0 || first_moment_ || parameter_storage_ || loaded_state_) {
    throw std::logic_error("AdamW state can only be loaded before its first step");
  }
  if (state.step_count == 0) {
    if (!state.shape.empty() || !state.first_moment.empty() ||
        !state.second_moment.empty()) {
      throw std::invalid_argument("AdamW zero-step state must be empty");
    }
    return;
  }
  const Blob shape_metadata(DType::kFloat32, state.shape);
  const std::size_t element_count =
      static_cast<std::size_t>(shape_metadata.element_count());
  if (state.first_moment.size() != element_count ||
      state.second_moment.size() != element_count) {
    throw std::invalid_argument("AdamW state moment sizes do not match shape");
  }
  AdamWState loaded_state = state;
  loaded_state_.emplace(std::move(loaded_state));
  step_count_ = state.step_count;
}

Solver::Solver(Net net, ExecutionContext context,
               std::map<std::string, Blob> parameters, SolverOptions options)
    : net_(std::move(net)),
      context_(std::move(context)),
      parameters_(std::move(parameters)),
      optimizer_options_(options.optimizer),
      max_gradient_norm_(options.max_gradient_norm),
      learning_rate_schedule_(options.learning_rate_schedule),
      gradient_accumulation_steps_(options.gradient_accumulation_steps),
      loss_blob_(std::move(options.loss_blob)) {
  if (parameters_.empty()) {
    throw std::invalid_argument("Solver requires at least one parameter");
  }
  if (max_gradient_norm_ &&
      (!std::isfinite(*max_gradient_norm_) || *max_gradient_norm_ <= 0.0F)) {
    throw std::invalid_argument(
        "Solver maximum gradient norm must be finite and positive");
  }
  if (gradient_accumulation_steps_ == 0) {
    throw std::invalid_argument(
        "Solver gradient accumulation steps must be positive");
  }
  if (learning_rate_schedule_ &&
      (learning_rate_schedule_->total_updates == 0 ||
       learning_rate_schedule_->warmup_updates >=
           learning_rate_schedule_->total_updates ||
       !std::isfinite(learning_rate_schedule_->final_learning_rate) ||
       learning_rate_schedule_->final_learning_rate <= 0.0F ||
       learning_rate_schedule_->final_learning_rate >
           optimizer_options_.learning_rate)) {
    throw std::invalid_argument(
        "Solver learning-rate schedule is outside its valid range");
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
    accumulated_gradients_.emplace(
        parameter->first,
        std::vector<float>(
            static_cast<std::size_t>(parameter->second.element_count()), 0.0F));
  }
}

Blob Solver::step(const std::map<std::string, Blob>& batch) {
  if (failed_) {
    throw std::logic_error("Solver is unusable after an optimizer failure");
  }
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
  std::map<std::string, Blob> gradients =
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
  const std::uint64_t next_accumulation_step = accumulation_step_ + 1;
  std::map<std::string, std::vector<float>> prospective =
      accumulated_gradients_;
  for (const auto& parameter : parameters_) {
    Blob host = Blob::allocate_cpu(DType::kFloat32, parameter.second.shape());
    host.copy_from(gradients.at(parameter.first));
    const auto* values = static_cast<const float*>(host.cpu_data());
    std::vector<float>& averaged = prospective.at(parameter.first);
    for (std::size_t index = 0; index < averaged.size(); ++index) {
      if (!std::isfinite(values[index])) {
        throw std::runtime_error("Solver gradient is not finite");
      }
      const double next =
          static_cast<double>(averaged[index]) +
          (static_cast<double>(values[index]) -
           static_cast<double>(averaged[index])) /
              static_cast<double>(next_accumulation_step);
      averaged[index] = static_cast<float>(next);
      if (!std::isfinite(averaged[index])) {
        throw std::runtime_error("Solver accumulated gradient is not finite");
      }
    }
  }
  if (next_accumulation_step < gradient_accumulation_steps_) {
    accumulated_gradients_ = std::move(prospective);
    accumulation_step_ = next_accumulation_step;
    return loss;
  }
  for (const auto& parameter : parameters_) {
    Blob host = Blob::allocate_cpu(DType::kFloat32, parameter.second.shape());
    auto* values = static_cast<float*>(host.mutable_cpu_data());
    const std::vector<float>& averaged = prospective.at(parameter.first);
    std::copy(averaged.begin(), averaged.end(), values);
    Blob gradient = Blob::allocate(context_.backend(), context_.device(),
                                   DType::kFloat32, parameter.second.shape());
    gradient.copy_from(host);
    gradients.insert_or_assign(parameter.first, std::move(gradient));
  }
  if (max_gradient_norm_) {
    double squared_norm = 0.0;
    std::map<std::string, Blob> host_gradients;
    for (const auto& parameter : parameters_) {
      const Blob& gradient = gradients.at(parameter.first);
      Blob host = Blob::allocate_cpu(DType::kFloat32, gradient.shape());
      host.copy_from(gradient);
      const auto* values = static_cast<const float*>(host.cpu_data());
      for (std::uint64_t index = 0; index < host.element_count(); ++index) {
        const double value = values[index];
        squared_norm += value * value;
      }
      host_gradients.emplace(parameter.first, std::move(host));
    }
    if (!std::isfinite(squared_norm)) {
      throw std::runtime_error("Solver gradient norm is not finite");
    }
    const double norm = std::sqrt(squared_norm);
    last_gradient_norm_ = static_cast<float>(norm);
    if (!std::isfinite(*last_gradient_norm_)) {
      throw std::runtime_error("Solver gradient norm exceeds f32 range");
    }
    if (norm > static_cast<double>(*max_gradient_norm_)) {
      const float scale =
          static_cast<float>(static_cast<double>(*max_gradient_norm_) / norm);
      for (const auto& parameter : parameters_) {
        Blob& host = host_gradients.at(parameter.first);
        auto* values = static_cast<float*>(host.mutable_cpu_data());
        for (std::uint64_t index = 0; index < host.element_count(); ++index) {
          values[index] *= scale;
        }
        Blob clipped = Blob::allocate(context_.backend(), context_.device(),
                                      DType::kFloat32, host.shape());
        clipped.copy_from(host);
        gradients.insert_or_assign(parameter.first, std::move(clipped));
      }
    }
  }
  const float learning_rate = learning_rate_for_update(
      optimizer_options_, learning_rate_schedule_, iteration_ + 1);
  try {
    for (auto& parameter : parameters_) {
      optimizers_.at(parameter.first)
          ->step(context_, parameter.second, gradients.at(parameter.first),
                 learning_rate);
    }
  } catch (...) {
    failed_ = true;
    throw;
  }
  ++iteration_;
  accumulation_step_ = 0;
  for (auto& accumulated : accumulated_gradients_) {
    std::fill(accumulated.second.begin(), accumulated.second.end(), 0.0F);
  }
  return loss;
}

Blob Solver::evaluate(const std::map<std::string, Blob>& batch) const {
  if (failed_) {
    throw std::logic_error("Solver is unusable after an optimizer failure");
  }
  std::map<std::string, Blob> inputs = batch;
  for (const auto& parameter : parameters_) {
    if (!inputs.emplace(parameter.first, parameter.second).second) {
      throw std::invalid_argument(
          "Solver batch must not provide a trainable parameter: " +
          parameter.first);
    }
  }
  Blob loss = net_.forward(context_, inputs).at(loss_blob_);
  if (loss.dtype() != DType::kFloat32 || !loss.shape().empty() ||
      loss.device() != context_.device() || !loss.is_contiguous()) {
    throw std::invalid_argument("Solver loss must be a contiguous scalar f32 Blob");
  }
  return loss;
}

SolverState Solver::state() const {
  if (failed_) {
    throw std::logic_error("Solver is unusable after an optimizer failure");
  }
  SolverState result;
  result.optimizer = optimizer_options_;
  result.max_gradient_norm = max_gradient_norm_;
  result.learning_rate_schedule = learning_rate_schedule_;
  result.gradient_accumulation_steps = gradient_accumulation_steps_;
  result.iteration = iteration_;
  result.accumulation_step = accumulation_step_;
  result.accumulated_gradients = accumulated_gradients_;
  for (const auto& parameter : parameters_) {
    SolverParameterState parameter_state;
    parameter_state.shape = parameter.second.shape();
    parameter_state.values.resize(
        static_cast<std::size_t>(parameter.second.element_count()));
    Blob host = Blob::allocate_cpu(DType::kFloat32, parameter_state.shape);
    host.copy_from(parameter.second);
    if (host.byte_size() != 0) {
      std::memcpy(parameter_state.values.data(), host.cpu_data(),
                  static_cast<std::size_t>(host.byte_size()));
    }
    parameter_state.optimizer = optimizers_.at(parameter.first)->state();
    result.parameters.emplace(parameter.first, std::move(parameter_state));
  }
  return result;
}

void Solver::load_state(const SolverState& state) {
  if (failed_ || iteration_ != 0 || accumulation_step_ != 0) {
    throw std::logic_error("Solver state can only be loaded before its first step");
  }
  if (state.optimizer.learning_rate != optimizer_options_.learning_rate ||
      state.optimizer.beta1 != optimizer_options_.beta1 ||
      state.optimizer.beta2 != optimizer_options_.beta2 ||
      state.optimizer.epsilon != optimizer_options_.epsilon ||
      state.optimizer.weight_decay != optimizer_options_.weight_decay ||
      state.max_gradient_norm != max_gradient_norm_ ||
      !schedules_equal(state.learning_rate_schedule, learning_rate_schedule_) ||
      state.gradient_accumulation_steps != gradient_accumulation_steps_) {
    throw std::invalid_argument(
        "Solver state options do not match the Solver");
  }
  if (state.parameters.size() != parameters_.size()) {
    throw std::invalid_argument(
        "Solver state parameter names do not match the Solver");
  }
  if (state.accumulation_step >= gradient_accumulation_steps_ ||
      state.accumulated_gradients.size() != parameters_.size()) {
    throw std::invalid_argument(
        "Solver state accumulation does not match the Solver");
  }

  std::map<std::string, std::unique_ptr<AdamW>> loaded_optimizers;
  for (const auto& parameter : parameters_) {
    const auto saved = state.parameters.find(parameter.first);
    if (saved == state.parameters.end()) {
      throw std::invalid_argument(
          "Solver state parameter names do not match the Solver");
    }
    const std::size_t element_count =
        static_cast<std::size_t>(parameter.second.element_count());
    const auto accumulated = state.accumulated_gradients.find(parameter.first);
    if (accumulated == state.accumulated_gradients.end() ||
        accumulated->second.size() != element_count) {
      throw std::invalid_argument(
          "Solver state accumulated gradient does not match its parameter: " +
          parameter.first);
    }
    for (float value : accumulated->second) {
      if (!std::isfinite(value) ||
          (state.accumulation_step == 0 && value != 0.0F)) {
        throw std::invalid_argument(
            "Solver state has an invalid accumulated gradient: " +
            parameter.first);
      }
    }
    if (saved->second.shape != parameter.second.shape() ||
        saved->second.values.size() != element_count) {
      throw std::invalid_argument(
          "Solver state parameter shape does not match the Solver: " +
          parameter.first);
    }
    if (saved->second.optimizer.step_count != state.iteration) {
      throw std::invalid_argument(
          "Solver state optimizer step does not match its iteration");
    }
    if (state.iteration != 0 &&
        saved->second.optimizer.shape != parameter.second.shape()) {
      throw std::invalid_argument(
          "Solver state optimizer shape does not match its parameter: " +
          parameter.first);
    }
    auto optimizer = std::make_unique<AdamW>(optimizer_options_);
    optimizer->load_state(saved->second.optimizer);
    loaded_optimizers.emplace(parameter.first, std::move(optimizer));
  }

  std::map<std::string, std::vector<float>> loaded_accumulated_gradients =
      state.accumulated_gradients;
  std::map<std::string, Blob> loaded_parameters;
  for (const auto& parameter : parameters_) {
    const SolverParameterState& saved = state.parameters.at(parameter.first);
    Blob host = Blob::allocate_cpu(DType::kFloat32, saved.shape);
    if (host.byte_size() != 0) {
      std::memcpy(host.mutable_cpu_data(), saved.values.data(),
                  static_cast<std::size_t>(host.byte_size()));
    }
    Blob loaded = Blob::allocate(context_.backend(), context_.device(),
                                 DType::kFloat32, saved.shape);
    loaded.copy_from(host);
    loaded_parameters.emplace(parameter.first, std::move(loaded));
  }
  for (auto& parameter : parameters_) {
    parameter.second.copy_from(loaded_parameters.at(parameter.first));
  }
  optimizers_ = std::move(loaded_optimizers);
  iteration_ = state.iteration;
  accumulation_step_ = state.accumulation_step;
  accumulated_gradients_ = std::move(loaded_accumulated_gradients);
}

const Blob& Solver::parameter(std::string_view name) const {
  if (failed_) {
    throw std::logic_error("Solver is unusable after an optimizer failure");
  }
  const auto found = parameters_.find(std::string(name));
  if (found == parameters_.end()) {
    throw std::out_of_range("Solver has no parameter named: " +
                            std::string(name));
  }
  return found->second;
}

}  // namespace caffe
