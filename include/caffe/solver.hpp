#ifndef CAFFE_SOLVER_HPP_
#define CAFFE_SOLVER_HPP_

#include "caffe/layer.hpp"
#include "caffe/net.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace caffe {

struct AdamWOptions {
  float learning_rate;
  float beta1;
  float beta2;
  float epsilon;
  float weight_decay;
};

struct AdamWState {
  std::uint64_t step_count = 0;
  std::vector<std::int64_t> shape;
  std::vector<float> first_moment;
  std::vector<float> second_moment;
};

class AdamW {
 public:
  explicit AdamW(AdamWOptions options);
  AdamW(const AdamW&) = delete;
  AdamW& operator=(const AdamW&) = delete;

  void step(const ExecutionContext& context, Blob& parameter,
            const Blob& gradient,
            std::optional<float> learning_rate = std::nullopt);
  AdamWState state() const;
  void load_state(const AdamWState& state);
  std::uint64_t step_count() const noexcept { return step_count_; }

 private:
  AdamWOptions options_;
  std::uint64_t step_count_ = 0;
  std::optional<Blob> first_moment_;
  std::optional<Blob> second_moment_;
  std::optional<Blob> parameter_storage_;
  std::optional<AdamWState> loaded_state_;
};

struct LinearWarmupDecaySchedule {
  std::uint64_t warmup_updates;
  std::uint64_t total_updates;
  float final_learning_rate;
};

struct SolverOptions {
  std::string loss_blob;
  AdamWOptions optimizer;
  std::optional<float> max_gradient_norm;
  std::optional<LinearWarmupDecaySchedule> learning_rate_schedule;
  std::uint64_t gradient_accumulation_steps = 1;
};

struct SolverParameterState {
  std::vector<std::int64_t> shape;
  std::vector<float> values;
  AdamWState optimizer;
};

struct SolverState {
  AdamWOptions optimizer{};
  std::optional<float> max_gradient_norm;
  std::optional<LinearWarmupDecaySchedule> learning_rate_schedule;
  std::uint64_t gradient_accumulation_steps = 1;
  std::uint64_t iteration = 0;
  std::uint64_t accumulation_step = 0;
  std::map<std::string, std::vector<float>> accumulated_gradients;
  std::map<std::string, SolverParameterState> parameters;
};

class Solver {
 public:
  Solver(Net net, ExecutionContext context,
         std::map<std::string, Blob> parameters, SolverOptions options);
  Solver(const Solver&) = delete;
  Solver& operator=(const Solver&) = delete;

  Blob step(const std::map<std::string, Blob>& batch);
  Blob evaluate(const std::map<std::string, Blob>& batch) const;
  SolverState state() const;
  void load_state(const SolverState& state);
  void save_checkpoint(std::string_view path) const;
  void load_checkpoint(std::string_view path);
  std::uint64_t iteration() const noexcept { return iteration_; }
  const std::optional<float>& last_gradient_norm() const noexcept {
    return last_gradient_norm_;
  }
  std::uint64_t accumulation_step() const noexcept {
    return accumulation_step_;
  }
  const Blob& parameter(std::string_view name) const;

 private:
  Net net_;
  ExecutionContext context_;
  std::map<std::string, Blob> parameters_;
  std::map<std::string, std::unique_ptr<AdamW>> optimizers_;
  AdamWOptions optimizer_options_;
  std::optional<float> max_gradient_norm_;
  std::optional<float> last_gradient_norm_;
  std::optional<LinearWarmupDecaySchedule> learning_rate_schedule_;
  std::uint64_t gradient_accumulation_steps_ = 1;
  std::uint64_t accumulation_step_ = 0;
  std::map<std::string, std::vector<float>> accumulated_gradients_;
  std::string loss_blob_;
  std::uint64_t iteration_ = 0;
  bool failed_ = false;
};

}  // namespace caffe

#endif  // CAFFE_SOLVER_HPP_
