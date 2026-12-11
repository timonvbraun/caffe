#include "caffe/solver.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

caffe::Blob make_blob(const std::shared_ptr<caffe::Backend>& backend,
                      caffe::Device device,
                      const std::vector<std::int64_t>& shape,
                      const std::vector<float>& values) {
  caffe::Blob host = caffe::Blob::allocate_cpu(caffe::DType::kFloat32, shape);
  if (host.element_count() != values.size()) {
    throw std::invalid_argument("test values do not match shape");
  }
  auto* data = static_cast<float*>(host.mutable_cpu_data());
  for (std::size_t index = 0; index < values.size(); ++index) {
    data[index] = values[index];
  }
  if (device.type == caffe::DeviceType::kCpu) {
    return host;
  }
  caffe::Blob result =
      caffe::Blob::allocate(backend, device, caffe::DType::kFloat32, shape);
  result.copy_from(host);
  return result;
}

float scalar(const caffe::Blob& blob) {
  caffe::Blob host =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, blob.shape());
  host.copy_from(blob);
  return *static_cast<const float*>(host.cpu_data());
}

caffe::Net make_net() {
  return caffe::Net(
      {"scheduled_regression",
       {"x", "weight", "target"},
       {{"project", "Linear", {"x", "weight"}, {"prediction"}},
        {"loss", "MeanSquaredError", {"prediction", "target"}, {"loss"}}},
       {"loss"}});
}

}  // namespace

int main(int argc, char** argv) {
  const bool use_cuda = argc == 2 && std::string(argv[1]) == "--cuda";
  if (argc > 2 || (argc == 2 && !use_cuda)) {
    return EXIT_FAILURE;
  }

  auto backend = std::shared_ptr<caffe::Backend>(
      use_cuda ? caffe::make_cuda_backend() : caffe::make_cpu_backend());
  const caffe::Device device{use_cuda ? caffe::DeviceType::kCuda
                                      : caffe::DeviceType::kCpu,
                             0};
  const caffe::ExecutionContext context(backend, device);
  const caffe::SolverOptions options{
      "loss",
      {0.1F, 0.0F, 0.0F, 1.0e-12F, 0.0F},
      std::nullopt,
      caffe::LinearWarmupDecaySchedule{2, 4, 0.05F}};
  caffe::Solver solver(
      make_net(), context,
      {{"weight", make_blob(backend, device, {1, 1}, {0.0F})}},
      options);
  const std::map<std::string, caffe::Blob> batch{
      {"x", make_blob(backend, device, {1, 1}, {1.0F})},
      {"target", make_blob(backend, device, {1, 1}, {10.0F})}};

  const std::vector<float> expected_weights{0.05F, 0.15F, 0.225F, 0.275F,
                                             0.325F};
  const std::filesystem::path checkpoint =
      std::filesystem::temp_directory_path() /
      (use_cuda ? "caffe_schedule_cuda.ckpt" : "caffe_schedule_cpu.ckpt");
  std::filesystem::remove(checkpoint);
  for (std::size_t index = 0; index < expected_weights.size(); ++index) {
    (void)solver.step(batch);
    if (std::fabs(scalar(solver.parameter("weight")) -
                  expected_weights[index]) > 1.0e-5F) {
      return EXIT_FAILURE;
    }
    if (index == 2) {
      solver.save_checkpoint(checkpoint.string());
    }
  }

  caffe::Solver resumed(
      make_net(), context,
      {{"weight", make_blob(backend, device, {1, 1}, {99.0F})}}, options);
  resumed.load_checkpoint(checkpoint.string());
  if (resumed.iteration() != 3 ||
      std::fabs(scalar(resumed.parameter("weight")) - 0.225F) > 1.0e-5F) {
    return EXIT_FAILURE;
  }
  (void)resumed.step(batch);
  if (std::fabs(scalar(resumed.parameter("weight")) - 0.275F) > 1.0e-5F) {
    return EXIT_FAILURE;
  }

  caffe::SolverOptions mismatched_options = options;
  mismatched_options.learning_rate_schedule =
      caffe::LinearWarmupDecaySchedule{1, 4, 0.05F};
  caffe::Solver mismatched(
      make_net(), context,
      {{"weight", make_blob(backend, device, {1, 1}, {99.0F})}},
      mismatched_options);
  try {
    mismatched.load_checkpoint(checkpoint.string());
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  if (mismatched.iteration() != 0 ||
      scalar(mismatched.parameter("weight")) != 99.0F) {
    return EXIT_FAILURE;
  }
  std::filesystem::remove(checkpoint);

  const std::vector<caffe::LinearWarmupDecaySchedule> invalid_schedules{
      {0, 0, 0.05F},
      {2, 2, 0.05F},
      {0, 2, 0.0F},
      {0, 2, 0.2F},
      {0, 2, std::numeric_limits<float>::quiet_NaN()}};
  for (const auto& invalid_schedule : invalid_schedules) {
    caffe::SolverOptions invalid_options = options;
    invalid_options.learning_rate_schedule = invalid_schedule;
    try {
      caffe::Solver invalid(
          make_net(), context,
          {{"weight", make_blob(backend, device, {1, 1}, {0.0F})}},
          invalid_options);
      return EXIT_FAILURE;
    } catch (const std::invalid_argument&) {
    }
  }

  caffe::SolverOptions long_schedule_options = options;
  long_schedule_options.learning_rate_schedule =
      caffe::LinearWarmupDecaySchedule{
          0, 16777217,
          std::numeric_limits<float>::denorm_min()};
  caffe::Solver long_schedule_seed(
      make_net(), context,
      {{"weight", make_blob(backend, device, {1, 1}, {0.0F})}},
      long_schedule_options);
  (void)long_schedule_seed.step(batch);
  caffe::SolverState late_state = long_schedule_seed.state();
  late_state.iteration = 16777215;
  late_state.parameters.at("weight").optimizer.step_count = 16777215;
  caffe::Solver late_schedule(
      make_net(), context,
      {{"weight", make_blob(backend, device, {1, 1}, {0.0F})}},
      long_schedule_options);
  late_schedule.load_state(late_state);
  (void)late_schedule.step(batch);

  return EXIT_SUCCESS;
}
