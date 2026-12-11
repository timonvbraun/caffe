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

class ThrowingKernel final : public caffe::PreparedKernel {
 public:
  std::uint64_t workspace_size() const override { return 0; }
  void execute(const std::vector<const caffe::Blob*>&,
               const std::vector<caffe::Blob*>&, void*) override {
    throw std::runtime_error("injected optimizer failure");
  }
};

class FailingSecondAdamWBackend final : public caffe::Backend {
 public:
  FailingSecondAdamWBackend() : inner_(caffe::make_cpu_backend()) {}

  caffe::BackendCapabilities capabilities() const override {
    return inner_->capabilities();
  }
  void* allocate(caffe::Device device, std::uint64_t byte_size) override {
    return inner_->allocate(device, byte_size);
  }
  void deallocate(caffe::Device device, void* pointer) override {
    inner_->deallocate(device, pointer);
  }
  void copy(void* destination, caffe::Device destination_device,
            const void* source, caffe::Device source_device,
            std::uint64_t byte_size) override {
    inner_->copy(destination, destination_device, source, source_device,
                 byte_size);
  }
  void synchronize(caffe::Device device) override { inner_->synchronize(device); }
  std::unique_ptr<caffe::PreparedKernel> prepare(
      const caffe::KernelRequest& request) override {
    if (request.operation == "AdamW" && ++adamw_preparations_ == 2) {
      return std::make_unique<ThrowingKernel>();
    }
    return inner_->prepare(request);
  }

 private:
  std::unique_ptr<caffe::Backend> inner_;
  int adamw_preparations_ = 0;
};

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
      {"accumulated_regression",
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
      "loss", {0.1F, 0.0F, 0.0F, 1.0F, 0.0F}, std::nullopt, std::nullopt, 2};
  const std::map<std::string, caffe::Blob> first_batch{
      {"x", make_blob(backend, device, {1, 1}, {1.0F})},
      {"target", make_blob(backend, device, {1, 1}, {2.0F})}};
  const std::map<std::string, caffe::Blob> second_batch{
      {"x", make_blob(backend, device, {1, 1}, {1.0F})},
      {"target", make_blob(backend, device, {1, 1}, {4.0F})}};

  caffe::Blob uninterrupted_storage =
      make_blob(backend, device, {1, 1}, {0.0F});
  caffe::Solver uninterrupted(make_net(), context,
                              {{"weight", uninterrupted_storage}}, options);
  (void)uninterrupted.step(first_batch);
  if (uninterrupted.iteration() != 0 ||
      uninterrupted.accumulation_step() != 1 ||
      scalar(uninterrupted.parameter("weight")) != 0.0F) {
    return EXIT_FAILURE;
  }

  const caffe::SolverState midpoint = uninterrupted.state();
  try {
    uninterrupted.load_state(midpoint);
    return EXIT_FAILURE;
  } catch (const std::logic_error&) {
  }

  caffe::SolverState stale = midpoint;
  stale.accumulation_step = 0;
  try {
    caffe::Solver malformed(
        make_net(), context,
        {{"weight", make_blob(backend, device, {1, 1}, {0.0F})}}, options);
    malformed.load_state(stale);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  caffe::SolverState nonfinite = midpoint;
  nonfinite.accumulated_gradients.at("weight").at(0) =
      std::numeric_limits<float>::infinity();
  try {
    caffe::Solver malformed(
        make_net(), context,
        {{"weight", make_blob(backend, device, {1, 1}, {0.0F})}}, options);
    malformed.load_state(nonfinite);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  caffe::Blob resumed_storage = make_blob(backend, device, {1, 1}, {99.0F});
  caffe::Solver resumed(make_net(), context, {{"weight", resumed_storage}},
                        options);
  resumed.load_state(midpoint);
  if (resumed.iteration() != 0 || resumed.accumulation_step() != 1 ||
      scalar(resumed.parameter("weight")) != 0.0F) {
    return EXIT_FAILURE;
  }

  const std::filesystem::path checkpoint =
      std::filesystem::temp_directory_path() /
      (use_cuda ? "caffe_accumulation_cuda.ckpt" :
                  "caffe_accumulation_cpu.ckpt");
  uninterrupted.save_checkpoint(checkpoint.string());
  caffe::Blob disk_resumed_storage =
      make_blob(backend, device, {1, 1}, {99.0F});
  caffe::Solver disk_resumed(make_net(), context,
                             {{"weight", disk_resumed_storage}}, options);
  disk_resumed.load_checkpoint(checkpoint.string());
  std::filesystem::remove(checkpoint);
  if (disk_resumed.iteration() != 0 ||
      disk_resumed.accumulation_step() != 1 ||
      scalar(disk_resumed.parameter("weight")) != 0.0F) {
    return EXIT_FAILURE;
  }

  const caffe::SolverState before_failed_microbatch = resumed.state();
  const std::map<std::string, caffe::Blob> invalid_batch{
      {"x", make_blob(backend, device, {1, 1}, {1.0F})},
      {"target", make_blob(backend, device, {1, 1},
                           {std::numeric_limits<float>::quiet_NaN()})}};
  try {
    (void)resumed.step(invalid_batch);
    return EXIT_FAILURE;
  } catch (const std::runtime_error&) {
  }
  if (resumed.accumulation_step() != before_failed_microbatch.accumulation_step ||
      resumed.state().accumulated_gradients !=
          before_failed_microbatch.accumulated_gradients) {
    return EXIT_FAILURE;
  }

  caffe::SolverState overflow = midpoint;
  overflow.accumulated_gradients.at("weight").at(0) =
      std::numeric_limits<float>::max();
  caffe::Solver overflow_solver(
      make_net(), context,
      {{"weight", make_blob(backend, device, {1, 1}, {0.0F})}}, options);
  overflow_solver.load_state(overflow);
  const std::map<std::string, caffe::Blob> overflow_batch{
      {"x", make_blob(backend, device, {1, 1}, {1.0F})},
      {"target", make_blob(backend, device, {1, 1},
                           {-std::numeric_limits<float>::max() / 2.0F})}};
  (void)overflow_solver.step(overflow_batch);
  if (!std::isfinite(scalar(overflow_solver.parameter("weight")))) {
    return EXIT_FAILURE;
  }

  if (!use_cuda) {
    auto failing_backend = std::make_shared<FailingSecondAdamWBackend>();
    const caffe::Device cpu{caffe::DeviceType::kCpu, 0};
    const caffe::ExecutionContext failing_context(failing_backend, cpu);
    caffe::Solver failing_solver(
        caffe::Net(
            {"failing_update",
             {"x", "first_weight", "second_weight", "target"},
             {{"first", "Linear", {"x", "first_weight"}, {"hidden"}},
              {"second", "Linear", {"hidden", "second_weight"},
               {"prediction"}},
              {"loss", "MeanSquaredError", {"prediction", "target"},
               {"loss"}}},
             {"loss"}}),
        failing_context,
        {{"first_weight", make_blob(failing_backend, cpu, {1, 1}, {1.0F})},
         {"second_weight", make_blob(failing_backend, cpu, {1, 1}, {1.0F})}},
        {"loss", {0.1F, 0.0F, 0.0F, 1.0F, 0.0F}});
    const std::map<std::string, caffe::Blob> failing_batch{
        {"x", make_blob(failing_backend, cpu, {1, 1}, {1.0F})},
        {"target", make_blob(failing_backend, cpu, {1, 1}, {2.0F})}};
    try {
      (void)failing_solver.step(failing_batch);
      return EXIT_FAILURE;
    } catch (const std::runtime_error&) {
    }
    try {
      (void)failing_solver.state();
      return EXIT_FAILURE;
    } catch (const std::logic_error&) {
    }
    try {
      (void)failing_solver.parameter("first_weight");
      return EXIT_FAILURE;
    } catch (const std::logic_error&) {
    }
    try {
      (void)failing_solver.step(failing_batch);
      return EXIT_FAILURE;
    } catch (const std::logic_error&) {
    }
  }

  (void)uninterrupted.step(second_batch);
  (void)resumed.step(second_batch);
  (void)disk_resumed.step(second_batch);
  if (uninterrupted.iteration() != 1 || resumed.iteration() != 1 ||
      disk_resumed.iteration() != 1 ||
      uninterrupted.accumulation_step() != 0 ||
      resumed.accumulation_step() != 0 ||
      disk_resumed.accumulation_step() != 0 ||
      scalar(uninterrupted.parameter("weight")) !=
          scalar(resumed.parameter("weight")) ||
      scalar(uninterrupted.parameter("weight")) !=
          scalar(disk_resumed.parameter("weight")) ||
      std::fabs(scalar(uninterrupted.parameter("weight")) - (0.6F / 7.0F)) >
          1.0e-7F) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}