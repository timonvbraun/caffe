#include "caffe/solver.hpp"

#include <cmath>
#include <cstdlib>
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
  if (blob.element_count() != 1) {
    throw std::invalid_argument("test expected one element");
  }
  caffe::Blob host =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, blob.shape());
  host.copy_from(blob);
  return *static_cast<const float*>(host.cpu_data());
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
  caffe::Blob weight = make_blob(backend, device, {1, 1}, {0.0F});
  caffe::Solver solver(
      caffe::Net({"linear_regression",
                  {"x", "weight", "target"},
                  {{"project", "Linear", {"x", "weight"}, {"prediction"}},
                   {"loss", "MeanSquaredError", {"prediction", "target"},
                    {"loss"}}},
                  {"loss"}}),
      context, {{"weight", weight}},
      {"loss", {0.1F, 0.9F, 0.999F, 1.0e-8F, 0.0F}});
  const std::map<std::string, caffe::Blob> batch{
      {"x", make_blob(backend, device, {4, 1}, {-2.0F, -1.0F, 1.0F, 2.0F})},
      {"target",
       make_blob(backend, device, {4, 1}, {-6.0F, -3.0F, 3.0F, 6.0F})}};

  float first_loss = 0.0F;
  float final_loss = 0.0F;
  for (int iteration = 0; iteration < 200; ++iteration) {
    const float loss = scalar(solver.step(batch));
    if (iteration == 0) {
      first_loss = loss;
      if (std::fabs(scalar(solver.parameter("weight")) - 0.1F) > 1.0e-5F) {
        return EXIT_FAILURE;
      }
    }
    final_loss = loss;
  }

  if (std::fabs(first_loss - 22.5F) > 1.0e-5F || final_loss >= 2.0e-8F ||
      std::fabs(scalar(solver.parameter("weight")) - 3.0F) > 1.0e-4F ||
      solver.iteration() != 200 ||
      !solver.parameter("weight").shares_storage_with(weight)) {
    return EXIT_FAILURE;
  }

  caffe::Blob first_weight = make_blob(backend, device, {1, 1}, {0.5F});
  caffe::Blob second_weight = make_blob(backend, device, {1, 1}, {0.5F});
  caffe::Solver multi_parameter_solver(
      caffe::Net({"two_layer_regression",
                  {"x", "first_weight", "second_weight", "target"},
                  {{"first_project", "Linear", {"x", "first_weight"},
                    {"hidden"}},
                   {"second_project", "Linear", {"hidden", "second_weight"},
                    {"prediction"}},
                   {"loss", "MeanSquaredError", {"prediction", "target"},
                    {"loss"}}},
                  {"loss"}}),
      context,
      {{"first_weight", first_weight}, {"second_weight", second_weight}},
      {"loss", {0.05F, 0.9F, 0.999F, 1.0e-8F, 0.0F}});

  const float multi_initial_loss = scalar(multi_parameter_solver.step(batch));
  for (int iteration = 1; iteration < 200; ++iteration) {
    final_loss = scalar(multi_parameter_solver.step(batch));
  }
  if (std::fabs(multi_initial_loss - 18.90625F) > 1.0e-5F ||
      final_loss >= 1.0e-6F || multi_parameter_solver.iteration() != 200 ||
      !multi_parameter_solver.parameter("first_weight")
           .shares_storage_with(first_weight) ||
      !multi_parameter_solver.parameter("second_weight")
           .shares_storage_with(second_weight) ||
      std::fabs(scalar(multi_parameter_solver.parameter("first_weight")) -
                0.5F) < 1.0e-3F ||
      std::fabs(scalar(multi_parameter_solver.parameter("second_weight")) -
                0.5F) < 1.0e-3F) {
    return EXIT_FAILURE;
  }

  caffe::Blob checkpoint_weight =
      make_blob(backend, device, {1, 1}, {0.0F});
  caffe::Solver checkpoint_solver(
      caffe::Net({"checkpoint_regression",
                  {"x", "weight", "target"},
                  {{"project", "Linear", {"x", "weight"}, {"prediction"}},
                   {"loss", "MeanSquaredError", {"prediction", "target"},
                    {"loss"}}},
                  {"loss"}}),
      context, {{"weight", checkpoint_weight}},
      {"loss", {0.1F, 0.9F, 0.999F, 1.0e-8F, 0.0F}});
  for (int iteration = 0; iteration < 5; ++iteration) {
    (void)checkpoint_solver.step(batch);
  }
  const caffe::SolverState checkpoint = checkpoint_solver.state();

  caffe::SolverState malformed_checkpoint = checkpoint;
  malformed_checkpoint.parameters.at("weight").optimizer.shape = {2};
  malformed_checkpoint.parameters.at("weight").optimizer.first_moment.resize(2);
  malformed_checkpoint.parameters.at("weight").optimizer.second_moment.resize(2);
  caffe::Blob malformed_weight = make_blob(backend, device, {1, 1}, {99.0F});
  caffe::Solver malformed_solver(
      caffe::Net({"malformed_checkpoint_regression",
                  {"x", "weight", "target"},
                  {{"project", "Linear", {"x", "weight"}, {"prediction"}},
                   {"loss", "MeanSquaredError", {"prediction", "target"},
                    {"loss"}}},
                  {"loss"}}),
      context, {{"weight", malformed_weight}},
      {"loss", {0.1F, 0.9F, 0.999F, 1.0e-8F, 0.0F}});
  try {
    malformed_solver.load_state(malformed_checkpoint);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  if (malformed_solver.iteration() != 0 ||
      scalar(malformed_solver.parameter("weight")) != 99.0F) {
    return EXIT_FAILURE;
  }

  caffe::Blob incompatible_weight =
      make_blob(backend, device, {1, 1}, {99.0F});
  caffe::Solver incompatible_solver(
      caffe::Net({"incompatible_checkpoint_regression",
                  {"x", "weight", "target"},
                  {{"project", "Linear", {"x", "weight"}, {"prediction"}},
                   {"loss", "MeanSquaredError", {"prediction", "target"},
                    {"loss"}}},
                  {"loss"}}),
      context, {{"weight", incompatible_weight}},
      {"loss", {0.2F, 0.9F, 0.999F, 1.0e-8F, 0.0F}});
  try {
    incompatible_solver.load_state(checkpoint);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  if (incompatible_solver.iteration() != 0 ||
      scalar(incompatible_solver.parameter("weight")) != 99.0F) {
    return EXIT_FAILURE;
  }

  caffe::Blob resumed_weight = make_blob(backend, device, {1, 1}, {99.0F});
  caffe::Solver resumed_solver(
      caffe::Net({"resumed_regression",
                  {"x", "weight", "target"},
                  {{"project", "Linear", {"x", "weight"}, {"prediction"}},
                   {"loss", "MeanSquaredError", {"prediction", "target"},
                    {"loss"}}},
                  {"loss"}}),
      context, {{"weight", resumed_weight}},
      {"loss", {0.1F, 0.9F, 0.999F, 1.0e-8F, 0.0F}});
  resumed_solver.load_state(checkpoint);
  if (resumed_solver.iteration() != 5 ||
      scalar(resumed_solver.parameter("weight")) !=
          scalar(checkpoint_solver.parameter("weight")) ||
      !resumed_solver.parameter("weight").shares_storage_with(resumed_weight)) {
    return EXIT_FAILURE;
  }

  const float uninterrupted_loss = scalar(checkpoint_solver.step(batch));
  const float resumed_loss = scalar(resumed_solver.step(batch));
  if (resumed_loss != uninterrupted_loss || resumed_solver.iteration() != 6 ||
      scalar(resumed_solver.parameter("weight")) !=
          scalar(checkpoint_solver.parameter("weight"))) {
    return EXIT_FAILURE;
  }

  caffe::Blob clipped_weight = make_blob(backend, device, {1, 1}, {0.0F});
  caffe::Solver clipped_solver(
      caffe::Net({"clipped_regression",
                  {"x", "weight", "target"},
                  {{"project", "Linear", {"x", "weight"}, {"prediction"}},
                   {"loss", "MeanSquaredError", {"prediction", "target"},
                    {"loss"}}},
                  {"loss"}}),
      context, {{"weight", clipped_weight}},
      {"loss", {0.1F, 0.0F, 0.0F, 1.0F, 0.0F}, 2.0F});
  const std::map<std::string, caffe::Blob> clipping_batch{
      {"x", make_blob(backend, device, {1, 1}, {1.0F})},
      {"target", make_blob(backend, device, {1, 1}, {10.0F})}};
  (void)clipped_solver.step(clipping_batch);
  if (std::fabs(scalar(clipped_solver.parameter("weight")) -
                (2.0F / 3.0F * 0.1F)) > 1.0e-6F) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
