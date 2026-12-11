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
  caffe::Solver solver(
      caffe::Net({"evaluation_regression",
                  {"x", "weight", "target"},
                  {{"project", "Linear", {"x", "weight"}, {"prediction"}},
                   {"loss", "MeanSquaredError", {"prediction", "target"},
                    {"loss"}}},
                  {"loss"}}),
      context, {{"weight", make_blob(backend, device, {1, 1}, {2.0F})}},
      {"loss", {0.1F, 0.9F, 0.999F, 1.0e-8F, 0.0F}});
  const std::map<std::string, caffe::Blob> batch{
      {"x", make_blob(backend, device, {2, 1}, {1.0F, 2.0F})},
      {"target", make_blob(backend, device, {2, 1}, {3.0F, 6.0F})}};

  const caffe::SolverState before = solver.state();
  const float loss = scalar(solver.evaluate(batch));
  const caffe::SolverState after = solver.state();
  if (!std::isfinite(loss) || std::fabs(loss - 2.5F) > 1.0e-6F ||
      after.iteration != before.iteration ||
      after.accumulation_step != before.accumulation_step ||
      after.accumulated_gradients != before.accumulated_gradients ||
      after.parameters.at("weight").values !=
          before.parameters.at("weight").values ||
      after.parameters.at("weight").optimizer.step_count !=
          before.parameters.at("weight").optimizer.step_count) {
    return EXIT_FAILURE;
  }

  std::map<std::string, caffe::Blob> invalid_batch = batch;
  invalid_batch.emplace("weight", make_blob(backend, device, {1, 1}, {9.0F}));
  try {
    (void)solver.evaluate(invalid_batch);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  return EXIT_SUCCESS;
}
