#include "caffe/solver.hpp"

#include <cmath>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

static_assert(!std::is_copy_constructible_v<caffe::AdamW>);
static_assert(!std::is_copy_assignable_v<caffe::AdamW>);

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

bool matches(const caffe::Blob& blob, const std::vector<float>& expected) {
  caffe::Blob host =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, blob.shape());
  host.copy_from(blob);
  const auto* values = static_cast<const float*>(host.cpu_data());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    if (std::fabs(values[index] - expected[index]) > 1.0e-6F) {
      return false;
    }
  }
  return true;
}

bool matches_exactly(const caffe::Blob& left, const caffe::Blob& right) {
  if (left.dtype() != right.dtype() || left.shape() != right.shape()) {
    return false;
  }
  caffe::Blob left_host =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, left.shape());
  caffe::Blob right_host =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, right.shape());
  left_host.copy_from(left);
  right_host.copy_from(right);
  if (left_host.byte_size() == 0) {
    return true;
  }
  return std::memcmp(left_host.cpu_data(), right_host.cpu_data(),
                     static_cast<std::size_t>(left_host.byte_size())) == 0;
}

bool rejects_adamw_attributes(caffe::Backend& backend, caffe::Device device,
                              const char* name, double value) {
  caffe::KernelRequest request{
      "AdamW",
      1,
      caffe::DType::kFloat32,
      {{2}},
      {{2}, {2}, {2}},
      device,
      caffe::ExecutionMode::kTraining,
      true,
      {{"learning_rate", 0.1},
       {"beta1", 0.9},
       {"beta2", 0.99},
       {"epsilon", 1.0e-8},
       {"weight_decay", 0.01},
       {"step", 1.0}}};
  request.attributes[name] = value;
  try {
    (void)backend.prepare(request);
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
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
  const double rounds_to_one = std::nextafter(1.0, 0.0);
  if (!rejects_adamw_attributes(*backend, device, "learning_rate",
                                std::numeric_limits<double>::denorm_min()) ||
      !rejects_adamw_attributes(*backend, device, "epsilon",
                                std::numeric_limits<double>::denorm_min()) ||
      !rejects_adamw_attributes(*backend, device, "learning_rate",
                                std::numeric_limits<double>::max()) ||
      !rejects_adamw_attributes(*backend, device, "weight_decay",
                                std::numeric_limits<double>::max()) ||
      !rejects_adamw_attributes(*backend, device, "beta1", rounds_to_one) ||
      !rejects_adamw_attributes(*backend, device, "beta2", rounds_to_one)) {
    return EXIT_FAILURE;
  }

  caffe::Blob parameter = make_blob(backend, device, {2}, {1.0F, -2.0F});
  caffe::AdamW solver({0.1F, 0.9F, 0.99F, 1.0e-8F, 0.01F});

  solver.step(context, parameter,
              make_blob(backend, device, {2}, {0.5F, -0.25F}));
  if (solver.step_count() != 1 ||
      !matches(parameter, {0.899000002F, -1.898000004F})) {
    return EXIT_FAILURE;
  }

  solver.step(context, parameter,
              make_blob(backend, device, {2}, {0.25F, 0.5F}));
  if (solver.step_count() != 2 ||
      !matches(parameter, {0.804756224F, -1.932662725F})) {
    return EXIT_FAILURE;
  }

  const caffe::AdamWState checkpoint = solver.state();
  caffe::Blob resumed_parameter =
      caffe::Blob::allocate(backend, device, caffe::DType::kFloat32,
                            parameter.shape());
  resumed_parameter.copy_from(parameter);
  caffe::AdamW resumed_solver({0.1F, 0.9F, 0.99F, 1.0e-8F, 0.01F});
  resumed_solver.load_state(checkpoint);
  const caffe::Blob next_gradient =
      make_blob(backend, device, {2}, {-0.125F, 0.75F});
  solver.step(context, parameter, next_gradient);
  resumed_solver.step(context, resumed_parameter, next_gradient);
  if (solver.step_count() != 3 || resumed_solver.step_count() != 3 ||
      !matches_exactly(resumed_parameter, parameter)) {
    return EXIT_FAILURE;
  }

  caffe::Blob other_parameter =
      make_blob(backend, device, {2}, {1.0F, -2.0F});
  try {
    solver.step(context, other_parameter,
                make_blob(backend, device, {2}, {0.5F, -0.25F}));
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  if (solver.step_count() != 3 ||
      !matches(other_parameter, {1.0F, -2.0F})) {
    return EXIT_FAILURE;
  }

  caffe::Blob empty_parameter = make_blob(backend, device, {0}, {});
  caffe::AdamW empty_solver({0.1F, 0.9F, 0.99F, 1.0e-8F, 0.01F});
  empty_solver.step(context, empty_parameter,
                    make_blob(backend, device, {0}, {}));
  caffe::Blob other_empty_parameter = make_blob(backend, device, {0}, {});
  try {
    empty_solver.step(context, other_empty_parameter,
                      make_blob(backend, device, {0}, {}));
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  if (empty_solver.step_count() != 1) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
