#include "caffe/layer.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

caffe::Blob make_f32_blob(const std::shared_ptr<caffe::Backend>& backend,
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

caffe::Blob make_i64_blob(const std::shared_ptr<caffe::Backend>& backend,
                          caffe::Device device,
                          const std::vector<std::int64_t>& shape,
                          const std::vector<std::int64_t>& values) {
  caffe::Blob host = caffe::Blob::allocate_cpu(caffe::DType::kInt64, shape);
  if (host.element_count() != values.size()) {
    throw std::invalid_argument("test values do not match shape");
  }
  auto* data = static_cast<std::int64_t*>(host.mutable_cpu_data());
  for (std::size_t index = 0; index < values.size(); ++index) {
    data[index] = values[index];
  }
  if (device.type == caffe::DeviceType::kCpu) {
    return host;
  }
  caffe::Blob result =
      caffe::Blob::allocate(backend, device, caffe::DType::kInt64, shape);
  result.copy_from(host);
  return result;
}

caffe::Blob make_zero_f32_blob(
    const std::shared_ptr<caffe::Backend>& backend, caffe::Device device,
    const std::vector<std::int64_t>& shape) {
  caffe::Blob host = caffe::Blob::allocate_cpu(caffe::DType::kFloat32, shape);
  auto* data = static_cast<float*>(host.mutable_cpu_data());
  for (std::uint64_t index = 0; index < host.element_count(); ++index) {
    data[index] = 0.0F;
  }
  if (device.type == caffe::DeviceType::kCpu) {
    return host;
  }
  caffe::Blob result =
      caffe::Blob::allocate(backend, device, caffe::DType::kFloat32, shape);
  result.copy_from(host);
  return result;
}

bool matches(const caffe::Blob& blob, const std::vector<float>& expected,
             float tolerance = 1.0e-6F) {
  if (blob.element_count() != expected.size()) {
    return false;
  }
  caffe::Blob host =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, blob.shape());
  host.copy_from(blob);
  const auto* values = static_cast<const float*>(host.cpu_data());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    if (!std::isfinite(values[index]) ||
        std::fabs(values[index] - expected[index]) > tolerance) {
      return false;
    }
  }
  return true;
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
  const caffe::Blob logits = make_f32_blob(
      backend, device, {2, 3}, {1.0F, 2.0F, 3.0F, 1000.0F, 1001.0F, 999.0F});
  const caffe::Blob targets = make_i64_blob(backend, device, {2}, {2, 0});

  const caffe::CrossEntropyLossLayer layer;
  const caffe::Blob loss = layer.forward(context, logits, targets);
  if (!loss.shape().empty() || loss.device() != device ||
      !matches(loss, {0.907605964F})) {
    return EXIT_FAILURE;
  }

  const caffe::Blob loss_gradient =
      make_f32_blob(backend, device, {}, {2.0F});
  const caffe::Blob logits_gradient =
      layer.backward(context, logits, targets, loss_gradient);
  if (logits_gradient.shape() != logits.shape() ||
      logits_gradient.device() != device ||
      !matches(logits_gradient,
               {0.090030573F, 0.244728471F, -0.334759044F,
                -0.755271529F, 0.665240956F, 0.090030573F})) {
    return EXIT_FAILURE;
  }

  const caffe::Blob extreme_logits = make_f32_blob(
      backend, device, {2, 2}, {0.0F, -3.0e38F, 0.0F, -3.0e38F});
  const caffe::Blob extreme_targets =
      make_i64_blob(backend, device, {2}, {1, 1});
  const caffe::Blob extreme_loss =
      layer.forward(context, extreme_logits, extreme_targets);
  caffe::Blob host_extreme_loss =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {});
  host_extreme_loss.copy_from(extreme_loss);
  const float extreme_value =
      static_cast<const float*>(host_extreme_loss.cpu_data())[0];
  if (!std::isfinite(extreme_value) ||
      std::fabs((extreme_value - 3.0e38F) / 3.0e38F) > 1.0e-6F) {
    return EXIT_FAILURE;
  }

  constexpr std::int64_t large_class_count = 33554432;
  const caffe::Blob large_logits =
      make_zero_f32_blob(backend, device, {1, large_class_count});
  const caffe::Blob large_target =
      make_i64_blob(backend, device, {1}, {0});
  const caffe::Blob large_loss =
      layer.forward(context, large_logits, large_target);
  caffe::Blob host_large_loss =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {});
  host_large_loss.copy_from(large_loss);
  const float large_value =
      static_cast<const float*>(host_large_loss.cpu_data())[0];
  if (!std::isfinite(large_value) ||
      std::fabs(large_value - std::log(static_cast<float>(large_class_count))) >
          1.0e-6F) {
    return EXIT_FAILURE;
  }

  for (const caffe::KernelRequest& request : {
           caffe::KernelRequest{"CrossEntropyLoss", 1, caffe::DType::kFloat32,
                                {{0, 3}, {0}}, {{}}, device,
                                caffe::ExecutionMode::kInference, true},
           caffe::KernelRequest{"CrossEntropyLossBackward", 1,
                                caffe::DType::kFloat32,
                                {{0, 3}, {0}, {}}, {{0, 3}}, device,
                                caffe::ExecutionMode::kTraining, true}}) {
    try {
      (void)backend->prepare(request);
      return EXIT_FAILURE;
    } catch (const std::invalid_argument&) {
    }
  }

  return EXIT_SUCCESS;
}
