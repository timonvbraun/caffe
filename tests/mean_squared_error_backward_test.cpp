#include "caffe/layer.hpp"

#include <cmath>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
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
  caffe::Blob result = caffe::Blob::allocate(
      backend, device, caffe::DType::kFloat32, shape);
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

bool rejects_prepared_kernel_aliases(
    const std::shared_ptr<caffe::Backend>& backend, caffe::Device device) {
  const caffe::KernelRequest request{
      "MeanSquaredErrorBackward", 1, caffe::DType::kFloat32, {{}, {}, {}},
      {{}, {}}, device, caffe::ExecutionMode::kTraining, true};
  std::unique_ptr<caffe::PreparedKernel> kernel = backend->prepare(request);
  std::vector<caffe::Blob> blobs;
  for (float value : {1.0F, 2.0F, 0.5F, 0.0F, 0.0F}) {
    blobs.push_back(make_blob(backend, device, {}, {value}));
  }

  for (std::size_t output_index = 0; output_index < 2; ++output_index) {
    for (std::size_t input_index = 0; input_index < 3; ++input_index) {
      const std::vector<const caffe::Blob*> inputs = {
          &blobs[0], &blobs[1], &blobs[2]};
      std::vector<caffe::Blob*> outputs = {&blobs[3], &blobs[4]};
      outputs[output_index] = &blobs[input_index];
      try {
        kernel->execute(inputs, outputs, nullptr);
        return false;
      } catch (const std::invalid_argument&) {
      }
    }
  }

  try {
    kernel->execute({&blobs[0], &blobs[1], &blobs[2]},
                    {&blobs[3], &blobs[3]}, nullptr);
    return false;
  } catch (const std::invalid_argument&) {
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
  const caffe::Blob prediction = make_blob(
      backend, device, {2, 2}, {1.0F, 2.0F, 4.0F, -1.0F});
  const caffe::Blob target = make_blob(
      backend, device, {2, 2}, {0.0F, 2.0F, 1.0F, 1.0F});
  const caffe::Blob loss_gradient = make_blob(backend, device, {}, {0.5F});

  const auto gradients = caffe::MeanSquaredErrorLayer().backward(
      context, prediction, target, loss_gradient);
  if (gradients.first.shape() != prediction.shape() ||
      gradients.second.shape() != target.shape() ||
      gradients.first.device() != device || gradients.second.device() != device ||
      !matches(gradients.first, {0.25F, 0.0F, 0.75F, -0.5F}) ||
      !matches(gradients.second, {-0.25F, 0.0F, -0.75F, 0.5F})) {
    return EXIT_FAILURE;
  }
  if (!rejects_prepared_kernel_aliases(backend, device)) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
