#include "caffe/layer.hpp"

#include <cmath>
#include <cstdlib>
#include <memory>
#include <vector>

int main() {
  auto backend = std::shared_ptr<caffe::Backend>(caffe::make_cpu_backend());
  caffe::ExecutionContext context(backend, {caffe::DeviceType::kCpu, 0});

  caffe::Blob prediction =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {2, 2});
  caffe::Blob target =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {2, 2});
  auto* prediction_data =
      static_cast<float*>(prediction.mutable_cpu_data());
  auto* target_data = static_cast<float*>(target.mutable_cpu_data());
  const float prediction_values[] = {1.0F, 2.0F, 4.0F, -1.0F};
  const float target_values[] = {0.0F, 2.0F, 1.0F, 1.0F};
  for (int index = 0; index < 4; ++index) {
    prediction_data[index] = prediction_values[index];
    target_data[index] = target_values[index];
  }

  caffe::Blob loss =
      caffe::MeanSquaredErrorLayer().forward(context, prediction, target);
  if (loss.dtype() != caffe::DType::kFloat32 || !loss.shape().empty() ||
      loss.device() != caffe::Device{caffe::DeviceType::kCpu, 0}) {
    return EXIT_FAILURE;
  }
  const float value = static_cast<const float*>(loss.cpu_data())[0];
  if (std::fabs(value - 3.5F) > 1.0e-6F) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
