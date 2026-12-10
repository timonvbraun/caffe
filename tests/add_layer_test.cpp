#include "caffe/layer.hpp"

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

int main() {
  auto backend = std::shared_ptr<caffe::Backend>(caffe::make_cpu_backend());
  caffe::ExecutionContext context(backend, {caffe::DeviceType::kCpu, 0});
  caffe::AddLayer add;

  caffe::Blob left = caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {2, 2});
  caffe::Blob right = caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {2, 2});
  auto* left_data = static_cast<float*>(left.mutable_cpu_data());
  auto* right_data = static_cast<float*>(right.mutable_cpu_data());
  for (int index = 0; index < 4; ++index) {
    left_data[index] = static_cast<float>(index + 1);
    right_data[index] = static_cast<float>(index) * 0.5F;
  }

  caffe::Blob output = add.forward(context, left, right);
  if (output.dtype() != caffe::DType::kFloat32 ||
      output.shape() != std::vector<std::int64_t>({2, 2}) ||
      output.device() != caffe::Device{caffe::DeviceType::kCpu, 0}) {
    return EXIT_FAILURE;
  }
  const auto* output_data = static_cast<const float*>(output.cpu_data());
  const float expected[] = {1.0F, 2.5F, 4.0F, 5.5F};
  for (int index = 0; index < 4; ++index) {
    if (output_data[index] != expected[index]) {
      return EXIT_FAILURE;
    }
  }

  try {
    caffe::Blob wrong_shape =
        caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {4});
    (void)add.forward(context, left, wrong_shape);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  try {
    caffe::Blob wrong_dtype =
        caffe::Blob::allocate_cpu(caffe::DType::kInt32, {2, 2});
    (void)add.forward(context, left, wrong_dtype);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  try {
    caffe::Blob strided = left.slice({0, 1}, {2, 1});
    (void)add.forward(context, strided, strided);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  return EXIT_SUCCESS;
}
