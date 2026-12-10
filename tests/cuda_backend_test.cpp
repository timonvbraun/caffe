#include "caffe/backend.hpp"
#include "caffe/layer.hpp"

#include <array>
#include <cstdlib>
#include <stdexcept>
#include <vector>

int main() {
  caffe::BackendRegistry registry;
  registry.register_backend(caffe::make_cuda_backend());

  const caffe::BackendCapabilities capabilities =
      registry.require("cuda").capabilities();
  if (capabilities.name != "cuda" || !capabilities.available ||
      capabilities.devices.empty()) {
    return EXIT_FAILURE;
  }

  for (std::size_t index = 0; index < capabilities.devices.size(); ++index) {
    const caffe::Device expected{caffe::DeviceType::kCuda,
                                 static_cast<std::int32_t>(index)};
    if (capabilities.devices[index] != expected) {
      return EXIT_FAILURE;
    }
  }

  caffe::Backend& cuda = registry.require("cuda");
  const caffe::Device gpu = capabilities.devices.front();
  const caffe::Device cpu{caffe::DeviceType::kCpu, 0};
  const std::array<std::uint8_t, 4> source = {2, 7, 1, 8};
  std::array<std::uint8_t, 4> destination = {};
  void* first = cuda.allocate(gpu, source.size());
  void* second = cuda.allocate(gpu, source.size());
  cuda.copy(first, gpu, source.data(), cpu, source.size());
  cuda.copy(second, gpu, first, gpu, source.size());
  cuda.copy(destination.data(), cpu, second, gpu, destination.size());
  cuda.synchronize(gpu);
  cuda.deallocate(gpu, second);
  cuda.deallocate(gpu, first);
  if (destination != source || cuda.allocate(gpu, 0) != nullptr) {
    return EXIT_FAILURE;
  }
  cuda.copy(nullptr, gpu, nullptr, cpu, 0);

  auto blob_backend = std::shared_ptr<caffe::Backend>(caffe::make_cuda_backend());
  caffe::Blob device_blob = caffe::Blob::allocate(
      blob_backend, gpu, caffe::DType::kUInt8,
      {static_cast<std::int64_t>(source.size())});
  blob_backend->copy(device_blob.mutable_data(gpu), gpu, source.data(), cpu,
                     source.size());
  std::array<std::uint8_t, 4> blob_destination = {};
  blob_backend->copy(blob_destination.data(), cpu, device_blob.data(gpu), gpu,
                     blob_destination.size());
  if (blob_destination != source) {
    return EXIT_FAILURE;
  }

  caffe::Blob host_source = caffe::Blob::allocate_cpu(
      caffe::DType::kUInt8, {static_cast<std::int64_t>(source.size())});
  auto* host_source_data =
      static_cast<std::uint8_t*>(host_source.mutable_cpu_data());
  for (std::size_t index = 0; index < source.size(); ++index) {
    host_source_data[index] = source[index];
  }
  caffe::Blob copied_device_blob = caffe::Blob::allocate(
      blob_backend, gpu, caffe::DType::kUInt8,
      {static_cast<std::int64_t>(source.size())});
  copied_device_blob.copy_from(host_source);
  copied_device_blob.copy_from(copied_device_blob);
  caffe::Blob overlapping_device_owner = caffe::Blob::allocate(
      blob_backend, gpu, caffe::DType::kUInt8, {8});
  caffe::Blob overlapping_device_source =
      overlapping_device_owner.slice({0}, {6});
  caffe::Blob overlapping_device_destination =
      overlapping_device_owner.slice({2}, {6});
  try {
    overlapping_device_destination.copy_from(overlapping_device_source);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  caffe::Blob host_destination = caffe::Blob::allocate_cpu(
      caffe::DType::kUInt8, {static_cast<std::int64_t>(source.size())});
  host_destination.copy_from(copied_device_blob);
  const auto* host_destination_data =
      static_cast<const std::uint8_t*>(host_destination.cpu_data());
  for (std::size_t index = 0; index < source.size(); ++index) {
    if (host_destination_data[index] != source[index]) {
      return EXIT_FAILURE;
    }
  }

  caffe::Blob host_left =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {4});
  caffe::Blob host_right =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {4});
  auto* host_left_data = static_cast<float*>(host_left.mutable_cpu_data());
  auto* host_right_data = static_cast<float*>(host_right.mutable_cpu_data());
  for (int index = 0; index < 4; ++index) {
    host_left_data[index] = static_cast<float>(index + 1);
    host_right_data[index] = static_cast<float>(index) * 0.5F;
  }
  caffe::Blob device_left = caffe::Blob::allocate(
      blob_backend, gpu, caffe::DType::kFloat32, {4});
  caffe::Blob device_right = caffe::Blob::allocate(
      blob_backend, gpu, caffe::DType::kFloat32, {4});
  device_left.copy_from(host_left);
  device_right.copy_from(host_right);
  caffe::ExecutionContext context(blob_backend, gpu);
  caffe::Blob device_sum =
      caffe::AddLayer().forward(context, device_left, device_right);
  caffe::Blob host_sum =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {4});
  host_sum.copy_from(device_sum);
  const auto* sum = static_cast<const float*>(host_sum.cpu_data());
  const float expected_sum[] = {1.0F, 2.5F, 4.0F, 5.5F};
  for (int index = 0; index < 4; ++index) {
    if (sum[index] != expected_sum[index]) {
      return EXIT_FAILURE;
    }
  }

  try {
    const caffe::Device invalid_gpu{caffe::DeviceType::kCuda, -1};
    cuda.copy(nullptr, invalid_gpu, nullptr, cpu, 0);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)cuda.allocate(cpu, 1);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  return EXIT_SUCCESS;
}
