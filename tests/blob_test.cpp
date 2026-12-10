#include "caffe/blob.hpp"
#include "caffe/backend.hpp"

#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

int main() {
  std::weak_ptr<caffe::Backend> retained_backend;
  {
    auto backend = std::shared_ptr<caffe::Backend>(caffe::make_cpu_backend());
    retained_backend = backend;
    caffe::Blob backend_blob = caffe::Blob::allocate(
        backend, {caffe::DeviceType::kCpu, 0}, caffe::DType::kUInt8, {4});
    backend.reset();
    if (retained_backend.expired() ||
        backend_blob.device() != caffe::Device{caffe::DeviceType::kCpu, 0}) {
      return EXIT_FAILURE;
    }
    auto* data = static_cast<std::uint8_t*>(
        backend_blob.mutable_data({caffe::DeviceType::kCpu, 0}));
    data[0] = 19;
    if (*static_cast<const std::uint8_t*>(
            backend_blob.data({caffe::DeviceType::kCpu, 0})) != 19) {
      return EXIT_FAILURE;
    }
    try {
      (void)backend_blob.data({caffe::DeviceType::kCuda, 0});
      return EXIT_FAILURE;
    } catch (const std::invalid_argument&) {
    }
  }
  if (!retained_backend.expired()) {
    return EXIT_FAILURE;
  }

  const caffe::Blob cpu_blob = caffe::Blob::allocate_cpu(
      caffe::DType::kFloat32, {2});
  if (cpu_blob.device().type != caffe::DeviceType::kCpu ||
      cpu_blob.device().ordinal != 0) {
    return EXIT_FAILURE;
  }
  const caffe::Blob cpu_slice = cpu_blob.slice({1}, {1});
  if (cpu_slice.device() != cpu_blob.device()) {
    return EXIT_FAILURE;
  }

  const caffe::Blob surviving_slice = [] {
    caffe::Blob owner = caffe::Blob::allocate_cpu(
        caffe::DType::kUInt8, {2, 3});
    auto* owner_data = static_cast<std::uint8_t*>(owner.mutable_cpu_data());
    owner_data[1] = 7;

    caffe::Blob slice = owner.slice({0, 1}, {2, 2});
    auto* slice_data = static_cast<std::uint8_t*>(slice.mutable_cpu_data());
    if (slice_data[0] != 7) {
      throw std::runtime_error("CPU slice does not alias its parent");
    }
    slice_data[0] = 11;
    if (owner_data[1] != 11) {
      throw std::runtime_error("CPU parent does not alias its slice");
    }
    return slice;
  }();
  if (*static_cast<const std::uint8_t*>(surviving_slice.cpu_data()) != 11) {
    return EXIT_FAILURE;
  }

  caffe::Blob copy_source =
      caffe::Blob::allocate_cpu(caffe::DType::kUInt8, {4});
  auto* copy_source_data =
      static_cast<std::uint8_t*>(copy_source.mutable_cpu_data());
  copy_source_data[0] = 3;
  copy_source_data[1] = 1;
  copy_source_data[2] = 4;
  copy_source_data[3] = 1;
  caffe::Blob copy_destination =
      caffe::Blob::allocate_cpu(caffe::DType::kUInt8, {4});
  copy_destination.copy_from(copy_source);
  const auto* copy_destination_data =
      static_cast<const std::uint8_t*>(copy_destination.cpu_data());
  if (copy_destination_data[0] != 3 || copy_destination_data[1] != 1 ||
      copy_destination_data[2] != 4 || copy_destination_data[3] != 1) {
    return EXIT_FAILURE;
  }
  copy_destination.copy_from(copy_destination);
  if (copy_destination_data[0] != 3 || copy_destination_data[1] != 1 ||
      copy_destination_data[2] != 4 || copy_destination_data[3] != 1) {
    return EXIT_FAILURE;
  }
  caffe::Blob overlapping_owner =
      caffe::Blob::allocate_cpu(caffe::DType::kUInt8, {8});
  caffe::Blob overlapping_source = overlapping_owner.slice({0}, {6});
  caffe::Blob overlapping_destination = overlapping_owner.slice({2}, {6});
  try {
    overlapping_destination.copy_from(overlapping_source);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  for (const caffe::Blob& incompatible :
       {caffe::Blob::allocate_cpu(caffe::DType::kUInt8, {2, 2}),
        caffe::Blob::allocate_cpu(caffe::DType::kInt32, {4})}) {
    try {
      copy_destination.copy_from(incompatible);
      return EXIT_FAILURE;
    } catch (const std::invalid_argument&) {
    }
  }
  const caffe::Blob strided_owner =
      caffe::Blob::allocate_cpu(caffe::DType::kUInt8, {2, 3});
  const caffe::Blob strided_source = strided_owner.slice({0, 1}, {2, 2});
  caffe::Blob strided_destination =
      caffe::Blob::allocate_cpu(caffe::DType::kUInt8, {2, 2});
  try {
    strided_destination.copy_from(strided_source);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  const caffe::Blob allocated = caffe::Blob::allocate_cpu(
      caffe::DType::kUInt8, {2, 3});
  caffe::Blob empty_boundary = allocated.slice({2, 3}, {0, 0});
  if (empty_boundary.cpu_data() != nullptr ||
      empty_boundary.mutable_cpu_data() != nullptr) {
    return EXIT_FAILURE;
  }

  const caffe::Blob blob(caffe::DType::kFloat32, {2, 3, 4});
  try {
    (void)blob.cpu_data();
    return EXIT_FAILURE;
  } catch (const std::logic_error&) {
  }

  if (blob.dtype() != caffe::DType::kFloat32) {
    return EXIT_FAILURE;
  }
  if (blob.shape() != std::vector<std::int64_t>({2, 3, 4})) {
    return EXIT_FAILURE;
  }
  if (blob.element_count() != 24 || blob.byte_size() != 96) {
    return EXIT_FAILURE;
  }
  if (blob.strides() != std::vector<std::uint64_t>({12, 4, 1})) {
    return EXIT_FAILURE;
  }
  if (blob.offset({1, 2, 3}) != 23) {
    return EXIT_FAILURE;
  }
  if (!blob.is_contiguous() || blob.storage_offset() != 0) {
    return EXIT_FAILURE;
  }

  const caffe::Blob slice = blob.slice({0, 1, 0}, {2, 2, 4});
  if (slice.shape() != std::vector<std::int64_t>({2, 2, 4}) ||
      slice.strides() != std::vector<std::uint64_t>({12, 4, 1}) ||
      slice.element_count() != 16 || slice.byte_size() != 64 ||
      slice.storage_offset() != 4 || slice.offset({1, 1, 3}) != 23 ||
      slice.is_contiguous()) {
    return EXIT_FAILURE;
  }

  const caffe::Blob contiguous_slice =
      blob.slice({1, 1, 0}, {1, 2, 4});
  if (!contiguous_slice.is_contiguous() ||
      contiguous_slice.storage_offset() != 16 ||
      contiguous_slice.offset({0, 1, 3}) != 23) {
    return EXIT_FAILURE;
  }

  const caffe::Blob nested = slice.slice({1, 0, 1}, {1, 2, 3});
  if (nested.storage_offset() != 17 || nested.offset({0, 1, 2}) != 23) {
    return EXIT_FAILURE;
  }

  try {
    (void)blob.slice({0, 2, 0}, {2, 2, 4});
    return EXIT_FAILURE;
  } catch (const std::out_of_range&) {
  }

  try {
    (void)blob.slice({0, 0}, {1, 1});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)blob.slice({0, 0, 0}, {1, -1, 1});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)blob.offset({1, 2});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)blob.offset({1, 3, 0});
    return EXIT_FAILURE;
  } catch (const std::out_of_range&) {
  }

  try {
    (void)blob.offset({-1, 0, 0});
    return EXIT_FAILURE;
  } catch (const std::out_of_range&) {
  }

  const caffe::Blob zero_after_overflowing_extents(
      caffe::DType::kFloat32,
      {std::numeric_limits<std::int64_t>::max(), 3, 0});
  if (zero_after_overflowing_extents.element_count() != 0 ||
      zero_after_overflowing_extents.byte_size() != 0) {
    return EXIT_FAILURE;
  }

  const std::vector<std::pair<caffe::DType, std::uint64_t>> widths = {
      {caffe::DType::kFloat16, 2},
      {caffe::DType::kBFloat16, 2},
      {caffe::DType::kInt32, 4},
      {caffe::DType::kInt64, 8},
      {caffe::DType::kUInt8, 1},
      {caffe::DType::kFloat64, 8},
  };
  for (const auto& [dtype, width] : widths) {
    if (caffe::Blob(dtype, {3}).byte_size() != 3 * width) {
      return EXIT_FAILURE;
    }
  }

  try {
    const caffe::Blob invalid(caffe::DType::kFloat32, {2, -1});
    (void)invalid;
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    const caffe::Blob too_large(
        caffe::DType::kFloat32,
        {std::numeric_limits<std::int64_t>::max(), 3});
    (void)too_large;
    return EXIT_FAILURE;
  } catch (const std::overflow_error&) {
  }

  try {
    const caffe::Blob bytes_too_large(
        caffe::DType::kFloat32,
        {std::numeric_limits<std::int64_t>::max()});
    (void)bytes_too_large;
    return EXIT_FAILURE;
  } catch (const std::overflow_error&) {
  }

  return EXIT_SUCCESS;
}
