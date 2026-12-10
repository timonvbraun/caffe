#include "caffe/blob.hpp"

#include "caffe/backend.hpp"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>

namespace caffe {

struct Blob::Storage {
  Storage(std::shared_ptr<Backend> storage_backend, Device storage_device,
          std::uint64_t byte_size)
      : backend(std::move(storage_backend)), device(storage_device) {
    pointer = backend->allocate(device, byte_size);
  }

  ~Storage() {
    try {
      backend->deallocate(device, pointer);
    } catch (...) {
    }
  }

  std::shared_ptr<Backend> backend;
  Device device;
  void* pointer = nullptr;
};

Blob Blob::allocate(std::shared_ptr<Backend> backend, Device device, DType dtype,
                    std::vector<std::int64_t> shape) {
  if (!backend) {
    throw std::invalid_argument("Blob allocation requires a backend");
  }
  Blob result(dtype, std::move(shape));
  result.storage_ =
      std::make_shared<Storage>(std::move(backend), device, result.byte_size_);
  result.device_ = device;
  return result;
}

Blob Blob::allocate_cpu(DType dtype, std::vector<std::int64_t> shape) {
  return allocate(std::shared_ptr<Backend>(make_cpu_backend()),
                  {DeviceType::kCpu, 0}, dtype, std::move(shape));
}

void* Blob::mutable_data(Device device) {
  return const_cast<void*>(static_cast<const Blob&>(*this).data(device));
}

const void* Blob::data(Device device) const {
  if (!storage_) {
    throw std::logic_error("Blob has no storage");
  }
  if (device != device_) {
    throw std::invalid_argument("Blob data requested for the wrong device");
  }
  if (byte_size_ == 0) {
    return nullptr;
  }
  const auto* bytes = static_cast<const std::byte*>(storage_->pointer);
  return bytes + storage_byte_offset();
}

void* Blob::mutable_cpu_data() {
  return mutable_data({DeviceType::kCpu, 0});
}

const void* Blob::cpu_data() const {
  return data({DeviceType::kCpu, 0});
}

void Blob::copy_from(const Blob& source) {
  if (dtype_ != source.dtype_ || shape_ != source.shape_) {
    throw std::invalid_argument(
        "Blob copy requires matching dtype and shape");
  }
  if (!is_contiguous() || !source.is_contiguous()) {
    throw std::invalid_argument("Blob copy requires contiguous storage");
  }
  if (!storage_) {
    throw std::logic_error("Destination Blob has no storage");
  }
  if (source.storage_ && storage_ == source.storage_) {
    if (storage_offset_ == source.storage_offset_) {
      return;
    }
    const std::uint64_t offset_distance =
        storage_offset_ > source.storage_offset_
            ? storage_offset_ - source.storage_offset_
            : source.storage_offset_ - storage_offset_;
    if (offset_distance < element_count_) {
      throw std::invalid_argument("Blob copy storage ranges overlap");
    }
  }
  void* destination_data = mutable_data(device_);
  const void* source_data = source.data(source.device_);
  Backend* transfer_backend = storage_->backend.get();
  if (device_.type == DeviceType::kCpu &&
      source.device_.type != DeviceType::kCpu) {
    transfer_backend = source.storage_->backend.get();
  }
  transfer_backend->copy(destination_data, device_, source_data,
                         source.device_, byte_size_);
}

}  // namespace caffe
