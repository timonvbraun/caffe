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

}  // namespace caffe
