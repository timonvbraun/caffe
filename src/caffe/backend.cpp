#include "caffe/backend.hpp"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace caffe {
namespace {

class CpuBackend final : public Backend {
 public:
  BackendCapabilities capabilities() const override {
    return {"cpu", true, {{DeviceType::kCpu, 0}}};
  }

  void* allocate(Device device, std::uint64_t byte_size) override {
    require_cpu(device);
    if (byte_size == 0) {
      return nullptr;
    }
    if (byte_size > std::numeric_limits<std::size_t>::max()) {
      throw std::overflow_error("CPU allocation exceeds address space");
    }
    return ::operator new(static_cast<std::size_t>(byte_size));
  }

  void deallocate(Device device, void* pointer) override {
    require_cpu(device);
    ::operator delete(pointer);
  }

  void copy(void* destination, Device destination_device, const void* source,
            Device source_device, std::uint64_t byte_size) override {
    require_cpu(destination_device);
    require_cpu(source_device);
    if (byte_size == 0) {
      return;
    }
    if (destination == nullptr || source == nullptr) {
      throw std::invalid_argument("CPU copy pointers must not be null");
    }
    if (byte_size > std::numeric_limits<std::size_t>::max()) {
      throw std::overflow_error("CPU copy exceeds address space");
    }
    std::memmove(destination, source, static_cast<std::size_t>(byte_size));
  }

  void synchronize(Device device) override { require_cpu(device); }

 private:
  static void require_cpu(Device device) {
    if (device != Device{DeviceType::kCpu, 0}) {
      throw std::invalid_argument("CPU backend requires device cpu:0");
    }
  }
};

}  // namespace

void BackendRegistry::register_backend(std::unique_ptr<Backend> backend) {
  if (!backend) {
    throw std::invalid_argument("Cannot register a null backend");
  }
  std::string name = backend->capabilities().name;
  if (name.empty()) {
    throw std::invalid_argument("Backend name must not be empty");
  }
  const auto [entry, inserted] =
      backends_.emplace(std::move(name), std::move(backend));
  if (!inserted) {
    throw std::invalid_argument("Backend is already registered: " + entry->first);
  }
}

Backend* BackendRegistry::find(std::string_view name) {
  const auto entry = backends_.find(name);
  return entry == backends_.end() ? nullptr : entry->second.get();
}

const Backend* BackendRegistry::find(std::string_view name) const {
  const auto entry = backends_.find(name);
  return entry == backends_.end() ? nullptr : entry->second.get();
}

Backend& BackendRegistry::require(std::string_view name) {
  Backend* backend = find(name);
  if (backend == nullptr) {
    throw std::out_of_range("Backend is not registered: " + std::string(name));
  }
  return *backend;
}

const Backend& BackendRegistry::require(std::string_view name) const {
  const Backend* backend = find(name);
  if (backend == nullptr) {
    throw std::out_of_range("Backend is not registered: " + std::string(name));
  }
  return *backend;
}

std::vector<std::string> BackendRegistry::names() const {
  std::vector<std::string> result;
  result.reserve(backends_.size());
  for (const auto& [name, backend] : backends_) {
    (void)backend;
    result.push_back(name);
  }
  return result;
}

std::unique_ptr<Backend> make_cpu_backend() {
  return std::make_unique<CpuBackend>();
}

}  // namespace caffe
