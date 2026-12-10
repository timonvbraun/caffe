#include "caffe/backend.hpp"

#include <stdexcept>
#include <utility>

namespace caffe {
namespace {

class CpuBackend final : public Backend {
 public:
  BackendCapabilities capabilities() const override {
    return {"cpu", true, {{DeviceType::kCpu, 0}}};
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
