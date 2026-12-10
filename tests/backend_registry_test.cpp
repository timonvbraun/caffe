#include "caffe/backend.hpp"

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

class UnavailableBackend final : public caffe::Backend {
 public:
  explicit UnavailableBackend(std::string name) : name_(std::move(name)) {}

  caffe::BackendCapabilities capabilities() const override {
    return {name_, false, {}};
  }

 private:
  std::string name_;
};

}  // namespace

int main() {
  caffe::BackendRegistry registry;
  registry.register_backend(caffe::make_cpu_backend());
  registry.register_backend(std::make_unique<UnavailableBackend>("vulkan"));

  if (registry.names() != std::vector<std::string>({"cpu", "vulkan"})) {
    return EXIT_FAILURE;
  }

  const caffe::BackendCapabilities cpu = registry.require("cpu").capabilities();
  if (cpu.name != "cpu" || !cpu.available ||
      cpu.devices != std::vector<caffe::Device>({{caffe::DeviceType::kCpu, 0}})) {
    return EXIT_FAILURE;
  }

  const caffe::BackendCapabilities vulkan =
      registry.require("vulkan").capabilities();
  if (vulkan.name != "vulkan" || vulkan.available || !vulkan.devices.empty()) {
    return EXIT_FAILURE;
  }

  if (registry.find("metal") != nullptr) {
    return EXIT_FAILURE;
  }

  const caffe::BackendRegistry& const_registry = registry;
  if (const_registry.find("cpu") == nullptr ||
      const_registry.require("cpu").capabilities().name != "cpu") {
    return EXIT_FAILURE;
  }

  try {
    (void)registry.require("metal");
    return EXIT_FAILURE;
  } catch (const std::out_of_range&) {
  }

  try {
    registry.register_backend(caffe::make_cpu_backend());
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    registry.register_backend(nullptr);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    registry.register_backend(std::make_unique<UnavailableBackend>(""));
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  return EXIT_SUCCESS;
}
