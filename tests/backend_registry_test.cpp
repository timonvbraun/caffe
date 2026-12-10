#include "caffe/backend.hpp"

#include <array>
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

  void* allocate(caffe::Device, std::uint64_t) override {
    throw std::runtime_error("unavailable");
  }
  void deallocate(caffe::Device, void*) override {
    throw std::runtime_error("unavailable");
  }
  void copy(void*, caffe::Device, const void*, caffe::Device,
            std::uint64_t) override {
    throw std::runtime_error("unavailable");
  }
  void synchronize(caffe::Device) override {
    throw std::runtime_error("unavailable");
  }
  std::unique_ptr<caffe::PreparedKernel> prepare(
      const caffe::KernelRequest&) override {
    throw std::runtime_error("unavailable");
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

  caffe::Backend& cpu_backend = registry.require("cpu");
  const caffe::Device cpu_device{caffe::DeviceType::kCpu, 0};
  const std::array<std::uint8_t, 4> source = {3, 1, 4, 1};
  std::array<std::uint8_t, 4> destination = {};
  void* cpu_buffer = cpu_backend.allocate(cpu_device, source.size());
  cpu_backend.copy(cpu_buffer, cpu_device, source.data(), cpu_device,
                   source.size());
  cpu_backend.copy(destination.data(), cpu_device, cpu_buffer, cpu_device,
                   destination.size());
  cpu_backend.synchronize(cpu_device);
  cpu_backend.deallocate(cpu_device, cpu_buffer);
  if (destination != source) {
    return EXIT_FAILURE;
  }
  if (cpu_backend.allocate(cpu_device, 0) != nullptr) {
    return EXIT_FAILURE;
  }
  cpu_backend.copy(nullptr, cpu_device, nullptr, cpu_device, 0);

  try {
    (void)cpu_backend.allocate({caffe::DeviceType::kCpu, 1}, 1);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  try {
    cpu_backend.copy(destination.data(), cpu_device, source.data(),
                     {caffe::DeviceType::kCuda, 0}, source.size());
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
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
