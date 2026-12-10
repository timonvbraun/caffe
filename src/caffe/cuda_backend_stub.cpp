#include "caffe/backend.hpp"

#include <memory>
#include <stdexcept>

namespace caffe {
namespace {

class UnavailableCudaBackend final : public Backend {
 public:
  BackendCapabilities capabilities() const override {
    return {"cuda", false, {}};
  }

  void* allocate(Device, std::uint64_t) override { return unavailable(); }
  void deallocate(Device, void*) override { unavailable(); }
  void copy(void*, Device, const void*, Device, std::uint64_t) override {
    unavailable();
  }
  void synchronize(Device) override { unavailable(); }
  std::unique_ptr<PreparedKernel> prepare(const KernelRequest&) override {
    return unavailable_kernel();
  }

 private:
  [[noreturn]] static void* unavailable() {
    throw std::runtime_error("CUDA backend was not built");
  }
  [[noreturn]] static std::unique_ptr<PreparedKernel> unavailable_kernel() {
    throw std::runtime_error("CUDA backend was not built");
  }
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend() {
  return std::make_unique<UnavailableCudaBackend>();
}

}  // namespace caffe
