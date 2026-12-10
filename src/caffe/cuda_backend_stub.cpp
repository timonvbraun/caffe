#include "caffe/backend.hpp"

#include <memory>

namespace caffe {
namespace {

class UnavailableCudaBackend final : public Backend {
 public:
  BackendCapabilities capabilities() const override {
    return {"cuda", false, {}};
  }
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend() {
  return std::make_unique<UnavailableCudaBackend>();
}

}  // namespace caffe
