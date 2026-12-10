#include "caffe/layer.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace caffe {

ExecutionContext::ExecutionContext(std::shared_ptr<Backend> backend, Device device)
    : backend_(std::move(backend)), device_(device) {
  if (!backend_) {
    throw std::invalid_argument("Execution context requires a backend");
  }
  const BackendCapabilities capabilities = backend_->capabilities();
  if (!capabilities.available ||
      std::find(capabilities.devices.begin(), capabilities.devices.end(),
                device_) == capabilities.devices.end()) {
    throw std::invalid_argument("Execution device is not available on backend");
  }
}

void ExecutionContext::execute(const KernelRequest& request,
                               const std::vector<const Blob*>& inputs,
                               const std::vector<Blob*>& outputs) const {
  if (request.device != device_) {
    throw std::invalid_argument("Kernel request device does not match context");
  }
  std::unique_ptr<PreparedKernel> kernel = backend_->prepare(request);
  if (!kernel) {
    throw std::logic_error("Backend returned a null prepared kernel");
  }
  if (kernel->workspace_size() != 0) {
    throw std::runtime_error("Kernel workspace allocation is not implemented");
  }
  kernel->execute(inputs, outputs, nullptr);
}

Blob AddLayer::forward(const ExecutionContext& context, const Blob& left,
                       const Blob& right) const {
  if (left.dtype() != DType::kFloat32 || right.dtype() != DType::kFloat32) {
    throw std::invalid_argument("Add v1 requires FP32 inputs");
  }
  if (left.shape() != right.shape()) {
    throw std::invalid_argument("Add inputs must have matching shapes");
  }
  if (!left.is_contiguous() || !right.is_contiguous()) {
    throw std::invalid_argument("Add inputs must be contiguous");
  }
  if (left.device() != context.device() || right.device() != context.device()) {
    throw std::invalid_argument("Add inputs must be on the execution device");
  }

  Blob output = Blob::allocate(context.backend(), context.device(),
                               DType::kFloat32, left.shape());
  const KernelRequest request{"Add", 1, DType::kFloat32,
                              {left.shape(), right.shape()}, {left.shape()},
                              context.device(), ExecutionMode::kInference, true};
  context.execute(request, {&left, &right}, {&output});
  return output;
}

Blob LinearLayer::forward(const ExecutionContext& context, const Blob& input,
                          const Blob& weight) const {
  if (input.dtype() != DType::kFloat32 || weight.dtype() != DType::kFloat32) {
    throw std::invalid_argument("Linear v1 requires FP32 inputs");
  }
  if (input.shape().empty() || weight.shape().size() != 2 ||
      input.shape().back() != weight.shape()[1]) {
    throw std::invalid_argument("Linear input and weight shapes are incompatible");
  }
  if (!input.is_contiguous() || !weight.is_contiguous()) {
    throw std::invalid_argument("Linear inputs must be contiguous");
  }
  if (input.device() != context.device() || weight.device() != context.device()) {
    throw std::invalid_argument("Linear inputs must be on the execution device");
  }

  std::vector<std::int64_t> output_shape = input.shape();
  output_shape.back() = weight.shape()[0];
  Blob output = Blob::allocate(context.backend(), context.device(),
                               DType::kFloat32, output_shape);
  const KernelRequest request{"Linear", 1, DType::kFloat32,
                              {input.shape(), weight.shape()}, {output_shape},
                              context.device(), ExecutionMode::kInference, true};
  context.execute(request, {&input, &weight}, {&output});
  return output;
}

Blob MeanSquaredErrorLayer::forward(const ExecutionContext& context,
                                    const Blob& prediction,
                                    const Blob& target) const {
  if (prediction.dtype() != DType::kFloat32 ||
      target.dtype() != DType::kFloat32) {
    throw std::invalid_argument("MeanSquaredError v1 requires FP32 inputs");
  }
  if (prediction.shape() != target.shape() ||
      prediction.element_count() == 0) {
    throw std::invalid_argument(
        "MeanSquaredError inputs must have matching nonempty shapes");
  }
  if (!prediction.is_contiguous() || !target.is_contiguous()) {
    throw std::invalid_argument("MeanSquaredError inputs must be contiguous");
  }
  if (prediction.device() != context.device() ||
      target.device() != context.device()) {
    throw std::invalid_argument(
        "MeanSquaredError inputs must be on the execution device");
  }

  Blob output = Blob::allocate(context.backend(), context.device(),
                               DType::kFloat32, {});
  const KernelRequest request{"MeanSquaredError",
                              1,
                              DType::kFloat32,
                              {prediction.shape(), target.shape()},
                              {{}},
                              context.device(),
                              ExecutionMode::kInference,
                              true};
  context.execute(request, {&prediction, &target}, {&output});
  return output;
}

}  // namespace caffe
