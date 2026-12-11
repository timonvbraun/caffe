#include "caffe/layer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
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

std::pair<Blob, Blob> AddLayer::backward(
    const Blob& output_gradient) const {
  if (output_gradient.dtype() != DType::kFloat32 ||
      !output_gradient.is_contiguous()) {
    throw std::invalid_argument(
        "Add backward v1 requires a contiguous FP32 gradient");
  }
  return {output_gradient, output_gradient};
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

Blob LinearLayer::forward(const ExecutionContext& context, const Blob& input,
                          const Blob& weight, const Blob& bias) const {
  if (input.dtype() != DType::kFloat32 || weight.dtype() != DType::kFloat32 ||
      bias.dtype() != DType::kFloat32) {
    throw std::invalid_argument("Linear v1 requires FP32 inputs");
  }
  if (input.shape().empty() || weight.shape().size() != 2 ||
      input.shape().back() != weight.shape()[1] ||
      bias.shape() != std::vector<std::int64_t>{weight.shape()[0]}) {
    throw std::invalid_argument(
        "Linear input, weight, and bias shapes are incompatible");
  }
  if (!input.is_contiguous() || !weight.is_contiguous() ||
      !bias.is_contiguous()) {
    throw std::invalid_argument("Linear inputs must be contiguous");
  }
  if (input.device() != context.device() || weight.device() != context.device() ||
      bias.device() != context.device()) {
    throw std::invalid_argument("Linear inputs must be on the execution device");
  }

  std::vector<std::int64_t> output_shape = input.shape();
  output_shape.back() = weight.shape()[0];
  Blob output = Blob::allocate(context.backend(), context.device(),
                               DType::kFloat32, output_shape);
  const KernelRequest request{"Linear", 1, DType::kFloat32,
                              {input.shape(), weight.shape(), bias.shape()},
                              {output_shape}, context.device(),
                              ExecutionMode::kInference, true};
  context.execute(request, {&input, &weight, &bias}, {&output});
  return output;
}

std::pair<Blob, Blob> LinearLayer::backward(
    const ExecutionContext& context, const Blob& input, const Blob& weight,
    const Blob& output_gradient) const {
  if (input.dtype() != DType::kFloat32 || weight.dtype() != DType::kFloat32 ||
      output_gradient.dtype() != DType::kFloat32) {
    throw std::invalid_argument("Linear backward v1 requires FP32 inputs");
  }
  if (input.shape().empty() || weight.shape().size() != 2 ||
      input.shape().back() != weight.shape()[1]) {
    throw std::invalid_argument(
        "Linear backward input and weight shapes are incompatible");
  }
  std::vector<std::int64_t> expected_gradient_shape = input.shape();
  expected_gradient_shape.back() = weight.shape()[0];
  if (output_gradient.shape() != expected_gradient_shape) {
    throw std::invalid_argument(
        "Linear backward output gradient shape is incompatible");
  }
  if (!input.is_contiguous() || !weight.is_contiguous() ||
      !output_gradient.is_contiguous()) {
    throw std::invalid_argument("Linear backward inputs must be contiguous");
  }
  if (input.device() != context.device() || weight.device() != context.device() ||
      output_gradient.device() != context.device()) {
    throw std::invalid_argument(
        "Linear backward inputs must be on the execution device");
  }

  Blob input_gradient = Blob::allocate(context.backend(), context.device(),
                                       DType::kFloat32, input.shape());
  Blob weight_gradient = Blob::allocate(context.backend(), context.device(),
                                        DType::kFloat32, weight.shape());
  const KernelRequest request{"LinearBackward",
                              1,
                              DType::kFloat32,
                              {input.shape(), weight.shape(),
                               output_gradient.shape()},
                              {input.shape(), weight.shape()},
                              context.device(),
                              ExecutionMode::kTraining,
                              true};
  context.execute(request, {&input, &weight, &output_gradient},
                  {&input_gradient, &weight_gradient});
  return {std::move(input_gradient), std::move(weight_gradient)};
}

LinearGradients LinearLayer::backward(
    const ExecutionContext& context, const Blob& input, const Blob& weight,
    const Blob& bias, const Blob& output_gradient) const {
  if (input.dtype() != DType::kFloat32 || weight.dtype() != DType::kFloat32 ||
      bias.dtype() != DType::kFloat32 ||
      output_gradient.dtype() != DType::kFloat32) {
    throw std::invalid_argument("Linear backward v1 requires FP32 inputs");
  }
  if (input.shape().empty() || weight.shape().size() != 2 ||
      input.shape().back() != weight.shape()[1] ||
      bias.shape() != std::vector<std::int64_t>{weight.shape()[0]}) {
    throw std::invalid_argument(
        "Linear backward input, weight, and bias shapes are incompatible");
  }
  std::vector<std::int64_t> expected_gradient_shape = input.shape();
  expected_gradient_shape.back() = weight.shape()[0];
  if (output_gradient.shape() != expected_gradient_shape) {
    throw std::invalid_argument(
        "Linear backward output gradient shape is incompatible");
  }
  if (!input.is_contiguous() || !weight.is_contiguous() ||
      !bias.is_contiguous() || !output_gradient.is_contiguous()) {
    throw std::invalid_argument("Linear backward inputs must be contiguous");
  }
  if (input.device() != context.device() || weight.device() != context.device() ||
      bias.device() != context.device() ||
      output_gradient.device() != context.device()) {
    throw std::invalid_argument(
        "Linear backward inputs must be on the execution device");
  }

  LinearGradients gradients{
      Blob::allocate(context.backend(), context.device(), DType::kFloat32,
                     input.shape()),
      Blob::allocate(context.backend(), context.device(), DType::kFloat32,
                     weight.shape()),
      Blob::allocate(context.backend(), context.device(), DType::kFloat32,
                     bias.shape())};
  const KernelRequest request{"LinearBackward",
                              1,
                              DType::kFloat32,
                              {input.shape(), weight.shape(), bias.shape(),
                               output_gradient.shape()},
                              {input.shape(), weight.shape(), bias.shape()},
                              context.device(),
                              ExecutionMode::kTraining,
                              true};
  context.execute(request, {&input, &weight, &bias, &output_gradient},
                  {&gradients.input, &gradients.weight, &gradients.bias});
  return gradients;
}

Blob EmbeddingLayer::forward(const ExecutionContext& context,
                             const Blob& indices, const Blob& weight) const {
  if (indices.dtype() != DType::kInt64 || weight.dtype() != DType::kFloat32) {
    throw std::invalid_argument(
        "Embedding v1 requires I64 indices and FP32 weights");
  }
  if (weight.shape().size() != 2 || weight.shape()[0] == 0) {
    throw std::invalid_argument(
        "Embedding weight must have shape [vocabulary, width]");
  }
  if (!indices.is_contiguous() || !weight.is_contiguous()) {
    throw std::invalid_argument("Embedding inputs must be contiguous");
  }
  if (indices.device() != context.device() ||
      weight.device() != context.device()) {
    throw std::invalid_argument(
        "Embedding inputs must be on the execution device");
  }

  std::vector<std::int64_t> output_shape = indices.shape();
  output_shape.push_back(weight.shape()[1]);
  Blob output = Blob::allocate(context.backend(), context.device(),
                               DType::kFloat32, output_shape);
  const KernelRequest request{"Embedding",
                              1,
                              DType::kFloat32,
                              {indices.shape(), weight.shape()},
                              {output_shape},
                              context.device(),
                              ExecutionMode::kInference,
                              true};
  context.execute(request, {&indices, &weight}, {&output});
  return output;
}

Blob EmbeddingLayer::backward(const ExecutionContext& context,
                              const Blob& indices, const Blob& weight,
                              const Blob& output_gradient) const {
  if (indices.dtype() != DType::kInt64 || weight.dtype() != DType::kFloat32 ||
      output_gradient.dtype() != DType::kFloat32) {
    throw std::invalid_argument(
        "Embedding backward v1 requires I64 indices and FP32 values");
  }
  if (weight.shape().size() != 2 || weight.shape()[0] == 0) {
    throw std::invalid_argument(
        "Embedding backward weight must have shape [vocabulary, width]");
  }
  std::vector<std::int64_t> expected_gradient_shape = indices.shape();
  expected_gradient_shape.push_back(weight.shape()[1]);
  if (output_gradient.shape() != expected_gradient_shape) {
    throw std::invalid_argument(
        "Embedding backward output gradient shape is incompatible");
  }
  if (!indices.is_contiguous() || !weight.is_contiguous() ||
      !output_gradient.is_contiguous()) {
    throw std::invalid_argument("Embedding backward inputs must be contiguous");
  }
  if (indices.device() != context.device() ||
      weight.device() != context.device() ||
      output_gradient.device() != context.device()) {
    throw std::invalid_argument(
        "Embedding backward inputs must be on the execution device");
  }

  Blob weight_gradient = Blob::allocate(
      context.backend(), context.device(), DType::kFloat32, weight.shape());
  const KernelRequest request{"EmbeddingBackward",
                              1,
                              DType::kFloat32,
                              {indices.shape(), output_gradient.shape()},
                              {weight.shape()},
                              context.device(),
                              ExecutionMode::kTraining,
                              true};
  context.execute(request, {&indices, &output_gradient}, {&weight_gradient});
  return weight_gradient;
}

LayerNormLayer::LayerNormLayer(float epsilon) : epsilon_(epsilon) {
  if (!std::isfinite(epsilon_) || epsilon_ <= 0.0F) {
    throw std::invalid_argument("LayerNorm epsilon must be finite and positive");
  }
}

Blob LayerNormLayer::forward(const ExecutionContext& context, const Blob& input,
                             const Blob& scale, const Blob& bias) const {
  if (input.dtype() != DType::kFloat32 || scale.dtype() != DType::kFloat32 ||
      bias.dtype() != DType::kFloat32) {
    throw std::invalid_argument("LayerNorm v1 requires FP32 inputs");
  }
  if (input.shape().empty() || input.shape().back() == 0 ||
      scale.shape() != std::vector<std::int64_t>{input.shape().back()} ||
      bias.shape() != scale.shape()) {
    throw std::invalid_argument(
        "LayerNorm input, scale, and bias shapes are incompatible");
  }
  if (!input.is_contiguous() || !scale.is_contiguous() ||
      !bias.is_contiguous()) {
    throw std::invalid_argument("LayerNorm inputs must be contiguous");
  }
  if (input.device() != context.device() || scale.device() != context.device() ||
      bias.device() != context.device()) {
    throw std::invalid_argument(
        "LayerNorm inputs must be on the execution device");
  }

  Blob output = Blob::allocate(context.backend(), context.device(),
                               DType::kFloat32, input.shape());
  KernelRequest request{"LayerNorm",
                        1,
                        DType::kFloat32,
                        {input.shape(), scale.shape(), bias.shape()},
                        {input.shape()},
                        context.device(),
                        ExecutionMode::kInference,
                        true};
  request.attributes.emplace("epsilon", epsilon_);
  context.execute(request, {&input, &scale, &bias}, {&output});
  return output;
}

LayerNormGradients LayerNormLayer::backward(
    const ExecutionContext& context, const Blob& input, const Blob& scale,
    const Blob& output_gradient) const {
  if (input.dtype() != DType::kFloat32 || scale.dtype() != DType::kFloat32 ||
      output_gradient.dtype() != DType::kFloat32) {
    throw std::invalid_argument("LayerNorm backward v1 requires FP32 inputs");
  }
  if (input.shape().empty() || input.shape().back() == 0 ||
      scale.shape() != std::vector<std::int64_t>{input.shape().back()} ||
      output_gradient.shape() != input.shape()) {
    throw std::invalid_argument(
        "LayerNorm backward input and gradient shapes are incompatible");
  }
  if (!input.is_contiguous() || !scale.is_contiguous() ||
      !output_gradient.is_contiguous()) {
    throw std::invalid_argument("LayerNorm backward inputs must be contiguous");
  }
  if (input.device() != context.device() || scale.device() != context.device() ||
      output_gradient.device() != context.device()) {
    throw std::invalid_argument(
        "LayerNorm backward inputs must be on the execution device");
  }

  LayerNormGradients gradients{
      Blob::allocate(context.backend(), context.device(), DType::kFloat32,
                     input.shape()),
      Blob::allocate(context.backend(), context.device(), DType::kFloat32,
                     scale.shape()),
      Blob::allocate(context.backend(), context.device(), DType::kFloat32,
                     scale.shape())};
  KernelRequest request{"LayerNormBackward",
                        1,
                        DType::kFloat32,
                        {input.shape(), scale.shape(), output_gradient.shape()},
                        {input.shape(), scale.shape(), scale.shape()},
                        context.device(),
                        ExecutionMode::kTraining,
                        true};
  request.attributes.emplace("epsilon", epsilon_);
  context.execute(request, {&input, &scale, &output_gradient},
                  {&gradients.input, &gradients.scale, &gradients.bias});
  return gradients;
}

Blob GeluLayer::forward(const ExecutionContext& context, const Blob& input) const {
  if (input.dtype() != DType::kFloat32 || !input.is_contiguous()) {
    throw std::invalid_argument("GELU v1 requires a contiguous FP32 input");
  }
  if (input.device() != context.device()) {
    throw std::invalid_argument("GELU input must be on the execution device");
  }

  Blob output = Blob::allocate(context.backend(), context.device(),
                               DType::kFloat32, input.shape());
  const KernelRequest request{"GELU", 1, DType::kFloat32, {input.shape()},
                              {input.shape()}, context.device(),
                              ExecutionMode::kInference, true};
  context.execute(request, {&input}, {&output});
  return output;
}

Blob GeluLayer::backward(const ExecutionContext& context, const Blob& input,
                         const Blob& output_gradient) const {
  if (input.dtype() != DType::kFloat32 ||
      output_gradient.dtype() != DType::kFloat32) {
    throw std::invalid_argument("GELU backward v1 requires FP32 inputs");
  }
  if (output_gradient.shape() != input.shape()) {
    throw std::invalid_argument(
        "GELU backward input and gradient shapes are incompatible");
  }
  if (!input.is_contiguous() || !output_gradient.is_contiguous()) {
    throw std::invalid_argument("GELU backward inputs must be contiguous");
  }
  if (input.device() != context.device() ||
      output_gradient.device() != context.device()) {
    throw std::invalid_argument(
        "GELU backward inputs must be on the execution device");
  }

  Blob input_gradient = Blob::allocate(context.backend(), context.device(),
                                       DType::kFloat32, input.shape());
  const KernelRequest request{"GELUBackward",
                              1,
                              DType::kFloat32,
                              {input.shape(), output_gradient.shape()},
                              {input.shape()},
                              context.device(),
                              ExecutionMode::kTraining,
                              true};
  context.execute(request, {&input, &output_gradient}, {&input_gradient});
  return input_gradient;
}

SplitHeadsLayer::SplitHeadsLayer(std::int64_t heads) : heads_(heads) {
  if (heads_ <= 0) {
    throw std::invalid_argument("SplitHeads head count must be positive");
  }
}

Blob SplitHeadsLayer::forward(const ExecutionContext& context,
                              const Blob& input) const {
  if (input.dtype() != DType::kFloat32) {
    throw std::invalid_argument("SplitHeads v1 requires an FP32 input");
  }
  if (input.shape().size() != 3 || input.shape()[2] == 0 ||
      input.shape()[2] % heads_ != 0) {
    throw std::invalid_argument(
        "SplitHeads input must be [batch, sequence, width] with divisible width");
  }
  if (!input.is_contiguous() || input.device() != context.device()) {
    throw std::invalid_argument(
        "SplitHeads input must be contiguous and on the execution device");
  }
  const std::vector<std::int64_t> output_shape{
      input.shape()[0], heads_, input.shape()[1], input.shape()[2] / heads_};
  Blob output = Blob::allocate(context.backend(), context.device(),
                               DType::kFloat32, output_shape);
  const KernelRequest request{"SplitHeads", 1, DType::kFloat32,
                              {input.shape()}, {output_shape}, context.device(),
                              ExecutionMode::kInference, true,
                              {{"heads", static_cast<double>(heads_)}}};
  context.execute(request, {&input}, {&output});
  return output;
}

Blob SplitHeadsLayer::backward(const ExecutionContext& context,
                               const Blob& output_gradient) const {
  if (output_gradient.dtype() != DType::kFloat32 ||
      output_gradient.shape().size() != 4 ||
      output_gradient.shape()[1] != heads_) {
    throw std::invalid_argument(
        "SplitHeads backward gradient has an incompatible dtype or shape");
  }
  if (!output_gradient.is_contiguous() ||
      output_gradient.device() != context.device()) {
    throw std::invalid_argument(
        "SplitHeads backward gradient must be contiguous and on the execution device");
  }
  if (output_gradient.shape()[3] >
      std::numeric_limits<std::int64_t>::max() / heads_) {
    throw std::overflow_error("SplitHeads backward width overflows int64");
  }
  const std::vector<std::int64_t> input_shape{
      output_gradient.shape()[0], output_gradient.shape()[2],
      output_gradient.shape()[1] * output_gradient.shape()[3]};
  Blob input_gradient = Blob::allocate(context.backend(), context.device(),
                                       DType::kFloat32, input_shape);
  const KernelRequest request{"SplitHeadsBackward", 1, DType::kFloat32,
                              {output_gradient.shape()}, {input_shape},
                              context.device(), ExecutionMode::kTraining, true,
                              {{"heads", static_cast<double>(heads_)}}};
  context.execute(request, {&output_gradient}, {&input_gradient});
  return input_gradient;
}

Blob MergeHeadsLayer::forward(const ExecutionContext& context,
                              const Blob& input) const {
  if (input.dtype() != DType::kFloat32 || input.shape().size() != 4 ||
      input.shape()[1] <= 0 || input.shape()[3] <= 0) {
    throw std::invalid_argument(
        "MergeHeads input must be FP32 [batch, heads, sequence, head_width]");
  }
  if (!input.is_contiguous() || input.device() != context.device()) {
    throw std::invalid_argument(
        "MergeHeads input must be contiguous and on the execution device");
  }
  if (input.shape()[3] >
      std::numeric_limits<std::int64_t>::max() / input.shape()[1]) {
    throw std::overflow_error("MergeHeads width overflows int64");
  }
  const std::vector<std::int64_t> output_shape{
      input.shape()[0], input.shape()[2], input.shape()[1] * input.shape()[3]};
  Blob output = Blob::allocate(context.backend(), context.device(),
                               DType::kFloat32, output_shape);
  const KernelRequest request{"MergeHeads", 1, DType::kFloat32,
                              {input.shape()}, {output_shape}, context.device(),
                              ExecutionMode::kInference, true};
  context.execute(request, {&input}, {&output});
  return output;
}

Blob MergeHeadsLayer::backward(const ExecutionContext& context,
                               const Blob& input,
                               const Blob& output_gradient) const {
  if (input.dtype() != DType::kFloat32 || input.shape().size() != 4 ||
      input.shape()[1] <= 0 || input.shape()[3] <= 0 ||
      output_gradient.dtype() != DType::kFloat32) {
    throw std::invalid_argument(
        "MergeHeads backward inputs have an incompatible dtype or shape");
  }
  if (input.shape()[3] >
      std::numeric_limits<std::int64_t>::max() / input.shape()[1]) {
    throw std::overflow_error("MergeHeads backward width overflows int64");
  }
  const std::vector<std::int64_t> expected_gradient_shape{
      input.shape()[0], input.shape()[2], input.shape()[1] * input.shape()[3]};
  if (output_gradient.shape() != expected_gradient_shape ||
      !input.is_contiguous() || !output_gradient.is_contiguous() ||
      input.device() != context.device() ||
      output_gradient.device() != context.device()) {
    throw std::invalid_argument(
        "MergeHeads backward inputs must match and be contiguous on the execution device");
  }
  Blob input_gradient = Blob::allocate(context.backend(), context.device(),
                                       DType::kFloat32, input.shape());
  const KernelRequest request{"MergeHeadsBackward", 1, DType::kFloat32,
                              {output_gradient.shape()}, {input.shape()},
                              context.device(), ExecutionMode::kTraining, true};
  context.execute(request, {&output_gradient}, {&input_gradient});
  return input_gradient;
}

Blob CausalSelfAttentionLayer::forward(const ExecutionContext& context,
                                       const Blob& query, const Blob& key,
                                       const Blob& value) const {
  if (query.dtype() != DType::kFloat32 || key.dtype() != DType::kFloat32 ||
      value.dtype() != DType::kFloat32) {
    throw std::invalid_argument(
        "CausalSelfAttention v1 requires FP32 inputs");
  }
  if (query.shape().size() != 4 || query.shape() != key.shape() ||
      query.shape() != value.shape() || query.shape()[0] <= 0 ||
      query.shape()[1] <= 0 || query.shape()[2] <= 0 ||
      query.shape()[3] <= 0) {
    throw std::invalid_argument(
        "CausalSelfAttention inputs must have matching nonempty [batch, heads, sequence, width] shapes");
  }
  if (!query.is_contiguous() || !key.is_contiguous() ||
      !value.is_contiguous()) {
    throw std::invalid_argument(
        "CausalSelfAttention inputs must be contiguous");
  }
  if (query.device() != context.device() || key.device() != context.device() ||
      value.device() != context.device()) {
    throw std::invalid_argument(
        "CausalSelfAttention inputs must be on the execution device");
  }

  Blob output = Blob::allocate(context.backend(), context.device(),
                               DType::kFloat32, query.shape());
  const KernelRequest request{"CausalSelfAttention",
                              1,
                              DType::kFloat32,
                              {query.shape(), key.shape(), value.shape()},
                              {query.shape()},
                              context.device(),
                              ExecutionMode::kInference,
                              true};
  context.execute(request, {&query, &key, &value}, {&output});
  return output;
}

CausalSelfAttentionGradients CausalSelfAttentionLayer::backward(
    const ExecutionContext& context, const Blob& query, const Blob& key,
    const Blob& value, const Blob& output_gradient) const {
  if (query.dtype() != DType::kFloat32 || key.dtype() != DType::kFloat32 ||
      value.dtype() != DType::kFloat32 ||
      output_gradient.dtype() != DType::kFloat32) {
    throw std::invalid_argument(
        "CausalSelfAttention backward v1 requires FP32 inputs");
  }
  if (query.shape().size() != 4 || query.shape() != key.shape() ||
      query.shape() != value.shape() ||
      query.shape() != output_gradient.shape() || query.shape()[0] <= 0 ||
      query.shape()[1] <= 0 || query.shape()[2] <= 0 ||
      query.shape()[3] <= 0) {
    throw std::invalid_argument(
        "CausalSelfAttention backward inputs must have matching nonempty [batch, heads, sequence, width] shapes");
  }
  if (!query.is_contiguous() || !key.is_contiguous() ||
      !value.is_contiguous() || !output_gradient.is_contiguous()) {
    throw std::invalid_argument(
        "CausalSelfAttention backward inputs must be contiguous");
  }
  if (query.device() != context.device() || key.device() != context.device() ||
      value.device() != context.device() ||
      output_gradient.device() != context.device()) {
    throw std::invalid_argument(
        "CausalSelfAttention backward inputs must be on the execution device");
  }

  CausalSelfAttentionGradients gradients{
      Blob::allocate(context.backend(), context.device(), DType::kFloat32,
                     query.shape()),
      Blob::allocate(context.backend(), context.device(), DType::kFloat32,
                     key.shape()),
      Blob::allocate(context.backend(), context.device(), DType::kFloat32,
                     value.shape())};
  const KernelRequest request{
      "CausalSelfAttentionBackward",
      1,
      DType::kFloat32,
      {query.shape(), key.shape(), value.shape(), output_gradient.shape()},
      {query.shape(), key.shape(), value.shape()},
      context.device(),
      ExecutionMode::kTraining,
      true};
  context.execute(request, {&query, &key, &value, &output_gradient},
                  {&gradients.query, &gradients.key, &gradients.value});
  return gradients;
}

Blob CrossEntropyLossLayer::forward(const ExecutionContext& context,
                                    const Blob& logits,
                                    const Blob& targets) const {
  if (logits.dtype() != DType::kFloat32 || targets.dtype() != DType::kInt64) {
    throw std::invalid_argument(
        "CrossEntropyLoss v1 requires FP32 logits and I64 targets");
  }
  if (logits.shape().empty() || logits.shape().back() <= 0) {
    throw std::invalid_argument(
        "CrossEntropyLoss logits must have a nonempty class dimension");
  }
  std::vector<std::int64_t> expected_targets = logits.shape();
  expected_targets.pop_back();
  if (targets.shape() != expected_targets || targets.element_count() == 0) {
    throw std::invalid_argument(
        "CrossEntropyLoss targets must match the logits row shape");
  }
  if (!logits.is_contiguous() || !targets.is_contiguous()) {
    throw std::invalid_argument("CrossEntropyLoss inputs must be contiguous");
  }
  if (logits.device() != context.device() ||
      targets.device() != context.device()) {
    throw std::invalid_argument(
        "CrossEntropyLoss inputs must be on the execution device");
  }

  Blob loss = Blob::allocate(context.backend(), context.device(),
                             DType::kFloat32, {});
  const KernelRequest request{"CrossEntropyLoss",
                              1,
                              DType::kFloat32,
                              {logits.shape(), targets.shape()},
                              {{}},
                              context.device(),
                              ExecutionMode::kInference,
                              true};
  context.execute(request, {&logits, &targets}, {&loss});
  return loss;
}

Blob CrossEntropyLossLayer::backward(const ExecutionContext& context,
                                     const Blob& logits, const Blob& targets,
                                     const Blob& loss_gradient) const {
  if (logits.dtype() != DType::kFloat32 || targets.dtype() != DType::kInt64 ||
      loss_gradient.dtype() != DType::kFloat32) {
    throw std::invalid_argument(
        "CrossEntropyLoss backward v1 requires FP32 logits and gradient and I64 targets");
  }
  if (logits.shape().empty() || logits.shape().back() <= 0) {
    throw std::invalid_argument(
        "CrossEntropyLoss backward logits must have a nonempty class dimension");
  }
  std::vector<std::int64_t> expected_targets = logits.shape();
  expected_targets.pop_back();
  if (targets.shape() != expected_targets || targets.element_count() == 0 ||
      !loss_gradient.shape().empty()) {
    throw std::invalid_argument(
        "CrossEntropyLoss backward requires matching targets and a scalar gradient");
  }
  if (!logits.is_contiguous() || !targets.is_contiguous() ||
      !loss_gradient.is_contiguous()) {
    throw std::invalid_argument(
        "CrossEntropyLoss backward inputs must be contiguous");
  }
  if (logits.device() != context.device() ||
      targets.device() != context.device() ||
      loss_gradient.device() != context.device()) {
    throw std::invalid_argument(
        "CrossEntropyLoss backward inputs must be on the execution device");
  }

  Blob logits_gradient = Blob::allocate(
      context.backend(), context.device(), DType::kFloat32, logits.shape());
  const KernelRequest request{"CrossEntropyLossBackward",
                              1,
                              DType::kFloat32,
                              {logits.shape(), targets.shape(),
                               loss_gradient.shape()},
                              {logits.shape()},
                              context.device(),
                              ExecutionMode::kTraining,
                              true};
  context.execute(request, {&logits, &targets, &loss_gradient},
                  {&logits_gradient});
  return logits_gradient;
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

std::pair<Blob, Blob> MeanSquaredErrorLayer::backward(
    const ExecutionContext& context, const Blob& prediction, const Blob& target,
    const Blob& loss_gradient) const {
  if (prediction.dtype() != DType::kFloat32 ||
      target.dtype() != DType::kFloat32 ||
      loss_gradient.dtype() != DType::kFloat32) {
    throw std::invalid_argument("MeanSquaredError backward v1 requires FP32 inputs");
  }
  if (prediction.shape() != target.shape() ||
      prediction.element_count() == 0 || !loss_gradient.shape().empty()) {
    throw std::invalid_argument(
        "MeanSquaredError backward requires matching nonempty inputs and a scalar gradient");
  }
  if (!prediction.is_contiguous() || !target.is_contiguous() ||
      !loss_gradient.is_contiguous()) {
    throw std::invalid_argument(
        "MeanSquaredError backward inputs must be contiguous");
  }
  if (prediction.device() != context.device() ||
      target.device() != context.device() ||
      loss_gradient.device() != context.device()) {
    throw std::invalid_argument(
        "MeanSquaredError backward inputs must be on the execution device");
  }

  Blob prediction_gradient = Blob::allocate(
      context.backend(), context.device(), DType::kFloat32, prediction.shape());
  Blob target_gradient = Blob::allocate(
      context.backend(), context.device(), DType::kFloat32, target.shape());
  const KernelRequest request{
      "MeanSquaredErrorBackward",
      1,
      DType::kFloat32,
      {prediction.shape(), target.shape(), loss_gradient.shape()},
      {prediction.shape(), target.shape()},
      context.device(),
      ExecutionMode::kTraining,
      true};
  context.execute(request, {&prediction, &target, &loss_gradient},
                  {&prediction_gradient, &target_gradient});
  return {std::move(prediction_gradient), std::move(target_gradient)};
}

}  // namespace caffe
