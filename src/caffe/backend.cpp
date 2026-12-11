#include "caffe/backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace caffe {
namespace {

bool storage_ranges_overlap(const Blob& left, const Blob& right) {
  if (left.byte_size() == 0 || right.byte_size() == 0) {
    return false;
  }
  const auto left_address =
      reinterpret_cast<std::uintptr_t>(left.data(left.device()));
  const auto right_address =
      reinterpret_cast<std::uintptr_t>(right.data(right.device()));
  return left_address <= right_address
             ? right_address - left_address < left.byte_size()
             : left_address - right_address < right.byte_size();
}

bool has_negative_extent(const KernelRequest& request) {
  const auto shapes_have_negative_extent = [](const auto& shapes) {
    for (const auto& shape : shapes) {
      for (const std::int64_t extent : shape) {
        if (extent < 0) {
          return true;
        }
      }
    }
    return false;
  };
  return shapes_have_negative_extent(request.input_shapes) ||
         shapes_have_negative_extent(request.output_shapes);
}

class CpuAddKernel final : public PreparedKernel {
 public:
  explicit CpuAddKernel(KernelRequest request) : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    if (workspace != nullptr || inputs.size() != 2 || outputs.size() != 1 ||
        inputs[0] == nullptr || inputs[1] == nullptr || outputs[0] == nullptr) {
      throw std::invalid_argument("Add v1 received invalid execution arguments");
    }
    require_blob(*inputs[0], request_.input_shapes[0]);
    require_blob(*inputs[1], request_.input_shapes[1]);
    require_blob(*outputs[0], request_.output_shapes[0]);
    const auto* left = static_cast<const float*>(inputs[0]->cpu_data());
    const auto* right = static_cast<const float*>(inputs[1]->cpu_data());
    auto* output = static_cast<float*>(outputs[0]->mutable_cpu_data());
    for (std::uint64_t index = 0; index < outputs[0]->element_count(); ++index) {
      output[index] = left[index] + right[index];
    }
  }

 private:
  void require_blob(const Blob& blob,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != request_.dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument("Add v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

class CpuSplitHeadsKernel final : public PreparedKernel {
 public:
  explicit CpuSplitHeadsKernel(KernelRequest request, bool backward)
      : request_(std::move(request)), backward_(backward) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    if (workspace != nullptr || inputs.size() != 1 || outputs.size() != 1 ||
        inputs[0] == nullptr || outputs[0] == nullptr) {
      throw std::invalid_argument(
          "SplitHeads v1 received invalid execution arguments");
    }
    require_blob(*inputs[0], request_.input_shapes[0]);
    require_blob(*outputs[0], request_.output_shapes[0]);
    if (storage_ranges_overlap(*inputs[0], *outputs[0])) {
      throw std::invalid_argument("SplitHeads v1 input and output storage overlap");
    }
    const auto* input = static_cast<const float*>(inputs[0]->cpu_data());
    auto* output = static_cast<float*>(outputs[0]->mutable_cpu_data());
    const std::vector<std::int64_t>& split_shape =
        backward_ ? request_.input_shapes[0] : request_.output_shapes[0];
    const std::uint64_t heads = static_cast<std::uint64_t>(split_shape[1]);
    const std::uint64_t sequence = static_cast<std::uint64_t>(split_shape[2]);
    const std::uint64_t head_width = static_cast<std::uint64_t>(split_shape[3]);
    const std::uint64_t width = heads * head_width;
    const std::uint64_t count = outputs[0]->element_count();
    for (std::uint64_t destination = 0; destination < count; ++destination) {
      const std::uint64_t batch = destination / (sequence * width);
      const std::uint64_t within_batch = destination % (sequence * width);
      const std::uint64_t token = within_batch / width;
      const std::uint64_t feature = within_batch % width;
      const std::uint64_t head = feature / head_width;
      const std::uint64_t channel = feature % head_width;
      const std::uint64_t split_index =
          ((batch * heads + head) * sequence + token) * head_width + channel;
      if (backward_) {
        output[destination] = input[split_index];
      } else {
        output[split_index] = input[destination];
      }
    }
  }

 private:
  void require_blob(const Blob& blob,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != request_.dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument(
          "SplitHeads v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
  bool backward_;
};

class CpuLinearKernel final : public PreparedKernel {
 public:
  explicit CpuLinearKernel(KernelRequest request)
      : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    const bool biased = inputs.size() == 3;
    if (workspace != nullptr || (!biased && inputs.size() != 2) ||
        outputs.size() != 1 || inputs[0] == nullptr || inputs[1] == nullptr ||
        (biased && inputs[2] == nullptr) || outputs[0] == nullptr) {
      throw std::invalid_argument("Linear v1 received invalid execution arguments");
    }
    for (std::size_t index = 0; index < inputs.size(); ++index) {
      require_blob(*inputs[index], request_.input_shapes[index]);
    }
    require_blob(*outputs[0], request_.output_shapes[0]);
    for (const Blob* input_blob : inputs) {
      if (storage_ranges_overlap(*input_blob, *outputs[0])) {
        throw std::invalid_argument("Linear v1 input and output storage overlap");
      }
    }
    const auto* input = static_cast<const float*>(inputs[0]->cpu_data());
    const auto* weight = static_cast<const float*>(inputs[1]->cpu_data());
    const auto* bias = biased
                           ? static_cast<const float*>(inputs[2]->cpu_data())
                           : nullptr;
    auto* output = static_cast<float*>(outputs[0]->mutable_cpu_data());
    const std::uint64_t input_features =
        static_cast<std::uint64_t>(request_.input_shapes[1][1]);
    const std::uint64_t output_features =
        static_cast<std::uint64_t>(request_.input_shapes[1][0]);
    const std::uint64_t rows = output_features == 0
                                   ? 0
                                   : outputs[0]->element_count() / output_features;
    for (std::uint64_t row = 0; row < rows; ++row) {
      for (std::uint64_t out = 0; out < output_features; ++out) {
        float sum = biased ? bias[out] : 0.0F;
        for (std::uint64_t in = 0; in < input_features; ++in) {
          sum += input[row * input_features + in] *
                 weight[out * input_features + in];
        }
        output[row * output_features + out] = sum;
      }
    }
  }

 private:
  void require_blob(const Blob& blob,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != request_.dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument("Linear v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

class CpuLinearBackwardKernel final : public PreparedKernel {
 public:
  explicit CpuLinearBackwardKernel(KernelRequest request)
      : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    const bool biased = inputs.size() == 4;
    if (workspace != nullptr || (!biased && inputs.size() != 3) ||
        outputs.size() != (biased ? 3U : 2U) || inputs[0] == nullptr ||
        inputs[1] == nullptr || inputs[2] == nullptr ||
        (biased && inputs[3] == nullptr) || outputs[0] == nullptr ||
        outputs[1] == nullptr || (biased && outputs[2] == nullptr)) {
      throw std::invalid_argument(
          "LinearBackward v1 received invalid execution arguments");
    }
    for (std::size_t index = 0; index < inputs.size(); ++index) {
      require_blob(*inputs[index], request_.input_shapes[index]);
    }
    for (std::size_t index = 0; index < outputs.size(); ++index) {
      require_blob(*outputs[index], request_.output_shapes[index]);
    }
    for (const Blob* input : inputs) {
      for (const Blob* output : outputs) {
        if (storage_ranges_overlap(*input, *output)) {
          throw std::invalid_argument(
              "LinearBackward v1 input and output storage overlap");
        }
      }
    }
    for (std::size_t index = 0; index < outputs.size(); ++index) {
      for (std::size_t previous = 0; previous < index; ++previous) {
        if (storage_ranges_overlap(*outputs[index], *outputs[previous])) {
          throw std::invalid_argument("LinearBackward v1 output storage overlaps");
        }
      }
    }

    const auto* input = static_cast<const float*>(inputs[0]->cpu_data());
    const auto* weight = static_cast<const float*>(inputs[1]->cpu_data());
    const auto* output_gradient = static_cast<const float*>(
        inputs[biased ? 3 : 2]->cpu_data());
    auto* input_gradient = static_cast<float*>(outputs[0]->mutable_cpu_data());
    auto* weight_gradient =
        static_cast<float*>(outputs[1]->mutable_cpu_data());
    auto* bias_gradient =
        biased ? static_cast<float*>(outputs[2]->mutable_cpu_data()) : nullptr;
    const std::uint64_t input_features =
        static_cast<std::uint64_t>(request_.input_shapes[1][1]);
    const std::uint64_t output_features =
        static_cast<std::uint64_t>(request_.input_shapes[1][0]);
    const std::uint64_t rows =
        output_features != 0
            ? inputs[biased ? 3 : 2]->element_count() / output_features
            : (input_features == 0
                   ? 0
                   : inputs[0]->element_count() / input_features);
    for (std::uint64_t row = 0; row < rows; ++row) {
      for (std::uint64_t in = 0; in < input_features; ++in) {
        float sum = 0.0F;
        for (std::uint64_t out = 0; out < output_features; ++out) {
          sum += output_gradient[row * output_features + out] *
                 weight[out * input_features + in];
        }
        input_gradient[row * input_features + in] = sum;
      }
    }
    for (std::uint64_t out = 0; out < output_features; ++out) {
      for (std::uint64_t in = 0; in < input_features; ++in) {
        float sum = 0.0F;
        for (std::uint64_t row = 0; row < rows; ++row) {
          sum += output_gradient[row * output_features + out] *
                 input[row * input_features + in];
        }
        weight_gradient[out * input_features + in] = sum;
      }
      if (biased) {
        float sum = 0.0F;
        for (std::uint64_t row = 0; row < rows; ++row) {
          sum += output_gradient[row * output_features + out];
        }
        bias_gradient[out] = sum;
      }
    }
  }

 private:
  void require_blob(const Blob& blob,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != request_.dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument(
          "LinearBackward v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

class CpuEmbeddingKernel final : public PreparedKernel {
 public:
  explicit CpuEmbeddingKernel(KernelRequest request)
      : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    if (workspace != nullptr || inputs.size() != 2 || outputs.size() != 1 ||
        inputs[0] == nullptr || inputs[1] == nullptr || outputs[0] == nullptr) {
      throw std::invalid_argument(
          "Embedding v1 received invalid execution arguments");
    }
    require_blob(*inputs[0], DType::kInt64, request_.input_shapes[0]);
    require_blob(*inputs[1], DType::kFloat32, request_.input_shapes[1]);
    require_blob(*outputs[0], DType::kFloat32, request_.output_shapes[0]);
    if (storage_ranges_overlap(*inputs[0], *outputs[0]) ||
        storage_ranges_overlap(*inputs[1], *outputs[0])) {
      throw std::invalid_argument("Embedding v1 input and output storage overlap");
    }

    const auto* indices =
        static_cast<const std::int64_t*>(inputs[0]->cpu_data());
    const auto* weight = static_cast<const float*>(inputs[1]->cpu_data());
    auto* output = static_cast<float*>(outputs[0]->mutable_cpu_data());
    const std::int64_t vocabulary = request_.input_shapes[1][0];
    const std::uint64_t width =
        static_cast<std::uint64_t>(request_.input_shapes[1][1]);
    for (std::uint64_t row = 0; row < inputs[0]->element_count(); ++row) {
      if (indices[row] < 0 || indices[row] >= vocabulary) {
        throw std::out_of_range("Embedding index is outside the vocabulary");
      }
      const std::uint64_t source =
          static_cast<std::uint64_t>(indices[row]) * width;
      for (std::uint64_t column = 0; column < width; ++column) {
        output[row * width + column] = weight[source + column];
      }
    }
  }

 private:
  void require_blob(const Blob& blob, DType dtype,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument(
          "Embedding v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

class CpuEmbeddingBackwardKernel final : public PreparedKernel {
 public:
  explicit CpuEmbeddingBackwardKernel(KernelRequest request)
      : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    if (workspace != nullptr || inputs.size() != 2 || outputs.size() != 1 ||
        inputs[0] == nullptr || inputs[1] == nullptr || outputs[0] == nullptr) {
      throw std::invalid_argument(
          "EmbeddingBackward v1 received invalid execution arguments");
    }
    require_blob(*inputs[0], DType::kInt64, request_.input_shapes[0]);
    require_blob(*inputs[1], DType::kFloat32, request_.input_shapes[1]);
    require_blob(*outputs[0], DType::kFloat32, request_.output_shapes[0]);
    if (storage_ranges_overlap(*inputs[0], *outputs[0]) ||
        storage_ranges_overlap(*inputs[1], *outputs[0])) {
      throw std::invalid_argument(
          "EmbeddingBackward v1 input and output storage overlap");
    }

    const auto* indices =
        static_cast<const std::int64_t*>(inputs[0]->cpu_data());
    const auto* output_gradient =
        static_cast<const float*>(inputs[1]->cpu_data());
    auto* weight_gradient =
        static_cast<float*>(outputs[0]->mutable_cpu_data());
    const std::int64_t vocabulary = request_.output_shapes[0][0];
    const std::uint64_t width =
        static_cast<std::uint64_t>(request_.output_shapes[0][1]);
    for (std::uint64_t row = 0; row < inputs[0]->element_count(); ++row) {
      if (indices[row] < 0 || indices[row] >= vocabulary) {
        throw std::out_of_range(
            "Embedding backward index is outside the vocabulary");
      }
    }
    for (std::int64_t token = 0; token < vocabulary; ++token) {
      for (std::uint64_t column = 0; column < width; ++column) {
        float sum = 0.0F;
        for (std::uint64_t row = 0; row < inputs[0]->element_count(); ++row) {
          if (indices[row] == token) {
            sum += output_gradient[row * width + column];
          }
        }
        weight_gradient[static_cast<std::uint64_t>(token) * width + column] = sum;
      }
    }
  }

 private:
  void require_blob(const Blob& blob, DType dtype,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument(
          "EmbeddingBackward v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

class CpuLayerNormKernel final : public PreparedKernel {
 public:
  explicit CpuLayerNormKernel(KernelRequest request)
      : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    if (workspace != nullptr || inputs.size() != 3 || outputs.size() != 1 ||
        inputs[0] == nullptr || inputs[1] == nullptr || inputs[2] == nullptr ||
        outputs[0] == nullptr) {
      throw std::invalid_argument(
          "LayerNorm v1 received invalid execution arguments");
    }
    for (std::size_t index = 0; index < inputs.size(); ++index) {
      require_blob(*inputs[index], request_.input_shapes[index]);
    }
    require_blob(*outputs[0], request_.output_shapes[0]);
    for (const Blob* input : inputs) {
      if (storage_ranges_overlap(*input, *outputs[0])) {
        throw std::invalid_argument(
            "LayerNorm v1 input and output storage overlap");
      }
    }

    const auto* input = static_cast<const float*>(inputs[0]->cpu_data());
    const auto* scale = static_cast<const float*>(inputs[1]->cpu_data());
    const auto* bias = static_cast<const float*>(inputs[2]->cpu_data());
    auto* output = static_cast<float*>(outputs[0]->mutable_cpu_data());
    const std::uint64_t width =
        static_cast<std::uint64_t>(request_.input_shapes[0].back());
    const std::uint64_t rows = inputs[0]->element_count() / width;
    const float epsilon =
        static_cast<float>(request_.attributes.at("epsilon"));
    for (std::uint64_t row = 0; row < rows; ++row) {
      float mean = 0.0F;
      for (std::uint64_t column = 0; column < width; ++column) {
        mean += input[row * width + column];
      }
      mean /= static_cast<float>(width);
      float variance = 0.0F;
      for (std::uint64_t column = 0; column < width; ++column) {
        const float centered = input[row * width + column] - mean;
        variance += centered * centered;
      }
      variance /= static_cast<float>(width);
      const float inverse_standard_deviation =
          1.0F / std::sqrt(variance + epsilon);
      for (std::uint64_t column = 0; column < width; ++column) {
        output[row * width + column] =
            (input[row * width + column] - mean) *
                inverse_standard_deviation * scale[column] +
            bias[column];
      }
    }
  }

 private:
  void require_blob(const Blob& blob,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != request_.dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument(
          "LayerNorm v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

class CpuLayerNormBackwardKernel final : public PreparedKernel {
 public:
  explicit CpuLayerNormBackwardKernel(KernelRequest request)
      : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    if (workspace != nullptr || inputs.size() != 3 || outputs.size() != 3 ||
        inputs[0] == nullptr || inputs[1] == nullptr || inputs[2] == nullptr ||
        outputs[0] == nullptr || outputs[1] == nullptr || outputs[2] == nullptr) {
      throw std::invalid_argument(
          "LayerNormBackward v1 received invalid execution arguments");
    }
    for (std::size_t index = 0; index < inputs.size(); ++index) {
      require_blob(*inputs[index], request_.input_shapes[index]);
      require_blob(*outputs[index], request_.output_shapes[index]);
    }
    for (const Blob* input : inputs) {
      for (const Blob* output : outputs) {
        if (storage_ranges_overlap(*input, *output)) {
          throw std::invalid_argument(
              "LayerNormBackward v1 input and output storage overlap");
        }
      }
    }
    for (std::size_t index = 0; index < outputs.size(); ++index) {
      for (std::size_t other = 0; other < index; ++other) {
        if (storage_ranges_overlap(*outputs[index], *outputs[other])) {
          throw std::invalid_argument(
              "LayerNormBackward v1 output storage overlaps");
        }
      }
    }

    const auto* input = static_cast<const float*>(inputs[0]->cpu_data());
    const auto* scale = static_cast<const float*>(inputs[1]->cpu_data());
    const auto* output_gradient =
        static_cast<const float*>(inputs[2]->cpu_data());
    auto* input_gradient = static_cast<float*>(outputs[0]->mutable_cpu_data());
    auto* scale_gradient = static_cast<float*>(outputs[1]->mutable_cpu_data());
    auto* bias_gradient = static_cast<float*>(outputs[2]->mutable_cpu_data());
    const std::uint64_t width =
        static_cast<std::uint64_t>(request_.input_shapes[0].back());
    const std::uint64_t rows = inputs[0]->element_count() / width;
    const float epsilon =
        static_cast<float>(request_.attributes.at("epsilon"));
    for (std::uint64_t column = 0; column < width; ++column) {
      scale_gradient[column] = 0.0F;
      bias_gradient[column] = 0.0F;
    }
    for (std::uint64_t row = 0; row < rows; ++row) {
      float mean = 0.0F;
      for (std::uint64_t column = 0; column < width; ++column) {
        mean += input[row * width + column];
      }
      mean /= static_cast<float>(width);
      float variance = 0.0F;
      for (std::uint64_t column = 0; column < width; ++column) {
        const float centered = input[row * width + column] - mean;
        variance += centered * centered;
      }
      variance /= static_cast<float>(width);
      const float inverse_standard_deviation =
          1.0F / std::sqrt(variance + epsilon);
      float gradient_sum = 0.0F;
      float gradient_normalized_sum = 0.0F;
      for (std::uint64_t column = 0; column < width; ++column) {
        const float normalized =
            (input[row * width + column] - mean) * inverse_standard_deviation;
        const float scaled_gradient =
            output_gradient[row * width + column] * scale[column];
        gradient_sum += scaled_gradient;
        gradient_normalized_sum += scaled_gradient * normalized;
        scale_gradient[column] +=
            output_gradient[row * width + column] * normalized;
        bias_gradient[column] += output_gradient[row * width + column];
      }
      for (std::uint64_t column = 0; column < width; ++column) {
        const float normalized =
            (input[row * width + column] - mean) * inverse_standard_deviation;
        const float scaled_gradient =
            output_gradient[row * width + column] * scale[column];
        input_gradient[row * width + column] =
            inverse_standard_deviation / static_cast<float>(width) *
            (static_cast<float>(width) * scaled_gradient - gradient_sum -
             normalized * gradient_normalized_sum);
      }
    }
  }

 private:
  void require_blob(const Blob& blob,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != request_.dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument(
          "LayerNormBackward v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

class CpuGeluKernel final : public PreparedKernel {
 public:
  explicit CpuGeluKernel(KernelRequest request) : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    if (workspace != nullptr || inputs.size() != 1 || outputs.size() != 1 ||
        inputs[0] == nullptr || outputs[0] == nullptr) {
      throw std::invalid_argument("GELU v1 received invalid execution arguments");
    }
    require_blob(*inputs[0], request_.input_shapes[0]);
    require_blob(*outputs[0], request_.output_shapes[0]);
    if (storage_ranges_overlap(*inputs[0], *outputs[0])) {
      throw std::invalid_argument("GELU v1 input and output storage overlap");
    }
    constexpr float inverse_sqrt_two = 0.70710678118654752440F;
    const auto* input = static_cast<const float*>(inputs[0]->cpu_data());
    auto* output = static_cast<float*>(outputs[0]->mutable_cpu_data());
    for (std::uint64_t index = 0; index < inputs[0]->element_count(); ++index) {
      output[index] = 0.5F * input[index] *
                      (1.0F + std::erf(input[index] * inverse_sqrt_two));
    }
  }

 private:
  void require_blob(const Blob& blob,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != request_.dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument("GELU v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

class CpuGeluBackwardKernel final : public PreparedKernel {
 public:
  explicit CpuGeluBackwardKernel(KernelRequest request)
      : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    if (workspace != nullptr || inputs.size() != 2 || outputs.size() != 1 ||
        inputs[0] == nullptr || inputs[1] == nullptr || outputs[0] == nullptr) {
      throw std::invalid_argument(
          "GELUBackward v1 received invalid execution arguments");
    }
    require_blob(*inputs[0], request_.input_shapes[0]);
    require_blob(*inputs[1], request_.input_shapes[1]);
    require_blob(*outputs[0], request_.output_shapes[0]);
    if (storage_ranges_overlap(*inputs[0], *outputs[0]) ||
        storage_ranges_overlap(*inputs[1], *outputs[0])) {
      throw std::invalid_argument(
          "GELUBackward v1 input and output storage overlap");
    }
    constexpr float inverse_sqrt_two = 0.70710678118654752440F;
    constexpr float inverse_sqrt_two_pi = 0.39894228040143267794F;
    const auto* input = static_cast<const float*>(inputs[0]->cpu_data());
    const auto* output_gradient =
        static_cast<const float*>(inputs[1]->cpu_data());
    auto* input_gradient = static_cast<float*>(outputs[0]->mutable_cpu_data());
    for (std::uint64_t index = 0; index < inputs[0]->element_count(); ++index) {
      const float value = input[index];
      const float derivative =
          0.5F * (1.0F + std::erf(value * inverse_sqrt_two)) +
          value * std::exp(-0.5F * value * value) * inverse_sqrt_two_pi;
      input_gradient[index] = output_gradient[index] * derivative;
    }
  }

 private:
  void require_blob(const Blob& blob,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != request_.dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument(
          "GELUBackward v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

class CpuCausalSelfAttentionKernel final : public PreparedKernel {
 public:
  explicit CpuCausalSelfAttentionKernel(KernelRequest request)
      : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    if (workspace != nullptr || inputs.size() != 3 || outputs.size() != 1 ||
        inputs[0] == nullptr || inputs[1] == nullptr || inputs[2] == nullptr ||
        outputs[0] == nullptr) {
      throw std::invalid_argument(
          "CausalSelfAttention v1 received invalid execution arguments");
    }
    for (std::size_t index = 0; index < inputs.size(); ++index) {
      require_blob(*inputs[index], request_.input_shapes[index]);
      if (storage_ranges_overlap(*inputs[index], *outputs[0])) {
        throw std::invalid_argument(
            "CausalSelfAttention v1 input and output storage overlap");
      }
    }
    require_blob(*outputs[0], request_.output_shapes[0]);

    const auto* query = static_cast<const float*>(inputs[0]->cpu_data());
    const auto* key = static_cast<const float*>(inputs[1]->cpu_data());
    const auto* value = static_cast<const float*>(inputs[2]->cpu_data());
    auto* output = static_cast<float*>(outputs[0]->mutable_cpu_data());
    const std::uint64_t sequence =
        static_cast<std::uint64_t>(request_.input_shapes[0][2]);
    const std::uint64_t width =
        static_cast<std::uint64_t>(request_.input_shapes[0][3]);
    const std::uint64_t rows = inputs[0]->element_count() / (sequence * width);
    const float scale = 1.0F / std::sqrt(static_cast<float>(width));
    for (std::uint64_t row = 0; row < rows; ++row) {
      const std::uint64_t base = row * sequence * width;
      for (std::uint64_t position = 0; position < sequence; ++position) {
        float maximum = -std::numeric_limits<float>::infinity();
        for (std::uint64_t source = 0; source <= position; ++source) {
          float score = 0.0F;
          for (std::uint64_t feature = 0; feature < width; ++feature) {
            score += query[base + position * width + feature] *
                     key[base + source * width + feature];
          }
          maximum = std::max(maximum, score * scale);
        }
        double denominator = 0.0;
        for (std::uint64_t source = 0; source <= position; ++source) {
          float score = 0.0F;
          for (std::uint64_t feature = 0; feature < width; ++feature) {
            score += query[base + position * width + feature] *
                     key[base + source * width + feature];
          }
          denominator += std::exp(static_cast<double>(score * scale - maximum));
        }
        for (std::uint64_t feature = 0; feature < width; ++feature) {
          double sum = 0.0;
          for (std::uint64_t source = 0; source <= position; ++source) {
            float score = 0.0F;
            for (std::uint64_t inner = 0; inner < width; ++inner) {
              score += query[base + position * width + inner] *
                       key[base + source * width + inner];
            }
            const double probability =
                std::exp(static_cast<double>(score * scale - maximum)) /
                denominator;
            sum += probability * value[base + source * width + feature];
          }
          output[base + position * width + feature] = static_cast<float>(sum);
        }
      }
    }
  }

 private:
  void require_blob(const Blob& blob,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != request_.dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument(
          "CausalSelfAttention v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

class CpuCausalSelfAttentionBackwardKernel final : public PreparedKernel {
 public:
  explicit CpuCausalSelfAttentionBackwardKernel(KernelRequest request)
      : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    if (workspace != nullptr || inputs.size() != 4 || outputs.size() != 3 ||
        inputs[0] == nullptr || inputs[1] == nullptr || inputs[2] == nullptr ||
        inputs[3] == nullptr || outputs[0] == nullptr || outputs[1] == nullptr ||
        outputs[2] == nullptr) {
      throw std::invalid_argument(
          "CausalSelfAttentionBackward v1 received invalid execution arguments");
    }
    for (std::size_t index = 0; index < inputs.size(); ++index) {
      require_blob(*inputs[index], request_.input_shapes[index]);
      for (const Blob* output : outputs) {
        if (storage_ranges_overlap(*inputs[index], *output)) {
          throw std::invalid_argument(
              "CausalSelfAttentionBackward v1 input and output storage overlap");
        }
      }
    }
    for (std::size_t index = 0; index < outputs.size(); ++index) {
      require_blob(*outputs[index], request_.output_shapes[index]);
      for (std::size_t previous = 0; previous < index; ++previous) {
        if (storage_ranges_overlap(*outputs[index], *outputs[previous])) {
          throw std::invalid_argument(
              "CausalSelfAttentionBackward v1 output storage overlaps");
        }
      }
    }

    const auto* query = static_cast<const float*>(inputs[0]->cpu_data());
    const auto* key = static_cast<const float*>(inputs[1]->cpu_data());
    const auto* value = static_cast<const float*>(inputs[2]->cpu_data());
    const auto* gradient = static_cast<const float*>(inputs[3]->cpu_data());
    auto* query_gradient =
        static_cast<float*>(outputs[0]->mutable_cpu_data());
    auto* key_gradient = static_cast<float*>(outputs[1]->mutable_cpu_data());
    auto* value_gradient =
        static_cast<float*>(outputs[2]->mutable_cpu_data());
    std::fill(query_gradient, query_gradient + outputs[0]->element_count(), 0.0F);
    std::fill(key_gradient, key_gradient + outputs[1]->element_count(), 0.0F);
    std::fill(value_gradient, value_gradient + outputs[2]->element_count(), 0.0F);

    const std::uint64_t sequence =
        static_cast<std::uint64_t>(request_.input_shapes[0][2]);
    const std::uint64_t width =
        static_cast<std::uint64_t>(request_.input_shapes[0][3]);
    const std::uint64_t rows = inputs[0]->element_count() / (sequence * width);
    const float scale = 1.0F / std::sqrt(static_cast<float>(width));
    std::vector<double> probabilities(static_cast<std::size_t>(sequence));
    std::vector<double> probability_gradients(
        static_cast<std::size_t>(sequence));
    for (std::uint64_t row = 0; row < rows; ++row) {
      const std::uint64_t base = row * sequence * width;
      for (std::uint64_t position = 0; position < sequence; ++position) {
        float maximum = -std::numeric_limits<float>::infinity();
        for (std::uint64_t source = 0; source <= position; ++source) {
          float score = 0.0F;
          for (std::uint64_t feature = 0; feature < width; ++feature) {
            score += query[base + position * width + feature] *
                     key[base + source * width + feature];
          }
          maximum = std::max(maximum, score * scale);
        }
        double denominator = 0.0;
        for (std::uint64_t source = 0; source <= position; ++source) {
          float score = 0.0F;
          double probability_gradient = 0.0;
          for (std::uint64_t feature = 0; feature < width; ++feature) {
            score += query[base + position * width + feature] *
                     key[base + source * width + feature];
            probability_gradient +=
                gradient[base + position * width + feature] *
                value[base + source * width + feature];
          }
          probabilities[source] =
              std::exp(static_cast<double>(score * scale - maximum));
          denominator += probabilities[source];
          probability_gradients[source] = probability_gradient;
        }
        double weighted_gradient = 0.0;
        for (std::uint64_t source = 0; source <= position; ++source) {
          probabilities[source] /= denominator;
          weighted_gradient +=
              probabilities[source] * probability_gradients[source];
          for (std::uint64_t feature = 0; feature < width; ++feature) {
            value_gradient[base + source * width + feature] +=
                static_cast<float>(probabilities[source]) *
                gradient[base + position * width + feature];
          }
        }
        for (std::uint64_t source = 0; source <= position; ++source) {
          const float score_gradient = static_cast<float>(
              probabilities[source] *
              (probability_gradients[source] - weighted_gradient));
          for (std::uint64_t feature = 0; feature < width; ++feature) {
            query_gradient[base + position * width + feature] +=
                score_gradient * key[base + source * width + feature] * scale;
            key_gradient[base + source * width + feature] +=
                score_gradient * query[base + position * width + feature] * scale;
          }
        }
      }
    }
  }

 private:
  void require_blob(const Blob& blob,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != request_.dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument(
          "CausalSelfAttentionBackward v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

class CpuCrossEntropyLossKernel final : public PreparedKernel {
 public:
  explicit CpuCrossEntropyLossKernel(KernelRequest request)
      : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    if (workspace != nullptr || inputs.size() != 2 || outputs.size() != 1 ||
        inputs[0] == nullptr || inputs[1] == nullptr || outputs[0] == nullptr) {
      throw std::invalid_argument(
          "CrossEntropyLoss v1 received invalid execution arguments");
    }
    require_blob(*inputs[0], DType::kFloat32, request_.input_shapes[0]);
    require_blob(*inputs[1], DType::kInt64, request_.input_shapes[1]);
    require_blob(*outputs[0], DType::kFloat32, request_.output_shapes[0]);
    if (storage_ranges_overlap(*inputs[0], *outputs[0]) ||
        storage_ranges_overlap(*inputs[1], *outputs[0])) {
      throw std::invalid_argument(
          "CrossEntropyLoss v1 input and output storage overlap");
    }
    const auto* logits = static_cast<const float*>(inputs[0]->cpu_data());
    const auto* targets =
        static_cast<const std::int64_t*>(inputs[1]->cpu_data());
    const std::uint64_t classes =
        static_cast<std::uint64_t>(request_.input_shapes[0].back());
    const std::uint64_t rows = inputs[1]->element_count();
    float mean_loss = 0.0F;
    for (std::uint64_t row = 0; row < rows; ++row) {
      if (targets[row] < 0 ||
          static_cast<std::uint64_t>(targets[row]) >= classes) {
        throw std::out_of_range(
            "CrossEntropyLoss target is outside the class dimension");
      }
      const float* row_logits = logits + row * classes;
      float maximum = row_logits[0];
      for (std::uint64_t column = 1; column < classes; ++column) {
        maximum = std::max(maximum, row_logits[column]);
      }
      double exponential_sum = 0.0;
      for (std::uint64_t column = 0; column < classes; ++column) {
        exponential_sum +=
            std::exp(static_cast<double>(row_logits[column] - maximum));
      }
      const float row_loss =
          static_cast<float>(std::log(exponential_sum)) +
          (maximum - row_logits[static_cast<std::uint64_t>(targets[row])]);
      mean_loss +=
          (row_loss - mean_loss) / static_cast<float>(row + 1);
    }
    static_cast<float*>(outputs[0]->mutable_cpu_data())[0] = mean_loss;
  }

 private:
  void require_blob(const Blob& blob, DType dtype,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument(
          "CrossEntropyLoss v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

class CpuCrossEntropyLossBackwardKernel final : public PreparedKernel {
 public:
  explicit CpuCrossEntropyLossBackwardKernel(KernelRequest request)
      : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    if (workspace != nullptr || inputs.size() != 3 || outputs.size() != 1 ||
        inputs[0] == nullptr || inputs[1] == nullptr || inputs[2] == nullptr ||
        outputs[0] == nullptr) {
      throw std::invalid_argument(
          "CrossEntropyLossBackward v1 received invalid execution arguments");
    }
    require_blob(*inputs[0], DType::kFloat32, request_.input_shapes[0]);
    require_blob(*inputs[1], DType::kInt64, request_.input_shapes[1]);
    require_blob(*inputs[2], DType::kFloat32, request_.input_shapes[2]);
    require_blob(*outputs[0], DType::kFloat32, request_.output_shapes[0]);
    for (const Blob* input : inputs) {
      if (storage_ranges_overlap(*input, *outputs[0])) {
        throw std::invalid_argument(
            "CrossEntropyLossBackward v1 input and output storage overlap");
      }
    }
    const auto* logits = static_cast<const float*>(inputs[0]->cpu_data());
    const auto* targets =
        static_cast<const std::int64_t*>(inputs[1]->cpu_data());
    const float upstream = static_cast<const float*>(inputs[2]->cpu_data())[0];
    auto* gradient = static_cast<float*>(outputs[0]->mutable_cpu_data());
    const std::uint64_t classes =
        static_cast<std::uint64_t>(request_.input_shapes[0].back());
    const std::uint64_t rows = inputs[1]->element_count();
    const float scale = upstream / static_cast<float>(rows);
    for (std::uint64_t row = 0; row < rows; ++row) {
      if (targets[row] < 0 ||
          static_cast<std::uint64_t>(targets[row]) >= classes) {
        throw std::out_of_range(
            "CrossEntropyLossBackward target is outside the class dimension");
      }
      const float* row_logits = logits + row * classes;
      float maximum = row_logits[0];
      for (std::uint64_t column = 1; column < classes; ++column) {
        maximum = std::max(maximum, row_logits[column]);
      }
      double exponential_sum = 0.0;
      for (std::uint64_t column = 0; column < classes; ++column) {
        exponential_sum +=
            std::exp(static_cast<double>(row_logits[column] - maximum));
      }
      for (std::uint64_t column = 0; column < classes; ++column) {
        const float probability =
            static_cast<float>(
                std::exp(static_cast<double>(row_logits[column] - maximum)) /
                exponential_sum);
        gradient[row * classes + column] =
            scale * (probability - (column ==
                                    static_cast<std::uint64_t>(targets[row])));
      }
    }
  }

 private:
  void require_blob(const Blob& blob, DType dtype,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument(
          "CrossEntropyLossBackward v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

class CpuMeanSquaredErrorKernel final : public PreparedKernel {
 public:
  explicit CpuMeanSquaredErrorKernel(KernelRequest request)
      : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    if (workspace != nullptr || inputs.size() != 2 || outputs.size() != 1 ||
        inputs[0] == nullptr || inputs[1] == nullptr || outputs[0] == nullptr) {
      throw std::invalid_argument(
          "MeanSquaredError v1 received invalid execution arguments");
    }
    require_blob(*inputs[0], request_.input_shapes[0]);
    require_blob(*inputs[1], request_.input_shapes[1]);
    require_blob(*outputs[0], request_.output_shapes[0]);
    const auto* prediction =
        static_cast<const float*>(inputs[0]->cpu_data());
    const auto* target = static_cast<const float*>(inputs[1]->cpu_data());
    float sum = 0.0F;
    for (std::uint64_t index = 0; index < inputs[0]->element_count(); ++index) {
      const float difference = prediction[index] - target[index];
      sum += difference * difference;
    }
    static_cast<float*>(outputs[0]->mutable_cpu_data())[0] =
        sum / static_cast<float>(inputs[0]->element_count());
  }

 private:
  void require_blob(const Blob& blob,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != request_.dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument(
          "MeanSquaredError v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

class CpuMeanSquaredErrorBackwardKernel final : public PreparedKernel {
 public:
  explicit CpuMeanSquaredErrorBackwardKernel(KernelRequest request)
      : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    if (workspace != nullptr || inputs.size() != 3 || outputs.size() != 2 ||
        inputs[0] == nullptr || inputs[1] == nullptr || inputs[2] == nullptr ||
        outputs[0] == nullptr || outputs[1] == nullptr) {
      throw std::invalid_argument(
          "MeanSquaredErrorBackward v1 received invalid execution arguments");
    }
    for (std::size_t index = 0; index < inputs.size(); ++index) {
      require_blob(*inputs[index], request_.input_shapes[index]);
    }
    for (std::size_t index = 0; index < outputs.size(); ++index) {
      require_blob(*outputs[index], request_.output_shapes[index]);
    }
    for (const Blob* input : inputs) {
      for (const Blob* output : outputs) {
        if (storage_ranges_overlap(*input, *output)) {
          throw std::invalid_argument(
              "MeanSquaredErrorBackward v1 input and output storage overlap");
        }
      }
    }
    if (storage_ranges_overlap(*outputs[0], *outputs[1])) {
      throw std::invalid_argument(
          "MeanSquaredErrorBackward v1 output storage overlaps");
    }
    const auto* prediction = static_cast<const float*>(inputs[0]->cpu_data());
    const auto* target = static_cast<const float*>(inputs[1]->cpu_data());
    const float upstream = static_cast<const float*>(inputs[2]->cpu_data())[0];
    auto* prediction_gradient =
        static_cast<float*>(outputs[0]->mutable_cpu_data());
    auto* target_gradient = static_cast<float*>(outputs[1]->mutable_cpu_data());
    const float scale =
        2.0F * upstream / static_cast<float>(inputs[0]->element_count());
    for (std::uint64_t index = 0; index < inputs[0]->element_count(); ++index) {
      prediction_gradient[index] = scale * (prediction[index] - target[index]);
      target_gradient[index] = -prediction_gradient[index];
    }
  }

 private:
  void require_blob(const Blob& blob,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != request_.dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument(
          "MeanSquaredErrorBackward v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

class CpuAdamWKernel final : public PreparedKernel {
 public:
  explicit CpuAdamWKernel(KernelRequest request)
      : request_(std::move(request)) {}

  std::uint64_t workspace_size() const override { return 0; }

  void execute(const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs, void* workspace) override {
    if (workspace != nullptr || inputs.size() != 1 || outputs.size() != 3 ||
        inputs[0] == nullptr || outputs[0] == nullptr || outputs[1] == nullptr ||
        outputs[2] == nullptr) {
      throw std::invalid_argument("AdamW v1 received invalid execution arguments");
    }
    require_blob(*inputs[0], request_.input_shapes[0]);
    for (std::size_t index = 0; index < outputs.size(); ++index) {
      require_blob(*outputs[index], request_.output_shapes[index]);
      if (storage_ranges_overlap(*inputs[0], *outputs[index])) {
        throw std::invalid_argument("AdamW v1 gradient overlaps optimizer state");
      }
      for (std::size_t previous = 0; previous < index; ++previous) {
        if (storage_ranges_overlap(*outputs[previous], *outputs[index])) {
          throw std::invalid_argument("AdamW v1 optimizer state overlaps");
        }
      }
    }

    const float learning_rate = attribute("learning_rate");
    const float beta1 = attribute("beta1");
    const float beta2 = attribute("beta2");
    const float epsilon = attribute("epsilon");
    const float weight_decay = attribute("weight_decay");
    const double step = request_.attributes.at("step");
    const float first_correction =
        1.0F - static_cast<float>(std::pow(beta1, step));
    const float second_correction =
        1.0F - static_cast<float>(std::pow(beta2, step));
    const auto* gradient = static_cast<const float*>(inputs[0]->cpu_data());
    auto* parameter = static_cast<float*>(outputs[0]->mutable_cpu_data());
    auto* first = static_cast<float*>(outputs[1]->mutable_cpu_data());
    auto* second = static_cast<float*>(outputs[2]->mutable_cpu_data());
    for (std::uint64_t index = 0; index < outputs[0]->element_count(); ++index) {
      first[index] = beta1 * first[index] + (1.0F - beta1) * gradient[index];
      second[index] = beta2 * second[index] +
                      (1.0F - beta2) * gradient[index] * gradient[index];
      const float update =
          (first[index] / first_correction) /
              (std::sqrt(second[index] / second_correction) + epsilon) +
          weight_decay * parameter[index];
      parameter[index] -= learning_rate * update;
    }
  }

 private:
  float attribute(const char* name) const {
    return static_cast<float>(request_.attributes.at(name));
  }

  void require_blob(const Blob& blob,
                    const std::vector<std::int64_t>& shape) const {
    if (blob.dtype() != request_.dtype || blob.shape() != shape ||
        blob.device() != request_.device || !blob.is_contiguous()) {
      throw std::invalid_argument("AdamW v1 Blob does not match prepared request");
    }
  }

  KernelRequest request_;
};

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

  std::unique_ptr<PreparedKernel> prepare(
      const KernelRequest& request) override {
    require_cpu(request.device);
    if (request.version != 1 || request.dtype != DType::kFloat32 ||
        !request.deterministic) {
      throw std::invalid_argument("CPU backend does not support kernel request");
    }
    if (has_negative_extent(request)) {
      throw std::invalid_argument("CPU kernel shapes must be nonnegative");
    }
    if (request.mode == ExecutionMode::kInference &&
        request.operation == "Add" && request.input_shapes.size() == 2 &&
        request.output_shapes.size() == 1 &&
        request.input_shapes[0] == request.input_shapes[1] &&
        request.input_shapes[0] == request.output_shapes[0]) {
      return std::make_unique<CpuAddKernel>(request);
    }
    if (request.operation == "SplitHeads" &&
        request.mode == ExecutionMode::kInference &&
        request.input_shapes.size() == 1 && request.output_shapes.size() == 1 &&
        request.input_shapes[0].size() == 3 &&
        request.output_shapes[0].size() == 4 &&
        request.attributes.size() == 1 &&
        request.attributes.count("heads") == 1) {
      const double heads_value = request.attributes.at("heads");
      const std::int64_t heads = request.output_shapes[0][1];
      if (heads > 0 && heads_value == static_cast<double>(heads) &&
          request.input_shapes[0][2] > 0 &&
          request.input_shapes[0][2] % heads == 0 &&
          request.output_shapes[0] ==
              std::vector<std::int64_t>{request.input_shapes[0][0], heads,
                                        request.input_shapes[0][1],
                                        request.input_shapes[0][2] / heads}) {
        return std::make_unique<CpuSplitHeadsKernel>(request, false);
      }
    }
    if (request.operation == "SplitHeadsBackward" &&
        request.mode == ExecutionMode::kTraining &&
        request.input_shapes.size() == 1 && request.output_shapes.size() == 1 &&
        request.input_shapes[0].size() == 4 &&
        request.output_shapes[0].size() == 3 &&
        request.attributes.size() == 1 &&
        request.attributes.count("heads") == 1) {
      const std::int64_t heads = request.input_shapes[0][1];
      const std::int64_t head_width = request.input_shapes[0][3];
      const std::int64_t width = request.output_shapes[0][2];
      if (heads > 0 && request.attributes.at("heads") == static_cast<double>(heads) &&
          head_width > 0 && width > 0 && width % heads == 0 &&
          width / heads == head_width &&
          request.output_shapes[0][0] == request.input_shapes[0][0] &&
          request.output_shapes[0][1] == request.input_shapes[0][2]) {
        return std::make_unique<CpuSplitHeadsKernel>(request, true);
      }
    }
    if (request.operation == "MergeHeads" &&
        request.mode == ExecutionMode::kInference &&
        request.input_shapes.size() == 1 && request.output_shapes.size() == 1 &&
        request.input_shapes[0].size() == 4 &&
        request.output_shapes[0].size() == 3 && request.attributes.empty()) {
      const std::int64_t heads = request.input_shapes[0][1];
      const std::int64_t head_width = request.input_shapes[0][3];
      const std::int64_t width = request.output_shapes[0][2];
      if (heads > 0 && head_width > 0 && width > 0 && width % heads == 0 &&
          width / heads == head_width &&
          request.output_shapes[0][0] == request.input_shapes[0][0] &&
          request.output_shapes[0][1] == request.input_shapes[0][2]) {
        return std::make_unique<CpuSplitHeadsKernel>(request, true);
      }
    }
    if (request.operation == "MergeHeadsBackward" &&
        request.mode == ExecutionMode::kTraining &&
        request.input_shapes.size() == 1 && request.output_shapes.size() == 1 &&
        request.input_shapes[0].size() == 3 &&
        request.output_shapes[0].size() == 4 && request.attributes.empty()) {
      const std::int64_t heads = request.output_shapes[0][1];
      if (heads > 0 && request.input_shapes[0][2] > 0 &&
          request.input_shapes[0][2] % heads == 0 &&
          request.output_shapes[0] ==
              std::vector<std::int64_t>{request.input_shapes[0][0], heads,
                                        request.input_shapes[0][1],
                                        request.input_shapes[0][2] / heads}) {
        return std::make_unique<CpuSplitHeadsKernel>(request, false);
      }
    }
    if (request.mode == ExecutionMode::kInference &&
        request.operation == "Linear" &&
        (request.input_shapes.size() == 2 || request.input_shapes.size() == 3) &&
        request.output_shapes.size() == 1 &&
        !request.input_shapes[0].empty() && request.input_shapes[1].size() == 2 &&
        request.input_shapes[0].back() == request.input_shapes[1][1] &&
        (request.input_shapes.size() == 2 ||
         request.input_shapes[2] ==
             std::vector<std::int64_t>{request.input_shapes[1][0]}) &&
        request.output_shapes[0].size() == request.input_shapes[0].size()) {
      std::vector<std::int64_t> expected = request.input_shapes[0];
      expected.back() = request.input_shapes[1][0];
      if (request.output_shapes[0] == expected) {
        return std::make_unique<CpuLinearKernel>(request);
      }
    }
    if (request.mode == ExecutionMode::kTraining &&
        request.operation == "LinearBackward" &&
        (request.input_shapes.size() == 3 || request.input_shapes.size() == 4) &&
        (request.output_shapes.size() == 2 || request.output_shapes.size() == 3) &&
        request.output_shapes.size() + 1 == request.input_shapes.size() &&
        !request.input_shapes[0].empty() && request.input_shapes[1].size() == 2 &&
        request.input_shapes[0].back() == request.input_shapes[1][1] &&
        (request.input_shapes.size() == 3 ||
         (request.input_shapes[2] ==
              std::vector<std::int64_t>{request.input_shapes[1][0]} &&
          request.output_shapes[2] == request.input_shapes[2])) &&
        request.input_shapes.back().size() == request.input_shapes[0].size() &&
        request.output_shapes[0] == request.input_shapes[0] &&
        request.output_shapes[1] == request.input_shapes[1]) {
      std::vector<std::int64_t> expected = request.input_shapes[0];
      expected.back() = request.input_shapes[1][0];
      if (request.input_shapes.back() == expected) {
        return std::make_unique<CpuLinearBackwardKernel>(request);
      }
    }
    if (request.mode == ExecutionMode::kInference &&
        request.operation == "Embedding" &&
        request.input_shapes.size() == 2 && request.output_shapes.size() == 1 &&
        request.input_shapes[1].size() == 2 && request.input_shapes[1][0] > 0) {
      std::vector<std::int64_t> expected = request.input_shapes[0];
      expected.push_back(request.input_shapes[1][1]);
      if (request.output_shapes[0] == expected) {
        return std::make_unique<CpuEmbeddingKernel>(request);
      }
    }
    if (request.mode == ExecutionMode::kTraining &&
        request.operation == "EmbeddingBackward" &&
        request.input_shapes.size() == 2 && request.output_shapes.size() == 1 &&
        request.output_shapes[0].size() == 2 && request.output_shapes[0][0] > 0) {
      std::vector<std::int64_t> expected = request.input_shapes[0];
      expected.push_back(request.output_shapes[0][1]);
      if (request.input_shapes[1] == expected) {
        return std::make_unique<CpuEmbeddingBackwardKernel>(request);
      }
    }
    if (request.mode == ExecutionMode::kInference &&
        request.operation == "LayerNorm" &&
        request.input_shapes.size() == 3 && request.output_shapes.size() == 1 &&
        !request.input_shapes[0].empty() &&
        request.input_shapes[0].back() > 0 &&
        request.input_shapes[1] ==
            std::vector<std::int64_t>{request.input_shapes[0].back()} &&
        request.input_shapes[2] == request.input_shapes[1] &&
        request.output_shapes[0] == request.input_shapes[0] &&
        valid_layer_norm_attributes(request)) {
      return std::make_unique<CpuLayerNormKernel>(request);
    }
    if (request.mode == ExecutionMode::kTraining &&
        request.operation == "LayerNormBackward" &&
        request.input_shapes.size() == 3 && request.output_shapes.size() == 3 &&
        !request.input_shapes[0].empty() &&
        request.input_shapes[0].back() > 0 &&
        request.input_shapes[1] ==
            std::vector<std::int64_t>{request.input_shapes[0].back()} &&
        request.input_shapes[2] == request.input_shapes[0] &&
        request.output_shapes[0] == request.input_shapes[0] &&
        request.output_shapes[1] == request.input_shapes[1] &&
        request.output_shapes[2] == request.input_shapes[1] &&
        valid_layer_norm_attributes(request)) {
      return std::make_unique<CpuLayerNormBackwardKernel>(request);
    }
    if (request.mode == ExecutionMode::kInference &&
        request.operation == "GELU" && request.input_shapes.size() == 1 &&
        request.output_shapes.size() == 1 &&
        request.output_shapes[0] == request.input_shapes[0] &&
        request.attributes.empty()) {
      return std::make_unique<CpuGeluKernel>(request);
    }
    if (request.mode == ExecutionMode::kTraining &&
        request.operation == "GELUBackward" &&
        request.input_shapes.size() == 2 && request.output_shapes.size() == 1 &&
        request.input_shapes[1] == request.input_shapes[0] &&
        request.output_shapes[0] == request.input_shapes[0] &&
        request.attributes.empty()) {
      return std::make_unique<CpuGeluBackwardKernel>(request);
    }
    if (request.mode == ExecutionMode::kInference &&
        request.operation == "CausalSelfAttention" &&
        request.input_shapes.size() == 3 && request.output_shapes.size() == 1 &&
        request.input_shapes[0].size() == 4 &&
        request.input_shapes[0] == request.input_shapes[1] &&
        request.input_shapes[0] == request.input_shapes[2] &&
        request.output_shapes[0] == request.input_shapes[0] &&
        std::find(request.input_shapes[0].begin(), request.input_shapes[0].end(),
                  0) == request.input_shapes[0].end() &&
        request.attributes.empty()) {
      return std::make_unique<CpuCausalSelfAttentionKernel>(request);
    }
    if (request.mode == ExecutionMode::kTraining &&
        request.operation == "CausalSelfAttentionBackward" &&
        request.input_shapes.size() == 4 && request.output_shapes.size() == 3 &&
        request.input_shapes[0].size() == 4 &&
        request.input_shapes[0] == request.input_shapes[1] &&
        request.input_shapes[0] == request.input_shapes[2] &&
        request.input_shapes[0] == request.input_shapes[3] &&
        request.output_shapes[0] == request.input_shapes[0] &&
        request.output_shapes[1] == request.input_shapes[0] &&
        request.output_shapes[2] == request.input_shapes[0] &&
        std::find(request.input_shapes[0].begin(), request.input_shapes[0].end(),
                  0) == request.input_shapes[0].end() &&
        request.attributes.empty()) {
      return std::make_unique<CpuCausalSelfAttentionBackwardKernel>(request);
    }
    if (request.operation == "CrossEntropyLoss" &&
        request.mode == ExecutionMode::kInference &&
        request.input_shapes.size() == 2 && request.output_shapes.size() == 1 &&
        !request.input_shapes[0].empty() &&
        request.input_shapes[0].back() > 0 &&
        request.output_shapes[0].empty() && request.attributes.empty()) {
      std::vector<std::int64_t> expected_targets = request.input_shapes[0];
      expected_targets.pop_back();
      if (request.input_shapes[1] == expected_targets &&
          std::find(expected_targets.begin(), expected_targets.end(), 0) ==
              expected_targets.end()) {
        return std::make_unique<CpuCrossEntropyLossKernel>(request);
      }
    }
    if (request.operation == "CrossEntropyLossBackward" &&
        request.mode == ExecutionMode::kTraining &&
        request.input_shapes.size() == 3 && request.output_shapes.size() == 1 &&
        !request.input_shapes[0].empty() &&
        request.input_shapes[0].back() > 0 && request.input_shapes[2].empty() &&
        request.output_shapes[0] == request.input_shapes[0] &&
        request.attributes.empty()) {
      std::vector<std::int64_t> expected_targets = request.input_shapes[0];
      expected_targets.pop_back();
      if (request.input_shapes[1] == expected_targets &&
          std::find(expected_targets.begin(), expected_targets.end(), 0) ==
              expected_targets.end()) {
        return std::make_unique<CpuCrossEntropyLossBackwardKernel>(request);
      }
    }
    if (request.mode == ExecutionMode::kInference &&
        request.operation == "MeanSquaredError" &&
        request.input_shapes.size() == 2 && request.output_shapes.size() == 1 &&
        request.input_shapes[0] == request.input_shapes[1] &&
        request.output_shapes[0].empty()) {
      for (const std::int64_t extent : request.input_shapes[0]) {
        if (extent == 0) {
          throw std::invalid_argument(
              "MeanSquaredError v1 requires nonempty inputs");
        }
      }
      return std::make_unique<CpuMeanSquaredErrorKernel>(request);
    }
    if (request.mode == ExecutionMode::kTraining &&
        request.operation == "MeanSquaredErrorBackward" &&
        request.input_shapes.size() == 3 && request.output_shapes.size() == 2 &&
        request.input_shapes[0] == request.input_shapes[1] &&
        request.input_shapes[2].empty() &&
        request.output_shapes[0] == request.input_shapes[0] &&
        request.output_shapes[1] == request.input_shapes[1]) {
      for (const std::int64_t extent : request.input_shapes[0]) {
        if (extent == 0) {
          throw std::invalid_argument(
              "MeanSquaredErrorBackward v1 requires nonempty inputs");
        }
      }
      return std::make_unique<CpuMeanSquaredErrorBackwardKernel>(request);
    }
    if (request.mode == ExecutionMode::kTraining &&
        request.operation == "AdamW" && request.input_shapes.size() == 1 &&
        request.output_shapes.size() == 3 &&
        request.output_shapes[0] == request.input_shapes[0] &&
        request.output_shapes[1] == request.input_shapes[0] &&
        request.output_shapes[2] == request.input_shapes[0] &&
        valid_adamw_attributes(request)) {
      return std::make_unique<CpuAdamWKernel>(request);
    }
    throw std::invalid_argument("CPU backend does not support kernel request");
  }

 private:
  static bool valid_layer_norm_attributes(const KernelRequest& request) {
    if (request.attributes.size() != 1) {
      return false;
    }
    const auto epsilon = request.attributes.find("epsilon");
    if (epsilon == request.attributes.end()) {
      return false;
    }
    const float epsilon_f32 = static_cast<float>(epsilon->second);
    return std::isfinite(epsilon->second) && epsilon->second > 0.0 &&
           std::isfinite(epsilon_f32) && epsilon_f32 > 0.0F;
  }

  static bool valid_adamw_attributes(const KernelRequest& request) {
    if (request.attributes.size() != 6) {
      return false;
    }
    const auto value = [&](const char* name) -> double {
      const auto entry = request.attributes.find(name);
      return entry == request.attributes.end()
                 ? std::numeric_limits<double>::quiet_NaN()
                 : entry->second;
    };
    const double learning_rate = value("learning_rate");
    const double beta1 = value("beta1");
    const double beta2 = value("beta2");
    const double epsilon = value("epsilon");
    const double weight_decay = value("weight_decay");
    const double step = value("step");
    const float learning_rate_f32 = static_cast<float>(learning_rate);
    const float beta1_f32 = static_cast<float>(beta1);
    const float beta2_f32 = static_cast<float>(beta2);
    const float epsilon_f32 = static_cast<float>(epsilon);
    const float weight_decay_f32 = static_cast<float>(weight_decay);
    return std::isfinite(learning_rate) && learning_rate > 0.0 &&
           std::isfinite(beta1) && beta1 >= 0.0 && beta1 < 1.0 &&
           std::isfinite(beta2) && beta2 >= 0.0 && beta2 < 1.0 &&
           std::isfinite(epsilon) && epsilon > 0.0 &&
           std::isfinite(weight_decay) && weight_decay >= 0.0 &&
           std::isfinite(learning_rate_f32) && learning_rate_f32 > 0.0F &&
           std::isfinite(beta1_f32) && beta1_f32 >= 0.0F && beta1_f32 < 1.0F &&
           std::isfinite(beta2_f32) && beta2_f32 >= 0.0F && beta2_f32 < 1.0F &&
           std::isfinite(epsilon_f32) && epsilon_f32 > 0.0F &&
           std::isfinite(weight_decay_f32) && weight_decay_f32 >= 0.0F &&
           std::isfinite(step) && step >= 1.0 && std::floor(step) == step;
  }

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
