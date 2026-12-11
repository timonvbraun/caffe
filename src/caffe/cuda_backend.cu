#include "caffe/backend.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace caffe {
namespace {

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

void check_cublas(cublasStatus_t status, const char* operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": cuBLAS status " +
                             std::to_string(static_cast<int>(status)));
  }
}

class CublasHandle final {
 public:
  explicit CublasHandle(std::int32_t device) {
    check_cuda(cudaSetDevice(device), "cudaSetDevice");
    check_cublas(cublasCreate(&handle_), "cublasCreate");
    try {
      check_cublas(cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_HOST),
                   "cublasSetPointerMode");
      check_cublas(cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH),
                   "cublasSetMathMode");
      check_cublas(cublasSetAtomicsMode(handle_, CUBLAS_ATOMICS_NOT_ALLOWED),
                   "cublasSetAtomicsMode");
    } catch (...) {
      (void)cublasDestroy(handle_);
      throw;
    }
  }

  ~CublasHandle() { (void)cublasDestroy(handle_); }
  CublasHandle(const CublasHandle&) = delete;
  CublasHandle& operator=(const CublasHandle&) = delete;

  cublasHandle_t get() const noexcept { return handle_; }

 private:
  cublasHandle_t handle_ = nullptr;
};

cublasHandle_t cublas_handle(std::int32_t device) {
  thread_local std::map<std::int32_t, std::unique_ptr<CublasHandle>> handles;
  auto& handle = handles[device];
  if (!handle) {
    handle = std::make_unique<CublasHandle>(device);
  }
  return handle->get();
}

bool cublas_dimensions_fit(std::uint64_t rows, std::uint64_t input_features,
                           std::uint64_t output_features) {
  const auto limit = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
  return rows != 0 && input_features != 0 && output_features != 0 &&
         rows <= limit && input_features <= limit && output_features <= limit;
}

class CudaBuffer final {
 public:
  explicit CudaBuffer(std::uint64_t byte_size) {
    if (byte_size > std::numeric_limits<std::size_t>::max()) {
      throw std::overflow_error("CUDA temporary allocation exceeds address space");
    }
    check_cuda(cudaMalloc(&data_, static_cast<std::size_t>(byte_size)),
               "cudaMalloc temporary");
  }
  ~CudaBuffer() { (void)cudaFree(data_); }
  CudaBuffer(const CudaBuffer&) = delete;
  CudaBuffer& operator=(const CudaBuffer&) = delete;
  void* get() const noexcept { return data_; }

 private:
  void* data_ = nullptr;
};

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

__global__ void add_f32_kernel(const float* left, const float* right,
                               float* output, std::uint64_t count) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    output[index] = left[index] + right[index];
  }
}

__global__ void split_heads_f32_kernel(
    const float* input, float* output, std::uint64_t heads,
    std::uint64_t sequence, std::uint64_t head_width, std::uint64_t count,
    bool backward) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    const std::uint64_t width = heads * head_width;
    const std::uint64_t batch = index / (sequence * width);
    const std::uint64_t within_batch = index % (sequence * width);
    const std::uint64_t token = within_batch / width;
    const std::uint64_t feature = within_batch % width;
    const std::uint64_t head = feature / head_width;
    const std::uint64_t channel = feature % head_width;
    const std::uint64_t split_index =
        ((batch * heads + head) * sequence + token) * head_width + channel;
    if (backward) {
      output[index] = input[split_index];
    } else {
      output[split_index] = input[index];
    }
  }
}

__global__ void linear_f32_kernel(const float* input, const float* weight,
                                  const float* bias, float* output,
                                  std::uint64_t input_features,
                                  std::uint64_t output_features,
                                  std::uint64_t count) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    const std::uint64_t row = index / output_features;
    const std::uint64_t out = index % output_features;
    float sum = bias == nullptr ? 0.0F : bias[out];
    for (std::uint64_t in = 0; in < input_features; ++in) {
      sum += input[row * input_features + in] *
             weight[out * input_features + in];
    }
    output[index] = sum;
  }
}

__global__ void linear_bias_f32_kernel(float* output, const float* bias,
                                       std::uint64_t output_features,
                                       std::uint64_t count) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    output[index] += bias[index % output_features];
  }
}

__global__ void linear_backward_input_f32_kernel(
    const float* weight, const float* output_gradient, float* input_gradient,
    std::uint64_t input_features, std::uint64_t output_features,
    std::uint64_t count) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    const std::uint64_t row = index / input_features;
    const std::uint64_t in = index % input_features;
    float sum = 0.0F;
    for (std::uint64_t out = 0; out < output_features; ++out) {
      sum += output_gradient[row * output_features + out] *
             weight[out * input_features + in];
    }
    input_gradient[index] = sum;
  }
}

__global__ void linear_backward_weight_f32_kernel(
    const float* input, const float* output_gradient, float* weight_gradient,
    std::uint64_t rows, std::uint64_t input_features,
    std::uint64_t output_features, std::uint64_t count) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    const std::uint64_t out = index / input_features;
    const std::uint64_t in = index % input_features;
    float sum = 0.0F;
    for (std::uint64_t row = 0; row < rows; ++row) {
      sum += output_gradient[row * output_features + out] *
             input[row * input_features + in];
    }
    weight_gradient[index] = sum;
  }
}

__global__ void linear_backward_bias_f32_kernel(
    const float* output_gradient, float* bias_gradient, std::uint64_t rows,
    std::uint64_t output_features) {
  const std::uint64_t out =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out < output_features) {
    float sum = 0.0F;
    for (std::uint64_t row = 0; row < rows; ++row) {
      sum += output_gradient[row * output_features + out];
    }
    bias_gradient[out] = sum;
  }
}

__global__ void embedding_f32_kernel(const std::int64_t* indices,
                                     const float* weight, float* output,
                                     std::uint64_t width,
                                     std::uint64_t count) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    const std::uint64_t row = index / width;
    const std::uint64_t column = index % width;
    output[index] =
        weight[static_cast<std::uint64_t>(indices[row]) * width + column];
  }
}

__global__ void embedding_backward_f32_kernel(
    const std::int64_t* indices, const float* output_gradient,
    float* weight_gradient, std::uint64_t index_count, std::uint64_t width,
    std::uint64_t count) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    const std::int64_t token = static_cast<std::int64_t>(index / width);
    const std::uint64_t column = index % width;
    float sum = 0.0F;
    for (std::uint64_t row = 0; row < index_count; ++row) {
      if (indices[row] == token) {
        sum += output_gradient[row * width + column];
      }
    }
    weight_gradient[index] = sum;
  }
}

__global__ void layer_norm_f32_kernel(
    const float* input, const float* scale, const float* bias, float* output,
    std::uint64_t rows, std::uint64_t width, float epsilon) {
  const std::uint64_t row =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < rows) {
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
    const float inverse_standard_deviation = rsqrtf(variance + epsilon);
    for (std::uint64_t column = 0; column < width; ++column) {
      output[row * width + column] =
          (input[row * width + column] - mean) *
              inverse_standard_deviation * scale[column] +
          bias[column];
    }
  }
}

__global__ void layer_norm_backward_input_f32_kernel(
    const float* input, const float* scale, const float* output_gradient,
    float* input_gradient, std::uint64_t rows, std::uint64_t width,
    float epsilon) {
  const std::uint64_t row =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < rows) {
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
    const float inverse_standard_deviation = rsqrtf(variance + epsilon);
    float gradient_sum = 0.0F;
    float gradient_normalized_sum = 0.0F;
    for (std::uint64_t column = 0; column < width; ++column) {
      const float normalized =
          (input[row * width + column] - mean) * inverse_standard_deviation;
      const float scaled_gradient =
          output_gradient[row * width + column] * scale[column];
      gradient_sum += scaled_gradient;
      gradient_normalized_sum += scaled_gradient * normalized;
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

__global__ void layer_norm_backward_parameter_f32_kernel(
    const float* input, const float* output_gradient, float* scale_gradient,
    float* bias_gradient, std::uint64_t rows, std::uint64_t width,
    float epsilon) {
  const std::uint64_t column =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (column < width) {
    float scale_sum = 0.0F;
    float bias_sum = 0.0F;
    for (std::uint64_t row = 0; row < rows; ++row) {
      float mean = 0.0F;
      for (std::uint64_t feature = 0; feature < width; ++feature) {
        mean += input[row * width + feature];
      }
      mean /= static_cast<float>(width);
      float variance = 0.0F;
      for (std::uint64_t feature = 0; feature < width; ++feature) {
        const float centered = input[row * width + feature] - mean;
        variance += centered * centered;
      }
      variance /= static_cast<float>(width);
      const float normalized =
          (input[row * width + column] - mean) * rsqrtf(variance + epsilon);
      scale_sum += output_gradient[row * width + column] * normalized;
      bias_sum += output_gradient[row * width + column];
    }
    scale_gradient[column] = scale_sum;
    bias_gradient[column] = bias_sum;
  }
}

__global__ void gelu_f32_kernel(const float* input, float* output,
                                std::uint64_t count) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    constexpr float inverse_sqrt_two = 0.70710678118654752440F;
    output[index] =
        0.5F * input[index] * (1.0F + erff(input[index] * inverse_sqrt_two));
  }
}

__global__ void gelu_backward_f32_kernel(const float* input,
                                         const float* output_gradient,
                                         float* input_gradient,
                                         std::uint64_t count) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    constexpr float inverse_sqrt_two = 0.70710678118654752440F;
    constexpr float inverse_sqrt_two_pi = 0.39894228040143267794F;
    const float value = input[index];
    const float derivative =
        0.5F * (1.0F + erff(value * inverse_sqrt_two)) +
        value * expf(-0.5F * value * value) * inverse_sqrt_two_pi;
    input_gradient[index] = output_gradient[index] * derivative;
  }
}

__global__ void causal_softmax_f32_kernel(float* probabilities,
                                           std::uint64_t sequence,
                                           std::uint64_t count) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    const std::uint64_t position = index % sequence;
    float* row = probabilities + index * sequence;
    float maximum = -3.402823466e+38F;
    for (std::uint64_t source = 0; source <= position; ++source) {
      maximum = fmaxf(maximum, row[source]);
    }
    double denominator = 0.0;
    for (std::uint64_t source = 0; source <= position; ++source) {
      denominator += exp(static_cast<double>(row[source] - maximum));
    }
    for (std::uint64_t source = 0; source <= position; ++source) {
      row[source] = static_cast<float>(
          exp(static_cast<double>(row[source] - maximum)) / denominator);
    }
    for (std::uint64_t source = position + 1; source < sequence; ++source) {
      row[source] = 0.0F;
    }
  }
}

__global__ void causal_softmax_backward_f32_kernel(
    const float* probabilities, float* gradient, std::uint64_t sequence,
    std::uint64_t count, float scale) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    const std::uint64_t position = index % sequence;
    const float* probability_row = probabilities + index * sequence;
    float* gradient_row = gradient + index * sequence;
    double weighted = 0.0;
    for (std::uint64_t source = 0; source <= position; ++source) {
      weighted += static_cast<double>(probability_row[source]) *
                  gradient_row[source];
    }
    for (std::uint64_t source = 0; source <= position; ++source) {
      gradient_row[source] =
          scale * probability_row[source] *
          (gradient_row[source] - static_cast<float>(weighted));
    }
    for (std::uint64_t source = position + 1; source < sequence; ++source) {
      gradient_row[source] = 0.0F;
    }
  }
}

__global__ void causal_self_attention_f32_kernel(
    const float* query, const float* key, const float* value, float* output,
    std::uint64_t sequence, std::uint64_t width, std::uint64_t count) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    const std::uint64_t row = index / sequence;
    const std::uint64_t position = index % sequence;
    const std::uint64_t base = row * sequence * width;
    const float scale = rsqrtf(static_cast<float>(width));
    float maximum = -3.402823466e+38F;
    for (std::uint64_t source = 0; source <= position; ++source) {
      float score = 0.0F;
      for (std::uint64_t feature = 0; feature < width; ++feature) {
        score += query[base + position * width + feature] *
                 key[base + source * width + feature];
      }
      maximum = fmaxf(maximum, score * scale);
    }
    double denominator = 0.0;
    for (std::uint64_t source = 0; source <= position; ++source) {
      float score = 0.0F;
      for (std::uint64_t feature = 0; feature < width; ++feature) {
        score += query[base + position * width + feature] *
                 key[base + source * width + feature];
      }
      denominator += exp(static_cast<double>(score * scale - maximum));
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
            exp(static_cast<double>(score * scale - maximum)) / denominator;
        sum += probability * value[base + source * width + feature];
      }
      output[base + position * width + feature] = static_cast<float>(sum);
    }
  }
}

__global__ void causal_self_attention_backward_f32_kernel(
    const float* query, const float* key, const float* value,
    const float* gradient, float* query_gradient, float* key_gradient,
    float* value_gradient, std::uint64_t sequence, std::uint64_t width,
    std::uint64_t rows) {
  const std::uint64_t row =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < rows) {
    const std::uint64_t base = row * sequence * width;
    const float scale = rsqrtf(static_cast<float>(width));
    for (std::uint64_t index = 0; index < sequence * width; ++index) {
      query_gradient[base + index] = 0.0F;
      key_gradient[base + index] = 0.0F;
      value_gradient[base + index] = 0.0F;
    }
    for (std::uint64_t position = 0; position < sequence; ++position) {
      float maximum = -3.402823466e+38F;
      for (std::uint64_t source = 0; source <= position; ++source) {
        float score = 0.0F;
        for (std::uint64_t feature = 0; feature < width; ++feature) {
          score += query[base + position * width + feature] *
                   key[base + source * width + feature];
        }
        maximum = fmaxf(maximum, score * scale);
      }
      double denominator = 0.0;
      for (std::uint64_t source = 0; source <= position; ++source) {
        float score = 0.0F;
        for (std::uint64_t feature = 0; feature < width; ++feature) {
          score += query[base + position * width + feature] *
                   key[base + source * width + feature];
        }
        denominator += exp(static_cast<double>(score * scale - maximum));
      }
      double weighted_gradient = 0.0;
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
        const double probability =
            exp(static_cast<double>(score * scale - maximum)) / denominator;
        weighted_gradient += probability * probability_gradient;
        for (std::uint64_t feature = 0; feature < width; ++feature) {
          value_gradient[base + source * width + feature] +=
              static_cast<float>(probability) *
              gradient[base + position * width + feature];
        }
      }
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
        const double probability =
            exp(static_cast<double>(score * scale - maximum)) / denominator;
        const float score_gradient = static_cast<float>(
            probability * (probability_gradient - weighted_gradient));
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

__global__ void cross_entropy_loss_f32_kernel(
    const float* logits, const std::int64_t* targets, float* loss,
    std::uint64_t rows, std::uint64_t classes) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    float mean_loss = 0.0F;
    for (std::uint64_t row = 0; row < rows; ++row) {
      const float* row_logits = logits + row * classes;
      float maximum = row_logits[0];
      for (std::uint64_t column = 1; column < classes; ++column) {
        maximum = fmaxf(maximum, row_logits[column]);
      }
      double exponential_sum = 0.0;
      for (std::uint64_t column = 0; column < classes; ++column) {
        exponential_sum +=
            exp(static_cast<double>(row_logits[column] - maximum));
      }
      const float row_loss =
          static_cast<float>(log(exponential_sum)) +
          (maximum - row_logits[static_cast<std::uint64_t>(targets[row])]);
      mean_loss +=
          (row_loss - mean_loss) / static_cast<float>(row + 1);
    }
    loss[0] = mean_loss;
  }
}

__global__ void cross_entropy_loss_backward_f32_kernel(
    const float* logits, const std::int64_t* targets,
    const float* loss_gradient, float* logits_gradient, std::uint64_t rows,
    std::uint64_t classes) {
  const std::uint64_t row =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < rows) {
    const float* row_logits = logits + row * classes;
    float maximum = row_logits[0];
    for (std::uint64_t column = 1; column < classes; ++column) {
      maximum = fmaxf(maximum, row_logits[column]);
    }
    double exponential_sum = 0.0;
    for (std::uint64_t column = 0; column < classes; ++column) {
      exponential_sum +=
          exp(static_cast<double>(row_logits[column] - maximum));
    }
    const float scale = loss_gradient[0] / static_cast<float>(rows);
    for (std::uint64_t column = 0; column < classes; ++column) {
      const float probability =
          static_cast<float>(
              exp(static_cast<double>(row_logits[column] - maximum)) /
              exponential_sum);
      logits_gradient[row * classes + column] =
          scale * (probability -
                   (column == static_cast<std::uint64_t>(targets[row])));
    }
  }
}

__global__ void mean_squared_error_f32_kernel(const float* prediction,
                                              const float* target,
                                              float* output,
                                              std::uint64_t count) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    float sum = 0.0F;
    for (std::uint64_t index = 0; index < count; ++index) {
      const float difference = prediction[index] - target[index];
      sum += difference * difference;
    }
    output[0] = sum / static_cast<float>(count);
  }
}

__global__ void mean_squared_error_backward_f32_kernel(
    const float* prediction, const float* target, const float* loss_gradient,
    float* prediction_gradient, float* target_gradient, std::uint64_t count) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    const float gradient = (2.0F * loss_gradient[0] / static_cast<float>(count)) *
                           (prediction[index] - target[index]);
    prediction_gradient[index] = gradient;
    target_gradient[index] = -gradient;
  }
}

__global__ void adamw_f32_kernel(
    const float* gradient, float* parameter, float* first, float* second,
    float learning_rate, float beta1, float beta2, float epsilon,
    float weight_decay, float first_correction, float second_correction,
    std::uint64_t count) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    first[index] = beta1 * first[index] + (1.0F - beta1) * gradient[index];
    second[index] = beta2 * second[index] +
                    (1.0F - beta2) * gradient[index] * gradient[index];
    const float update =
        (first[index] / first_correction) /
            (sqrtf(second[index] / second_correction) + epsilon) +
        weight_decay * parameter[index];
    parameter[index] -= learning_rate * update;
  }
}

class CudaAddKernel final : public PreparedKernel {
 public:
  explicit CudaAddKernel(KernelRequest request) : request_(std::move(request)) {}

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
    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    const std::uint64_t count = outputs[0]->element_count();
    if (count == 0) {
      return;
    }
    constexpr unsigned int threads = 256;
    const std::uint64_t block_count = (count + threads - 1) / threads;
    if (block_count > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error("Add v1 CUDA launch exceeds grid limit");
    }
    add_f32_kernel<<<static_cast<unsigned int>(block_count), threads>>>(
        static_cast<const float*>(inputs[0]->data(request_.device)),
        static_cast<const float*>(inputs[1]->data(request_.device)),
        static_cast<float*>(outputs[0]->mutable_data(request_.device)), count);
    check_cuda(cudaGetLastError(), "Add v1 CUDA launch");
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

class CudaSplitHeadsKernel final : public PreparedKernel {
 public:
  explicit CudaSplitHeadsKernel(KernelRequest request, bool backward)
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
    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    const std::vector<std::int64_t>& split_shape =
        backward_ ? request_.input_shapes[0] : request_.output_shapes[0];
    const std::uint64_t count = outputs[0]->element_count();
    if (count == 0) {
      return;
    }
    constexpr unsigned int threads = 256;
    const std::uint64_t block_count = (count + threads - 1) / threads;
    if (block_count > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error("SplitHeads v1 CUDA launch exceeds grid limit");
    }
    split_heads_f32_kernel<<<static_cast<unsigned int>(block_count), threads>>>(
        static_cast<const float*>(inputs[0]->data(request_.device)),
        static_cast<float*>(outputs[0]->mutable_data(request_.device)),
        static_cast<std::uint64_t>(split_shape[1]),
        static_cast<std::uint64_t>(split_shape[2]),
        static_cast<std::uint64_t>(split_shape[3]), count, backward_);
    check_cuda(cudaGetLastError(), "SplitHeads v1 CUDA launch");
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

class CudaLinearKernel final : public PreparedKernel {
 public:
  explicit CudaLinearKernel(KernelRequest request)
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
    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    const std::uint64_t count = outputs[0]->element_count();
    if (count == 0) {
      return;
    }
    const std::uint64_t input_features =
        static_cast<std::uint64_t>(request_.input_shapes[1][1]);
    const std::uint64_t output_features =
        static_cast<std::uint64_t>(request_.input_shapes[1][0]);
    const std::uint64_t rows = count / output_features;
    constexpr unsigned int threads = 256;
    const std::uint64_t block_count = (count + threads - 1) / threads;
    if (block_count > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error("Linear v1 CUDA launch exceeds grid limit");
    }
    if (cublas_dimensions_fit(rows, input_features, output_features)) {
      const float alpha = 1.0F;
      const float beta = 0.0F;
      check_cublas(
          cublasSgemm(
              cublas_handle(request_.device.ordinal), CUBLAS_OP_T, CUBLAS_OP_N,
              static_cast<int>(output_features), static_cast<int>(rows),
              static_cast<int>(input_features), &alpha,
              static_cast<const float*>(inputs[1]->data(request_.device)),
              static_cast<int>(input_features),
              static_cast<const float*>(inputs[0]->data(request_.device)),
              static_cast<int>(input_features), &beta,
              static_cast<float*>(outputs[0]->mutable_data(request_.device)),
              static_cast<int>(output_features)),
          "Linear v1 cuBLAS GEMM");
      if (biased) {
        linear_bias_f32_kernel<<<static_cast<unsigned int>(block_count), threads>>>(
            static_cast<float*>(outputs[0]->mutable_data(request_.device)),
            static_cast<const float*>(inputs[2]->data(request_.device)),
            output_features, count);
        check_cuda(cudaGetLastError(), "Linear v1 CUDA bias launch");
      }
    } else {
      linear_f32_kernel<<<static_cast<unsigned int>(block_count), threads>>>(
          static_cast<const float*>(inputs[0]->data(request_.device)),
          static_cast<const float*>(inputs[1]->data(request_.device)),
          biased ? static_cast<const float*>(inputs[2]->data(request_.device))
                 : nullptr,
          static_cast<float*>(outputs[0]->mutable_data(request_.device)),
          input_features, output_features, count);
      check_cuda(cudaGetLastError(), "Linear v1 CUDA launch");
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

class CudaLinearBackwardKernel final : public PreparedKernel {
 public:
  explicit CudaLinearBackwardKernel(KernelRequest request)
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

    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    constexpr unsigned int threads = 256;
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
    const std::uint64_t input_count = outputs[0]->element_count();
    const std::uint64_t weight_count = outputs[1]->element_count();
    const std::uint64_t bias_count = biased ? outputs[2]->element_count() : 0;
    const std::uint64_t input_blocks = (input_count + threads - 1) / threads;
    const std::uint64_t weight_blocks = (weight_count + threads - 1) / threads;
    const std::uint64_t bias_blocks = (bias_count + threads - 1) / threads;
    if (input_blocks > std::numeric_limits<unsigned int>::max() ||
        weight_blocks > std::numeric_limits<unsigned int>::max() ||
        bias_blocks > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error("LinearBackward v1 CUDA launch exceeds grid limit");
    }
    const std::size_t output_gradient_index = biased ? 3 : 2;
    const bool use_cublas =
        cublas_dimensions_fit(rows, input_features, output_features);
    if (use_cublas) {
      const float alpha = 1.0F;
      const float beta = 0.0F;
      cublasHandle_t handle = cublas_handle(request_.device.ordinal);
      check_cublas(
          cublasSgemm(
              handle, CUBLAS_OP_N, CUBLAS_OP_N,
              static_cast<int>(input_features), static_cast<int>(rows),
              static_cast<int>(output_features), &alpha,
              static_cast<const float*>(inputs[1]->data(request_.device)),
              static_cast<int>(input_features),
              static_cast<const float*>(
                  inputs[output_gradient_index]->data(request_.device)),
              static_cast<int>(output_features), &beta,
              static_cast<float*>(outputs[0]->mutable_data(request_.device)),
              static_cast<int>(input_features)),
          "LinearBackward v1 cuBLAS input-gradient GEMM");
      check_cublas(
          cublasSgemm(
              handle, CUBLAS_OP_N, CUBLAS_OP_T,
              static_cast<int>(input_features),
              static_cast<int>(output_features), static_cast<int>(rows), &alpha,
              static_cast<const float*>(inputs[0]->data(request_.device)),
              static_cast<int>(input_features),
              static_cast<const float*>(
                  inputs[output_gradient_index]->data(request_.device)),
              static_cast<int>(output_features), &beta,
              static_cast<float*>(outputs[1]->mutable_data(request_.device)),
              static_cast<int>(input_features)),
          "LinearBackward v1 cuBLAS weight-gradient GEMM");
    } else if (input_count != 0) {
      linear_backward_input_f32_kernel<<<
          static_cast<unsigned int>(input_blocks), threads>>>(
          static_cast<const float*>(inputs[1]->data(request_.device)),
          static_cast<const float*>(
              inputs[output_gradient_index]->data(request_.device)),
          static_cast<float*>(outputs[0]->mutable_data(request_.device)),
          input_features, output_features, input_count);
      check_cuda(cudaGetLastError(),
                 "LinearBackward v1 CUDA input-gradient launch");
    }
    if (!use_cublas && weight_count != 0) {
      linear_backward_weight_f32_kernel<<<
          static_cast<unsigned int>(weight_blocks), threads>>>(
          static_cast<const float*>(inputs[0]->data(request_.device)),
          static_cast<const float*>(
              inputs[output_gradient_index]->data(request_.device)),
          static_cast<float*>(outputs[1]->mutable_data(request_.device)), rows,
          input_features, output_features, weight_count);
      check_cuda(cudaGetLastError(),
                 "LinearBackward v1 CUDA weight-gradient launch");
    }
    if (bias_count != 0) {
      linear_backward_bias_f32_kernel<<<
          static_cast<unsigned int>(bias_blocks), threads>>>(
          static_cast<const float*>(
              inputs[output_gradient_index]->data(request_.device)),
          static_cast<float*>(outputs[2]->mutable_data(request_.device)), rows,
          output_features);
      check_cuda(cudaGetLastError(),
                 "LinearBackward v1 CUDA bias-gradient launch");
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

void validate_embedding_indices(const Blob& indices, Device device,
                                std::int64_t vocabulary,
                                const char* operation) {
  const std::uint64_t count = indices.element_count();
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(std::int64_t)) {
    throw std::overflow_error(std::string(operation) +
                              " index count exceeds address space");
  }
  std::vector<std::int64_t> host(static_cast<std::size_t>(count));
  if (count != 0) {
    check_cuda(cudaMemcpy(host.data(), indices.data(device),
                          host.size() * sizeof(std::int64_t),
                          cudaMemcpyDeviceToHost),
               operation);
  }
  for (const std::int64_t index : host) {
    if (index < 0 || index >= vocabulary) {
      throw std::out_of_range(std::string(operation) +
                              " index is outside the vocabulary");
    }
  }
}

class CudaEmbeddingKernel final : public PreparedKernel {
 public:
  explicit CudaEmbeddingKernel(KernelRequest request)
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
    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    validate_embedding_indices(*inputs[0], request_.device,
                               request_.input_shapes[1][0], "Embedding v1");
    const std::uint64_t count = outputs[0]->element_count();
    if (count == 0) {
      return;
    }
    constexpr unsigned int threads = 256;
    const std::uint64_t block_count = (count + threads - 1) / threads;
    if (block_count > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error("Embedding v1 CUDA launch exceeds grid limit");
    }
    embedding_f32_kernel<<<static_cast<unsigned int>(block_count), threads>>>(
        static_cast<const std::int64_t*>(inputs[0]->data(request_.device)),
        static_cast<const float*>(inputs[1]->data(request_.device)),
        static_cast<float*>(outputs[0]->mutable_data(request_.device)),
        static_cast<std::uint64_t>(request_.input_shapes[1][1]), count);
    check_cuda(cudaGetLastError(), "Embedding v1 CUDA launch");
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

class CudaEmbeddingBackwardKernel final : public PreparedKernel {
 public:
  explicit CudaEmbeddingBackwardKernel(KernelRequest request)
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
    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    validate_embedding_indices(*inputs[0], request_.device,
                               request_.output_shapes[0][0],
                               "EmbeddingBackward v1");
    const std::uint64_t count = outputs[0]->element_count();
    if (count == 0) {
      return;
    }
    constexpr unsigned int threads = 256;
    const std::uint64_t block_count = (count + threads - 1) / threads;
    if (block_count > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error(
          "EmbeddingBackward v1 CUDA launch exceeds grid limit");
    }
    embedding_backward_f32_kernel<<<
        static_cast<unsigned int>(block_count), threads>>>(
        static_cast<const std::int64_t*>(inputs[0]->data(request_.device)),
        static_cast<const float*>(inputs[1]->data(request_.device)),
        static_cast<float*>(outputs[0]->mutable_data(request_.device)),
        inputs[0]->element_count(),
        static_cast<std::uint64_t>(request_.output_shapes[0][1]), count);
    check_cuda(cudaGetLastError(), "EmbeddingBackward v1 CUDA launch");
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

class CudaLayerNormKernel final : public PreparedKernel {
 public:
  explicit CudaLayerNormKernel(KernelRequest request)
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
    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    const std::uint64_t width =
        static_cast<std::uint64_t>(request_.input_shapes[0].back());
    const std::uint64_t rows = inputs[0]->element_count() / width;
    constexpr unsigned int threads = 128;
    const std::uint64_t block_count = (rows + threads - 1) / threads;
    if (block_count > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error("LayerNorm v1 CUDA launch exceeds grid limit");
    }
    if (rows != 0) {
      layer_norm_f32_kernel<<<static_cast<unsigned int>(block_count), threads>>>(
          static_cast<const float*>(inputs[0]->data(request_.device)),
          static_cast<const float*>(inputs[1]->data(request_.device)),
          static_cast<const float*>(inputs[2]->data(request_.device)),
          static_cast<float*>(outputs[0]->mutable_data(request_.device)), rows,
          width, static_cast<float>(request_.attributes.at("epsilon")));
      check_cuda(cudaGetLastError(), "LayerNorm v1 CUDA launch");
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

class CudaLayerNormBackwardKernel final : public PreparedKernel {
 public:
  explicit CudaLayerNormBackwardKernel(KernelRequest request)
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
    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    const std::uint64_t width =
        static_cast<std::uint64_t>(request_.input_shapes[0].back());
    const std::uint64_t rows = inputs[0]->element_count() / width;
    constexpr unsigned int threads = 128;
    const std::uint64_t row_blocks = (rows + threads - 1) / threads;
    const std::uint64_t width_blocks = (width + threads - 1) / threads;
    if (row_blocks > std::numeric_limits<unsigned int>::max() ||
        width_blocks > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error(
          "LayerNormBackward v1 CUDA launch exceeds grid limit");
    }
    const float epsilon =
        static_cast<float>(request_.attributes.at("epsilon"));
    if (rows != 0) {
      layer_norm_backward_input_f32_kernel<<<
          static_cast<unsigned int>(row_blocks), threads>>>(
          static_cast<const float*>(inputs[0]->data(request_.device)),
          static_cast<const float*>(inputs[1]->data(request_.device)),
          static_cast<const float*>(inputs[2]->data(request_.device)),
          static_cast<float*>(outputs[0]->mutable_data(request_.device)), rows,
          width, epsilon);
      check_cuda(cudaGetLastError(),
                 "LayerNormBackward v1 CUDA input-gradient launch");
    }
    layer_norm_backward_parameter_f32_kernel<<<
        static_cast<unsigned int>(width_blocks), threads>>>(
        static_cast<const float*>(inputs[0]->data(request_.device)),
        static_cast<const float*>(inputs[2]->data(request_.device)),
        static_cast<float*>(outputs[1]->mutable_data(request_.device)),
        static_cast<float*>(outputs[2]->mutable_data(request_.device)), rows,
        width, epsilon);
    check_cuda(cudaGetLastError(),
               "LayerNormBackward v1 CUDA parameter-gradient launch");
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

class CudaGeluKernel final : public PreparedKernel {
 public:
  explicit CudaGeluKernel(KernelRequest request) : request_(std::move(request)) {}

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
    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    const std::uint64_t count = inputs[0]->element_count();
    if (count == 0) {
      return;
    }
    constexpr unsigned int threads = 256;
    const std::uint64_t block_count = (count + threads - 1) / threads;
    if (block_count > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error("GELU v1 CUDA launch exceeds grid limit");
    }
    gelu_f32_kernel<<<static_cast<unsigned int>(block_count), threads>>>(
        static_cast<const float*>(inputs[0]->data(request_.device)),
        static_cast<float*>(outputs[0]->mutable_data(request_.device)), count);
    check_cuda(cudaGetLastError(), "GELU v1 CUDA launch");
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

class CudaGeluBackwardKernel final : public PreparedKernel {
 public:
  explicit CudaGeluBackwardKernel(KernelRequest request)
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
    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    const std::uint64_t count = inputs[0]->element_count();
    if (count == 0) {
      return;
    }
    constexpr unsigned int threads = 256;
    const std::uint64_t block_count = (count + threads - 1) / threads;
    if (block_count > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error(
          "GELUBackward v1 CUDA launch exceeds grid limit");
    }
    gelu_backward_f32_kernel<<<static_cast<unsigned int>(block_count), threads>>>(
        static_cast<const float*>(inputs[0]->data(request_.device)),
        static_cast<const float*>(inputs[1]->data(request_.device)),
        static_cast<float*>(outputs[0]->mutable_data(request_.device)), count);
    check_cuda(cudaGetLastError(), "GELUBackward v1 CUDA launch");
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

class CudaCausalSelfAttentionKernel final : public PreparedKernel {
 public:
  explicit CudaCausalSelfAttentionKernel(KernelRequest request)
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
    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    const std::uint64_t sequence =
        static_cast<std::uint64_t>(request_.input_shapes[0][2]);
    const std::uint64_t width =
        static_cast<std::uint64_t>(request_.input_shapes[0][3]);
    const std::uint64_t count = inputs[0]->element_count() / width;
    const std::uint64_t batch_count = count / sequence;
    constexpr unsigned int threads = 128;
    const std::uint64_t block_count = (count + threads - 1) / threads;
    if (block_count > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error(
          "CausalSelfAttention v1 CUDA launch exceeds grid limit");
    }
    if (!cublas_dimensions_fit(batch_count, sequence, width)) {
      causal_self_attention_f32_kernel<<<
          static_cast<unsigned int>(block_count), threads>>>(
          static_cast<const float*>(inputs[0]->data(request_.device)),
          static_cast<const float*>(inputs[1]->data(request_.device)),
          static_cast<const float*>(inputs[2]->data(request_.device)),
          static_cast<float*>(outputs[0]->mutable_data(request_.device)),
          sequence, width, count);
      check_cuda(cudaGetLastError(), "CausalSelfAttention v1 CUDA launch");
      return;
    }
    if (batch_count > std::numeric_limits<std::uint64_t>::max() / sequence /
                          sequence / sizeof(float)) {
      throw std::overflow_error("CausalSelfAttention temporary size overflow");
    }
    CudaBuffer probabilities_buffer(batch_count * sequence * sequence *
                                    sizeof(float));
    auto* probabilities = static_cast<float*>(probabilities_buffer.get());
    const float scale = 1.0F / std::sqrt(static_cast<float>(width));
    const float one = 1.0F;
    const float zero = 0.0F;
    cublasHandle_t handle = cublas_handle(request_.device.ordinal);
    check_cublas(
        cublasSgemmStridedBatched(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(sequence),
            static_cast<int>(sequence), static_cast<int>(width), &scale,
            static_cast<const float*>(inputs[1]->data(request_.device)),
            static_cast<int>(width), static_cast<long long>(sequence * width),
            static_cast<const float*>(inputs[0]->data(request_.device)),
            static_cast<int>(width), static_cast<long long>(sequence * width),
            &zero, probabilities, static_cast<int>(sequence),
            static_cast<long long>(sequence * sequence),
            static_cast<int>(batch_count)),
        "CausalSelfAttention v1 cuBLAS score GEMM");
    causal_softmax_f32_kernel<<<static_cast<unsigned int>(block_count), threads>>>(
        probabilities, sequence, count);
    check_cuda(cudaGetLastError(), "CausalSelfAttention v1 CUDA softmax launch");
    check_cublas(
        cublasSgemmStridedBatched(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(width),
            static_cast<int>(sequence), static_cast<int>(sequence), &one,
            static_cast<const float*>(inputs[2]->data(request_.device)),
            static_cast<int>(width), static_cast<long long>(sequence * width),
            probabilities, static_cast<int>(sequence),
            static_cast<long long>(sequence * sequence), &zero,
            static_cast<float*>(outputs[0]->mutable_data(request_.device)),
            static_cast<int>(width), static_cast<long long>(sequence * width),
            static_cast<int>(batch_count)),
        "CausalSelfAttention v1 cuBLAS output GEMM");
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

class CudaCausalSelfAttentionBackwardKernel final : public PreparedKernel {
 public:
  explicit CudaCausalSelfAttentionBackwardKernel(KernelRequest request)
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
    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    const std::uint64_t sequence =
        static_cast<std::uint64_t>(request_.input_shapes[0][2]);
    const std::uint64_t width =
        static_cast<std::uint64_t>(request_.input_shapes[0][3]);
    const std::uint64_t rows =
        inputs[0]->element_count() / (sequence * width);
    constexpr unsigned int threads = 128;
    const std::uint64_t block_count = (rows + threads - 1) / threads;
    if (block_count > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error(
          "CausalSelfAttentionBackward v1 CUDA launch exceeds grid limit");
    }
    if (!cublas_dimensions_fit(rows, sequence, width)) {
      causal_self_attention_backward_f32_kernel<<<
          static_cast<unsigned int>(block_count), threads>>>(
          static_cast<const float*>(inputs[0]->data(request_.device)),
          static_cast<const float*>(inputs[1]->data(request_.device)),
          static_cast<const float*>(inputs[2]->data(request_.device)),
          static_cast<const float*>(inputs[3]->data(request_.device)),
          static_cast<float*>(outputs[0]->mutable_data(request_.device)),
          static_cast<float*>(outputs[1]->mutable_data(request_.device)),
          static_cast<float*>(outputs[2]->mutable_data(request_.device)),
          sequence, width, rows);
      check_cuda(cudaGetLastError(),
                 "CausalSelfAttentionBackward v1 CUDA launch");
      return;
    }
    if (rows > std::numeric_limits<std::uint64_t>::max() / sequence / sequence /
                   (2U * sizeof(float))) {
      throw std::overflow_error(
          "CausalSelfAttentionBackward temporary size overflow");
    }
    const std::uint64_t matrix_count = rows * sequence * sequence;
    CudaBuffer temporary_buffer(matrix_count * 2U * sizeof(float));
    auto* probabilities = static_cast<float*>(temporary_buffer.get());
    float* score_gradient = probabilities + matrix_count;
    const float scale = 1.0F / std::sqrt(static_cast<float>(width));
    const float one = 1.0F;
    const float zero = 0.0F;
    cublasHandle_t handle = cublas_handle(request_.device.ordinal);
    const auto vector_stride = static_cast<long long>(sequence * width);
    const auto matrix_stride = static_cast<long long>(sequence * sequence);
    const int batch_count = static_cast<int>(rows);
    check_cublas(
        cublasSgemmStridedBatched(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(sequence),
            static_cast<int>(sequence), static_cast<int>(width), &scale,
            static_cast<const float*>(inputs[1]->data(request_.device)),
            static_cast<int>(width), vector_stride,
            static_cast<const float*>(inputs[0]->data(request_.device)),
            static_cast<int>(width), vector_stride, &zero, probabilities,
            static_cast<int>(sequence), matrix_stride, batch_count),
        "CausalSelfAttentionBackward v1 cuBLAS score GEMM");
    const std::uint64_t softmax_count = rows * sequence;
    const std::uint64_t softmax_blocks =
        (softmax_count + threads - 1) / threads;
    if (softmax_blocks > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error(
          "CausalSelfAttentionBackward softmax launch exceeds grid limit");
    }
    causal_softmax_f32_kernel<<<static_cast<unsigned int>(softmax_blocks),
                                threads>>>(probabilities, sequence,
                                           softmax_count);
    check_cuda(cudaGetLastError(),
               "CausalSelfAttentionBackward v1 CUDA softmax launch");
    check_cublas(
        cublasSgemmStridedBatched(
            handle, CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(width),
            static_cast<int>(sequence), static_cast<int>(sequence), &one,
            static_cast<const float*>(inputs[3]->data(request_.device)),
            static_cast<int>(width), vector_stride, probabilities,
            static_cast<int>(sequence), matrix_stride, &zero,
            static_cast<float*>(outputs[2]->mutable_data(request_.device)),
            static_cast<int>(width), vector_stride, batch_count),
        "CausalSelfAttentionBackward v1 cuBLAS value-gradient GEMM");
    check_cublas(
        cublasSgemmStridedBatched(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(sequence),
            static_cast<int>(sequence), static_cast<int>(width), &one,
            static_cast<const float*>(inputs[2]->data(request_.device)),
            static_cast<int>(width), vector_stride,
            static_cast<const float*>(inputs[3]->data(request_.device)),
            static_cast<int>(width), vector_stride, &zero, score_gradient,
            static_cast<int>(sequence), matrix_stride, batch_count),
        "CausalSelfAttentionBackward v1 cuBLAS probability-gradient GEMM");
    causal_softmax_backward_f32_kernel<<<
        static_cast<unsigned int>(softmax_blocks), threads>>>(
        probabilities, score_gradient, sequence, softmax_count, scale);
    check_cuda(cudaGetLastError(),
               "CausalSelfAttentionBackward v1 CUDA softmax-gradient launch");
    check_cublas(
        cublasSgemmStridedBatched(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(width),
            static_cast<int>(sequence), static_cast<int>(sequence), &one,
            static_cast<const float*>(inputs[1]->data(request_.device)),
            static_cast<int>(width), vector_stride, score_gradient,
            static_cast<int>(sequence), matrix_stride, &zero,
            static_cast<float*>(outputs[0]->mutable_data(request_.device)),
            static_cast<int>(width), vector_stride, batch_count),
        "CausalSelfAttentionBackward v1 cuBLAS query-gradient GEMM");
    check_cublas(
        cublasSgemmStridedBatched(
            handle, CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(width),
            static_cast<int>(sequence), static_cast<int>(sequence), &one,
            static_cast<const float*>(inputs[0]->data(request_.device)),
            static_cast<int>(width), vector_stride, score_gradient,
            static_cast<int>(sequence), matrix_stride, &zero,
            static_cast<float*>(outputs[1]->mutable_data(request_.device)),
            static_cast<int>(width), vector_stride, batch_count),
        "CausalSelfAttentionBackward v1 cuBLAS key-gradient GEMM");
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

class CudaCrossEntropyLossKernel final : public PreparedKernel {
 public:
  explicit CudaCrossEntropyLossKernel(KernelRequest request)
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
    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    const std::uint64_t classes =
        static_cast<std::uint64_t>(request_.input_shapes[0].back());
    validate_embedding_indices(*inputs[1], request_.device,
                               request_.input_shapes[0].back(),
                               "CrossEntropyLoss v1");
    cross_entropy_loss_f32_kernel<<<1, 1>>>(
        static_cast<const float*>(inputs[0]->data(request_.device)),
        static_cast<const std::int64_t*>(inputs[1]->data(request_.device)),
        static_cast<float*>(outputs[0]->mutable_data(request_.device)),
        inputs[1]->element_count(), classes);
    check_cuda(cudaGetLastError(), "CrossEntropyLoss v1 CUDA launch");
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

class CudaCrossEntropyLossBackwardKernel final : public PreparedKernel {
 public:
  explicit CudaCrossEntropyLossBackwardKernel(KernelRequest request)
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
    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    const std::uint64_t rows = inputs[1]->element_count();
    const std::uint64_t classes =
        static_cast<std::uint64_t>(request_.input_shapes[0].back());
    validate_embedding_indices(*inputs[1], request_.device,
                               request_.input_shapes[0].back(),
                               "CrossEntropyLossBackward v1");
    constexpr unsigned int threads = 256;
    const std::uint64_t block_count = (rows + threads - 1) / threads;
    if (block_count > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error(
          "CrossEntropyLossBackward v1 CUDA launch exceeds grid limit");
    }
    cross_entropy_loss_backward_f32_kernel<<<
        static_cast<unsigned int>(block_count), threads>>>(
        static_cast<const float*>(inputs[0]->data(request_.device)),
        static_cast<const std::int64_t*>(inputs[1]->data(request_.device)),
        static_cast<const float*>(inputs[2]->data(request_.device)),
        static_cast<float*>(outputs[0]->mutable_data(request_.device)), rows,
        classes);
    check_cuda(cudaGetLastError(),
               "CrossEntropyLossBackward v1 CUDA launch");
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

class CudaMeanSquaredErrorKernel final : public PreparedKernel {
 public:
  explicit CudaMeanSquaredErrorKernel(KernelRequest request)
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
    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    mean_squared_error_f32_kernel<<<1, 1>>>(
        static_cast<const float*>(inputs[0]->data(request_.device)),
        static_cast<const float*>(inputs[1]->data(request_.device)),
        static_cast<float*>(outputs[0]->mutable_data(request_.device)),
        inputs[0]->element_count());
    check_cuda(cudaGetLastError(), "MeanSquaredError v1 CUDA launch");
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

class CudaMeanSquaredErrorBackwardKernel final : public PreparedKernel {
 public:
  explicit CudaMeanSquaredErrorBackwardKernel(KernelRequest request)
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
    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    const std::uint64_t count = inputs[0]->element_count();
    constexpr unsigned int threads = 256;
    const std::uint64_t block_count = (count + threads - 1) / threads;
    if (block_count > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error(
          "MeanSquaredErrorBackward v1 CUDA launch exceeds grid limit");
    }
    mean_squared_error_backward_f32_kernel<<<
        static_cast<unsigned int>(block_count), threads>>>(
        static_cast<const float*>(inputs[0]->data(request_.device)),
        static_cast<const float*>(inputs[1]->data(request_.device)),
        static_cast<const float*>(inputs[2]->data(request_.device)),
        static_cast<float*>(outputs[0]->mutable_data(request_.device)),
        static_cast<float*>(outputs[1]->mutable_data(request_.device)), count);
    check_cuda(cudaGetLastError(), "MeanSquaredErrorBackward v1 CUDA launch");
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

class CudaAdamWKernel final : public PreparedKernel {
 public:
  explicit CudaAdamWKernel(KernelRequest request)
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

    check_cuda(cudaSetDevice(request_.device.ordinal), "cudaSetDevice");
    const std::uint64_t count = outputs[0]->element_count();
    if (count == 0) {
      return;
    }
    constexpr unsigned int threads = 256;
    const std::uint64_t block_count = (count + threads - 1) / threads;
    if (block_count > std::numeric_limits<unsigned int>::max()) {
      throw std::overflow_error("AdamW v1 CUDA launch exceeds grid limit");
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
    adamw_f32_kernel<<<static_cast<unsigned int>(block_count), threads>>>(
        static_cast<const float*>(inputs[0]->data(request_.device)),
        static_cast<float*>(outputs[0]->mutable_data(request_.device)),
        static_cast<float*>(outputs[1]->mutable_data(request_.device)),
        static_cast<float*>(outputs[2]->mutable_data(request_.device)),
        learning_rate, beta1, beta2, epsilon, weight_decay, first_correction,
        second_correction, count);
    check_cuda(cudaGetLastError(), "AdamW v1 CUDA launch");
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

class CudaBackend final : public Backend {
 public:
  BackendCapabilities capabilities() const override {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess) {
      (void)cudaGetLastError();
      return {"cuda", false, {}};
    }

    std::vector<Device> devices;
    devices.reserve(static_cast<std::size_t>(device_count));
    for (int ordinal = 0; ordinal < device_count; ++ordinal) {
      devices.push_back(
          {DeviceType::kCuda, static_cast<std::int32_t>(ordinal)});
    }
    return {"cuda", !devices.empty(), std::move(devices)};
  }

  void* allocate(Device device, std::uint64_t byte_size) override {
    select_cuda_device(device);
    if (byte_size == 0) {
      return nullptr;
    }
    require_addressable(byte_size);
    void* pointer = nullptr;
    check_cuda(cudaMalloc(&pointer, static_cast<std::size_t>(byte_size)),
               "cudaMalloc");
    return pointer;
  }

  void deallocate(Device device, void* pointer) override {
    select_cuda_device(device);
    check_cuda(cudaFree(pointer), "cudaFree");
  }

  void copy(void* destination, Device destination_device, const void* source,
            Device source_device, std::uint64_t byte_size) override {
    const cudaMemcpyKind kind = copy_kind(destination_device, source_device);
    const Device selected = destination_device.type == DeviceType::kCuda
                                ? destination_device
                                : source_device;
    select_cuda_device(selected);
    if (byte_size == 0) {
      return;
    }
    if (destination == nullptr || source == nullptr) {
      throw std::invalid_argument("CUDA copy pointers must not be null");
    }
    require_addressable(byte_size);
    check_cuda(cudaMemcpy(destination, source,
                          static_cast<std::size_t>(byte_size), kind),
               "cudaMemcpy");
  }

  void synchronize(Device device) override {
    select_cuda_device(device);
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  }

  std::unique_ptr<PreparedKernel> prepare(
      const KernelRequest& request) override {
    select_cuda_device(request.device);
    if (request.version != 1 || request.dtype != DType::kFloat32 ||
        !request.deterministic) {
      throw std::invalid_argument("CUDA backend does not support kernel request");
    }
    if (has_negative_extent(request)) {
      throw std::invalid_argument("CUDA kernel shapes must be nonnegative");
    }
    if (request.mode == ExecutionMode::kInference &&
        request.operation == "Add" && request.input_shapes.size() == 2 &&
        request.output_shapes.size() == 1 &&
        request.input_shapes[0] == request.input_shapes[1] &&
        request.input_shapes[0] == request.output_shapes[0]) {
      return std::make_unique<CudaAddKernel>(request);
    }
    if (request.operation == "SplitHeads" &&
        request.mode == ExecutionMode::kInference &&
        request.input_shapes.size() == 1 && request.output_shapes.size() == 1 &&
        request.input_shapes[0].size() == 3 &&
        request.output_shapes[0].size() == 4 &&
        request.attributes.size() == 1 &&
        request.attributes.count("heads") == 1) {
      const std::int64_t heads = request.output_shapes[0][1];
      if (heads > 0 && request.attributes.at("heads") == static_cast<double>(heads) &&
          request.input_shapes[0][2] > 0 &&
          request.input_shapes[0][2] % heads == 0 &&
          request.output_shapes[0] ==
              std::vector<std::int64_t>{request.input_shapes[0][0], heads,
                                        request.input_shapes[0][1],
                                        request.input_shapes[0][2] / heads}) {
        return std::make_unique<CudaSplitHeadsKernel>(request, false);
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
        return std::make_unique<CudaSplitHeadsKernel>(request, true);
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
        return std::make_unique<CudaSplitHeadsKernel>(request, true);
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
        return std::make_unique<CudaSplitHeadsKernel>(request, false);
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
        return std::make_unique<CudaLinearKernel>(request);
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
        return std::make_unique<CudaLinearBackwardKernel>(request);
      }
    }
    if (request.mode == ExecutionMode::kInference &&
        request.operation == "Embedding" &&
        request.input_shapes.size() == 2 && request.output_shapes.size() == 1 &&
        request.input_shapes[1].size() == 2 && request.input_shapes[1][0] > 0) {
      std::vector<std::int64_t> expected = request.input_shapes[0];
      expected.push_back(request.input_shapes[1][1]);
      if (request.output_shapes[0] == expected) {
        return std::make_unique<CudaEmbeddingKernel>(request);
      }
    }
    if (request.mode == ExecutionMode::kTraining &&
        request.operation == "EmbeddingBackward" &&
        request.input_shapes.size() == 2 && request.output_shapes.size() == 1 &&
        request.output_shapes[0].size() == 2 && request.output_shapes[0][0] > 0) {
      std::vector<std::int64_t> expected = request.input_shapes[0];
      expected.push_back(request.output_shapes[0][1]);
      if (request.input_shapes[1] == expected) {
        return std::make_unique<CudaEmbeddingBackwardKernel>(request);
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
      return std::make_unique<CudaLayerNormKernel>(request);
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
      return std::make_unique<CudaLayerNormBackwardKernel>(request);
    }
    if (request.mode == ExecutionMode::kInference &&
        request.operation == "GELU" && request.input_shapes.size() == 1 &&
        request.output_shapes.size() == 1 &&
        request.output_shapes[0] == request.input_shapes[0] &&
        request.attributes.empty()) {
      return std::make_unique<CudaGeluKernel>(request);
    }
    if (request.mode == ExecutionMode::kTraining &&
        request.operation == "GELUBackward" &&
        request.input_shapes.size() == 2 && request.output_shapes.size() == 1 &&
        request.input_shapes[1] == request.input_shapes[0] &&
        request.output_shapes[0] == request.input_shapes[0] &&
        request.attributes.empty()) {
      return std::make_unique<CudaGeluBackwardKernel>(request);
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
      return std::make_unique<CudaCausalSelfAttentionKernel>(request);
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
      return std::make_unique<CudaCausalSelfAttentionBackwardKernel>(request);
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
        return std::make_unique<CudaCrossEntropyLossKernel>(request);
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
        return std::make_unique<CudaCrossEntropyLossBackwardKernel>(request);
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
      return std::make_unique<CudaMeanSquaredErrorKernel>(request);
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
      return std::make_unique<CudaMeanSquaredErrorBackwardKernel>(request);
    }
    if (request.mode == ExecutionMode::kTraining &&
        request.operation == "AdamW" && request.input_shapes.size() == 1 &&
        request.output_shapes.size() == 3 &&
        request.output_shapes[0] == request.input_shapes[0] &&
        request.output_shapes[1] == request.input_shapes[0] &&
        request.output_shapes[2] == request.input_shapes[0] &&
        valid_adamw_attributes(request)) {
      return std::make_unique<CudaAdamWKernel>(request);
    }
    throw std::invalid_argument("CUDA backend does not support kernel request");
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

  static void require_addressable(std::uint64_t byte_size) {
    if (byte_size > std::numeric_limits<std::size_t>::max()) {
      throw std::overflow_error("CUDA byte size exceeds address space");
    }
  }

  static void select_cuda_device(Device device) {
    if (device.type != DeviceType::kCuda || device.ordinal < 0) {
      throw std::invalid_argument("CUDA backend requires a CUDA device");
    }
    int device_count = 0;
    check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (device.ordinal >= device_count) {
      throw std::invalid_argument("CUDA device ordinal is unavailable");
    }
    check_cuda(cudaSetDevice(device.ordinal), "cudaSetDevice");
  }

  static cudaMemcpyKind copy_kind(Device destination, Device source) {
    const Device cpu{DeviceType::kCpu, 0};
    const bool destination_cpu = destination == cpu;
    const bool source_cpu = source == cpu;
    if (destination_cpu && source.type == DeviceType::kCuda) {
      return cudaMemcpyDeviceToHost;
    }
    if (destination.type == DeviceType::kCuda && source_cpu) {
      return cudaMemcpyHostToDevice;
    }
    if (destination.type == DeviceType::kCuda &&
        source.type == DeviceType::kCuda && destination == source) {
      return cudaMemcpyDeviceToDevice;
    }
    throw std::invalid_argument(
        "CUDA copy requires cpu:0 and/or one matching CUDA device");
  }
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend() {
  return std::make_unique<CudaBackend>();
}

}  // namespace caffe
