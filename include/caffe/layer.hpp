#ifndef CAFFE_LAYER_HPP_
#define CAFFE_LAYER_HPP_

#include "caffe/backend.hpp"

#include <memory>
#include <utility>

namespace caffe {

class ExecutionContext {
 public:
  ExecutionContext(std::shared_ptr<Backend> backend, Device device);

  const std::shared_ptr<Backend>& backend() const { return backend_; }
  Device device() const { return device_; }
  void execute(const KernelRequest& request,
               const std::vector<const Blob*>& inputs,
               const std::vector<Blob*>& outputs) const;

 private:
  std::shared_ptr<Backend> backend_;
  Device device_;
};

class AddLayer {
 public:
  Blob forward(const ExecutionContext& context, const Blob& left,
               const Blob& right) const;
  std::pair<Blob, Blob> backward(const Blob& output_gradient) const;
};

struct LinearGradients {
  Blob input;
  Blob weight;
  Blob bias;
};

class LinearLayer {
 public:
  Blob forward(const ExecutionContext& context, const Blob& input,
               const Blob& weight) const;
  Blob forward(const ExecutionContext& context, const Blob& input,
               const Blob& weight, const Blob& bias) const;
  std::pair<Blob, Blob> backward(const ExecutionContext& context,
                                 const Blob& input, const Blob& weight,
                                 const Blob& output_gradient) const;
  LinearGradients backward(const ExecutionContext& context, const Blob& input,
                           const Blob& weight, const Blob& bias,
                           const Blob& output_gradient) const;
};

class EmbeddingLayer {
 public:
  Blob forward(const ExecutionContext& context, const Blob& indices,
               const Blob& weight) const;
  Blob backward(const ExecutionContext& context, const Blob& indices,
                const Blob& weight, const Blob& output_gradient) const;
};

struct LayerNormGradients {
  Blob input;
  Blob scale;
  Blob bias;
};

class LayerNormLayer {
 public:
  explicit LayerNormLayer(float epsilon);

  Blob forward(const ExecutionContext& context, const Blob& input,
               const Blob& scale, const Blob& bias) const;
  LayerNormGradients backward(const ExecutionContext& context,
                              const Blob& input, const Blob& scale,
                              const Blob& output_gradient) const;

 private:
  float epsilon_;
};

class GeluLayer {
 public:
  Blob forward(const ExecutionContext& context, const Blob& input) const;
  Blob backward(const ExecutionContext& context, const Blob& input,
                const Blob& output_gradient) const;
};

class SplitHeadsLayer {
 public:
  explicit SplitHeadsLayer(std::int64_t heads);

  Blob forward(const ExecutionContext& context, const Blob& input) const;
  Blob backward(const ExecutionContext& context,
                const Blob& output_gradient) const;

 private:
  std::int64_t heads_;
};

class MergeHeadsLayer {
 public:
  Blob forward(const ExecutionContext& context, const Blob& input) const;
  Blob backward(const ExecutionContext& context, const Blob& input,
                const Blob& output_gradient) const;
};

struct CausalSelfAttentionGradients {
  Blob query;
  Blob key;
  Blob value;
};

class CausalSelfAttentionLayer {
 public:
  Blob forward(const ExecutionContext& context, const Blob& query,
               const Blob& key, const Blob& value) const;
  CausalSelfAttentionGradients backward(
      const ExecutionContext& context, const Blob& query, const Blob& key,
      const Blob& value, const Blob& output_gradient) const;
};

class CrossEntropyLossLayer {
 public:
  Blob forward(const ExecutionContext& context, const Blob& logits,
               const Blob& targets) const;
  Blob backward(const ExecutionContext& context, const Blob& logits,
                const Blob& targets, const Blob& loss_gradient) const;
};

class MeanSquaredErrorLayer {
 public:
  Blob forward(const ExecutionContext& context, const Blob& prediction,
               const Blob& target) const;
  std::pair<Blob, Blob> backward(const ExecutionContext& context,
                                 const Blob& prediction, const Blob& target,
                                 const Blob& loss_gradient) const;
};

}  // namespace caffe

#endif  // CAFFE_LAYER_HPP_
