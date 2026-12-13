#ifndef CAFFE_MODELS_QWEN3_HPP_
#define CAFFE_MODELS_QWEN3_HPP_

#include "caffe/safetensors.hpp"

namespace caffe {
// Strict converter-v1 dense Qwen3 ingestion, not an inference model.
// Bundle files must remain immutable while the bundle is in use.
class Qwen3Bundle {
 public:
  static Qwen3Bundle open(const std::string& directory);
  const std::vector<SafetensorInfo>& tensors() const noexcept;
  // Lazy owned CPU FP32 storage, cached across copies of this bundle.
  // Tied embeddings and repeat loads share mutable storage. Blobs outlive us.
  Blob load_f32_cpu(std::string_view name) const;

 private:
  struct State;
  explicit Qwen3Bundle(std::shared_ptr<State> state);
  std::shared_ptr<State> state_;
};
}  // namespace caffe
#endif
