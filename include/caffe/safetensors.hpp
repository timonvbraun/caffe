#ifndef CAFFE_SAFETENSORS_HPP_
#define CAFFE_SAFETENSORS_HPP_

#include "caffe/blob.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace caffe {

struct SafetensorInfo {
  std::string name;
  DType dtype;
  std::vector<std::int64_t> shape;
  std::uint64_t data_offset = 0;
  std::uint64_t byte_size = 0;
};

class SafetensorsFile {
 public:
  static SafetensorsFile open(const std::string& path);

  const std::vector<SafetensorInfo>& tensors() const noexcept;
  const std::map<std::string, std::string>& metadata() const noexcept;
  const SafetensorInfo& tensor(std::string_view name) const;
  // Preserve the stored dtype and payload bits.
  Blob load_cpu(std::string_view name) const;
  // Explicit owned CPU FP32 materialization. Accept only F32 and BF16;
  // BF16 expands exactly (including non-finite bit patterns). Other dtypes
  // throw std::invalid_argument. Missing names throw std::out_of_range.
  Blob load_f32_cpu(std::string_view name) const;

 private:
  friend class Qwen3Bundle;
  // Bundle verification uses the same retained descriptor as materialization.
  void verify_integrity(std::uint64_t size, const std::string& sha256) const;
  bool equal_payload(std::string_view name, const SafetensorsFile& other,
                     std::string_view other_name) const;
  struct State;
  explicit SafetensorsFile(std::shared_ptr<State> state);
  std::shared_ptr<State> state_;
};

}  // namespace caffe

#endif  // CAFFE_SAFETENSORS_HPP_
