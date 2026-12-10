#ifndef CAFFE_MODERN_BLOB_HPP_
#define CAFFE_MODERN_BLOB_HPP_

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace caffe::modern {

enum class DType {
  kFloat16,
  kBFloat16,
  kFloat32,
  kFloat64,
  kInt32,
  kInt64,
  kUInt8,
};

inline std::uint64_t dtype_size(DType dtype) {
  switch (dtype) {
    case DType::kFloat16:
    case DType::kBFloat16:
      return 2;
    case DType::kFloat32:
    case DType::kInt32:
      return 4;
    case DType::kFloat64:
    case DType::kInt64:
      return 8;
    case DType::kUInt8:
      return 1;
  }
  throw std::invalid_argument("Unknown Blob dtype");
}

class Blob {
 public:
  Blob(DType dtype, std::vector<std::int64_t> shape)
      : dtype_(dtype), shape_(std::move(shape)) {
    element_count_ = 1;
    bool has_zero_extent = false;
    for (const std::int64_t dimension : shape_) {
      if (dimension < 0) {
        throw std::invalid_argument("Blob dimensions must be nonnegative");
      }
      has_zero_extent = has_zero_extent || dimension == 0;
    }
    if (has_zero_extent) {
      element_count_ = 0;
    } else {
      for (const std::int64_t dimension : shape_) {
        const auto extent = static_cast<std::uint64_t>(dimension);
        if (element_count_ >
            std::numeric_limits<std::uint64_t>::max() / extent) {
          throw std::overflow_error("Blob element count overflows uint64");
        }
        element_count_ *= extent;
      }
    }
    const std::uint64_t element_bytes = dtype_size(dtype_);
    if (element_count_ >
        std::numeric_limits<std::uint64_t>::max() / element_bytes) {
      throw std::overflow_error("Blob byte size overflows uint64");
    }
    byte_size_ = element_count_ * element_bytes;

    strides_.resize(shape_.size());
    if (has_zero_extent) {
      for (std::uint64_t& stride : strides_) {
        stride = 0;
      }
    } else {
      std::uint64_t stride = 1;
      for (std::size_t axis = shape_.size(); axis > 0; --axis) {
        strides_[axis - 1] = stride;
        stride *= static_cast<std::uint64_t>(shape_[axis - 1]);
      }
    }
  }

  DType dtype() const { return dtype_; }
  const std::vector<std::int64_t>& shape() const { return shape_; }
  const std::vector<std::uint64_t>& strides() const { return strides_; }
  std::uint64_t element_count() const { return element_count_; }
  std::uint64_t byte_size() const { return byte_size_; }
  std::uint64_t storage_offset() const { return storage_offset_; }

  bool is_contiguous() const {
    if (element_count_ == 0) {
      return true;
    }
    std::uint64_t expected_stride = 1;
    for (std::size_t axis = shape_.size(); axis > 0; --axis) {
      const std::size_t index = axis - 1;
      if (shape_[index] > 1 && strides_[index] != expected_stride) {
        return false;
      }
      expected_stride *= static_cast<std::uint64_t>(shape_[index]);
    }
    return true;
  }

  Blob slice(const std::vector<std::int64_t>& origin,
             const std::vector<std::int64_t>& shape) const {
    if (origin.size() != shape_.size() || shape.size() != shape_.size()) {
      throw std::invalid_argument("Blob slice rank must match shape rank");
    }

    std::uint64_t relative_offset = 0;
    for (std::size_t axis = 0; axis < shape_.size(); ++axis) {
      if (origin[axis] < 0 || shape[axis] < 0) {
        throw std::invalid_argument("Blob slice bounds must be nonnegative");
      }
      if (origin[axis] > shape_[axis] ||
          shape[axis] > shape_[axis] - origin[axis]) {
        throw std::out_of_range("Blob slice is outside its dimension");
      }
      relative_offset +=
          static_cast<std::uint64_t>(origin[axis]) * strides_[axis];
    }

    Blob result(dtype_, shape);
    result.strides_ = strides_;
    result.storage_offset_ = storage_offset_ + relative_offset;
    return result;
  }

  std::uint64_t offset(const std::vector<std::int64_t>& indices) const {
    if (indices.size() != shape_.size()) {
      throw std::invalid_argument("Blob index rank must match shape rank");
    }
    std::uint64_t result = storage_offset_;
    for (std::size_t axis = 0; axis < indices.size(); ++axis) {
      if (indices[axis] < 0 || indices[axis] >= shape_[axis]) {
        throw std::out_of_range("Blob index is outside its dimension");
      }
      result += static_cast<std::uint64_t>(indices[axis]) * strides_[axis];
    }
    return result;
  }

 private:
  DType dtype_;
  std::vector<std::int64_t> shape_;
  std::vector<std::uint64_t> strides_;
  std::uint64_t element_count_;
  std::uint64_t byte_size_;
  std::uint64_t storage_offset_ = 0;
};

}  // namespace caffe::modern

#endif  // CAFFE_MODERN_BLOB_HPP_
