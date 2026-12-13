#ifndef CAFFE_INTERNAL_SHA256_HPP_
#define CAFFE_INTERNAL_SHA256_HPP_
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace caffe::detail {
// Reader must fill exactly count bytes or throw. Hashing uses bounded storage.
using HashReader = std::function<void(std::uint64_t offset, std::uint8_t* data,
                                      std::size_t count)>;
std::string sha256(std::uint64_t size, const HashReader& read);
}  // namespace caffe::detail
#endif
