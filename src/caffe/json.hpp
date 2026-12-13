#ifndef CAFFE_INTERNAL_JSON_HPP_
#define CAFFE_INTERNAL_JSON_HPP_

#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace caffe::detail {
// Shared bounded, duplicate-key-rejecting native JSON parser.
enum class Kind { kNull, kBoolean, kNumber, kString, kArray, kObject };
struct Value {
  Kind kind = Kind::kNull;
  bool boolean = false;
  std::string text;
  std::vector<Value> array;
  std::map<std::string, Value> object;
};
Value parse_json(std::string_view input);
// Bounded regular-file read, rejecting final-component symlinks and FIFOs.
std::string read_json_bytes(const std::string& path);
}  // namespace caffe::detail
#endif
