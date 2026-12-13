#include "caffe/safetensors.hpp"
#include "json.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace caffe {
namespace {

constexpr std::uint64_t kMaxHeaderBytes = 16U * 1024U * 1024U;
constexpr std::size_t kMaxNodes = 100000U;
constexpr std::size_t kMaxMembers = 4096U;
constexpr std::size_t kMaxArrayElements = 16384U;
constexpr std::size_t kMaxRank = 32U;

using detail::Kind;
using detail::Value;

[[noreturn]] void fail(const std::string& message) {
  throw std::invalid_argument("Invalid safetensors file: " + message);
}

void append_utf8(std::string& output, std::uint32_t codepoint) {
  if (codepoint <= 0x7fU) {
    output.push_back(static_cast<char>(codepoint));
  } else if (codepoint <= 0x7ffU) {
    output.push_back(static_cast<char>(0xc0U | (codepoint >> 6U)));
    output.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
  } else if (codepoint <= 0xffffU) {
    output.push_back(static_cast<char>(0xe0U | (codepoint >> 12U)));
    output.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
    output.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
  } else {
    output.push_back(static_cast<char>(0xf0U | (codepoint >> 18U)));
    output.push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3fU)));
    output.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
    output.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
  }
}

class Parser {
 public:
  explicit Parser(std::string_view input) : input_(input) {}
  Value parse() {
    skip_space();
    Value value = parse_value(0);
    skip_space();
    if (position_ != input_.size()) fail("unexpected trailing header content");
    return value;
  }

 private:
  Value parse_value(std::size_t depth) {
    if (++nodes_ > kMaxNodes) fail("header exceeds node limit");
    if (depth > 128U) fail("header nesting exceeds 128 levels");
    if (position_ == input_.size()) fail("unexpected end of header");
    switch (input_[position_]) {
      case '{': return parse_object(depth + 1U);
      case '[': return parse_array(depth + 1U);
      case '"': {
        Value value;
        value.kind = Kind::kString;
        value.text = parse_string();
        return value;
      }
      case 't': consume_literal("true"); return boolean_value(true);
      case 'f': consume_literal("false"); return boolean_value(false);
      case 'n': consume_literal("null"); return Value{};
      default:
        if (input_[position_] == '-' ||
            std::isdigit(static_cast<unsigned char>(input_[position_])) != 0) {
          Value value;
          value.kind = Kind::kNumber;
          value.text = parse_number();
          return value;
        }
        fail("unexpected JSON token");
    }
  }

  static Value boolean_value(bool boolean) {
    Value value;
    value.kind = Kind::kBoolean;
    value.boolean = boolean;
    return value;
  }

  Value parse_object(std::size_t depth) {
    ++position_;
    Value value;
    value.kind = Kind::kObject;
    skip_space();
    if (consume('}')) return value;
    while (true) {
      if (value.object.size() >= kMaxMembers) fail("object exceeds member limit");
      if (position_ == input_.size() || input_[position_] != '"') {
        fail("object key must be a string");
      }
      std::string key = parse_string();
      skip_space();
      if (!consume(':')) fail("object key must be followed by ':'");
      skip_space();
      Value member = parse_value(depth);
      if (!value.object.emplace(std::move(key), std::move(member)).second) {
        fail("duplicate object key");
      }
      skip_space();
      if (consume('}')) return value;
      if (!consume(',')) fail("object members must be separated by ','");
      skip_space();
    }
  }

  Value parse_array(std::size_t depth) {
    ++position_;
    Value value;
    value.kind = Kind::kArray;
    skip_space();
    if (consume(']')) return value;
    while (true) {
      if (value.array.size() >= kMaxArrayElements) fail("array exceeds element limit");
      value.array.push_back(parse_value(depth));
      skip_space();
      if (consume(']')) return value;
      if (!consume(',')) fail("array elements must be separated by ','");
      skip_space();
    }
  }

  static std::uint32_t hex(char character) {
    if (character >= '0' && character <= '9') return character - '0';
    if (character >= 'a' && character <= 'f') return character - 'a' + 10U;
    if (character >= 'A' && character <= 'F') return character - 'A' + 10U;
    fail("invalid Unicode escape");
  }

  std::uint32_t hex_quad() {
    if (input_.size() - position_ < 4U) fail("incomplete Unicode escape");
    std::uint32_t result = 0;
    for (int index = 0; index < 4; ++index) {
      result = (result << 4U) | hex(input_[position_++]);
    }
    return result;
  }

  std::string parse_string() {
    ++position_;
    std::string output;
    while (position_ < input_.size()) {
      const unsigned char character = static_cast<unsigned char>(input_[position_++]);
      if (character == '"') return output;
      if (character < 0x20U) fail("unescaped control character in string");
      if (character < 0x80U && character != '\\') {
        output.push_back(static_cast<char>(character));
        continue;
      }
      if (character >= 0x80U) {
        const std::size_t start = position_ - 1U;
        std::size_t length = 0;
        std::uint32_t codepoint = 0;
        std::uint32_t minimum = 0;
        if (character >= 0xc2U && character <= 0xdfU) {
          length = 2; codepoint = character & 0x1fU; minimum = 0x80U;
        } else if (character >= 0xe0U && character <= 0xefU) {
          length = 3; codepoint = character & 0x0fU; minimum = 0x800U;
        } else if (character >= 0xf0U && character <= 0xf4U) {
          length = 4; codepoint = character & 0x07U; minimum = 0x10000U;
        } else {
          fail("invalid UTF-8 in string");
        }
        if (input_.size() - start < length) fail("invalid UTF-8 in string");
        for (std::size_t index = 1; index < length; ++index) {
          const auto continuation = static_cast<unsigned char>(input_[start + index]);
          if ((continuation & 0xc0U) != 0x80U) fail("invalid UTF-8 in string");
          codepoint = (codepoint << 6U) | (continuation & 0x3fU);
        }
        if (codepoint < minimum || codepoint > 0x10ffffU ||
            (codepoint >= 0xd800U && codepoint <= 0xdfffU)) {
          fail("invalid UTF-8 in string");
        }
        output.append(input_.substr(start, length));
        position_ = start + length;
        continue;
      }
      if (position_ == input_.size()) fail("incomplete string escape");
      switch (input_[position_++]) {
        case '"': output.push_back('"'); break;
        case '\\': output.push_back('\\'); break;
        case '/': output.push_back('/'); break;
        case 'b': output.push_back('\b'); break;
        case 'f': output.push_back('\f'); break;
        case 'n': output.push_back('\n'); break;
        case 'r': output.push_back('\r'); break;
        case 't': output.push_back('\t'); break;
        case 'u': {
          std::uint32_t codepoint = hex_quad();
          if (codepoint >= 0xd800U && codepoint <= 0xdbffU) {
            if (input_.size() - position_ < 6U || input_[position_] != '\\' ||
                input_[position_ + 1U] != 'u') fail("high surrogate lacks low surrogate");
            position_ += 2U;
            const std::uint32_t low = hex_quad();
            if (low < 0xdc00U || low > 0xdfffU) fail("invalid low surrogate");
            codepoint = 0x10000U + ((codepoint - 0xd800U) << 10U) +
                        (low - 0xdc00U);
          } else if (codepoint >= 0xdc00U && codepoint <= 0xdfffU) {
            fail("unexpected low surrogate");
          }
          append_utf8(output, codepoint);
          break;
        }
        default: fail("invalid string escape");
      }
    }
    fail("unterminated string");
  }

  std::string parse_number() {
    const std::size_t start = position_;
    consume('-');
    if (consume('0')) {
      if (position_ < input_.size() && std::isdigit(
              static_cast<unsigned char>(input_[position_])) != 0) {
        fail("number has a leading zero");
      }
    } else {
      if (position_ == input_.size() || input_[position_] < '1' ||
          input_[position_] > '9') fail("invalid number");
      while (position_ < input_.size() && std::isdigit(
                 static_cast<unsigned char>(input_[position_])) != 0) ++position_;
    }
    if (consume('.')) {
      if (position_ == input_.size() || std::isdigit(
              static_cast<unsigned char>(input_[position_])) == 0) fail("invalid fraction");
      while (position_ < input_.size() && std::isdigit(
                 static_cast<unsigned char>(input_[position_])) != 0) ++position_;
    }
    if (position_ < input_.size() &&
        (input_[position_] == 'e' || input_[position_] == 'E')) {
      ++position_;
      if (position_ < input_.size() &&
          (input_[position_] == '+' || input_[position_] == '-')) ++position_;
      if (position_ == input_.size() || std::isdigit(
              static_cast<unsigned char>(input_[position_])) == 0) fail("invalid exponent");
      while (position_ < input_.size() && std::isdigit(
                 static_cast<unsigned char>(input_[position_])) != 0) ++position_;
    }
    return std::string(input_.substr(start, position_ - start));
  }

  void consume_literal(std::string_view literal) {
    if (input_.substr(position_, literal.size()) != literal) fail("invalid literal");
    position_ += literal.size();
  }
  bool consume(char character) {
    if (position_ < input_.size() && input_[position_] == character) {
      ++position_;
      return true;
    }
    return false;
  }
  void skip_space() {
    while (position_ < input_.size() &&
           (input_[position_] == ' ' || input_[position_] == '\t' ||
            input_[position_] == '\r' || input_[position_] == '\n')) ++position_;
  }

  std::string_view input_;
  std::size_t position_ = 0;
  std::size_t nodes_ = 0;
};

const std::map<std::string, Value>& object(const Value& value,
                                           std::string_view context) {
  if (value.kind != Kind::kObject) fail(std::string(context) + " must be an object");
  return value.object;
}
const std::vector<Value>& array(const Value& value, std::string_view context) {
  if (value.kind != Kind::kArray) fail(std::string(context) + " must be an array");
  return value.array;
}
const std::string& string(const Value& value, std::string_view context) {
  if (value.kind != Kind::kString) fail(std::string(context) + " must be a string");
  return value.text;
}
const Value& member(const std::map<std::string, Value>& value,
                    std::string_view name, std::string_view context) {
  const auto found = value.find(std::string(name));
  if (found == value.end()) fail(std::string(context) + " is missing '" + std::string(name) + "'");
  return found->second;
}
void exact_members(const std::map<std::string, Value>& value,
                   std::initializer_list<std::string_view> names,
                   std::string_view context) {
  std::set<std::string, std::less<>> expected;
  for (auto name : names) expected.emplace(name);
  for (const auto& entry : value) {
    if (expected.count(entry.first) == 0) fail(std::string(context) + " has unknown member '" + entry.first + "'");
  }
  for (const auto& name : expected) {
    if (value.count(name) == 0) fail(std::string(context) + " is missing '" + name + "'");
  }
}
std::uint64_t unsigned_integer(const Value& value, std::string_view context) {
  if (value.kind != Kind::kNumber || value.text.empty() || value.text[0] == '-' ||
      value.text.find_first_of(".eE") != std::string::npos) {
    fail(std::string(context) + " must be a nonnegative integer");
  }
  std::uint64_t result = 0;
  const auto parsed = std::from_chars(value.text.data(),
                                      value.text.data() + value.text.size(), result);
  if (parsed.ec != std::errc{} || parsed.ptr != value.text.data() + value.text.size()) {
    fail(std::string(context) + " is outside uint64 range");
  }
  return result;
}

DType parse_dtype(const std::string& name) {
  if (name == "F16") return DType::kFloat16;
  if (name == "BF16") return DType::kBFloat16;
  if (name == "F32") return DType::kFloat32;
  if (name == "F64") return DType::kFloat64;
  if (name == "I32") return DType::kInt32;
  if (name == "I64") return DType::kInt64;
  if (name == "U8") return DType::kUInt8;
  fail("unsupported dtype '" + name + "'");
}

class FileDescriptor {
 public:
  explicit FileDescriptor(const std::string& path)
      : fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW)) {
    if (fd_ < 0) throw std::runtime_error("Cannot open safetensors file: " + path + ": " + std::strerror(errno));
  }
  ~FileDescriptor() { if (fd_ >= 0) ::close(fd_); }
  FileDescriptor(const FileDescriptor&) = delete;
  FileDescriptor& operator=(const FileDescriptor&) = delete;
  int get() const noexcept { return fd_; }
 private:
  int fd_;
};

void read_exact(int fd, void* destination, std::uint64_t bytes, std::uint64_t offset) {
  auto* output = static_cast<std::byte*>(destination);
  while (bytes != 0) {
    const std::uint64_t chunk = std::min<std::uint64_t>(
        bytes, static_cast<std::uint64_t>(std::numeric_limits<ssize_t>::max()));
    const ssize_t count = ::pread(fd, output, static_cast<std::size_t>(chunk),
                                  static_cast<off_t>(offset));
    if (count < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("Cannot read safetensors file: ") + std::strerror(errno));
    }
    if (count == 0) throw std::runtime_error("Safetensors file was truncated while reading");
    output += count;
    bytes -= static_cast<std::uint64_t>(count);
    offset += static_cast<std::uint64_t>(count);
  }
}

}  // namespace

detail::Value detail::parse_json(std::string_view input) {
  if (input.size() > kMaxHeaderBytes) fail("JSON exceeds 16 MiB");
  return Parser(input).parse();
}

std::string detail::read_json_bytes(const std::string& path) {
  FileDescriptor file(path);
  struct stat status {};
  if (::fstat(file.get(), &status) != 0 || !S_ISREG(status.st_mode) ||
      status.st_size < 0 || static_cast<std::uint64_t>(status.st_size) > kMaxHeaderBytes)
    fail("missing, non-regular or oversized JSON: " + path);
  std::string bytes(static_cast<std::size_t>(status.st_size), '\0');
  read_exact(file.get(), bytes.data(), bytes.size(), 0);
  return bytes;
}

struct SafetensorsFile::State {
  std::shared_ptr<FileDescriptor> file;
  std::uint64_t payload_offset = 0;
  std::vector<SafetensorInfo> tensors;
  std::map<std::string, std::string> metadata;
};

SafetensorsFile::SafetensorsFile(std::shared_ptr<State> state)
    : state_(std::move(state)) {}

SafetensorsFile SafetensorsFile::open(const std::string& path) {
  auto state = std::make_shared<State>();
  state->file = std::make_shared<FileDescriptor>(path);
  struct stat status {};
  if (::fstat(state->file->get(), &status) != 0) {
    throw std::runtime_error("Cannot stat safetensors file: " + path);
  }
  if (!S_ISREG(status.st_mode)) throw std::runtime_error("Safetensors path is not a regular file: " + path);
  if (status.st_size < 8) fail("file is shorter than its length prefix");
  const std::uint64_t file_size = static_cast<std::uint64_t>(status.st_size);
  std::array<std::byte, 8> prefix{};
  read_exact(state->file->get(), prefix.data(), prefix.size(), 0);
  std::uint64_t header_size = 0;
  for (unsigned int index = 0; index < 8; ++index) {
    header_size |= static_cast<std::uint64_t>(prefix[index]) << (index * 8U);
  }
  if (header_size == 0) fail("header is empty");
  if (header_size > kMaxHeaderBytes) fail("header exceeds 16 MiB");
  if (header_size > file_size - 8U) fail("header extends beyond the file");
  std::string header(static_cast<std::size_t>(header_size), '\0');
  read_exact(state->file->get(), header.data(), header_size, 8U);
  if (header.front() != '{') fail("header must begin with '{'");
  while (!header.empty() && header.back() == ' ') header.pop_back();
  const Value parsed_header = Parser(header).parse();
  const auto& root = object(parsed_header, "header");
  state->payload_offset = 8U + header_size;
  const std::uint64_t payload_size = file_size - state->payload_offset;

  for (const auto& entry : root) {
    if (entry.first == "__metadata__") {
      const auto& metadata = object(entry.second, "__metadata__");
      for (const auto& item : metadata) {
        state->metadata.emplace(item.first, string(item.second, "metadata value"));
      }
      continue;
    }
    if (entry.first.empty()) fail("tensor name must not be empty");
    const auto& descriptor = object(entry.second, "tensor '" + entry.first + "'");
    exact_members(descriptor, {"dtype", "shape", "data_offsets"},
                  "tensor '" + entry.first + "'");
    SafetensorInfo info;
    info.name = entry.first;
    info.dtype = parse_dtype(string(member(descriptor, "dtype", info.name), "dtype"));
    const auto& dimensions = array(member(descriptor, "shape", info.name), "shape");
    if (dimensions.size() > kMaxRank) fail("tensor '" + info.name + "' rank exceeds 32");
    for (const Value& dimension : dimensions) {
      const std::uint64_t extent = unsigned_integer(dimension, "shape dimension");
      if (extent > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        fail("shape dimension exceeds int64 range");
      }
      info.shape.push_back(static_cast<std::int64_t>(extent));
    }
    const auto& offsets = array(member(descriptor, "data_offsets", info.name), "data_offsets");
    if (offsets.size() != 2U) fail("data_offsets must contain two integers");
    const std::uint64_t begin = unsigned_integer(offsets[0], "data offset");
    const std::uint64_t end = unsigned_integer(offsets[1], "data offset");
    if (begin > end) fail("tensor '" + info.name + "' data offsets are reversed");
    Blob shape_check(info.dtype, info.shape);
    if (shape_check.byte_size() != end - begin) {
      fail("tensor '" + info.name + "' byte size does not match shape and dtype");
    }
    if (end > payload_size) fail("tensor '" + info.name + "' extends beyond payload");
    info.data_offset = begin;
    info.byte_size = end - begin;
    state->tensors.push_back(std::move(info));
  }
  if (state->tensors.empty()) fail("file contains no tensors");
  std::sort(state->tensors.begin(), state->tensors.end(),
            [](const SafetensorInfo& left, const SafetensorInfo& right) {
              return left.name < right.name;
            });
  std::vector<const SafetensorInfo*> ranges;
  for (const auto& tensor : state->tensors) ranges.push_back(&tensor);
  std::sort(ranges.begin(), ranges.end(), [](const auto* left, const auto* right) {
    if (left->data_offset != right->data_offset) return left->data_offset < right->data_offset;
    return left->byte_size < right->byte_size;
  });
  std::uint64_t covered = 0;
  for (const auto* range : ranges) {
    if (range->byte_size == 0) {
      if (range->data_offset > payload_size) fail("empty tensor offset is outside payload");
      continue;
    }
    if (range->data_offset < covered) fail("tensor payload ranges overlap");
    if (range->data_offset > covered) fail("tensor payload has uncovered bytes");
    covered += range->byte_size;
  }
  if (covered != payload_size) fail("tensor payload has uncovered trailing bytes");
  return SafetensorsFile(std::move(state));
}

const std::vector<SafetensorInfo>& SafetensorsFile::tensors() const noexcept {
  return state_->tensors;
}
void SafetensorsFile::verify_integrity(std::uint64_t size, const std::string& sha256) const {
  struct stat status {};
  if (::fstat(state_->file->get(), &status) != 0 || status.st_size < 0 ||
      static_cast<std::uint64_t>(status.st_size) != size) fail("shard size mismatch");
  const auto actual = detail::sha256(size, [&](std::uint64_t offset, std::uint8_t* data,
                                             std::size_t count) {
    read_exact(state_->file->get(), data, count, offset);
  });
  if (actual != sha256) fail("shard SHA-256 mismatch");
}
bool SafetensorsFile::equal_payload(std::string_view name, const SafetensorsFile& other,
                                    std::string_view other_name) const {
  const auto& left = tensor(name);
  const auto& right = other.tensor(other_name);
  if (left.dtype != right.dtype || left.shape != right.shape || left.byte_size != right.byte_size)
    return false;
  std::array<std::byte, 65536> a{}, b{};
  for (std::uint64_t offset = 0; offset < left.byte_size;) {
    const auto count = std::min<std::uint64_t>(a.size(), left.byte_size - offset);
    read_exact(state_->file->get(), a.data(), count, state_->payload_offset + left.data_offset + offset);
    read_exact(other.state_->file->get(), b.data(), count,
               other.state_->payload_offset + right.data_offset + offset);
    if (std::memcmp(a.data(), b.data(), count) != 0) return false;
    offset += count;
  }
  return true;
}
const std::map<std::string, std::string>& SafetensorsFile::metadata() const noexcept {
  return state_->metadata;
}
const SafetensorInfo& SafetensorsFile::tensor(std::string_view name) const {
  const auto found = std::lower_bound(
      state_->tensors.begin(), state_->tensors.end(), name,
      [](const SafetensorInfo& info, std::string_view requested) {
        return info.name < requested;
      });
  if (found == state_->tensors.end() || found->name != name) {
    throw std::out_of_range("Safetensors tensor was not found: " + std::string(name));
  }
  return *found;
}
Blob SafetensorsFile::load_cpu(std::string_view name) const {
  const SafetensorInfo& info = tensor(name);
  const std::uint16_t endian_probe = 1U;
  if (*reinterpret_cast<const std::uint8_t*>(&endian_probe) != 1U &&
      dtype_size(info.dtype) != 1U) {
    throw std::runtime_error(
        "Safetensors multi-byte tensors require a little-endian host");
  }
  Blob result = Blob::allocate_cpu(info.dtype, info.shape);
  if (info.byte_size != 0) {
    read_exact(state_->file->get(), result.mutable_cpu_data(), info.byte_size,
               state_->payload_offset + info.data_offset);
  }
  return result;
}

Blob SafetensorsFile::load_f32_cpu(std::string_view name) const {
  const SafetensorInfo& info = tensor(name);
  if (info.dtype == DType::kFloat32) return load_cpu(name);
  if (info.dtype != DType::kBFloat16) {
    throw std::invalid_argument(
        "Safetensors load_f32_cpu requires F32 or BF16: " + std::string(name));
  }
  // Reuse the checked, dtype-preserving reader and its host-endian guard.
  const Blob source = load_cpu(name);
  Blob result = Blob::allocate_cpu(DType::kFloat32, info.shape);
  const auto* words = static_cast<const std::uint16_t*>(source.cpu_data());
  auto* values = static_cast<float*>(result.mutable_cpu_data());
  for (std::uint64_t i = 0; i < result.element_count(); ++i) {
    const std::uint32_t bits = static_cast<std::uint32_t>(words[i]) << 16U;
    std::memcpy(values + i, &bits, sizeof(bits));
  }
  return result;
}

}  // namespace caffe
