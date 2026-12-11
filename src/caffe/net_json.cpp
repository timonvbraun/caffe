#include "caffe/net.hpp"

#include <charconv>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace caffe {
namespace {

constexpr std::size_t kMaxJsonNodes = 100000U;
constexpr std::size_t kMaxArrayElements = 16384U;
constexpr std::size_t kMaxObjectMembers = 4096U;
constexpr std::size_t kMaxLayers = 1024U;
constexpr std::size_t kMaxDimensions = 32U;

enum class JsonKind { kNull, kBoolean, kNumber, kString, kArray, kObject };

struct JsonValue {
  JsonKind kind = JsonKind::kNull;
  bool boolean = false;
  std::string text;
  std::vector<JsonValue> array;
  std::map<std::string, JsonValue> object;
};

[[noreturn]] void json_error(const std::string& message) {
  throw std::invalid_argument("Invalid net JSON: " + message);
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

class JsonParser {
 public:
  explicit JsonParser(std::string_view input) : input_(input) {
    if (input.size() > 16U * 1024U * 1024U) {
      json_error("document exceeds 16 MiB");
    }
  }

  JsonValue parse() {
    skip_whitespace();
    JsonValue value = parse_value(0);
    skip_whitespace();
    if (position_ != input_.size()) {
      json_error("unexpected trailing content");
    }
    return value;
  }

 private:
  static JsonValue boolean_value(bool boolean) {
    JsonValue value;
    value.kind = JsonKind::kBoolean;
    value.boolean = boolean;
    return value;
  }

  JsonValue parse_value(std::size_t depth) {
    if (++node_count_ > kMaxJsonNodes) {
      json_error("parsed nodes exceed 100000");
    }
    if (depth > 128U) {
      json_error("nesting exceeds 128 levels");
    }
    if (position_ == input_.size()) {
      json_error("unexpected end of document");
    }
    switch (input_[position_]) {
      case '{':
        return parse_object(depth + 1U);
      case '[':
        return parse_array(depth + 1U);
      case '"': {
        JsonValue value;
        value.kind = JsonKind::kString;
        value.text = parse_string();
        return value;
      }
      case 't':
        consume_literal("true");
        return boolean_value(true);
      case 'f':
        consume_literal("false");
        return boolean_value(false);
      case 'n':
        consume_literal("null");
        return JsonValue{};
      default:
        if (input_[position_] == '-' ||
            std::isdigit(static_cast<unsigned char>(input_[position_])) != 0) {
          JsonValue value;
          value.kind = JsonKind::kNumber;
          value.text = parse_number();
          return value;
        }
        json_error("unexpected token");
    }
  }

  JsonValue parse_object(std::size_t depth) {
    ++position_;
    JsonValue value;
    value.kind = JsonKind::kObject;
    skip_whitespace();
    if (consume('}')) {
      return value;
    }
    while (true) {
      if (value.object.size() >= kMaxObjectMembers) {
        json_error("object members exceed 4096");
      }
      if (position_ == input_.size() || input_[position_] != '"') {
        json_error("object key must be a string");
      }
      std::string key = parse_string();
      skip_whitespace();
      if (!consume(':')) {
        json_error("object key must be followed by ':'");
      }
      skip_whitespace();
      JsonValue member = parse_value(depth);
      if (!value.object.emplace(std::move(key), std::move(member)).second) {
        json_error("duplicate object key");
      }
      skip_whitespace();
      if (consume('}')) {
        return value;
      }
      if (!consume(',')) {
        json_error("object members must be separated by ','");
      }
      skip_whitespace();
    }
  }

  JsonValue parse_array(std::size_t depth) {
    ++position_;
    JsonValue value;
    value.kind = JsonKind::kArray;
    skip_whitespace();
    if (consume(']')) {
      return value;
    }
    while (true) {
      if (value.array.size() >= kMaxArrayElements) {
        json_error("array elements exceed 16384");
      }
      value.array.push_back(parse_value(depth));
      skip_whitespace();
      if (consume(']')) {
        return value;
      }
      if (!consume(',')) {
        json_error("array elements must be separated by ','");
      }
      skip_whitespace();
    }
  }

  static std::uint32_t hex_digit(char character) {
    if (character >= '0' && character <= '9') {
      return static_cast<std::uint32_t>(character - '0');
    }
    if (character >= 'a' && character <= 'f') {
      return static_cast<std::uint32_t>(character - 'a' + 10);
    }
    if (character >= 'A' && character <= 'F') {
      return static_cast<std::uint32_t>(character - 'A' + 10);
    }
    json_error("invalid Unicode escape");
  }

  std::uint32_t parse_hex_quad() {
    if (input_.size() - position_ < 4U) {
      json_error("incomplete Unicode escape");
    }
    std::uint32_t codepoint = 0;
    for (int index = 0; index < 4; ++index) {
      codepoint = (codepoint << 4U) | hex_digit(input_[position_++]);
    }
    return codepoint;
  }

  std::string parse_string() {
    ++position_;
    std::string output;
    while (position_ < input_.size()) {
      const unsigned char character =
          static_cast<unsigned char>(input_[position_++]);
      if (character == '"') {
        return output;
      }
      if (character < 0x20U) {
        json_error("unescaped control character in string");
      }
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
          length = 2U;
          codepoint = character & 0x1fU;
          minimum = 0x80U;
        } else if (character >= 0xe0U && character <= 0xefU) {
          length = 3U;
          codepoint = character & 0x0fU;
          minimum = 0x800U;
        } else if (character >= 0xf0U && character <= 0xf4U) {
          length = 4U;
          codepoint = character & 0x07U;
          minimum = 0x10000U;
        } else {
          json_error("invalid UTF-8 in string");
        }
        if (input_.size() - start < length) {
          json_error("invalid UTF-8 in string");
        }
        for (std::size_t index = 1U; index < length; ++index) {
          const unsigned char continuation =
              static_cast<unsigned char>(input_[start + index]);
          if ((continuation & 0xc0U) != 0x80U) {
            json_error("invalid UTF-8 in string");
          }
          codepoint = (codepoint << 6U) | (continuation & 0x3fU);
        }
        if (codepoint < minimum || codepoint > 0x10ffffU ||
            (codepoint >= 0xd800U && codepoint <= 0xdfffU)) {
          json_error("invalid UTF-8 in string");
        }
        output.append(input_.substr(start, length));
        position_ = start + length;
        continue;
      }
      if (position_ == input_.size()) {
        json_error("incomplete string escape");
      }
      const char escape = input_[position_++];
      switch (escape) {
        case '"': output.push_back('"'); break;
        case '\\': output.push_back('\\'); break;
        case '/': output.push_back('/'); break;
        case 'b': output.push_back('\b'); break;
        case 'f': output.push_back('\f'); break;
        case 'n': output.push_back('\n'); break;
        case 'r': output.push_back('\r'); break;
        case 't': output.push_back('\t'); break;
        case 'u': {
          std::uint32_t codepoint = parse_hex_quad();
          if (codepoint >= 0xd800U && codepoint <= 0xdbffU) {
            if (input_.size() - position_ < 6U || input_[position_] != '\\' ||
                input_[position_ + 1U] != 'u') {
              json_error("high surrogate lacks a low surrogate");
            }
            position_ += 2U;
            const std::uint32_t low = parse_hex_quad();
            if (low < 0xdc00U || low > 0xdfffU) {
              json_error("invalid low surrogate");
            }
            codepoint = 0x10000U + ((codepoint - 0xd800U) << 10U) +
                        (low - 0xdc00U);
          } else if (codepoint >= 0xdc00U && codepoint <= 0xdfffU) {
            json_error("unexpected low surrogate");
          }
          append_utf8(output, codepoint);
          break;
        }
        default:
          json_error("invalid string escape");
      }
    }
    json_error("unterminated string");
  }

  std::string parse_number() {
    const std::size_t start = position_;
    consume('-');
    if (consume('0')) {
      if (position_ < input_.size() &&
          std::isdigit(static_cast<unsigned char>(input_[position_])) != 0) {
        json_error("number has a leading zero");
      }
    } else {
      if (position_ == input_.size() || input_[position_] < '1' ||
          input_[position_] > '9') {
        json_error("invalid number");
      }
      while (position_ < input_.size() &&
             std::isdigit(static_cast<unsigned char>(input_[position_])) != 0) {
        ++position_;
      }
    }
    if (consume('.')) {
      if (position_ == input_.size() ||
          std::isdigit(static_cast<unsigned char>(input_[position_])) == 0) {
        json_error("fraction requires digits");
      }
      while (position_ < input_.size() &&
             std::isdigit(static_cast<unsigned char>(input_[position_])) != 0) {
        ++position_;
      }
    }
    if (position_ < input_.size() &&
        (input_[position_] == 'e' || input_[position_] == 'E')) {
      ++position_;
      if (position_ < input_.size() &&
          (input_[position_] == '+' || input_[position_] == '-')) {
        ++position_;
      }
      if (position_ == input_.size() ||
          std::isdigit(static_cast<unsigned char>(input_[position_])) == 0) {
        json_error("exponent requires digits");
      }
      while (position_ < input_.size() &&
             std::isdigit(static_cast<unsigned char>(input_[position_])) != 0) {
        ++position_;
      }
    }
    return std::string(input_.substr(start, position_ - start));
  }

  void consume_literal(std::string_view literal) {
    if (input_.substr(position_, literal.size()) != literal) {
      json_error("invalid literal");
    }
    position_ += literal.size();
  }

  bool consume(char character) {
    if (position_ < input_.size() && input_[position_] == character) {
      ++position_;
      return true;
    }
    return false;
  }

  void skip_whitespace() {
    while (position_ < input_.size() &&
           (input_[position_] == ' ' || input_[position_] == '\t' ||
            input_[position_] == '\n' || input_[position_] == '\r')) {
      ++position_;
    }
  }

  std::string_view input_;
  std::size_t position_ = 0;
  std::size_t node_count_ = 0;
};

const std::map<std::string, JsonValue>& require_object(
    const JsonValue& value, std::string_view context) {
  if (value.kind != JsonKind::kObject) {
    json_error(std::string(context) + " must be an object");
  }
  return value.object;
}

const std::vector<JsonValue>& require_array(const JsonValue& value,
                                            std::string_view context) {
  if (value.kind != JsonKind::kArray) {
    json_error(std::string(context) + " must be an array");
  }
  return value.array;
}

const std::string& require_string(const JsonValue& value,
                                  std::string_view context) {
  if (value.kind != JsonKind::kString) {
    json_error(std::string(context) + " must be a string");
  }
  return value.text;
}

std::int64_t require_integer(const JsonValue& value,
                             std::string_view context) {
  if (value.kind != JsonKind::kNumber || value.text.find_first_of(".eE") !=
                                           std::string::npos) {
    json_error(std::string(context) + " must be an integer");
  }
  std::int64_t result = 0;
  const auto parsed =
      std::from_chars(value.text.data(), value.text.data() + value.text.size(), result);
  if (parsed.ec != std::errc{} || parsed.ptr != value.text.data() + value.text.size()) {
    json_error(std::string(context) + " is outside int64 range");
  }
  return result;
}

float require_exact_float_integer(const JsonValue& value,
                                  std::string_view context) {
  const std::int64_t result = require_integer(value, context);
  const std::uint64_t magnitude =
      result < 0 ? static_cast<std::uint64_t>(-(result + 1)) + 1U
                 : static_cast<std::uint64_t>(result);
  std::uint64_t remaining = magnitude;
  unsigned int significant_bits = 0;
  while (remaining != 0) {
    ++significant_bits;
    remaining >>= 1U;
  }
  const unsigned int discarded_bits =
      significant_bits > 24U ? significant_bits - 24U : 0U;
  if (discarded_bits != 0U &&
      (magnitude & ((UINT64_C(1) << discarded_bits) - 1U)) != 0U) {
    json_error(std::string(context) +
               " cannot be represented exactly as a layer attribute");
  }
  return static_cast<float>(result);
}

float require_float(const JsonValue& value, std::string_view context) {
  if (value.kind != JsonKind::kNumber) {
    json_error(std::string(context) + " must be a number");
  }
  float result = 0.0F;
  const auto parsed = std::from_chars(
      value.text.data(), value.text.data() + value.text.size(), result);
  if (parsed.ec != std::errc{} ||
      parsed.ptr != value.text.data() + value.text.size() ||
      !std::isfinite(result)) {
    json_error(std::string(context) + " is outside finite float range");
  }
  return result;
}

const JsonValue& require_member(const std::map<std::string, JsonValue>& object,
                                std::string_view name,
                                std::string_view context) {
  const auto member = object.find(std::string(name));
  if (member == object.end()) {
    json_error(std::string(context) + " is missing required member '" +
               std::string(name) + "'");
  }
  return member->second;
}

void require_exact_members(const std::map<std::string, JsonValue>& object,
                           std::initializer_list<std::string_view> expected,
                           std::string_view context) {
  std::set<std::string, std::less<>> names;
  for (const std::string_view name : expected) {
    names.emplace(name);
  }
  for (const auto& member : object) {
    if (names.count(member.first) == 0) {
      json_error(std::string(context) + " has unknown member '" + member.first + "'");
    }
  }
  for (const std::string& name : names) {
    if (object.count(name) == 0) {
      json_error(std::string(context) + " is missing required member '" + name + "'");
    }
  }
}

std::vector<std::string> parse_string_array(const JsonValue& value,
                                            std::string_view context) {
  std::vector<std::string> result;
  const auto& array = require_array(value, context);
  result.reserve(array.size());
  for (std::size_t index = 0; index < array.size(); ++index) {
    result.push_back(
        require_string(array[index], std::string(context) + " element"));
  }
  return result;
}

DType parse_dtype(const std::string& dtype) {
  if (dtype == "f16") return DType::kFloat16;
  if (dtype == "bf16") return DType::kBFloat16;
  if (dtype == "f32") return DType::kFloat32;
  if (dtype == "f64") return DType::kFloat64;
  if (dtype == "i32") return DType::kInt32;
  if (dtype == "i64") return DType::kInt64;
  if (dtype == "u8") return DType::kUInt8;
  json_error("input dtype is unsupported: " + dtype);
}

}  // namespace

Net Net::from_json(std::string_view json) {
  const JsonValue document = JsonParser(json).parse();
  const auto& root = require_object(document, "root");
  require_exact_members(root, {"schema_version", "name", "inputs", "layers",
                               "outputs"},
                        "root");
  if (require_integer(require_member(root, "schema_version", "root"),
                      "schema_version") != 1) {
    json_error("unsupported schema_version");
  }

  NetDefinition definition;
  std::map<std::string, BlobDefinition> input_definitions;
  definition.name = require_string(require_member(root, "name", "root"), "name");

  const auto& inputs =
      require_object(require_member(root, "inputs", "root"), "inputs");
  for (const auto& input : inputs) {
    const auto& declaration = require_object(input.second, "input " + input.first);
    require_exact_members(declaration, {"dtype", "shape"},
                          "input " + input.first);
    const DType dtype = parse_dtype(require_string(
        require_member(declaration, "dtype", "input " + input.first),
        "input dtype"));
    const auto& dimensions = require_array(
        require_member(declaration, "shape", "input " + input.first),
        "input shape");
    if (dimensions.size() > kMaxDimensions) {
      json_error("input dimensions exceed 32");
    }
    std::vector<std::int64_t> shape;
    shape.reserve(dimensions.size());
    for (const JsonValue& dimension : dimensions) {
      shape.push_back(require_integer(dimension, "input dimension"));
    }
    (void)Blob(dtype, shape);
    definition.inputs.push_back(input.first);
    input_definitions.emplace(input.first,
                              BlobDefinition{dtype, std::move(shape)});
  }

  const auto& layers =
      require_array(require_member(root, "layers", "root"), "layers");
  if (layers.size() > kMaxLayers) {
    json_error("layers exceed 1024");
  }
  definition.layers.reserve(layers.size());
  for (const JsonValue& layer_value : layers) {
    const auto& layer = require_object(layer_value, "layer");
    require_exact_members(layer, {"name", "type", "bottom", "top", "attrs"},
                          "layer");
    LayerDefinition parsed_layer;
    parsed_layer.name =
        require_string(require_member(layer, "name", "layer"), "layer name");
    parsed_layer.type =
        require_string(require_member(layer, "type", "layer"), "layer type");
    if (parsed_layer.type != "Add" && parsed_layer.type != "Linear" &&
        parsed_layer.type != "Embedding" &&
        parsed_layer.type != "LayerNorm" && parsed_layer.type != "SplitHeads" &&
        parsed_layer.type != "MergeHeads" &&
        parsed_layer.type != "CausalSelfAttention" &&
        parsed_layer.type != "CrossEntropyLoss" &&
        parsed_layer.type != "MeanSquaredError" &&
        parsed_layer.type != "GELU") {
      json_error(
          "schema-v1 JSON currently supports only Add, Linear, Embedding, "
          "LayerNorm, SplitHeads, MergeHeads, GELU, CausalSelfAttention, "
          "CrossEntropyLoss, and MeanSquaredError layers");
    }
    const auto& attrs =
        require_object(require_member(layer, "attrs", "layer"), "layer attrs");
    if (parsed_layer.type == "LayerNorm") {
      require_exact_members(attrs, {"epsilon"}, "LayerNorm attrs");
      parsed_layer.attrs.emplace(
          "epsilon",
          require_float(require_member(attrs, "epsilon", "LayerNorm attrs"),
                        "LayerNorm epsilon"));
    } else if (parsed_layer.type == "SplitHeads") {
      require_exact_members(attrs, {"heads"}, "SplitHeads attrs");
      parsed_layer.attrs.emplace(
          "heads",
          require_exact_float_integer(
              require_member(attrs, "heads", "SplitHeads attrs"),
              "SplitHeads heads"));
    } else if (!attrs.empty()) {
      json_error("schema-v1 layer type does not accept attributes: " +
                 parsed_layer.type);
    }
    parsed_layer.bottom = parse_string_array(
        require_member(layer, "bottom", "layer"), "layer bottom");
    parsed_layer.top =
        parse_string_array(require_member(layer, "top", "layer"), "layer top");
    definition.layers.push_back(std::move(parsed_layer));
  }

  definition.outputs = parse_string_array(
      require_member(root, "outputs", "root"), "outputs");
  Net net(std::move(definition));
  net.input_definitions_ = std::move(input_definitions);
  return net;
}

}  // namespace caffe
