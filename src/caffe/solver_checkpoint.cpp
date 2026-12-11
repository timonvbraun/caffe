#include "caffe/solver.hpp"

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <unistd.h>

namespace caffe {
namespace {

constexpr std::array<unsigned char, 8> kMagic = {'C', 'A', 'F', 'F',
                                                  'E', 'S', 'V', '3'};
constexpr std::uint64_t kMaximumDimensions = 64;
constexpr std::uint64_t kMaximumNameBytes = 1U << 20U;
constexpr std::uint64_t kMaximumCheckpointBytes = 1ULL << 30U;
constexpr std::uint64_t kMaximumParameters = 1ULL << 16U;
constexpr std::uint64_t kMaximumTensorElements = 1ULL << 27U;
constexpr std::uint64_t kMaximumAllocationBytes = 1ULL << 30U;

class AllocationBudget {
 public:
  void consume(std::uint64_t count, std::uint64_t element_size) {
    if (count > kMaximumAllocationBytes / element_size ||
        used_ > kMaximumAllocationBytes - count * element_size) {
      throw std::runtime_error(
          "Solver checkpoint exceeds its allocation limit");
    }
    used_ += count * element_size;
  }

 private:
  std::uint64_t used_ = 0;
};

class CheckpointWriter {
 public:
  explicit CheckpointWriter(int descriptor) : descriptor_(descriptor) {}
  ~CheckpointWriter() {
    if (descriptor_ >= 0) {
      ::close(descriptor_);
    }
  }

  void bytes(const void* data, std::size_t count) {
    if (count > kMaximumCheckpointBytes - written_) {
      throw std::runtime_error("Solver checkpoint exceeds its file size limit");
    }
    const auto* next = static_cast<const unsigned char*>(data);
    std::size_t remaining = count;
    while (remaining != 0) {
      const ssize_t result = ::write(descriptor_, next, remaining);
      if (result < 0 && errno == EINTR) {
        continue;
      }
      if (result <= 0) {
        throw std::runtime_error("Could not write Solver checkpoint");
      }
      next += result;
      remaining -= static_cast<std::size_t>(result);
    }
    written_ += count;
  }

  void u8(std::uint8_t value) { bytes(&value, sizeof(value)); }

  void u64(std::uint64_t value) {
    std::array<unsigned char, 8> encoded{};
    for (std::size_t index = 0; index < encoded.size(); ++index) {
      encoded[index] = static_cast<unsigned char>(value >> (index * 8U));
    }
    bytes(encoded.data(), encoded.size());
  }

  void i64(std::int64_t value) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    u64(bits);
  }

  void f32(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::array<unsigned char, 4> encoded{};
    for (std::size_t index = 0; index < encoded.size(); ++index) {
      encoded[index] = static_cast<unsigned char>(bits >> (index * 8U));
    }
    bytes(encoded.data(), encoded.size());
  }

  void finish() {
    if (::fsync(descriptor_) != 0) {
      throw std::runtime_error("Could not flush Solver checkpoint");
    }
    if (::close(descriptor_) != 0) {
      descriptor_ = -1;
      throw std::runtime_error("Could not close Solver checkpoint");
    }
    descriptor_ = -1;
  }

 private:
  int descriptor_ = -1;
  std::uint64_t written_ = 0;
};

class CheckpointReader {
 public:
  explicit CheckpointReader(const std::filesystem::path& path)
      : input_(path, std::ios::binary) {
    if (!input_) {
      throw std::runtime_error("Could not open Solver checkpoint for reading");
    }
    input_.seekg(0, std::ios::end);
    const std::streamoff size = input_.tellg();
    if (size < 0) {
      throw std::runtime_error("Could not determine Solver checkpoint size");
    }
    remaining_ = static_cast<std::uint64_t>(size);
    if (remaining_ > kMaximumCheckpointBytes) {
      throw std::runtime_error("Solver checkpoint exceeds its file size limit");
    }
    input_.seekg(0, std::ios::beg);
  }

  void bytes(void* data, std::size_t count) {
    if (count > remaining_) {
      throw std::runtime_error("Solver checkpoint is truncated");
    }
    input_.read(static_cast<char*>(data), static_cast<std::streamsize>(count));
    if (!input_) {
      throw std::runtime_error("Could not read Solver checkpoint");
    }
    remaining_ -= count;
  }

  std::uint8_t u8() {
    std::uint8_t value = 0;
    bytes(&value, sizeof(value));
    return value;
  }

  std::uint64_t u64() {
    std::array<unsigned char, 8> encoded{};
    bytes(encoded.data(), encoded.size());
    std::uint64_t value = 0;
    for (std::size_t index = 0; index < encoded.size(); ++index) {
      value |= static_cast<std::uint64_t>(encoded[index]) << (index * 8U);
    }
    return value;
  }

  std::int64_t i64() {
    const std::uint64_t bits = u64();
    std::int64_t value = 0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  float f32() {
    std::array<unsigned char, 4> encoded{};
    bytes(encoded.data(), encoded.size());
    std::uint32_t bits = 0;
    for (std::size_t index = 0; index < encoded.size(); ++index) {
      bits |= static_cast<std::uint32_t>(encoded[index]) << (index * 8U);
    }
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  std::uint64_t remaining() const noexcept { return remaining_; }

 private:
  std::ifstream input_;
  std::uint64_t remaining_ = 0;
};

void write_shape(CheckpointWriter& writer,
                 const std::vector<std::int64_t>& shape) {
  if (shape.size() > kMaximumDimensions) {
    throw std::runtime_error("Solver checkpoint has an invalid shape");
  }
  std::uint64_t element_count = 1;
  bool has_zero_extent = false;
  for (const std::int64_t dimension : shape) {
    if (dimension < 0) {
      throw std::runtime_error("Solver checkpoint has a negative dimension");
    }
    has_zero_extent = has_zero_extent || dimension == 0;
    if (!has_zero_extent &&
        element_count >
            kMaximumTensorElements / static_cast<std::uint64_t>(dimension)) {
      throw std::runtime_error(
          "Solver checkpoint exceeds its tensor element limit");
    }
    if (!has_zero_extent) {
      element_count *= static_cast<std::uint64_t>(dimension);
    }
  }
  writer.u64(shape.size());
  for (std::int64_t dimension : shape) {
    writer.i64(dimension);
  }
}

void write_values(CheckpointWriter& writer, const std::vector<float>& values) {
  if (values.size() > kMaximumTensorElements) {
    throw std::runtime_error(
        "Solver checkpoint exceeds its tensor element limit");
  }
  writer.u64(values.size());
  for (float value : values) {
    writer.f32(value);
  }
}

std::vector<std::int64_t> read_shape(CheckpointReader& reader,
                                     AllocationBudget& budget) {
  const std::uint64_t count = reader.u64();
  if (count > kMaximumDimensions || count > reader.remaining() / 8U) {
    throw std::runtime_error("Solver checkpoint has an invalid shape");
  }
  budget.consume(count, sizeof(std::int64_t));
  std::vector<std::int64_t> shape;
  shape.reserve(static_cast<std::size_t>(count));
  for (std::uint64_t index = 0; index < count; ++index) {
    const std::int64_t dimension = reader.i64();
    if (dimension < 0) {
      throw std::runtime_error("Solver checkpoint has a negative dimension");
    }
    shape.push_back(dimension);
  }
  return shape;
}

std::uint64_t shape_element_count(const std::vector<std::int64_t>& shape) {
  std::uint64_t result = 1;
  for (const std::int64_t dimension : shape) {
    if (dimension == 0) {
      return 0;
    }
    const auto extent = static_cast<std::uint64_t>(dimension);
    if (result > kMaximumTensorElements / extent) {
      throw std::runtime_error(
          "Solver checkpoint exceeds its tensor element limit");
    }
    result *= extent;
  }
  return result;
}

std::vector<float> read_values(CheckpointReader& reader,
                               AllocationBudget& budget,
                               std::uint64_t expected_count) {
  const std::uint64_t count = reader.u64();
  if (count > kMaximumTensorElements || count != expected_count ||
      count > reader.remaining() / 4U ||
      count > std::numeric_limits<std::size_t>::max()) {
    throw std::runtime_error("Solver checkpoint has an invalid tensor size");
  }
  budget.consume(count, sizeof(float));
  std::vector<float> values;
  values.reserve(static_cast<std::size_t>(count));
  for (std::uint64_t index = 0; index < count; ++index) {
    values.push_back(reader.f32());
  }
  return values;
}

void write_optimizer_state(CheckpointWriter& writer,
                           const AdamWState& optimizer) {
  writer.u64(optimizer.step_count);
  write_shape(writer, optimizer.shape);
  write_values(writer, optimizer.first_moment);
  write_values(writer, optimizer.second_moment);
}

AdamWState read_optimizer_state(CheckpointReader& reader,
                                AllocationBudget& budget) {
  AdamWState optimizer;
  optimizer.step_count = reader.u64();
  optimizer.shape = read_shape(reader, budget);
  const std::uint64_t element_count =
      optimizer.step_count == 0 ? 0 : shape_element_count(optimizer.shape);
  optimizer.first_moment = read_values(reader, budget, element_count);
  optimizer.second_moment = read_values(reader, budget, element_count);
  if (optimizer.step_count == 0 && !optimizer.shape.empty()) {
    throw std::runtime_error(
        "Solver checkpoint has an invalid zero-step optimizer state");
  }
  return optimizer;
}

void write_solver_state(CheckpointWriter& writer, const SolverState& state) {
  if (state.parameters.size() > kMaximumParameters) {
    throw std::runtime_error("Solver checkpoint has an invalid parameter count");
  }
  writer.bytes(kMagic.data(), kMagic.size());
  writer.f32(state.optimizer.learning_rate);
  writer.f32(state.optimizer.beta1);
  writer.f32(state.optimizer.beta2);
  writer.f32(state.optimizer.epsilon);
  writer.f32(state.optimizer.weight_decay);
  writer.u8(state.max_gradient_norm ? 1U : 0U);
  if (state.max_gradient_norm) {
    writer.f32(*state.max_gradient_norm);
  }
  writer.u8(state.learning_rate_schedule ? 1U : 0U);
  if (state.learning_rate_schedule) {
    writer.u64(state.learning_rate_schedule->warmup_updates);
    writer.u64(state.learning_rate_schedule->total_updates);
    writer.f32(state.learning_rate_schedule->final_learning_rate);
  }
  writer.u64(state.iteration);
  writer.u64(state.parameters.size());
  for (const auto& parameter : state.parameters) {
    if (parameter.first.empty() ||
        parameter.first.size() > kMaximumNameBytes) {
      throw std::runtime_error("Solver checkpoint has an invalid parameter name");
    }
    writer.u64(parameter.first.size());
    writer.bytes(parameter.first.data(), parameter.first.size());
    write_shape(writer, parameter.second.shape);
    write_values(writer, parameter.second.values);
    write_optimizer_state(writer, parameter.second.optimizer);
  }
  writer.u64(state.gradient_accumulation_steps);
  writer.u64(state.accumulation_step);
  writer.u64(state.accumulated_gradients.size());
  for (const auto& gradient : state.accumulated_gradients) {
    if (gradient.first.empty() || gradient.first.size() > kMaximumNameBytes) {
      throw std::runtime_error("Solver checkpoint has an invalid parameter name");
    }
    writer.u64(gradient.first.size());
    writer.bytes(gradient.first.data(), gradient.first.size());
    write_values(writer, gradient.second);
  }
}

SolverState read_solver_state(CheckpointReader& reader) {
  AllocationBudget budget;
  std::array<unsigned char, kMagic.size()> magic{};
  reader.bytes(magic.data(), magic.size());
  if (magic != kMagic) {
    throw std::runtime_error("Solver checkpoint has an unsupported format");
  }

  SolverState state;
  state.optimizer.learning_rate = reader.f32();
  state.optimizer.beta1 = reader.f32();
  state.optimizer.beta2 = reader.f32();
  state.optimizer.epsilon = reader.f32();
  state.optimizer.weight_decay = reader.f32();
  const std::uint8_t has_maximum_norm = reader.u8();
  if (has_maximum_norm > 1U) {
    throw std::runtime_error("Solver checkpoint has an invalid option flag");
  }
  if (has_maximum_norm != 0U) {
    state.max_gradient_norm = reader.f32();
  }
  const std::uint8_t has_learning_rate_schedule = reader.u8();
  if (has_learning_rate_schedule > 1U) {
    throw std::runtime_error("Solver checkpoint has an invalid option flag");
  }
  if (has_learning_rate_schedule != 0U) {
    state.learning_rate_schedule = LinearWarmupDecaySchedule{
        reader.u64(), reader.u64(), reader.f32()};
  }
  state.iteration = reader.u64();

  const std::uint64_t parameter_count = reader.u64();
  if (parameter_count > kMaximumParameters ||
      parameter_count > reader.remaining() / 8U ||
      parameter_count > std::numeric_limits<std::size_t>::max()) {
    throw std::runtime_error("Solver checkpoint has an invalid parameter count");
  }
  budget.consume(parameter_count,
                 sizeof(SolverParameterState) + sizeof(std::string));
  for (std::uint64_t index = 0; index < parameter_count; ++index) {
    const std::uint64_t name_size = reader.u64();
    if (name_size == 0 || name_size > kMaximumNameBytes ||
        name_size > reader.remaining()) {
      throw std::runtime_error("Solver checkpoint has an invalid parameter name");
    }
    budget.consume(name_size, sizeof(char));
    std::string name(static_cast<std::size_t>(name_size), '\0');
    reader.bytes(name.data(), name.size());
    SolverParameterState parameter;
    parameter.shape = read_shape(reader, budget);
    parameter.values =
        read_values(reader, budget, shape_element_count(parameter.shape));
    parameter.optimizer = read_optimizer_state(reader, budget);
    if (!state.parameters.emplace(std::move(name), std::move(parameter)).second) {
      throw std::runtime_error("Solver checkpoint has duplicate parameters");
    }
  }
  state.gradient_accumulation_steps = reader.u64();
  state.accumulation_step = reader.u64();
  const std::uint64_t accumulated_count = reader.u64();
  if (state.gradient_accumulation_steps == 0 ||
      state.accumulation_step >= state.gradient_accumulation_steps ||
      accumulated_count != parameter_count) {
    throw std::runtime_error(
        "Solver checkpoint has invalid gradient accumulation state");
  }
  for (std::uint64_t index = 0; index < accumulated_count; ++index) {
    const std::uint64_t name_size = reader.u64();
    if (name_size == 0 || name_size > kMaximumNameBytes ||
        name_size > reader.remaining()) {
      throw std::runtime_error("Solver checkpoint has an invalid parameter name");
    }
    budget.consume(name_size, sizeof(char));
    std::string name(static_cast<std::size_t>(name_size), '\0');
    reader.bytes(name.data(), name.size());
    const auto parameter = state.parameters.find(name);
    if (parameter == state.parameters.end()) {
      throw std::runtime_error(
          "Solver checkpoint has an unknown accumulated gradient");
    }
    std::vector<float> values = read_values(
        reader, budget, shape_element_count(parameter->second.shape));
    if (!state.accumulated_gradients
             .emplace(std::move(name), std::move(values))
             .second) {
      throw std::runtime_error(
          "Solver checkpoint has duplicate accumulated gradients");
    }
  }
  if (reader.remaining() != 0) {
    throw std::runtime_error("Solver checkpoint has trailing data");
  }
  return state;
}

std::pair<std::filesystem::path, int> create_temporary_checkpoint(
    const std::filesystem::path& destination) {
  const std::filesystem::path directory = destination.has_parent_path()
                                              ? destination.parent_path()
                                              : std::filesystem::path(".");
  const std::string filename = destination.filename().string();
  std::string pattern = (directory / (filename + ".tmp.XXXXXX")).string();
  std::vector<char> writable_pattern(pattern.begin(), pattern.end());
  writable_pattern.push_back('\0');
  const int descriptor = ::mkstemp(writable_pattern.data());
  if (descriptor < 0) {
    throw std::runtime_error(
        "Could not exclusively create temporary Solver checkpoint");
  }
  try {
    return {std::filesystem::path(writable_pattern.data()), descriptor};
  } catch (...) {
    ::close(descriptor);
    ::unlink(writable_pattern.data());
    throw;
  }
}

}  // namespace

void Solver::save_checkpoint(std::string_view path) const {
  if (path.empty()) {
    throw std::invalid_argument("Solver checkpoint path must not be empty");
  }
  const std::filesystem::path destination{std::string(path)};
  auto temporary = create_temporary_checkpoint(destination);
  std::error_code ignored;
  try {
    CheckpointWriter writer(temporary.second);
    temporary.second = -1;
    write_solver_state(writer, state());
    writer.finish();
    if (::rename(temporary.first.c_str(), destination.c_str()) != 0) {
      throw std::runtime_error(
          "Could not atomically replace Solver checkpoint destination");
    }
  } catch (...) {
    if (temporary.second >= 0) {
      ::close(temporary.second);
    }
    std::filesystem::remove(temporary.first, ignored);
    throw;
  }
}

void Solver::load_checkpoint(std::string_view path) {
  if (path.empty()) {
    throw std::invalid_argument("Solver checkpoint path must not be empty");
  }
  CheckpointReader reader{std::filesystem::path(std::string(path))};
  SolverState checkpoint = read_solver_state(reader);
  load_state(checkpoint);
}

}  // namespace caffe
