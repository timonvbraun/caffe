#include "caffe/models/tiny_gpt.hpp"
#include "caffe/net.hpp"
#include "caffe/safetensors.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::streamoff kMaxGraphBytes = 16 * 1024 * 1024;

std::string read_graph(const char* path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    throw std::runtime_error(std::string("cannot open graph: ") + path);
  }
  const std::streamoff size = input.tellg();
  if (size < 0) {
    throw std::runtime_error(std::string("cannot determine graph size: ") + path);
  }
  if (size > kMaxGraphBytes) {
    throw std::runtime_error("graph exceeds 16 MiB");
  }
  std::string graph(static_cast<std::size_t>(size), '\0');
  input.seekg(0);
  if (size != 0 && !input.read(graph.data(), size)) {
    throw std::runtime_error(std::string("cannot read graph: ") + path);
  }
  return graph;
}

void print_names(std::string_view label, const std::vector<std::string>& names) {
  std::cout << label;
  for (const std::string& name : names) {
    std::cout << ' ' << name;
  }
  std::cout << '\n';
}

void inspect_graph(const char* path) {
  const caffe::Net net = caffe::Net::from_json(read_graph(path));
  const caffe::NetDefinition& definition = net.definition();
  std::cout << "net " << definition.name << '\n';
  print_names("inputs", definition.inputs);
  for (const caffe::LayerDefinition& layer : definition.layers) {
    std::cout << "layer " << layer.name << ' ' << layer.type;
    for (const std::string& bottom : layer.bottom) {
      std::cout << ' ' << bottom;
    }
    std::cout << " ->";
    for (const std::string& top : layer.top) {
      std::cout << ' ' << top;
    }
    std::cout << '\n';
  }
  print_names("outputs", definition.outputs);
}

std::vector<float> parse_values(std::string_view text) {
  if (text.empty()) {
    throw std::invalid_argument("input values must not be empty");
  }
  std::vector<float> values;
  while (true) {
    const std::size_t separator = text.find(',');
    const std::string_view token = text.substr(0, separator);
    float value = 0.0F;
    const auto parsed =
        std::from_chars(token.data(), token.data() + token.size(), value);
    if (token.empty() || parsed.ec != std::errc{} ||
        parsed.ptr != token.data() + token.size() || !std::isfinite(value)) {
      throw std::invalid_argument("input contains an invalid finite f32 value");
    }
    values.push_back(value);
    if (separator == std::string_view::npos) {
      return values;
    }
    text.remove_prefix(separator + 1U);
  }
}

void print_shape(const std::vector<std::int64_t>& shape) {
  std::cout << '[';
  for (std::size_t index = 0; index < shape.size(); ++index) {
    if (index != 0) std::cout << ',';
    std::cout << shape[index];
  }
  std::cout << ']';
}

std::string_view dtype_name(caffe::DType dtype) {
  switch (dtype) {
    case caffe::DType::kFloat16: return "f16";
    case caffe::DType::kBFloat16: return "bf16";
    case caffe::DType::kFloat32: return "f32";
    case caffe::DType::kFloat64: return "f64";
    case caffe::DType::kInt32: return "i32";
    case caffe::DType::kInt64: return "i64";
    case caffe::DType::kUInt8: return "u8";
  }
  throw std::invalid_argument("unknown dtype");
}

std::string escape_terminal_text(std::string_view text) {
  constexpr char hex[] = "0123456789abcdef";
  std::string result;
  for (std::size_t index = 0; index < text.size(); ++index) {
    const auto character = static_cast<unsigned char>(text[index]);
    if (character == 0xc2U && index + 1U < text.size()) {
      const auto continuation = static_cast<unsigned char>(text[index + 1U]);
      if (continuation >= 0x80U && continuation <= 0x9fU) {
        result += "\\u00";
        result.push_back(hex[continuation >> 4U]);
        result.push_back(hex[continuation & 0x0fU]);
        ++index;
        continue;
      }
    }
    if (character == '\n') {
      result += "\\n";
    } else if (character == '\r') {
      result += "\\r";
    } else if (character == '\t') {
      result += "\\t";
    } else if (character == '\\') {
      result += "\\\\";
    } else if (character < 0x20U || character == 0x7fU ||
               (character >= 0x80U && character <= 0x9fU)) {
      result += "\\u00";
      result.push_back(hex[character >> 4U]);
      result.push_back(hex[character & 0x0fU]);
    } else if (character >= 0x80U) {
      result += "\\x";
      result.push_back(hex[character >> 4U]);
      result.push_back(hex[character & 0x0fU]);
    } else {
      result.push_back(static_cast<char>(character));
    }
  }
  return result;
}

void print_escaped_name(std::string_view name) {
  std::cout << escape_terminal_text(name);
}

void inspect_safetensors(const char* path) {
  const caffe::SafetensorsFile file = caffe::SafetensorsFile::open(path);
  for (const caffe::SafetensorInfo& tensor : file.tensors()) {
    std::cout << "tensor ";
    print_escaped_name(tensor.name);
    std::cout << ' ' << dtype_name(tensor.dtype) << ' ';
    print_shape(tensor.shape);
    std::cout << " offset=" << tensor.data_offset
              << " bytes=" << tensor.byte_size << '\n';
  }
}

void run_graph(int argc, char** argv) {
  std::string backend_name = "cpu";
  std::map<std::string, std::vector<float>> values;
  std::vector<std::string> inspected_names;
  for (int index = 3; index < argc; index += 2) {
    if (index + 1 == argc) {
      throw std::invalid_argument("run options require a value");
    }
    const std::string_view option(argv[index]);
    const std::string_view argument(argv[index + 1]);
    if (option == "--backend") {
      backend_name = argument;
      continue;
    }
    if (option == "--input") {
      const std::size_t equals = argument.find('=');
      if (equals == 0 || equals == std::string_view::npos) {
        throw std::invalid_argument("input must use NAME=VALUE,... syntax");
      }
      const std::string name(argument.substr(0, equals));
      if (!values.emplace(name, parse_values(argument.substr(equals + 1U))).second) {
        throw std::invalid_argument("input was provided more than once: " + name);
      }
      continue;
    }
    if (option == "--inspect") {
      if (argument.empty()) {
        throw std::invalid_argument("inspected blob name must not be empty");
      }
      inspected_names.emplace_back(argument);
      continue;
    }
    throw std::invalid_argument("unknown run option: " + std::string(option));
  }

  std::shared_ptr<caffe::Backend> backend;
  caffe::Device device;
  if (backend_name == "cpu") {
    backend = caffe::make_cpu_backend();
    device = {caffe::DeviceType::kCpu, 0};
  } else if (backend_name == "cuda") {
    backend = caffe::make_cuda_backend();
    device = {caffe::DeviceType::kCuda, 0};
  } else {
    throw std::invalid_argument("backend must be cpu or cuda");
  }

  const caffe::Net net = caffe::Net::from_json(read_graph(argv[2]));
  std::map<std::string, caffe::Blob> inputs;
  for (const auto& declaration : net.input_definitions()) {
    if (declaration.second.dtype != caffe::DType::kFloat32) {
      throw std::invalid_argument("run currently accepts only f32 inputs");
    }
    const auto found = values.find(declaration.first);
    if (found == values.end()) {
      throw std::invalid_argument("missing input: " + declaration.first);
    }
    caffe::Blob host = caffe::Blob::allocate_cpu(
        declaration.second.dtype, declaration.second.shape);
    if (host.element_count() != found->second.size()) {
      throw std::invalid_argument("input value count does not match shape: " +
                                  declaration.first);
    }
    auto* destination = static_cast<float*>(host.mutable_cpu_data());
    std::copy(found->second.begin(), found->second.end(), destination);
    if (device.type == caffe::DeviceType::kCpu) {
      inputs.emplace(declaration.first, std::move(host));
    } else {
      caffe::Blob input = caffe::Blob::allocate(
          backend, device, declaration.second.dtype, declaration.second.shape);
      input.copy_from(host);
      inputs.emplace(declaration.first, std::move(input));
    }
  }
  if (values.size() != inputs.size()) {
    throw std::invalid_argument("an input name is not declared by the graph");
  }

  const caffe::ExecutionContext context(backend, device);
  const auto outputs = inspected_names.empty()
                           ? net.forward(context, inputs)
                           : net.inspect(context, inputs, inspected_names);
  const std::vector<std::string>& printed_names =
      inspected_names.empty() ? net.definition().outputs : inspected_names;
  for (const std::string& name : printed_names) {
    const caffe::Blob& output = outputs.at(name);
    if (output.dtype() != caffe::DType::kFloat32) {
      throw std::runtime_error("run currently prints only f32 outputs");
    }
    caffe::Blob host =
        caffe::Blob::allocate_cpu(output.dtype(), output.shape());
    host.copy_from(output);
    std::cout << name << " f32 ";
    print_shape(output.shape());
    std::cout << " =";
    const auto* output_values = static_cast<const float*>(host.cpu_data());
    for (std::uint64_t index = 0; index < host.element_count(); ++index) {
      std::cout << ' ' << output_values[index];
    }
    std::cout << '\n';
  }
}

std::uint64_t parse_u64(std::string_view text, const char* name) {
  std::uint64_t value = 0;
  const auto parsed =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (text.empty() || parsed.ec != std::errc{} ||
      parsed.ptr != text.data() + text.size()) {
    throw std::invalid_argument(std::string(name) + " must be an unsigned integer");
  }
  return value;
}

float scalar(const caffe::Blob& blob) {
  caffe::Blob host = caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {});
  host.copy_from(blob);
  return *static_cast<const float*>(host.cpu_data());
}

std::vector<float> f32_values(const caffe::Blob& blob) {
  caffe::Blob host =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, blob.shape());
  host.copy_from(blob);
  const auto* values = static_cast<const float*>(host.cpu_data());
  return {values, values + host.element_count()};
}

std::vector<std::int64_t> i64_values(const caffe::Blob& blob) {
  caffe::Blob host =
      caffe::Blob::allocate_cpu(caffe::DType::kInt64, blob.shape());
  host.copy_from(blob);
  const auto* values = static_cast<const std::int64_t*>(host.cpu_data());
  return {values, values + host.element_count()};
}

bool solver_states_equal(const caffe::SolverState& left,
                         const caffe::SolverState& right) {
  if (left.iteration != right.iteration ||
      left.accumulation_step != right.accumulation_step ||
      left.accumulated_gradients != right.accumulated_gradients ||
      left.parameters.size() != right.parameters.size()) {
    return false;
  }
  for (const auto& entry : left.parameters) {
    const auto found = right.parameters.find(entry.first);
    if (found == right.parameters.end() ||
        entry.second.shape != found->second.shape ||
        entry.second.values != found->second.values ||
        entry.second.optimizer.step_count !=
            found->second.optimizer.step_count ||
        entry.second.optimizer.shape != found->second.optimizer.shape ||
        entry.second.optimizer.first_moment !=
            found->second.optimizer.first_moment ||
        entry.second.optimizer.second_moment !=
            found->second.optimizer.second_moment) {
      return false;
    }
  }
  return true;
}

std::string escaped_bytes(const std::vector<std::int64_t>& tokens) {
  std::string result;
  constexpr char hex[] = "0123456789abcdef";
  for (std::int64_t token : tokens) {
    const unsigned char value = static_cast<unsigned char>(token);
    if (value == '\n') {
      result += "\\n";
    } else if (value == '\r') {
      result += "\\r";
    } else if (value == '\t') {
      result += "\\t";
    } else if (value == '\\') {
      result += "\\\\";
    } else if (value >= 32 && value <= 126) {
      result.push_back(static_cast<char>(value));
    } else {
      result += "\\x";
      result.push_back(hex[value >> 4U]);
      result.push_back(hex[value & 0xfU]);
    }
  }
  return result;
}

void train_tiny_gpt(int argc, char** argv) {
  std::string corpus_path;
  std::string checkpoint_path;
  std::string backend_name = "cuda";
  std::uint64_t updates = 2000;
  std::uint64_t batch_size = 1;
  std::uint64_t seed = 1729;
  std::uint64_t evaluation_batches = 8;
  std::uint64_t max_new_tokens = 64;
  for (int index = 3; index < argc; index += 2) {
    if (index + 1 == argc) {
      throw std::invalid_argument("train options require a value");
    }
    const std::string_view option(argv[index]);
    const std::string_view argument(argv[index + 1]);
    if (option == "--corpus") {
      corpus_path = argument;
    } else if (option == "--checkpoint") {
      checkpoint_path = argument;
    } else if (option == "--backend") {
      backend_name = argument;
    } else if (option == "--updates") {
      updates = parse_u64(argument, "updates");
    } else if (option == "--batch-size") {
      batch_size = parse_u64(argument, "batch size");
    } else if (option == "--seed") {
      seed = parse_u64(argument, "seed");
    } else if (option == "--evaluation-batches") {
      evaluation_batches = parse_u64(argument, "evaluation batches");
    } else if (option == "--max-new-tokens") {
      max_new_tokens = parse_u64(argument, "maximum new tokens");
    } else {
      throw std::invalid_argument("unknown train option: " + std::string(option));
    }
  }
  if (corpus_path.empty() || checkpoint_path.empty() || updates == 0 ||
      batch_size == 0 || evaluation_batches == 0 || max_new_tokens == 0 ||
      batch_size > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
    throw std::invalid_argument(
        "training requires corpus, checkpoint, and positive numeric options");
  }

  std::shared_ptr<caffe::Backend> backend;
  caffe::Device device;
  if (backend_name == "cpu") {
    backend = caffe::make_cpu_backend();
    device = {caffe::DeviceType::kCpu, 0};
  } else if (backend_name == "cuda") {
    backend = caffe::make_cuda_backend();
    device = {caffe::DeviceType::kCuda, 0};
  } else {
    throw std::invalid_argument("backend must be cpu or cuda");
  }
  const caffe::ExecutionContext context(backend, device);
  const caffe::TinyGptCorpus corpus =
      caffe::load_canonical_tiny_gpt_corpus(corpus_path);
  caffe::TinyGptCorpusSplit split = caffe::split_tiny_gpt_corpus(corpus.bytes);
  const caffe::TinyGptDefinition model =
      caffe::make_canonical_tiny_gpt_definition();
  std::optional<caffe::LinearWarmupDecaySchedule> schedule;
  if (updates > 1) {
    schedule = caffe::LinearWarmupDecaySchedule{
        std::min<std::uint64_t>(100, updates - 1), updates, 3.0e-5F};
  }
  const caffe::SolverOptions options{
      "loss", {3.0e-4F, 0.9F, 0.95F, 1.0e-8F, 0.1F}, 1.0F, schedule, 1};
  caffe::Solver solver(
      caffe::Net(model.net), context,
      caffe::initialize_tiny_gpt_parameters(model, context, seed), options);
  caffe::TinyGptByteBatcher training_batcher(
      split.training.bytes, split.training.corpus_id,
      static_cast<std::int64_t>(batch_size), 256, seed);

  std::map<std::string, std::vector<float>> initial_parameters;
  for (const auto& parameter : model.parameter_shapes) {
    initial_parameters.emplace(parameter.first,
                               f32_values(solver.parameter(parameter.first)));
  }
  caffe::TinyGptByteBatcher initial_validation(
      split.validation.bytes, split.validation.corpus_id,
      static_cast<std::int64_t>(batch_size), 256, seed + 1U);
  const float initial_validation_loss = caffe::evaluate_tiny_gpt_loss(
      solver, initial_validation, context, evaluation_batches);
  std::cout << "model=tiny-gpt-canonical device=" << backend_name << ":0"
            << " seed=" << seed << " updates=" << updates
            << " batch_size=" << batch_size << " context=256"
            << " parameters=10834944 corpus_sha256=" << corpus.corpus_id
            << '\n';
  std::cout << "initial_validation_loss=" << initial_validation_loss << '\n';

  const auto start = std::chrono::steady_clock::now();
  float first_training_loss = 0.0F;
  float final_training_loss = 0.0F;
  float maximum_gradient_norm = 0.0F;
  for (std::uint64_t update = 0; update < updates; ++update) {
    const float loss = scalar(solver.step(training_batcher.next(context)));
    if (!std::isfinite(loss) || !solver.last_gradient_norm().has_value() ||
        !std::isfinite(*solver.last_gradient_norm())) {
      throw std::runtime_error("Tiny GPT loss or gradient norm is not finite");
    }
    maximum_gradient_norm =
        std::max(maximum_gradient_norm, *solver.last_gradient_norm());
    if (update == 0) first_training_loss = loss;
    final_training_loss = loss;
    if ((update + 1U) % 100U == 0 || update + 1U == updates) {
      std::cout << "update=" << update + 1U << " training_loss=" << loss
                << '\n';
    }
  }
  backend->synchronize(device);
  const double seconds = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - start)
                             .count();
  caffe::TinyGptByteBatcher final_validation(
      split.validation.bytes, split.validation.corpus_id,
      static_cast<std::int64_t>(batch_size), 256, seed + 1U);
  const float final_validation_loss = caffe::evaluate_tiny_gpt_loss(
      solver, final_validation, context, evaluation_batches);

  std::uint64_t updated_groups = 0;
  for (const auto& parameter : initial_parameters) {
    const std::vector<float> final = f32_values(solver.parameter(parameter.first));
    const bool changed = final != parameter.second;
    const bool finite = std::all_of(final.begin(), final.end(),
                                    [](float value) { return std::isfinite(value); });
    if (!finite) {
      throw std::runtime_error("Tiny GPT parameter is not finite: " +
                               parameter.first);
    }
    updated_groups += changed ? 1U : 0U;
  }
  const std::uint64_t parameter_groups = model.parameter_shapes.size();
  if (updated_groups != parameter_groups) {
    throw std::runtime_error("Not every Tiny GPT parameter group updated");
  }
  initial_parameters.clear();

  std::map<std::string, caffe::Blob> generation_parameters;
  for (const auto& parameter : model.parameter_shapes) {
    generation_parameters.emplace(parameter.first,
                                  solver.parameter(parameter.first));
  }
  const std::vector<std::int64_t> prompt{'R', 'O', 'M', 'E', 'O', ':', '\n'};
  const std::vector<std::int64_t> generated = caffe::generate_tiny_gpt_greedy(
      model, context, generation_parameters, prompt, max_new_tokens);
  generation_parameters.clear();

  caffe::save_tiny_gpt_checkpoint(solver, training_batcher, checkpoint_path);
  const auto expected_batch = training_batcher.next(context);
  const float expected_loss = scalar(solver.step(expected_batch));
  caffe::Solver resumed(
      caffe::Net(model.net), context,
      caffe::initialize_tiny_gpt_parameters(model, context, seed + 2U), options);
  caffe::TinyGptByteBatcher resumed_batcher(
      split.training.bytes, split.training.corpus_id,
      static_cast<std::int64_t>(batch_size), 256, seed + 2U);
  caffe::load_tiny_gpt_checkpoint(resumed, resumed_batcher, checkpoint_path);
  const auto resumed_batch = resumed_batcher.next(context);
  const float resumed_loss = scalar(resumed.step(resumed_batch));
  const bool continuation_equivalent =
      expected_loss == resumed_loss &&
      i64_values(expected_batch.at("tokens")) ==
          i64_values(resumed_batch.at("tokens")) &&
      solver_states_equal(solver.state(), resumed.state()) &&
      training_batcher.state().random_state ==
          resumed_batcher.state().random_state &&
      training_batcher.state().batches_emitted ==
          resumed_batcher.state().batches_emitted;
  if (!continuation_equivalent) {
    throw std::runtime_error("Tiny GPT checkpoint continuation is not exact");
  }

  const double tokens = static_cast<double>(updates) *
                        static_cast<double>(batch_size) * 256.0;
  std::cout << "first_training_loss=" << first_training_loss
            << " final_training_loss=" << final_training_loss
            << " final_validation_loss=" << final_validation_loss << '\n';
  std::cout << "finite_gradients=true maximum_preclip_gradient_norm="
            << maximum_gradient_norm << " updated_parameter_groups="
            << updated_groups << '/' << parameter_groups
            << " checkpoint_continuation_exact=true" << '\n';
  std::cout << "wall_seconds=" << seconds
            << " tokens_per_second=" << tokens / seconds << '\n';
  std::cout << "generated_token_ids=";
  for (std::size_t index = 0; index < generated.size(); ++index) {
    if (index != 0) std::cout << ',';
    std::cout << generated[index];
  }
  std::cout << '\n' << "generated_text=" << escaped_bytes(generated) << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--version") {
    std::cout << "caffe " << CAFFE_VERSION << '\n';
    return 0;
  }

  if (argc == 3 && std::string_view(argv[1]) == "inspect") {
    try {
      inspect_graph(argv[2]);
      return 0;
    } catch (const std::exception& error) {
      std::cerr << "caffe inspect: " << error.what() << '\n';
      return 1;
    }
  }

  if (argc == 3 && std::string_view(argv[1]) == "inspect-safetensors") {
    try {
      inspect_safetensors(argv[2]);
      return 0;
    } catch (const std::exception& error) {
      std::cerr << "caffe inspect-safetensors: "
                << escape_terminal_text(error.what()) << '\n';
      return 1;
    }
  }

  if (argc >= 3 && std::string_view(argv[1]) == "train" &&
      std::string_view(argv[2]) == "tiny-gpt") {
    try {
      train_tiny_gpt(argc, argv);
      return 0;
    } catch (const std::exception& error) {
      std::cerr << "caffe train tiny-gpt: " << error.what() << '\n';
      return 1;
    }
  }

  if (argc >= 3 && std::string_view(argv[1]) == "run") {
    try {
      run_graph(argc, argv);
      return 0;
    } catch (const std::exception& error) {
      std::cerr << "caffe run: " << error.what() << '\n';
      return 1;
    }
  }

  std::cerr << "usage: caffe --version\n"
               "       caffe inspect GRAPH.json\n"
               "       caffe inspect-safetensors WEIGHTS.safetensors\n"
               "       caffe train tiny-gpt --corpus PATH --checkpoint PATH "
               "[--backend cpu|cuda] [--updates N] [--batch-size N] "
               "[--seed N] [--evaluation-batches N] [--max-new-tokens N]\n"
               "       caffe run GRAPH.json [--backend cpu|cuda] "
               "--input NAME=VALUE,... [--inspect BLOB]\n";
  return 2;
}
