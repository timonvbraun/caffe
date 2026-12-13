#include "caffe/safetensors.hpp"
#include "caffe/layer.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
struct TemporaryDirectory {
  std::filesystem::path path;
  TemporaryDirectory() {
    char pattern[] = "/tmp/caffe-f32-XXXXXX";
    const char* created = mkdtemp(pattern);
    if (!created) throw std::runtime_error("mkdtemp failed");
    path = created;
  }
  ~TemporaryDirectory() { std::filesystem::remove_all(path); }
};
void write_tensor(const std::filesystem::path& path, const std::string& dtype,
                  const std::string& shape, const std::vector<std::uint8_t>& bytes) {
  const std::string header = "{\"w\":{\"dtype\":\"" + dtype +
      "\",\"shape\":" + shape + ",\"data_offsets\":[0," +
      std::to_string(bytes.size()) + "]}}";
  std::ofstream out(path, std::ios::binary);
  for (unsigned i = 0; i < 8; ++i) out.put((std::uint64_t(header.size()) >> (8*i)) & 255);
  out << header;
  for (auto byte : bytes) out.put(byte);
  require(bool(out), "fixture write failed");
}
caffe::Blob on_device(const caffe::Blob& host,
                      const std::shared_ptr<caffe::Backend>& backend, caffe::Device device) {
  auto result = caffe::Blob::allocate(backend, device, host.dtype(), host.shape());
  result.copy_from(host);
  return result;
}
void embedding(const caffe::Blob& weights, bool cuda, const std::vector<float>& expected) {
  auto backend = std::shared_ptr<caffe::Backend>(cuda ? caffe::make_cuda_backend() : caffe::make_cpu_backend());
  caffe::Device device{cuda ? caffe::DeviceType::kCuda : caffe::DeviceType::kCpu, 0};
  auto ids = caffe::Blob::allocate_cpu(caffe::DType::kInt64, {3});
  auto* indices = static_cast<std::int64_t*>(ids.mutable_cpu_data());
  indices[0] = weights.shape()[0] - 1; indices[1] = 0; indices[2] = indices[0];
  auto output = caffe::EmbeddingLayer().forward(caffe::ExecutionContext(backend, device),
      on_device(ids, backend, device), on_device(weights, backend, device));
  require(output.device() == device, "wrong execution device");
  auto host = caffe::Blob::allocate_cpu(caffe::DType::kFloat32, output.shape());
  host.copy_from(output);
  require(host.element_count() == expected.size(), "wrong output size");
  require(std::memcmp(host.cpu_data(), expected.data(), host.byte_size()) == 0,
          "Embedding differs from independent expected values");
}
void fixtures(bool cuda) {
  TemporaryDirectory temp;
  const auto path = temp.path / "test.safetensors";
  // All BF16 encodings, including signed zeros, subnormals, infinities and NaN payloads.
  std::vector<std::uint8_t> bytes;
  for (unsigned word = 0; word < 65536; ++word) {
    bytes.push_back(word & 255); bytes.push_back(word >> 8);
  }
  write_tensor(path, "BF16", "[256,256]", bytes);
  const auto file = caffe::SafetensorsFile::open(path.string());
  const auto raw = file.load_cpu("w");
  const auto converted = file.load_f32_cpu("w");
  require(raw.dtype() == caffe::DType::kBFloat16 && raw.byte_size() == bytes.size(), "load_cpu dtype changed");
  require(std::memcmp(raw.cpu_data(), bytes.data(), bytes.size()) == 0, "load_cpu bits changed");
  require(converted.dtype() == caffe::DType::kFloat32 && converted.shape() == raw.shape() &&
          converted.device().type == caffe::DeviceType::kCpu, "wrong materialized metadata");
  for (std::uint32_t word = 0; word < 65536; ++word) {
    std::uint32_t actual;
    std::memcpy(&actual, static_cast<const float*>(converted.cpu_data()) + word, sizeof(actual));
    require(actual == (word << 16), "BF16 expansion changed bits");
  }
  try { (void)file.load_f32_cpu("missing"); throw std::runtime_error("missing name accepted"); }
  catch (const std::out_of_range&) {}
  for (const auto& type : std::vector<std::pair<std::string, unsigned>>{
           {"F16",2}, {"F64",8}, {"I32",4}, {"I64",8}, {"U8",1}}) {
    write_tensor(path, type.first, "[1]", std::vector<std::uint8_t>(type.second));
    auto unsupported = caffe::SafetensorsFile::open(path.string());
    require(unsupported.load_cpu("w").byte_size() == type.second, "raw dtype loading regressed");
    bool rejected = false;
    try { (void)unsupported.load_f32_cpu("w"); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "unsupported materialization dtype accepted");
  }
  for (const std::string dtype : {"BF16", "F32"}) {
    bytes.clear();
    for (std::uint32_t bits : {0x3f800000U,0xc0000000U,0x40600000U,0x3e800000U}) {
      if (dtype == "F32") { bytes.push_back(0); bytes.push_back(0); }
      bytes.push_back((bits >> 16) & 255); bytes.push_back(bits >> 24);
    }
    write_tensor(path, dtype, "[2,2]", bytes);
    auto weights = caffe::SafetensorsFile::open(path.string()).load_f32_cpu("w");
    embedding(weights, cuda, {3.5F,0.25F,1.F,-2.F,3.5F,0.25F});
    write_tensor(path, dtype, "[0,2]", {});
    auto empty = caffe::SafetensorsFile::open(path.string()).load_f32_cpu("w");
    require(empty.dtype() == caffe::DType::kFloat32 && empty.element_count() == 0 &&
            empty.shape() == std::vector<std::int64_t>({0,2}), "empty conversion failed");
    write_tensor(path, dtype, "[]", dtype == "BF16" ? std::vector<std::uint8_t>{0x80,0x3f} :
                 std::vector<std::uint8_t>{0,0,0x80,0x3f});
    auto scalar = caffe::SafetensorsFile::open(path.string()).load_f32_cpu("w");
    require(scalar.shape().empty() && *static_cast<const float*>(scalar.cpu_data()) == 1.F, "scalar conversion failed");
  }
  // F32 must remain bit-exact even for non-finite values and negative zero.
  bytes = {0,0,0,0x80, 1,0,0xc0,0x7f, 0,0,0x80,0xff};
  write_tensor(path, "F32", "[3]", bytes);
  auto exact = caffe::SafetensorsFile::open(path.string()).load_f32_cpu("w");
  require(std::memcmp(exact.cpu_data(), bytes.data(), bytes.size()) == 0, "F32 bits changed");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 2 || argc == 5, "usage: safetensors_f32_test cpu|cuda [shard tensor expected-f32-file]");
    const std::string backend = argv[1];
    require(backend == "cpu" || backend == "cuda", "unknown backend");
    const bool cuda = backend == "cuda";
    if (argc == 2) fixtures(cuda);
    else {
      const auto weights = caffe::SafetensorsFile::open(argv[2]).load_f32_cpu(argv[3]);
      // This opt-in real-artifact mode targets the pinned Qwen3 q_proj tensor.
      require(std::string(argv[3]) == "model.layers.0.self_attn.q_proj.weight" &&
              weights.shape() == std::vector<std::int64_t>({2048, 1024}),
              "unexpected real Qwen3 tensor name or shape");
      std::ifstream input(argv[4], std::ios::binary | std::ios::ate);
      require(bool(input) && input.tellg() == std::streamoff(weights.byte_size()), "expected file size mismatch");
      input.seekg(0);
      std::vector<float> expected(weights.element_count());
      input.read(reinterpret_cast<char*>(expected.data()), weights.byte_size());
      require(bool(input), "expected file read failed");
      require(std::memcmp(weights.cpu_data(), expected.data(), weights.byte_size()) == 0, "real tensor differs from source-byte expectation");
      std::vector<float> rows;
      const auto width = weights.shape()[1];
      for (auto row : {weights.shape()[0]-1, std::int64_t{0}, weights.shape()[0]-1})
        rows.insert(rows.end(), expected.begin()+row*width, expected.begin()+(row+1)*width);
      embedding(weights, cuda, rows);
      std::cout << "tensor=" << argv[3] << " elements=" << weights.element_count()
                << " materialization_max_abs_error=0 embedding_max_abs_error=0\n";
    }
    std::cout << "safetensors_f32 " << backend << " PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return EXIT_FAILURE;
  }
}
