#include "caffe/safetensors.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

class TemporaryDirectory {
 public:
  TemporaryDirectory() {
    std::array<char, 64> pattern{};
    const char* prefix = "/tmp/caffe-safetensors-XXXXXX";
    std::memcpy(pattern.data(), prefix, std::strlen(prefix) + 1U);
    char* created = mkdtemp(pattern.data());
    if (created == nullptr) throw std::runtime_error("mkdtemp failed");
    path_ = created;
  }
  ~TemporaryDirectory() { std::filesystem::remove_all(path_); }
  const std::filesystem::path& path() const { return path_; }
 private:
  std::filesystem::path path_;
};

void append_u64_le(std::vector<std::byte>& bytes, std::uint64_t value) {
  for (unsigned int shift = 0; shift < 64; shift += 8) {
    bytes.push_back(static_cast<std::byte>((value >> shift) & 0xffU));
  }
}

std::filesystem::path write_file(const std::filesystem::path& path,
                                 const std::string& header,
                                 const std::vector<std::byte>& payload) {
  std::vector<std::byte> bytes;
  append_u64_le(bytes, header.size());
  for (char byte : header) bytes.push_back(static_cast<std::byte>(byte));
  bytes.insert(bytes.end(), payload.begin(), payload.end());
  std::ofstream output(path, std::ios::binary);
  output.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
  if (!output) throw std::runtime_error("fixture write failed");
  return path;
}

bool rejects(const std::filesystem::path& path, const std::string& header,
             const std::vector<std::byte>& payload,
             const std::string& expected) {
  try {
    static_cast<void>(caffe::SafetensorsFile::open(
        write_file(path, header, payload).string()));
  } catch (const std::exception& error) {
    return std::string(error.what()).find(expected) != std::string::npos;
  }
  return false;
}

}  // namespace

int main() {
  try {
    TemporaryDirectory temporary;
    const std::string header =
        R"({"z":{"dtype":"BF16","shape":[2],"data_offsets":[4,8]},"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[],"data_offsets":[0,4]}})";
    std::vector<std::byte> payload = {
        std::byte{0x00}, std::byte{0x00}, std::byte{0x20}, std::byte{0x40},
        std::byte{0x80}, std::byte{0x3f}, std::byte{0x00}, std::byte{0xc0}};
    const auto path = write_file(temporary.path() / "valid.safetensors",
                                 header, payload);
    const caffe::SafetensorsFile file = caffe::SafetensorsFile::open(path.string());
    if (file.tensors().size() != 2U || file.tensors()[0].name != "a" ||
        file.tensors()[1].name != "z" || file.metadata().at("format") != "pt") {
      std::cerr << "Safetensors inventory was not stable or complete\n";
      return EXIT_FAILURE;
    }
    const auto& a = file.tensor("a");
    if (a.dtype != caffe::DType::kFloat32 || !a.shape.empty() ||
        a.data_offset != 0U || a.byte_size != 4U) {
      std::cerr << "Safetensors scalar descriptor is wrong\n";
      return EXIT_FAILURE;
    }
    const caffe::Blob scalar = file.load_cpu("a");
    if (*static_cast<const float*>(scalar.cpu_data()) != 2.5F) {
      std::cerr << "Safetensors scalar payload was not loaded\n";
      return EXIT_FAILURE;
    }
    const caffe::Blob bf16 = file.load_cpu("z");
    const auto* words = static_cast<const std::uint16_t*>(bf16.cpu_data());
    if (words[0] != 0x3f80U || words[1] != 0xc000U) {
      std::cerr << "Safetensors BF16 payload bits changed\n";
      return EXIT_FAILURE;
    }

    if (!rejects(temporary.path() / "duplicate.safetensors",
                 R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})",
                 {std::byte{0}}, "duplicate")) {
      std::cerr << "Duplicate tensor name was accepted\n";
      return EXIT_FAILURE;
    }
    if (!rejects(temporary.path() / "overlap.safetensors",
                 R"({"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}})",
                 {std::byte{0}, std::byte{1}, std::byte{2}}, "overlap")) {
      std::cerr << "Overlapping tensor data was accepted\n";
      return EXIT_FAILURE;
    }
    if (!rejects(temporary.path() / "hole.safetensors",
                 R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})",
                 {std::byte{0}, std::byte{1}}, "uncovered")) {
      std::cerr << "Uncovered payload bytes were accepted\n";
      return EXIT_FAILURE;
    }
    if (!rejects(temporary.path() / "wrong-size.safetensors",
                 R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}})",
                 {std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}},
                 "byte size")) {
      std::cerr << "Mismatched tensor byte size was accepted\n";
      return EXIT_FAILURE;
    }
    if (!rejects(temporary.path() / "unknown.safetensors",
                 R"({"a":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}})",
                 {std::byte{0}}, "unsupported dtype")) {
      std::cerr << "Unsupported dtype was accepted\n";
      return EXIT_FAILURE;
    }
    const std::filesystem::path fifo = temporary.path() / "weights.fifo";
    if (::mkfifo(fifo.c_str(), 0600) != 0) {
      throw std::runtime_error("mkfifo failed");
    }
    try {
      static_cast<void>(caffe::SafetensorsFile::open(fifo.string()));
      std::cerr << "FIFO was accepted as a safetensors file\n";
      return EXIT_FAILURE;
    } catch (const std::runtime_error& error) {
      if (std::string(error.what()).find("not a regular file") ==
          std::string::npos) {
        throw;
      }
    }
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
