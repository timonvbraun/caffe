#include <iostream>
#include <stdexcept>
#include <cstring>
#include <optional>
#include "caffe/models/qwen3.hpp"
#include "../src/caffe/sha256.hpp"

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  if (argc == 3 && std::string(argv[1]) == "--sha256") {
    const auto size = std::stoull(argv[2]);
    std::cout << caffe::detail::sha256(size, [](std::uint64_t offset, std::uint8_t* data,
                                              std::size_t count) {
      if (count > 65536) throw std::runtime_error("unbounded hash read");
      for (std::size_t i = 0; i < count; ++i) data[i] = (offset + i) % 251;
    }) << '\n';
    return 0;
  }
  try {
    auto bundle = caffe::Qwen3Bundle::open(argv[1]);
    if (argc > 2) return 0;  // Open-only rejection tests do not run binding assertions.
    if (bundle.tensors().size() != 25) throw std::runtime_error("inventory size");
    for (const auto& info : bundle.tensors()) {
      auto blob = bundle.load_f32_cpu(info.name);
      if (info.dtype != caffe::DType::kBFloat16 || info.byte_size * 2 != blob.byte_size() ||
          blob.shape() != info.shape || blob.dtype() != caffe::DType::kFloat32 ||
          !blob.is_contiguous() || blob.device().type != caffe::DeviceType::kCpu)
        throw std::runtime_error("binding descriptor");
      auto copy = bundle;
      if (!blob.shares_storage_with(copy.load_f32_cpu(info.name)))
        throw std::runtime_error("repeat-load cache across owner copies");
      for (std::size_t i = 0; i < blob.element_count(); ++i) {
        std::uint32_t bits;
        std::memcpy(&bits, static_cast<const char*>(blob.cpu_data()) + 4 * i, 4);
        if (bits != (0x3f80U + i % 128) << 16) throw std::runtime_error("binding bits");
      }
    }
    bool unknown = false;
    try { bundle.load_f32_cpu("absent"); } catch (const std::out_of_range&) { unknown = true; }
    if (!unknown) throw std::runtime_error("unknown name accepted");
    std::optional<caffe::Blob> survivor;
    {
      auto owner = caffe::Qwen3Bundle::open(argv[1]);
      auto head = owner.load_f32_cpu("lm_head.weight");
      auto embed = owner.load_f32_cpu("model.embed_tokens.weight");
      auto again = owner.load_f32_cpu("lm_head.weight");
      if (!head.shares_storage_with(embed) || head.cpu_data() != embed.cpu_data() ||
          !head.shares_storage_with(again)) throw std::runtime_error("tied storage");
      static_cast<float*>(head.mutable_cpu_data())[0] = 42;
      survivor = embed;
    }
    if (static_cast<const float*>(survivor->cpu_data())[0] != 42)
      throw std::runtime_error("alias lifetime");
    std::cout << "inventory, exact bindings, cache, alias and lifetime passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return argc > 2 ? 10 : 1;
  }
}
