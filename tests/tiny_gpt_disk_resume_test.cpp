#include "caffe/models/tiny_gpt.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {
std::vector<std::int64_t> values(const caffe::Blob& blob) {
  caffe::Blob host = caffe::Blob::allocate_cpu(caffe::DType::kInt64, blob.shape());
  host.copy_from(blob);
  const auto* data = static_cast<const std::int64_t*>(host.cpu_data());
  return {data, data + host.element_count()};
}

float scalar(const caffe::Blob& blob) {
  caffe::Blob host = caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {});
  host.copy_from(blob);
  return *static_cast<const float*>(host.cpu_data());
}
}  // namespace

int main(int argc, char** argv) {
  const bool use_cuda = argc == 2 && std::string(argv[1]) == "--cuda";
  if (argc > 2 || (argc == 2 && !use_cuda)) return EXIT_FAILURE;
  auto backend = std::shared_ptr<caffe::Backend>(
      use_cuda ? caffe::make_cuda_backend() : caffe::make_cpu_backend());
  const caffe::Device device{use_cuda ? caffe::DeviceType::kCuda
                                      : caffe::DeviceType::kCpu,
                             0};
  const caffe::ExecutionContext context(backend, device);
  const auto model = caffe::make_tiny_gpt_definition({32, 3, 4, 2, 8, 1});
  const caffe::SolverOptions options{
      "loss", {0.01F, 0.9F, 0.999F, 1.0e-8F, 0.0F}, 1.0F};
  const std::vector<std::uint8_t> corpus{10, 11, 12, 13, 14, 15, 16, 17};
  const std::string corpus_id =
      "5b7d294f9aad6850368d978da69622874053873110aa4d8c69d572422fb31e82";
  const auto path = std::filesystem::temp_directory_path() /
                    (use_cuda ? "caffe_tiny_gpt_cuda" : "caffe_tiny_gpt_cpu");

  caffe::Solver original(
      caffe::Net(model.net), context,
      caffe::initialize_tiny_gpt_parameters(model, context, 1729), options);
  caffe::TinyGptByteBatcher original_batcher(corpus, corpus_id, 1, 3, 1729);
  original.step(original_batcher.next(context));
  caffe::save_tiny_gpt_checkpoint(original, original_batcher, path.string());
  const auto expected_batch = original_batcher.next(context);
  const float expected_loss = scalar(original.step(expected_batch));

  caffe::Solver resumed(
      caffe::Net(model.net), context,
      caffe::initialize_tiny_gpt_parameters(model, context, 999), options);
  caffe::TinyGptByteBatcher resumed_batcher(corpus, corpus_id, 1, 3, 999);
  caffe::load_tiny_gpt_checkpoint(resumed, resumed_batcher, path.string());
  const auto actual_batch = resumed_batcher.next(context);
  const float actual_loss = scalar(resumed.step(actual_batch));
  if (expected_loss != actual_loss ||
      values(expected_batch.at("tokens")) != values(actual_batch.at("tokens")) ||
      original.iteration() != resumed.iteration()) {
    return EXIT_FAILURE;
  }

  std::string generation;
  {
    std::ifstream manifest(path, std::ios::binary);
    std::string magic;
    std::getline(manifest, magic);
    std::getline(manifest, generation);
  }
  {
    std::ofstream oversized(path, std::ios::binary | std::ios::trunc);
    oversized << std::string(4097, 'x');
  }
  bool rejected_oversized = false;
  try {
    caffe::load_tiny_gpt_checkpoint(resumed, resumed_batcher, path.string());
  } catch (const std::runtime_error& error) {
    rejected_oversized =
        std::string(error.what()) ==
        "Tiny GPT checkpoint metadata exceeds its size limit";
  }
  if (!rejected_oversized || resumed.iteration() != original.iteration()) {
    return EXIT_FAILURE;
  }

  std::filesystem::remove(path);
  std::filesystem::remove(path.string() + ".solver." + generation);
  return EXIT_SUCCESS;
}
