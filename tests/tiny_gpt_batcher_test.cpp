#include "caffe/models/tiny_gpt.hpp"

#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<std::int64_t> values(const caffe::Blob& blob) {
  caffe::Blob host = caffe::Blob::allocate_cpu(caffe::DType::kInt64, blob.shape());
  host.copy_from(blob);
  const auto* data = static_cast<const std::int64_t*>(host.cpu_data());
  return {data, data + host.element_count()};
}

}  // namespace

int main(int argc, char** argv) {
  const bool use_cuda = argc == 2 && std::string(argv[1]) == "--cuda";
  if (argc > 2 || (argc == 2 && !use_cuda)) {
    return EXIT_FAILURE;
  }
  auto backend = std::shared_ptr<caffe::Backend>(
      use_cuda ? caffe::make_cuda_backend() : caffe::make_cpu_backend());
  const caffe::Device device{use_cuda ? caffe::DeviceType::kCuda
                                      : caffe::DeviceType::kCpu,
                             0};
  const caffe::ExecutionContext context(backend, device);
  const std::vector<std::uint8_t> corpus{10, 11, 12, 13, 14, 15, 16, 17};
  const std::string corpus_id =
      "5b7d294f9aad6850368d978da69622874053873110aa4d8c69d572422fb31e82";

  const caffe::TinyGptCorpusSplit split =
      caffe::split_tiny_gpt_corpus(corpus);
  if (split.training.bytes !=
          std::vector<std::uint8_t>({10, 11, 12, 13, 14, 15, 16}) ||
      split.validation.bytes != std::vector<std::uint8_t>({17}) ||
      split.training.corpus_id !=
          "bab54b33ed64711b3ae523f6d718551f7f599cbca0b88e937f24c857e04b5995" ||
      split.validation.corpus_id !=
          "4a64a107f0cb32536e5bce6c98c393db21cca7f4ea187ba8c4dca8b51d4ea80a") {
    return EXIT_FAILURE;
  }
  try {
    (void)caffe::split_tiny_gpt_corpus({1});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  caffe::TinyGptByteBatcher first(corpus, corpus_id, 2, 3, 1729);
  caffe::TinyGptByteBatcher same(corpus, corpus_id, 2, 3, 1729);
  const auto first_batch = first.next(context);
  const auto same_batch = same.next(context);
  if (first_batch.size() != 3 || first_batch.count("tokens") != 1 ||
      first_batch.count("positions") != 1 || first_batch.count("targets") != 1 ||
      first_batch.at("tokens").shape() != std::vector<std::int64_t>({2, 3}) ||
      first_batch.at("tokens").device() != device ||
      values(first_batch.at("tokens")) !=
          std::vector<std::int64_t>({11, 12, 13, 12, 13, 14}) ||
      values(first_batch.at("tokens")) != values(same_batch.at("tokens")) ||
      values(first_batch.at("targets")) !=
          std::vector<std::int64_t>({12, 13, 14, 13, 14, 15}) ||
      values(first_batch.at("targets")) != values(same_batch.at("targets")) ||
      values(first_batch.at("positions")) !=
          std::vector<std::int64_t>({0, 1, 2, 0, 1, 2})) {
    return EXIT_FAILURE;
  }
  const auto tokens = values(first_batch.at("tokens"));
  const auto targets = values(first_batch.at("targets"));
  for (std::size_t row = 0; row < 2; ++row) {
    for (std::size_t column = 0; column < 3; ++column) {
      if (targets[row * 3 + column] != tokens[row * 3 + column] + 1) {
        return EXIT_FAILURE;
      }
    }
  }

  const caffe::TinyGptByteBatcherState midpoint = first.state();
  const auto uninterrupted_next = first.next(context);
  caffe::TinyGptByteBatcher resumed(corpus, corpus_id, 2, 3, 999);
  resumed.load_state(midpoint);
  const auto resumed_next = resumed.next(context);
  if (values(uninterrupted_next.at("tokens")) !=
          values(resumed_next.at("tokens")) ||
      first.state().batches_emitted != 2 ||
      resumed.state().batches_emitted != 2 ||
      first.state().random_state != resumed.state().random_state) {
    return EXIT_FAILURE;
  }

  try {
    caffe::TinyGptByteBatcher too_short(
        {1, 2, 3},
        "039058c6f2c0cb492c533b0a4d14ef77cc0f78abccced5287d84a1a2011cfb81",
        1, 3, 1);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  try {
    caffe::TinyGptByteBatcher invalid_id(corpus, "not-a-sha256", 1, 3, 1);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  const std::vector<std::pair<std::size_t, std::string>> boundary_hashes{
      {55, "463eb28e72f82e0a96c0a4cc53690c571281131f672aa229e0d45ae59b598b59"},
      {56, "da2ae4d6b36748f2a318f23e7ab1dfdf45acdc9d049bd80e59de82a60895f562"},
      {64, "fdeab9acf3710362bd2658cdc9a29e8f9c757fcf9811603a8c447cd1d9151108"},
      {65, "4bfd2c8b6f1eec7a2afeb48b934ee4b2694182027e6d0fc075074f2fabb31781"}};
  for (const auto& expected : boundary_hashes) {
    std::vector<std::uint8_t> boundary(expected.first);
    for (std::size_t index = 0; index < boundary.size(); ++index) {
      boundary[index] = static_cast<std::uint8_t>(index);
    }
    caffe::TinyGptByteBatcher verified(std::move(boundary), expected.second, 1,
                                       1, 1);
  }
  try {
    caffe::TinyGptByteBatcher wrong_corpus(
        corpus, std::string(64, 'a'), 1, 3, 1);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  const std::vector<std::uint8_t> other_corpus{10, 11, 12, 13,
                                                14, 15, 16, 18};
  const std::string other_corpus_id =
      "7287b5ea5a6785eeefa13f060ef761d0064e2cb4e8df2a37a29d44e310ffb9c2";
  try {
    caffe::TinyGptByteBatcher mismatch(other_corpus, other_corpus_id, 2, 3, 1);
    mismatch.load_state(midpoint);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  caffe::TinyGptByteBatcherState malformed = midpoint;
  malformed.batch_size = 0;
  try {
    resumed.load_state(malformed);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  return EXIT_SUCCESS;
}
