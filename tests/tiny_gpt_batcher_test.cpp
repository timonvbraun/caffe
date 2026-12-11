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
  const std::string corpus_id(64, 'a');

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
    caffe::TinyGptByteBatcher too_short({1, 2, 3}, corpus_id, 1, 3, 1);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  try {
    caffe::TinyGptByteBatcher invalid_id(corpus, "not-a-sha256", 1, 3, 1);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  try {
    caffe::TinyGptByteBatcher mismatch(corpus, std::string(64, 'b'), 2, 3, 1);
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
