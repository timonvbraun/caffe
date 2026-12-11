#include "caffe/models/tiny_gpt.hpp"
#include "caffe/solver.hpp"

#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<float> f32_values(const caffe::Blob& blob) {
  caffe::Blob host = caffe::Blob::allocate_cpu(caffe::DType::kFloat32, blob.shape());
  host.copy_from(blob);
  const auto* data = static_cast<const float*>(host.cpu_data());
  return {data, data + host.element_count()};
}

std::vector<std::int64_t> i64_values(const caffe::Blob& blob) {
  caffe::Blob host = caffe::Blob::allocate_cpu(caffe::DType::kInt64, blob.shape());
  host.copy_from(blob);
  const auto* data = static_cast<const std::int64_t*>(host.cpu_data());
  return {data, data + host.element_count()};
}

bool same_batch(const std::map<std::string, caffe::Blob>& left,
                const std::map<std::string, caffe::Blob>& right) {
  return i64_values(left.at("tokens")) == i64_values(right.at("tokens")) &&
         i64_values(left.at("positions")) == i64_values(right.at("positions")) &&
         i64_values(left.at("targets")) == i64_values(right.at("targets"));
}

bool same_solver_state(const caffe::SolverState& left,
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
        entry.second.values != found->second.values ||
        entry.second.optimizer.step_count != found->second.optimizer.step_count ||
        entry.second.optimizer.first_moment !=
            found->second.optimizer.first_moment ||
        entry.second.optimizer.second_moment !=
            found->second.optimizer.second_moment) {
      return false;
    }
  }
  return true;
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
  const caffe::TinyGptDefinition model =
      caffe::make_tiny_gpt_definition({32, 3, 4, 2, 8, 1});
  const caffe::SolverOptions options{
      "loss", {0.01F, 0.9F, 0.999F, 1.0e-8F, 0.0F}, 1.0F, std::nullopt, 2};
  const std::vector<std::uint8_t> corpus{10, 11, 12, 13, 14, 15, 16, 17};
  const std::string corpus_id =
      "5b7d294f9aad6850368d978da69622874053873110aa4d8c69d572422fb31e82";

  caffe::Solver uninterrupted(
      caffe::Net(model.net), context,
      caffe::initialize_tiny_gpt_parameters(model, context, 1729), options);
  caffe::TinyGptByteBatcher uninterrupted_batcher(corpus, corpus_id, 1, 3,
                                                   1729);
  uninterrupted.step(uninterrupted_batcher.next(context));
  const caffe::TinyGptTrainingState checkpoint =
      caffe::capture_tiny_gpt_training_state(uninterrupted,
                                             uninterrupted_batcher);
  const auto expected_batch = uninterrupted_batcher.next(context);
  const std::vector<float> expected_loss =
      f32_values(uninterrupted.step(expected_batch));
  uninterrupted.step(uninterrupted_batcher.next(context));

  caffe::Solver resumed(
      caffe::Net(model.net), context,
      caffe::initialize_tiny_gpt_parameters(model, context, 999), options);
  caffe::TinyGptByteBatcher resumed_batcher(corpus, corpus_id, 1, 3, 999);
  caffe::restore_tiny_gpt_training_state(resumed, resumed_batcher, checkpoint);
  const auto resumed_batch = resumed_batcher.next(context);
  const std::vector<float> resumed_loss = f32_values(resumed.step(resumed_batch));
  resumed.step(resumed_batcher.next(context));

  if (!same_batch(expected_batch, resumed_batch) ||
      expected_loss != resumed_loss ||
      !same_solver_state(uninterrupted.state(), resumed.state()) ||
      uninterrupted_batcher.state().random_state !=
          resumed_batcher.state().random_state ||
      uninterrupted_batcher.state().batches_emitted !=
          resumed_batcher.state().batches_emitted) {
    return EXIT_FAILURE;
  }

  caffe::TinyGptTrainingState incompatible = checkpoint;
  incompatible.batcher.corpus_id = std::string(64, 'a');
  const caffe::SolverState before_solver = resumed.state();
  const caffe::TinyGptByteBatcherState before_batcher = resumed_batcher.state();
  try {
    caffe::restore_tiny_gpt_training_state(resumed, resumed_batcher,
                                           incompatible);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  const caffe::TinyGptByteBatcherState after_batcher = resumed_batcher.state();
  if (!same_solver_state(before_solver, resumed.state()) ||
      before_batcher.corpus_id != after_batcher.corpus_id ||
      before_batcher.random_state != after_batcher.random_state ||
      before_batcher.batches_emitted != after_batcher.batches_emitted) {
    return EXIT_FAILURE;
  }

  incompatible = checkpoint;
  incompatible.solver.parameters.begin()->second.values.pop_back();
  caffe::Solver invalid_solver_target(
      caffe::Net(model.net), context,
      caffe::initialize_tiny_gpt_parameters(model, context, 314), options);
  caffe::TinyGptByteBatcher invalid_batcher_target(corpus, corpus_id, 1, 3,
                                                   314);
  const caffe::SolverState before_invalid_solver = invalid_solver_target.state();
  const caffe::TinyGptByteBatcherState before_invalid_batcher =
      invalid_batcher_target.state();
  try {
    caffe::restore_tiny_gpt_training_state(
        invalid_solver_target, invalid_batcher_target, incompatible);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  const caffe::TinyGptByteBatcherState after_invalid_batcher =
      invalid_batcher_target.state();
  if (!same_solver_state(before_invalid_solver, invalid_solver_target.state()) ||
      before_invalid_batcher.random_state !=
          after_invalid_batcher.random_state ||
      before_invalid_batcher.batches_emitted !=
          after_invalid_batcher.batches_emitted) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
