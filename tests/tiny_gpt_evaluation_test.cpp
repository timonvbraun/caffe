#include "caffe/models/tiny_gpt.hpp"
#include "caffe/solver.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

float scalar(const caffe::Blob& blob) {
  caffe::Blob host =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, blob.shape());
  host.copy_from(blob);
  return *static_cast<const float*>(host.cpu_data());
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
      caffe::make_tiny_gpt_definition({8, 3, 4, 2, 8, 1});
  caffe::Solver solver(
      caffe::Net(model.net), context,
      caffe::initialize_tiny_gpt_parameters(model, context, 1729),
      {"loss", {0.01F, 0.9F, 0.999F, 1.0e-8F, 0.0F}, 1.0F});
  const std::vector<std::uint8_t> corpus{0, 1, 2, 3, 4, 5, 6, 7};
  const std::string corpus_id =
      "8a851ff82ee7048ad09ec3847f1ddf44944104d2cbd17ef4e3db22c6785a0d45";
  caffe::TinyGptByteBatcher expected_batches(corpus, corpus_id, 2, 3, 41);
  caffe::TinyGptByteBatcher evaluated_batches(corpus, corpus_id, 2, 3, 41);

  float expected = 0.0F;
  for (int batch = 0; batch < 3; ++batch) {
    expected += scalar(solver.evaluate(expected_batches.next(context)));
  }
  expected /= 3.0F;
  const caffe::SolverState before = solver.state();
  const float actual = caffe::evaluate_tiny_gpt_loss(
      solver, evaluated_batches, context, 3);
  const caffe::SolverState after = solver.state();

  if (!std::isfinite(actual) || std::fabs(actual - expected) > 1.0e-6F ||
      evaluated_batches.state().batches_emitted != 3 ||
      after.iteration != before.iteration ||
      after.accumulation_step != before.accumulation_step ||
      after.accumulated_gradients != before.accumulated_gradients ||
      after.parameters.at("token_embedding.weight").values !=
          before.parameters.at("token_embedding.weight").values) {
    std::cerr << "Tiny GPT evaluation did not average without training\n";
    return EXIT_FAILURE;
  }

  try {
    (void)caffe::evaluate_tiny_gpt_loss(
        solver, evaluated_batches, context, 0);
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }
  return EXIT_SUCCESS;
}
