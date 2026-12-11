#include "caffe/solver.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

caffe::Blob make_f32(const std::shared_ptr<caffe::Backend>& backend,
                     caffe::Device device,
                     const std::vector<std::int64_t>& shape,
                     const std::vector<float>& values) {
  caffe::Blob host = caffe::Blob::allocate_cpu(caffe::DType::kFloat32, shape);
  if (host.element_count() != values.size()) {
    throw std::invalid_argument("test values do not match shape");
  }
  auto* data = static_cast<float*>(host.mutable_cpu_data());
  for (std::size_t index = 0; index < values.size(); ++index) {
    data[index] = values[index];
  }
  if (device.type == caffe::DeviceType::kCpu) {
    return host;
  }
  caffe::Blob result = caffe::Blob::allocate(
      backend, device, caffe::DType::kFloat32, shape);
  result.copy_from(host);
  return result;
}

caffe::Blob make_i64(const std::shared_ptr<caffe::Backend>& backend,
                     caffe::Device device,
                     const std::vector<std::int64_t>& shape,
                     const std::vector<std::int64_t>& values) {
  caffe::Blob host = caffe::Blob::allocate_cpu(caffe::DType::kInt64, shape);
  if (host.element_count() != values.size()) {
    throw std::invalid_argument("test values do not match shape");
  }
  auto* data = static_cast<std::int64_t*>(host.mutable_cpu_data());
  for (std::size_t index = 0; index < values.size(); ++index) {
    data[index] = values[index];
  }
  if (device.type == caffe::DeviceType::kCpu) {
    return host;
  }
  caffe::Blob result = caffe::Blob::allocate(
      backend, device, caffe::DType::kInt64, shape);
  result.copy_from(host);
  return result;
}

float scalar(const caffe::Blob& blob) {
  caffe::Blob host = caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {});
  host.copy_from(blob);
  return *static_cast<const float*>(host.cpu_data());
}

std::vector<float> values(const caffe::Blob& blob) {
  caffe::Blob host =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, blob.shape());
  host.copy_from(blob);
  const auto* data = static_cast<const float*>(host.cpu_data());
  return {data, data + host.element_count()};
}

bool changed(const std::vector<float>& before, const caffe::Blob& after) {
  const std::vector<float> current = values(after);
  if (before.size() != current.size()) {
    return false;
  }
  bool any_changed = false;
  for (std::size_t index = 0; index < before.size(); ++index) {
    if (!std::isfinite(current[index])) {
      return false;
    }
    any_changed = any_changed || before[index] != current[index];
  }
  return any_changed;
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

  const caffe::Net net({
      "tiny_transformer_block",
      {"tokens", "targets", "ln1_scale", "ln1_bias", "query_weight",
       "key_weight", "value_weight", "attention_weight", "ln2_scale",
       "ln2_bias", "up_weight", "up_bias", "down_weight", "down_bias",
       "head_weight", "head_bias"},
      {{"ln1", "LayerNorm", {"tokens", "ln1_scale", "ln1_bias"},
        {"normalized1"}, {{"epsilon", 1.0e-5F}}},
       {"query", "Linear", {"normalized1", "query_weight"},
        {"query_projection"}},
       {"key", "Linear", {"normalized1", "key_weight"},
        {"key_projection"}},
       {"value", "Linear", {"normalized1", "value_weight"},
        {"value_projection"}},
       {"split_query", "SplitHeads", {"query_projection"}, {"query_heads"},
        {{"heads", 1.0F}}},
       {"split_key", "SplitHeads", {"key_projection"}, {"key_heads"},
        {{"heads", 1.0F}}},
       {"split_value", "SplitHeads", {"value_projection"}, {"value_heads"},
        {{"heads", 1.0F}}},
       {"attention", "CausalSelfAttention",
        {"query_heads", "key_heads", "value_heads"}, {"attended"}},
       {"merge", "MergeHeads", {"attended"}, {"merged"}},
       {"attention_output", "Linear", {"merged", "attention_weight"},
        {"attention_projection"}},
       {"attention_residual", "Add", {"tokens", "attention_projection"},
        {"attention_result"}},
       {"ln2", "LayerNorm", {"attention_result", "ln2_scale", "ln2_bias"},
        {"normalized2"}, {{"epsilon", 1.0e-5F}}},
       {"up", "Linear", {"normalized2", "up_weight", "up_bias"},
        {"expanded"}},
       {"activation", "GELU", {"expanded"}, {"activated"}},
       {"down", "Linear", {"activated", "down_weight", "down_bias"},
        {"contracted"}},
       {"mlp_residual", "Add", {"attention_result", "contracted"},
        {"block_output"}},
       {"head", "Linear", {"block_output", "head_weight", "head_bias"},
        {"logits"}},
       {"loss", "CrossEntropyLoss", {"logits", "targets"}, {"loss"}}},
      {"loss"}});

  std::map<std::string, caffe::Blob> parameters{
      {"ln1_scale", make_f32(backend, device, {2}, {1.0F, 0.9F})},
      {"ln1_bias", make_f32(backend, device, {2}, {0.01F, -0.02F})},
      {"query_weight", make_f32(backend, device, {2, 2},
                                {0.2F, -0.1F, 0.05F, 0.3F})},
      {"key_weight", make_f32(backend, device, {2, 2},
                              {-0.15F, 0.25F, 0.35F, 0.1F})},
      {"value_weight", make_f32(backend, device, {2, 2},
                                {0.4F, -0.2F, 0.15F, 0.3F})},
      {"attention_weight", make_f32(backend, device, {2, 2},
                                    {0.3F, 0.1F, -0.25F, 0.2F})},
      {"ln2_scale", make_f32(backend, device, {2}, {0.8F, 1.1F})},
      {"ln2_bias", make_f32(backend, device, {2}, {-0.03F, 0.02F})},
      {"up_weight", make_f32(backend, device, {4, 2},
                             {0.2F, -0.1F, -0.3F, 0.4F,
                              0.15F, 0.25F, -0.2F, -0.35F})},
      {"up_bias", make_f32(backend, device, {4},
                           {0.01F, -0.02F, 0.03F, -0.01F})},
      {"down_weight", make_f32(backend, device, {2, 4},
                               {0.25F, -0.15F, 0.1F, 0.2F,
                                -0.2F, 0.3F, 0.15F, -0.1F})},
      {"down_bias", make_f32(backend, device, {2}, {0.02F, -0.01F})},
      {"head_weight", make_f32(backend, device, {3, 2},
                               {0.1F, -0.2F, 0.25F, 0.15F, -0.3F, 0.2F})},
      {"head_bias", make_f32(backend, device, {3}, {0.0F, 0.01F, -0.01F})}};

  std::map<std::string, std::vector<float>> initial_parameters;
  for (const auto& parameter : parameters) {
    initial_parameters.emplace(parameter.first, values(parameter.second));
  }

  caffe::Solver solver(
      net, context, parameters,
      {"loss", {0.02F, 0.9F, 0.999F, 1.0e-8F, 0.0F}, 1.0F});
  const std::map<std::string, caffe::Blob> batch{
      {"tokens", make_f32(backend, device, {1, 3, 2},
                          {0.4F, -0.7F, -0.2F, 0.6F, 0.8F, 0.1F})},
      {"targets", make_i64(backend, device, {1, 3}, {0, 1, 2})}};

  const float initial_loss = scalar(solver.step(batch));
  float final_loss = initial_loss;
  for (int iteration = 1; iteration < 80; ++iteration) {
    final_loss = scalar(solver.step(batch));
  }
  std::cout << "device=" << (use_cuda ? "cuda" : "cpu")
            << " initial_loss=" << initial_loss
            << " final_loss=" << final_loss << '\n';
  if (!std::isfinite(initial_loss) || !std::isfinite(final_loss) ||
      std::fabs(initial_loss - 1.12111F) > 1.0e-4F || final_loss >= 0.01F ||
      solver.iteration() != 80) {
    return EXIT_FAILURE;
  }
  for (const auto& parameter : initial_parameters) {
    if (!changed(parameter.second, solver.parameter(parameter.first))) {
      return EXIT_FAILURE;
    }
  }

  return EXIT_SUCCESS;
}
