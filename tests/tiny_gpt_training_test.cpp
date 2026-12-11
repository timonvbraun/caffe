#include "caffe/models/tiny_gpt.hpp"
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
  caffe::Blob result =
      caffe::Blob::allocate(backend, device, caffe::DType::kFloat32, shape);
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
  caffe::Blob result =
      caffe::Blob::allocate(backend, device, caffe::DType::kInt64, shape);
  result.copy_from(host);
  return result;
}

std::vector<float> values(const caffe::Blob& blob) {
  caffe::Blob host =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, blob.shape());
  host.copy_from(blob);
  const auto* data = static_cast<const float*>(host.cpu_data());
  return {data, data + host.element_count()};
}

float scalar(const caffe::Blob& blob) { return values(blob).at(0); }

bool changed(const std::vector<float>& before, const caffe::Blob& after) {
  const std::vector<float> current = values(after);
  if (before.size() != current.size()) {
    return false;
  }
  bool any_changed = false;
  for (std::size_t index = 0; index < current.size(); ++index) {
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

  const caffe::TinyGptDefinition model = caffe::make_tiny_gpt_definition(
      {4, 3, 4, 2, 8, 6});
  int token_embeddings = 0;
  int position_embeddings = 0;
  int decoder_attention_layers = 0;
  int tied_heads = 0;
  for (const caffe::LayerDefinition& layer : model.net.layers) {
    token_embeddings +=
        layer.type == "Embedding" && layer.bottom.at(1) == "token_embedding.weight";
    position_embeddings += layer.type == "Embedding" &&
                           layer.bottom.at(1) == "position_embedding.weight";
    decoder_attention_layers += layer.type == "CausalSelfAttention";
    tied_heads += layer.type == "Linear" && layer.name == "lm_head" &&
                  layer.bottom.at(1) == "token_embedding.weight";
  }
  if (token_embeddings != 1 || position_embeddings != 1 ||
      decoder_attention_layers != 6 || tied_heads != 1 ||
      model.parameter_shapes.count("lm_head.weight") != 0 ||
      model.parameter_shapes.at("token_embedding.weight") !=
          std::vector<std::int64_t>({4, 4})) {
    std::cerr << "tiny GPT graph does not preserve the requested topology\n";
    return EXIT_FAILURE;
  }

  auto backend = std::shared_ptr<caffe::Backend>(
      use_cuda ? caffe::make_cuda_backend() : caffe::make_cpu_backend());
  const caffe::Device device{use_cuda ? caffe::DeviceType::kCuda
                                      : caffe::DeviceType::kCpu,
                             0};
  const caffe::ExecutionContext context(backend, device);

  std::map<std::string, caffe::Blob> parameters;
  std::size_t parameter_index = 0;
  for (const auto& parameter : model.parameter_shapes) {
    caffe::Blob metadata(caffe::DType::kFloat32, parameter.second);
    std::vector<float> initialized(
        static_cast<std::size_t>(metadata.element_count()));
    const bool scale = parameter.first.find(".scale") != std::string::npos;
    for (std::size_t index = 0; index < initialized.size(); ++index) {
      initialized[index] = scale
                               ? 1.0F + 0.01F * static_cast<float>(index + 1)
                               : 0.03F * std::sin(static_cast<float>(
                                     1 + parameter_index * 17 + index * 7));
    }
    parameters.emplace(parameter.first,
                       make_f32(backend, device, parameter.second, initialized));
    ++parameter_index;
  }
  std::map<std::string, std::vector<float>> initial_parameters;
  for (const auto& parameter : parameters) {
    initial_parameters.emplace(parameter.first, values(parameter.second));
  }

  caffe::Solver solver(caffe::Net(model.net), context, std::move(parameters),
                       {"loss", {0.01F, 0.9F, 0.999F, 1.0e-8F, 0.0F}, 1.0F});
  const std::map<std::string, caffe::Blob> batch{
      {"tokens", make_i64(backend, device, {1, 3}, {0, 1, 2})},
      {"positions", make_i64(backend, device, {1, 3}, {0, 1, 2})},
      {"targets", make_i64(backend, device, {1, 3}, {1, 2, 3})}};

  const float initial_loss = scalar(solver.step(batch));
  float final_loss = initial_loss;
  for (int iteration = 1; iteration < 600; ++iteration) {
    final_loss = scalar(solver.step(batch));
  }
  std::cout << "device=" << (use_cuda ? "cuda" : "cpu")
            << " initial_loss=" << initial_loss
            << " final_loss=" << final_loss << '\n';
  if (!std::isfinite(initial_loss) || !std::isfinite(final_loss) ||
      final_loss >= 0.1F || solver.iteration() != 600) {
    return EXIT_FAILURE;
  }
  for (const auto& parameter : initial_parameters) {
    if (!changed(parameter.second, solver.parameter(parameter.first))) {
      std::cerr << "parameter did not update: " << parameter.first << '\n';
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}
