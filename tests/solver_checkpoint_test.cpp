#include "caffe/solver.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

caffe::Blob make_blob(const std::shared_ptr<caffe::Backend>& backend,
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

float scalar(const caffe::Blob& blob) {
  caffe::Blob host =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, blob.shape());
  host.copy_from(blob);
  return *static_cast<const float*>(host.cpu_data());
}

caffe::Net make_net() {
  return caffe::Net(
      {"checkpoint_regression",
       {"x", "weight", "target"},
       {{"project", "Linear", {"x", "weight"}, {"prediction"}},
        {"loss", "MeanSquaredError", {"prediction", "target"}, {"loss"}}},
       {"loss"}});
}

void write_u64(std::fstream& file, std::streamoff offset,
               std::uint64_t value) {
  unsigned char encoded[8]{};
  for (std::size_t index = 0; index < 8; ++index) {
    encoded[index] = static_cast<unsigned char>(value >> (index * 8U));
  }
  file.seekp(offset);
  file.write(reinterpret_cast<const char*>(encoded), sizeof(encoded));
}

bool contains(std::string_view text, std::string_view expected) {
  return text.find(expected) != std::string_view::npos;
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
  const caffe::SolverOptions options{
      "loss", {0.1F, 0.9F, 0.999F, 1.0e-8F, 0.0F}, 1.0F};
  const std::map<std::string, caffe::Blob> batch{
      {"x", make_blob(backend, device, {4, 1}, {-2.0F, -1.0F, 1.0F, 2.0F})},
      {"target",
       make_blob(backend, device, {4, 1}, {-6.0F, -3.0F, 3.0F, 6.0F})}};

  caffe::Solver uninterrupted(make_net(), context,
                              {{"weight", make_blob(backend, device, {1, 1},
                                                     {0.0F})}},
                              options);
  for (int iteration = 0; iteration < 5; ++iteration) {
    (void)uninterrupted.step(batch);
  }

  const std::filesystem::path directory =
      std::filesystem::temp_directory_path() /
      (use_cuda ? "caffe_solver_checkpoint_cuda" :
                  "caffe_solver_checkpoint_cpu");
  std::filesystem::remove_all(directory);
  std::filesystem::create_directories(directory);
  const std::filesystem::path checkpoint = directory / "solver.ckpt";
  uninterrupted.save_checkpoint(checkpoint.string());
  if (!std::filesystem::is_regular_file(checkpoint) ||
      std::filesystem::exists(checkpoint.string() + ".tmp")) {
    return EXIT_FAILURE;
  }

  // Saving again must atomically replace the destination. A predictable
  // legacy temporary pathname must neither be followed nor removed.
  const std::filesystem::path sentinel = directory / "sentinel";
  const std::filesystem::path legacy_temporary = checkpoint.string() + ".tmp";
  {
    std::ofstream output(sentinel);
    output << "do not overwrite";
  }
  std::filesystem::create_symlink(sentinel, legacy_temporary);
  uninterrupted.save_checkpoint(checkpoint.string());
  std::ifstream sentinel_input(sentinel);
  std::string sentinel_contents;
  std::getline(sentinel_input, sentinel_contents);
  if (!std::filesystem::is_symlink(legacy_temporary) ||
      sentinel_contents != "do not overwrite") {
    return EXIT_FAILURE;
  }

  // Concurrent writers need independent exclusive temporary files. The
  // resulting destination must always be one complete checkpoint.
  std::vector<std::string> save_errors(4);
  std::vector<std::thread> saves;
  for (std::size_t index = 0; index < save_errors.size(); ++index) {
    saves.emplace_back([&, index] {
      try {
        uninterrupted.save_checkpoint(checkpoint.string());
      } catch (const std::exception& error) {
        save_errors[index] = error.what();
      }
    });
  }
  for (std::thread& save : saves) {
    save.join();
  }
  for (const std::string& error : save_errors) {
    if (!error.empty()) {
      return EXIT_FAILURE;
    }
  }

  caffe::Blob resumed_storage =
      make_blob(backend, device, {1, 1}, {99.0F});
  caffe::Solver resumed(make_net(), context, {{"weight", resumed_storage}},
                        options);
  resumed.load_checkpoint(checkpoint.string());
  if (resumed.iteration() != 5 ||
      scalar(resumed.parameter("weight")) !=
          scalar(uninterrupted.parameter("weight")) ||
      !resumed.parameter("weight").shares_storage_with(resumed_storage)) {
    return EXIT_FAILURE;
  }

  const float uninterrupted_loss = scalar(uninterrupted.step(batch));
  const float resumed_loss = scalar(resumed.step(batch));
  if (resumed_loss != uninterrupted_loss || resumed.iteration() != 6 ||
      scalar(resumed.parameter("weight")) !=
          scalar(uninterrupted.parameter("weight"))) {
    return EXIT_FAILURE;
  }

  const std::filesystem::path malformed = directory / "malformed.ckpt";
  {
    std::ofstream output(malformed, std::ios::binary | std::ios::trunc);
    output << "not a solver checkpoint";
  }
  caffe::Blob untouched_storage =
      make_blob(backend, device, {1, 1}, {42.0F});
  caffe::Solver untouched(make_net(), context, {{"weight", untouched_storage}},
                          options);
  try {
    untouched.load_checkpoint(malformed.string());
    return EXIT_FAILURE;
  } catch (const std::runtime_error&) {
  }
  if (untouched.iteration() != 0 ||
      scalar(untouched.parameter("weight")) != 42.0F) {
    return EXIT_FAILURE;
  }

  // A negative dimension is syntactically complete but semantically invalid.
  // Rejection must happen before any Solver mutation.
  const std::filesystem::path negative_shape = directory / "negative.ckpt";
  std::filesystem::copy_file(checkpoint, negative_shape);
  {
    std::fstream file(negative_shape,
                      std::ios::binary | std::ios::in | std::ios::out);
    // Header(41), parameter count(8), name size(8), "weight"(6), rank(8).
    write_u64(file, 71, std::numeric_limits<std::uint64_t>::max());
  }
  try {
    untouched.load_checkpoint(negative_shape.string());
    return EXIT_FAILURE;
  } catch (const std::runtime_error&) {
  } catch (const std::invalid_argument&) {
  }
  if (untouched.iteration() != 0 ||
      scalar(untouched.parameter("weight")) != 42.0F) {
    return EXIT_FAILURE;
  }

  const std::filesystem::path inconsistent_shape =
      directory / "inconsistent_shape.ckpt";
  std::filesystem::copy_file(checkpoint, inconsistent_shape);
  {
    std::fstream file(inconsistent_shape,
                      std::ios::binary | std::ios::in | std::ios::out);
    write_u64(file, 87, 2);
  }
  try {
    untouched.load_checkpoint(inconsistent_shape.string());
    return EXIT_FAILURE;
  } catch (const std::runtime_error&) {
  }
  if (untouched.iteration() != 0 ||
      scalar(untouched.parameter("weight")) != 42.0F) {
    return EXIT_FAILURE;
  }

  const std::filesystem::path oversized_tensor =
      directory / "oversized_tensor.ckpt";
  std::filesystem::copy_file(checkpoint, oversized_tensor);
  {
    std::fstream file(oversized_tensor,
                      std::ios::binary | std::ios::in | std::ios::out);
    // The parameter value count follows its two-dimensional shape.
    write_u64(file, 87, (1ULL << 27U) + 1ULL);
  }
  try {
    untouched.load_checkpoint(oversized_tensor.string());
    return EXIT_FAILURE;
  } catch (const std::runtime_error& error) {
    if (!contains(error.what(), "tensor size")) {
      return EXIT_FAILURE;
    }
  }
  if (untouched.iteration() != 0 ||
      scalar(untouched.parameter("weight")) != 42.0F) {
    return EXIT_FAILURE;
  }

  // Resource limits must be explicit rather than relying on truncation or
  // allocator failure. Sparse files keep these regressions inexpensive.
  const std::filesystem::path oversized = directory / "oversized.ckpt";
  std::filesystem::copy_file(checkpoint, oversized);
  std::filesystem::resize_file(oversized, 1024ULL * 1024ULL * 1024ULL + 1ULL);
  try {
    untouched.load_checkpoint(oversized.string());
    return EXIT_FAILURE;
  } catch (const std::runtime_error& error) {
    if (!contains(error.what(), "file size")) {
      return EXIT_FAILURE;
    }
  }

  const std::filesystem::path too_many_parameters =
      directory / "too_many_parameters.ckpt";
  std::filesystem::copy_file(checkpoint, too_many_parameters);
  {
    std::fstream file(too_many_parameters,
                      std::ios::binary | std::ios::in | std::ios::out);
    write_u64(file, 41, (1ULL << 16U) + 1ULL);
  }
  std::filesystem::resize_file(too_many_parameters, 16ULL * 1024ULL * 1024ULL);
  try {
    untouched.load_checkpoint(too_many_parameters.string());
    return EXIT_FAILURE;
  } catch (const std::runtime_error& error) {
    if (!contains(error.what(), "parameter count")) {
      return EXIT_FAILURE;
    }
  }

  {
    std::ofstream output(checkpoint, std::ios::binary | std::ios::app);
    output.put('\0');
  }
  caffe::Solver trailing(make_net(), context,
                         {{"weight", make_blob(backend, device, {1, 1},
                                                {17.0F})}},
                         options);
  try {
    trailing.load_checkpoint(checkpoint.string());
    return EXIT_FAILURE;
  } catch (const std::runtime_error&) {
  }
  if (trailing.iteration() != 0 ||
      scalar(trailing.parameter("weight")) != 17.0F) {
    return EXIT_FAILURE;
  }

  std::filesystem::remove_all(directory);
  return EXIT_SUCCESS;
}
