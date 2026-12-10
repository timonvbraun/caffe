#ifndef CAFFE_BACKEND_HPP_
#define CAFFE_BACKEND_HPP_

#include "caffe/blob.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace caffe {

struct BackendCapabilities {
  std::string name;
  bool available = false;
  std::vector<Device> devices;
};

enum class ExecutionMode { kInference, kTraining };

struct KernelRequest {
  std::string operation;
  std::uint32_t version = 0;
  DType dtype = DType::kFloat32;
  std::vector<std::vector<std::int64_t>> input_shapes;
  std::vector<std::vector<std::int64_t>> output_shapes;
  Device device;
  ExecutionMode mode = ExecutionMode::kInference;
  bool deterministic = true;
  std::map<std::string, double, std::less<>> attributes;
};

class PreparedKernel {
 public:
  virtual ~PreparedKernel() = default;
  virtual std::uint64_t workspace_size() const = 0;
  virtual void execute(const std::vector<const Blob*>& inputs,
                       const std::vector<Blob*>& outputs,
                       void* workspace) = 0;
};

class Backend {
 public:
  virtual ~Backend() = default;

  virtual BackendCapabilities capabilities() const = 0;
  virtual void* allocate(Device device, std::uint64_t byte_size) = 0;
  virtual void deallocate(Device device, void* pointer) = 0;
  virtual void copy(void* destination, Device destination_device,
                    const void* source, Device source_device,
                    std::uint64_t byte_size) = 0;
  virtual void synchronize(Device device) = 0;
  virtual std::unique_ptr<PreparedKernel> prepare(
      const KernelRequest& request) = 0;
};

class BackendRegistry {
 public:
  void register_backend(std::unique_ptr<Backend> backend);

  Backend* find(std::string_view name);
  const Backend* find(std::string_view name) const;
  Backend& require(std::string_view name);
  const Backend& require(std::string_view name) const;
  std::vector<std::string> names() const;

 private:
  std::map<std::string, std::unique_ptr<Backend>, std::less<>> backends_;
};

std::unique_ptr<Backend> make_cpu_backend();
std::unique_ptr<Backend> make_cuda_backend();

}  // namespace caffe

#endif  // CAFFE_BACKEND_HPP_
