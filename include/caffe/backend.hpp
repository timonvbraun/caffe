#ifndef CAFFE_BACKEND_HPP_
#define CAFFE_BACKEND_HPP_

#include "caffe/blob.hpp"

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
