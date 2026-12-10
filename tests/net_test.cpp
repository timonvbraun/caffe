#include "caffe/net.hpp"

#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

int main() {
  auto backend = std::shared_ptr<caffe::Backend>(caffe::make_cpu_backend());
  caffe::ExecutionContext context(backend, {caffe::DeviceType::kCpu, 0});

  const caffe::NetDefinition definition{
      "sum", {"left", "right"},
      {{"sum_values", "Add", {"left", "right"}, {"total"}}}, {"total"}};
  const caffe::Net net(definition);

  caffe::Blob left = caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {3});
  caffe::Blob right = caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {3});
  auto* left_data = static_cast<float*>(left.mutable_cpu_data());
  auto* right_data = static_cast<float*>(right.mutable_cpu_data());
  left_data[0] = 1.0F;
  left_data[1] = 2.0F;
  left_data[2] = 3.0F;
  right_data[0] = 0.5F;
  right_data[1] = 1.5F;
  right_data[2] = -1.0F;

  std::map<std::string, caffe::Blob> outputs =
      net.forward(context, {{"left", left}, {"right", right}});
  if (outputs.size() != 1 || outputs.count("total") != 1) {
    return EXIT_FAILURE;
  }
  const caffe::Blob& total = outputs.at("total");
  if (total.shape() != std::vector<std::int64_t>({3}) ||
      total.device() != caffe::Device{caffe::DeviceType::kCpu, 0}) {
    return EXIT_FAILURE;
  }
  const auto* values = static_cast<const float*>(total.cpu_data());
  const float expected[] = {1.5F, 3.5F, 2.0F};
  for (int index = 0; index < 3; ++index) {
    if (values[index] != expected[index]) {
      return EXIT_FAILURE;
    }
  }

  try {
    (void)caffe::Net({"invalid", {"left"},
                      {{"sum", "Add", {"left", "missing"}, {"total"}}},
                      {"total"}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)caffe::Net({"invalid", {"value", "value"}, {}, {"value"}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)caffe::Net({"invalid", {"value"}, {}, {"missing"}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)caffe::Net({"invalid", {"value"}, {}, {"value", "value"}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)net.forward(context,
                      {{"left", left}, {"right", right}, {"extra", left}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  return EXIT_SUCCESS;
}
