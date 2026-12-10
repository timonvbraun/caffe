#include "caffe/net.hpp"

#include <cmath>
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

  const caffe::Net linear_net(
      {"projection", {"input", "weight"},
       {{"project", "Linear", {"input", "weight"}, {"output"}}},
       {"output"}});
  caffe::Blob input =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {2, 3});
  caffe::Blob weight =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {2, 3});
  auto* input_data = static_cast<float*>(input.mutable_cpu_data());
  auto* weight_data = static_cast<float*>(weight.mutable_cpu_data());
  const float input_values[] = {1.0F, 2.0F, 3.0F, -1.0F, 0.5F, 2.0F};
  const float weight_values[] = {2.0F, 0.0F, -1.0F, 1.0F, 3.0F, 2.0F};
  for (int index = 0; index < 6; ++index) {
    input_data[index] = input_values[index];
    weight_data[index] = weight_values[index];
  }
  const std::map<std::string, caffe::Blob> linear_outputs =
      linear_net.forward(context, {{"input", input}, {"weight", weight}});
  const auto* projected =
      static_cast<const float*>(linear_outputs.at("output").cpu_data());
  const float expected_projection[] = {-1.0F, 13.0F, -4.0F, 4.5F};
  for (int index = 0; index < 4; ++index) {
    if (projected[index] != expected_projection[index]) {
      return EXIT_FAILURE;
    }
  }

  const caffe::Net loss_net(
      {"loss", {"prediction", "target"},
       {{"measure", "MeanSquaredError", {"prediction", "target"}, {"loss"}}},
       {"loss"}});
  const std::map<std::string, caffe::Blob> loss_outputs = loss_net.forward(
      context, {{"prediction", input}, {"target", weight}});
  const caffe::Blob& loss = loss_outputs.at("loss");
  const float loss_value = static_cast<const float*>(loss.cpu_data())[0];
  if (!loss.shape().empty() || !std::isfinite(loss_value) ||
      std::fabs(loss_value - 5.2083335F) > 1.0e-6F) {
    return EXIT_FAILURE;
  }

  const caffe::Net out_of_order_net(
      {"out_of_order", {"left", "right"},
       {{"double_sum", "Add", {"sum", "sum"}, {"output"}},
        {"make_sum", "Add", {"left", "right"}, {"sum"}}},
       {"output"}});
  const std::map<std::string, caffe::Blob> out_of_order_outputs =
      out_of_order_net.forward(context, {{"left", left}, {"right", right}});
  const auto* doubled =
      static_cast<const float*>(out_of_order_outputs.at("output").cpu_data());
  const float expected_doubled[] = {3.0F, 7.0F, 4.0F};
  for (int index = 0; index < 3; ++index) {
    if (doubled[index] != expected_doubled[index]) {
      return EXIT_FAILURE;
    }
  }

  const std::map<std::string, caffe::Blob> inspected = out_of_order_net.inspect(
      context, {{"left", left}, {"right", right}}, {"sum"});
  if (inspected.size() != 1 || inspected.count("sum") != 1) {
    return EXIT_FAILURE;
  }
  const auto* intermediate =
      static_cast<const float*>(inspected.at("sum").cpu_data());
  for (int index = 0; index < 3; ++index) {
    if (intermediate[index] != expected[index]) {
      return EXIT_FAILURE;
    }
  }

  try {
    (void)out_of_order_net.inspect(
        context, {{"left", left}, {"right", right}}, {"missing"});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  caffe::Blob mismatched =
      caffe::Blob::allocate_cpu(caffe::DType::kFloat32, {2});
  try {
    (void)out_of_order_net.inspect(
        context, {{"left", left}, {"right", mismatched}}, {"missing"});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument& error) {
    if (std::string(error.what()) != "Net cannot inspect unknown blob: missing") {
      return EXIT_FAILURE;
    }
  }

  try {
    (void)out_of_order_net.inspect(
        context, {{"left", left}, {"right", right}}, {"sum", "sum"});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)out_of_order_net.inspect(
        context, {{"left", left}, {"right", right}}, {});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)caffe::Net({"invalid", {"left"},
                      {{"sum", "Add", {"left", "missing"}, {"total"}}},
                      {"total"}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)caffe::Net({"", {"value"}, {}, {"value"}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)caffe::Net(
        {"invalid", {"left", "right"},
         {{"mystery", "Unknown", {"left", "right"}, {"output"}}},
         {"output"}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)caffe::Net(
        {"invalid", {"left"},
         {{"malformed", "Add", {"left"}, {"output"}}}, {"output"}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)caffe::Net(
        {"invalid", {"left", "right"},
         {{"malformed", "Add", {"left", "right"}, {}}}, {}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)caffe::Net(
        {"invalid", {"left", "right"},
         {{"combine", "Add", {"left", "right"}, {"first"}},
          {"combine", "Add", {"first", "right"}, {"second"}}},
         {"second"}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)caffe::Net(
        {"invalid", {"left", "right"},
         {{"", "Add", {"left", "right"}, {"total"}}}, {"total"}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)caffe::Net({"invalid", {"value", "value"}, {}, {"value"}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)caffe::Net({"invalid", {""}, {}, {""}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)caffe::Net(
        {"invalid", {"value", "other"},
         {{"overwrite", "Add", {"value", "other"}, {"value"}}}, {"value"}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)caffe::Net(
        {"invalid", {"left", "right"},
         {{"sum", "Add", {"left", "right"}, {""}}}, {""}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)caffe::Net({"invalid", {"value"}, {}, {"missing"}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument&) {
  }

  try {
    (void)caffe::Net({"invalid", {"value"}, {}, {""}});
    return EXIT_FAILURE;
  } catch (const std::invalid_argument& error) {
    if (std::string(error.what()) != "Net output names must not be empty") {
      return EXIT_FAILURE;
    }
  }

  try {
    (void)caffe::Net({"invalid", {"value"}, {}, {}});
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
