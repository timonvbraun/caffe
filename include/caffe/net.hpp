#ifndef CAFFE_NET_HPP_
#define CAFFE_NET_HPP_

#include "caffe/layer.hpp"

#include <map>
#include <string>
#include <vector>

namespace caffe {

struct LayerDefinition {
  std::string name;
  std::string type;
  std::vector<std::string> bottom;
  std::vector<std::string> top;
};

struct NetDefinition {
  std::string name;
  std::vector<std::string> inputs;
  std::vector<LayerDefinition> layers;
  std::vector<std::string> outputs;
};

class Net {
 public:
  explicit Net(NetDefinition definition);

  std::map<std::string, Blob> forward(
      const ExecutionContext& context,
      const std::map<std::string, Blob>& inputs) const;

  std::map<std::string, Blob> inspect(
      const ExecutionContext& context,
      const std::map<std::string, Blob>& inputs,
      const std::vector<std::string>& blob_names) const;

 private:
  std::map<std::string, Blob> execute(
      const ExecutionContext& context,
      const std::map<std::string, Blob>& inputs) const;

  NetDefinition definition_;
};

}  // namespace caffe

#endif  // CAFFE_NET_HPP_
