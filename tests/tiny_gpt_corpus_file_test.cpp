#include "caffe/models/tiny_gpt.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
  const std::filesystem::path directory =
      std::filesystem::temp_directory_path() / "caffe_tiny_gpt_corpus_file";
  std::filesystem::remove_all(directory);
  std::filesystem::create_directories(directory);
  const std::filesystem::path path = directory / "corpus.txt";
  const std::vector<std::uint8_t> expected{
      'F', 'i', 'r', 's', 't', ' ', 'l', 'i', 'n', 'e', '\n', 0,
      'l', 'a', 's', 't', '\r', '\n'};
  {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(reinterpret_cast<const char*>(expected.data()),
                 static_cast<std::streamsize>(expected.size()));
  }

  const std::string checksum =
      "08de650ecfce8f97505b8efec2b15fd8135e8403ede723343514ee1d78fc8245";
  const caffe::TinyGptCorpus corpus =
      caffe::load_tiny_gpt_corpus(path.string(), checksum);
  if (corpus.bytes != expected || corpus.corpus_id != checksum) {
    return EXIT_FAILURE;
  }

  try {
    (void)caffe::load_tiny_gpt_corpus(path.string(), std::string(64, '0'));
    return EXIT_FAILURE;
  } catch (const std::runtime_error&) {
  }

  const std::filesystem::path oversized = directory / "oversized.txt";
  {
    std::ofstream output(oversized, std::ios::binary | std::ios::trunc);
  }
  std::filesystem::resize_file(oversized, 16U * 1024U * 1024U + 1U);
  try {
    (void)caffe::load_tiny_gpt_corpus(oversized.string(), std::string(64, '0'));
    return EXIT_FAILURE;
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()).find("exceeds 16 MiB") == std::string::npos) {
      return EXIT_FAILURE;
    }
  }

  std::filesystem::remove_all(directory);
  return EXIT_SUCCESS;
}
