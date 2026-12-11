#include "caffe/models/tiny_gpt.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

class TemporaryDirectory {
 public:
  TemporaryDirectory() {
    std::string path_template =
        (std::filesystem::temp_directory_path() /
         "caffe_tiny_gpt_corpus_spec_XXXXXX")
            .string();
    char* created = ::mkdtemp(path_template.data());
    if (created == nullptr) {
      throw std::runtime_error("Could not create temporary directory");
    }
    path_ = created;
  }

  ~TemporaryDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }

  TemporaryDirectory(const TemporaryDirectory&) = delete;
  TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;

  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc > 2) {
    return EXIT_FAILURE;
  }
  const caffe::TinyGptCorpusSpec& corpus =
      caffe::canonical_tiny_gpt_corpus_spec();
  if (corpus.repository != "karpathy/char-rnn" ||
      corpus.revision != "370cbcd448eb7daf32f21a6be560b70e0b33c4e3" ||
      corpus.path != "data/tinyshakespeare/input.txt" ||
      corpus.byte_size != 1115394U ||
      corpus.sha256 !=
          "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed" ||
      corpus.url() !=
          "https://raw.githubusercontent.com/karpathy/char-rnn/"
          "370cbcd448eb7daf32f21a6be560b70e0b33c4e3/"
          "data/tinyshakespeare/input.txt") {
    return EXIT_FAILURE;
  }

  if (argc == 2) {
    const caffe::TinyGptCorpus loaded =
        caffe::load_canonical_tiny_gpt_corpus(argv[1]);
    return loaded.bytes.size() == corpus.byte_size &&
                   loaded.corpus_id == corpus.sha256
               ? EXIT_SUCCESS
               : EXIT_FAILURE;
  }

  TemporaryDirectory temporary_directory;
  const std::filesystem::path wrong_corpus =
      temporary_directory.path() / "wrong_corpus.txt";
  {
    std::ofstream output(wrong_corpus, std::ios::binary | std::ios::trunc);
    if (!output) {
      return EXIT_FAILURE;
    }
    output << "not Tiny Shakespeare";
    if (!output) {
      return EXIT_FAILURE;
    }
    output.close();
    if (!output) {
      return EXIT_FAILURE;
    }
  }

  try {
    (void)caffe::load_canonical_tiny_gpt_corpus(wrong_corpus.string());
  } catch (const std::runtime_error& error) {
    return std::string(error.what()) ==
                   "Tiny GPT corpus SHA-256 does not match"
               ? EXIT_SUCCESS
               : EXIT_FAILURE;
  }
  return EXIT_FAILURE;
}
