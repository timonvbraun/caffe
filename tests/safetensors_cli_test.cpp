#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void write_u64(std::ofstream& output, std::uint64_t value) {
  std::array<char, 8> bytes{};
  for (unsigned int index = 0; index < 8; ++index) {
    bytes[index] = static_cast<char>((value >> (index * 8U)) & 0xffU);
  }
  output.write(bytes.data(), bytes.size());
}

std::string quote(const std::filesystem::path& path) {
  std::string result = "'";
  for (char character : path.string()) {
    if (character == '\'') result += "'\\''";
    else result.push_back(character);
  }
  return result + "'";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return EXIT_FAILURE;
  std::array<char, 64> pattern{};
  std::strcpy(pattern.data(), "/tmp/caffe-safetensors-cli-XXXXXX");
  char* directory = mkdtemp(pattern.data());
  if (directory == nullptr) return EXIT_FAILURE;
  const std::filesystem::path root(directory);
  try {
    const std::filesystem::path fixture = root / "fixture.safetensors";
    const std::filesystem::path output_path = root / "output.txt";
    const std::string header =
        R"({"weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}})";
    std::ofstream output(fixture, std::ios::binary);
    write_u64(output, header.size());
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    const std::array<char, 12> payload{};
    output.write(payload.data(), payload.size());
    output.close();
    const std::string command = quote(argv[1]) + " inspect-safetensors " +
        quote(fixture) + " >" + quote(output_path) + " 2>&1";
    if (std::system(command.c_str()) != 0) {
      std::cerr << "inspect-safetensors command failed\n";
      std::filesystem::remove_all(root);
      return EXIT_FAILURE;
    }
    std::ifstream result_file(output_path);
    const std::string result((std::istreambuf_iterator<char>(result_file)),
                             std::istreambuf_iterator<char>());
    const std::string expected = "tensor weight bf16 [2,3] offset=0 bytes=12\n";
    if (result != expected) {
      std::cerr << "unexpected output: " << result;
      std::filesystem::remove_all(root);
      return EXIT_FAILURE;
    }

    const std::filesystem::path control_fixture = root / "control.safetensors";
    const std::filesystem::path control_output_path = root / "control-output.txt";
    const std::string control_header =
        R"({"bad\n\u001b\u009bname":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})";
    std::ofstream control_output(control_fixture, std::ios::binary);
    write_u64(control_output, control_header.size());
    control_output.write(control_header.data(),
                         static_cast<std::streamsize>(control_header.size()));
    control_output.put('\0');
    control_output.close();
    const std::string control_command = quote(argv[1]) +
        " inspect-safetensors " + quote(control_fixture) + " >" +
        quote(control_output_path) + " 2>&1";
    if (std::system(control_command.c_str()) != 0) {
      std::cerr << "inspect-safetensors control-name command failed\n";
      std::filesystem::remove_all(root);
      return EXIT_FAILURE;
    }
    std::ifstream control_result_file(control_output_path);
    const std::string control_result(
        (std::istreambuf_iterator<char>(control_result_file)),
        std::istreambuf_iterator<char>());
    if (control_result !=
        "tensor bad\\n\\u001b\\u009bname u8 [1] offset=0 bytes=1\n") {
      std::cerr << "tensor name controls were not escaped: " << control_result;
      std::filesystem::remove_all(root);
      return EXIT_FAILURE;
    }

    const std::filesystem::path invalid_fixture =
        root / "invalid-control.safetensors";
    const std::filesystem::path invalid_output_path = root / "invalid-output.txt";
    const std::string invalid_header =
        R"({"bad\u001bname":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"bad\u001bmember":0}})";
    std::ofstream invalid_output(invalid_fixture, std::ios::binary);
    write_u64(invalid_output, invalid_header.size());
    invalid_output.write(invalid_header.data(),
                         static_cast<std::streamsize>(invalid_header.size()));
    invalid_output.put('\0');
    invalid_output.close();
    const std::string invalid_command = quote(argv[1]) +
        " inspect-safetensors " + quote(invalid_fixture) + " >" +
        quote(invalid_output_path) + " 2>&1";
    if (std::system(invalid_command.c_str()) == 0) {
      std::cerr << "malformed control-name fixture was accepted\n";
      std::filesystem::remove_all(root);
      return EXIT_FAILURE;
    }
    std::ifstream invalid_result_file(invalid_output_path);
    const std::string invalid_result(
        (std::istreambuf_iterator<char>(invalid_result_file)),
        std::istreambuf_iterator<char>());
    if (invalid_result.find('\x1b') != std::string::npos ||
        invalid_result.find("bad\\u001bname") == std::string::npos ||
        invalid_result.find("bad\\u001bmember") == std::string::npos) {
      std::cerr << "error diagnostic controls were not escaped\n";
      std::filesystem::remove_all(root);
      return EXIT_FAILURE;
    }

    const std::filesystem::path raw_control_path =
        root / std::string("missing-\x9b-path", 14U);
    const std::filesystem::path raw_output_path = root / "raw-output.txt";
    const std::string raw_command = quote(argv[1]) +
        " inspect-safetensors " + quote(raw_control_path) + " >" +
        quote(raw_output_path) + " 2>&1";
    if (std::system(raw_command.c_str()) == 0) {
      std::cerr << "missing raw-control path was accepted\n";
      std::filesystem::remove_all(root);
      return EXIT_FAILURE;
    }
    std::ifstream raw_result_file(raw_output_path);
    const std::string raw_result((std::istreambuf_iterator<char>(raw_result_file)),
                                 std::istreambuf_iterator<char>());
    if (raw_result.find('\x9b') != std::string::npos ||
        raw_result.find("missing-\\u009b-path") == std::string::npos) {
      std::cerr << "raw path control was not escaped\n";
      std::filesystem::remove_all(root);
      return EXIT_FAILURE;
    }
    std::filesystem::remove_all(root);
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    std::filesystem::remove_all(root);
    return EXIT_FAILURE;
  }
}
