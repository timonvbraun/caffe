cmake_minimum_required(VERSION 3.24)
project(CaffeModernProbe LANGUAGES CXX CUDA)

find_package(CUDAToolkit 12.0 REQUIRED)

add_executable(caffe_cuda_probe src/cuda_probe.cu)
target_compile_features(caffe_cuda_probe PRIVATE cxx_std_17 cuda_std_17)
target_include_directories(caffe_cuda_probe PRIVATE include)
target_link_libraries(caffe_cuda_probe PRIVATE CUDA::cudart CUDA::cublas)
set_target_properties(caffe_cuda_probe PROPERTIES
  CUDA_ARCHITECTURES 86
  CUDA_SEPARABLE_COMPILATION OFF)

enable_testing()
add_executable(blob_test tests/blob_test.cpp)
target_compile_features(blob_test PRIVATE cxx_std_17)
target_include_directories(blob_test PRIVATE include)
add_test(NAME blob COMMAND blob_test)

add_executable(numeric_check_test tests/numeric_check_test.cpp)
target_compile_features(numeric_check_test PRIVATE cxx_std_17)
target_include_directories(numeric_check_test PRIVATE include)
add_test(NAME numeric_check COMMAND numeric_check_test)
add_test(
  NAME cuda_probe
  COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_probe_test.sh
          $<TARGET_FILE:caffe_cuda_probe>)
