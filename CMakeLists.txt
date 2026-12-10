cmake_minimum_required(VERSION 3.24)
project(Caffe VERSION 1.0.0 LANGUAGES CXX)

include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

option(CAFFE_ENABLE_CUDA "Build the CUDA backend prerequisite probe" OFF)
option(CAFFE_BUILD_TESTS "Build Caffe tests" ON)
set(CAFFE_CUDA_ARCHITECTURES "86" CACHE STRING
    "CUDA architectures used by Caffe CUDA targets")

add_library(caffe STATIC src/caffe/numeric_check.cpp)
add_library(Caffe::caffe ALIAS caffe)
target_compile_features(caffe PUBLIC cxx_std_17)
target_include_directories(caffe
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(caffe PROPERTIES
  CXX_EXTENSIONS OFF
  EXPORT_NAME caffe)

if(CAFFE_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit 12.0 REQUIRED)

  add_executable(caffe_cuda_probe tools/cuda_probe.cu)
  target_compile_features(caffe_cuda_probe PRIVATE cxx_std_17 cuda_std_17)
  target_link_libraries(caffe_cuda_probe
    PRIVATE caffe CUDA::cudart CUDA::cublas)
  set_target_properties(caffe_cuda_probe PROPERTIES
    CUDA_ARCHITECTURES "${CAFFE_CUDA_ARCHITECTURES}"
    CUDA_EXTENSIONS OFF
    CUDA_SEPARABLE_COMPILATION OFF)
endif()

if(CAFFE_BUILD_TESTS)
  enable_testing()

  add_executable(blob_test tests/blob_test.cpp)
  target_compile_features(blob_test PRIVATE cxx_std_17)
  target_link_libraries(blob_test PRIVATE caffe)
  add_test(NAME blob COMMAND blob_test)

  add_executable(numeric_check_test tests/numeric_check_test.cpp)
  target_compile_features(numeric_check_test PRIVATE cxx_std_17)
  target_link_libraries(numeric_check_test PRIVATE caffe)
  add_test(NAME numeric_check COMMAND numeric_check_test)

  if(CAFFE_ENABLE_CUDA)
    add_test(
      NAME cuda_probe
      COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_probe_test.sh
              $<TARGET_FILE:caffe_cuda_probe>)
  endif()
endif()

install(TARGETS caffe
  EXPORT CaffeTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES
  include/caffe/blob.hpp
  include/caffe/numeric_check.hpp
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/caffe)
install(EXPORT CaffeTargets
  FILE CaffeTargets.cmake
  NAMESPACE Caffe::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Caffe)

configure_package_config_file(
  cmake/CaffeConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/CaffeConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Caffe)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/CaffeConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/CaffeConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/CaffeConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Caffe)
