cmake_minimum_required(VERSION 3.24)
project(Caffe VERSION 1.0.0 LANGUAGES CXX)

include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

option(CAFFE_ENABLE_CUDA "Build the CUDA backend and prerequisite probe" OFF)
option(CAFFE_BUILD_TESTS "Build Caffe tests" ON)
set(CAFFE_CUDA_ARCHITECTURES "86" CACHE STRING
    "CUDA architectures used by Caffe CUDA targets")

add_library(caffe STATIC
  src/caffe/backend.cpp
  src/caffe/blob.cpp
  src/caffe/layer.cpp
  src/caffe/models/tiny_gpt.cpp
  src/caffe/models/qwen3.cpp
  src/caffe/net.cpp
  src/caffe/net_json.cpp
  src/caffe/numeric_check.cpp
  src/caffe/safetensors.cpp
  src/caffe/solver.cpp
  src/caffe/solver_checkpoint.cpp)
add_library(Caffe::caffe ALIAS caffe)
target_compile_features(caffe PUBLIC cxx_std_17)
target_include_directories(caffe
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(caffe PROPERTIES
  CXX_EXTENSIONS OFF
  EXPORT_NAME caffe)

add_executable(caffe_cli tools/caffe.cpp)
target_compile_features(caffe_cli PRIVATE cxx_std_17)
target_compile_definitions(caffe_cli PRIVATE CAFFE_VERSION="${PROJECT_VERSION}")
target_link_libraries(caffe_cli PRIVATE caffe)
set_target_properties(caffe_cli PROPERTIES
  CXX_EXTENSIONS OFF
  OUTPUT_NAME caffe)

if(CAFFE_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit 12.0 REQUIRED)

  target_sources(caffe PRIVATE src/caffe/cuda_backend.cu)
  target_link_libraries(caffe PRIVATE CUDA::cudart CUDA::cublas)
  set_target_properties(caffe PROPERTIES
    CUDA_ARCHITECTURES "${CAFFE_CUDA_ARCHITECTURES}"
    CUDA_EXTENSIONS OFF
    CUDA_SEPARABLE_COMPILATION OFF)

  add_executable(caffe_cuda_probe tools/cuda_probe.cu)
  target_compile_features(caffe_cuda_probe PRIVATE cxx_std_17 cuda_std_17)
  target_link_libraries(caffe_cuda_probe
    PRIVATE caffe CUDA::cudart CUDA::cublas)
  set_target_properties(caffe_cuda_probe PROPERTIES
    CUDA_ARCHITECTURES "${CAFFE_CUDA_ARCHITECTURES}"
    CUDA_EXTENSIONS OFF
    CUDA_SEPARABLE_COMPILATION OFF)
else()
  target_sources(caffe PRIVATE src/caffe/cuda_backend_stub.cpp)
endif()

if(CAFFE_BUILD_TESTS)
  enable_testing()
  find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)

  add_executable(blob_test tests/blob_test.cpp)
  target_compile_features(blob_test PRIVATE cxx_std_17)
  target_link_libraries(blob_test PRIVATE caffe)
  add_test(NAME blob COMMAND blob_test)

  add_executable(safetensors_test tests/safetensors_test.cpp)
  target_compile_features(safetensors_test PRIVATE cxx_std_17)
  target_link_libraries(safetensors_test PRIVATE caffe)
  add_test(NAME safetensors COMMAND safetensors_test)

  add_executable(qwen3_bundle_test tests/qwen3_bundle_test.cpp)
  target_link_libraries(qwen3_bundle_test PRIVATE caffe)
  add_test(NAME qwen3_bundle COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen3_bundle_test.py
    $<TARGET_FILE:qwen3_bundle_test>)

  add_executable(safetensors_f32_test tests/safetensors_f32_test.cpp)
  target_compile_features(safetensors_f32_test PRIVATE cxx_std_17)
  target_link_libraries(safetensors_f32_test PRIVATE caffe)
  add_test(NAME safetensors_f32_cpu COMMAND safetensors_f32_test cpu)
  if(CAFFE_ENABLE_CUDA)
    add_test(NAME safetensors_f32_cuda COMMAND safetensors_f32_test cuda)
  endif()

  add_executable(safetensors_cli_test tests/safetensors_cli_test.cpp)
  target_compile_features(safetensors_cli_test PRIVATE cxx_std_17)
  add_test(NAME safetensors_cli
    COMMAND safetensors_cli_test $<TARGET_FILE:caffe_cli>)

  add_test(NAME qwen3_converter
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen3_converter_test.py
            --converter ${CMAKE_CURRENT_SOURCE_DIR}/tools/convert_qwen3.py
            --caffe $<TARGET_FILE:caffe_cli>)

  add_test(NAME qwen3_acceptance_progress
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen3_acceptance_progress_test.py
            ${CMAKE_CURRENT_SOURCE_DIR}/tools/qwen3_text_progress.py)

  add_executable(numeric_check_test tests/numeric_check_test.cpp)
  target_compile_features(numeric_check_test PRIVATE cxx_std_17)
  target_link_libraries(numeric_check_test PRIVATE caffe)
  add_test(NAME numeric_check COMMAND numeric_check_test)

  add_executable(backend_registry_test tests/backend_registry_test.cpp)
  target_compile_features(backend_registry_test PRIVATE cxx_std_17)
  target_link_libraries(backend_registry_test PRIVATE caffe)
  add_test(NAME backend_registry COMMAND backend_registry_test)

  add_executable(add_layer_test tests/add_layer_test.cpp)
  target_compile_features(add_layer_test PRIVATE cxx_std_17)
  target_link_libraries(add_layer_test PRIVATE caffe)
  add_test(NAME add_layer COMMAND add_layer_test)

  add_executable(linear_layer_test tests/linear_layer_test.cpp)
  target_compile_features(linear_layer_test PRIVATE cxx_std_17)
  target_link_libraries(linear_layer_test PRIVATE caffe)
  add_test(NAME linear_layer COMMAND linear_layer_test)

  add_executable(embedding_layer_test tests/embedding_layer_test.cpp)
  target_compile_features(embedding_layer_test PRIVATE cxx_std_17)
  target_link_libraries(embedding_layer_test PRIVATE caffe)
  add_test(NAME embedding_layer_cpu COMMAND embedding_layer_test)

  add_executable(layer_norm_test tests/layer_norm_test.cpp)
  target_compile_features(layer_norm_test PRIVATE cxx_std_17)
  target_link_libraries(layer_norm_test PRIVATE caffe)
  add_test(NAME layer_norm_cpu COMMAND layer_norm_test)

  add_executable(gelu_layer_test tests/gelu_layer_test.cpp)
  target_compile_features(gelu_layer_test PRIVATE cxx_std_17)
  target_link_libraries(gelu_layer_test PRIVATE caffe)
  add_test(NAME gelu_layer_cpu COMMAND gelu_layer_test)

  add_executable(cross_entropy_layer_test tests/cross_entropy_layer_test.cpp)
  target_compile_features(cross_entropy_layer_test PRIVATE cxx_std_17)
  target_link_libraries(cross_entropy_layer_test PRIVATE caffe)
  add_test(NAME cross_entropy_layer_cpu COMMAND cross_entropy_layer_test)

  add_executable(causal_self_attention_test
    tests/causal_self_attention_test.cpp)
  target_compile_features(causal_self_attention_test PRIVATE cxx_std_17)
  target_link_libraries(causal_self_attention_test PRIVATE caffe)
  add_test(NAME causal_self_attention_cpu COMMAND causal_self_attention_test)

  add_executable(split_heads_test tests/split_heads_test.cpp)
  target_compile_features(split_heads_test PRIVATE cxx_std_17)
  target_link_libraries(split_heads_test PRIVATE caffe)
  add_test(NAME split_heads_cpu COMMAND split_heads_test)

  add_executable(merge_heads_test tests/merge_heads_test.cpp)
  target_compile_features(merge_heads_test PRIVATE cxx_std_17)
  target_link_libraries(merge_heads_test PRIVATE caffe)
  add_test(NAME merge_heads_cpu COMMAND merge_heads_test)

  add_executable(mean_squared_error_layer_test
    tests/mean_squared_error_layer_test.cpp)
  target_compile_features(mean_squared_error_layer_test PRIVATE cxx_std_17)
  target_link_libraries(mean_squared_error_layer_test PRIVATE caffe)
  add_test(NAME mean_squared_error_layer COMMAND mean_squared_error_layer_test)

  add_executable(linear_backward_test tests/linear_backward_test.cpp)
  target_compile_features(linear_backward_test PRIVATE cxx_std_17)
  target_link_libraries(linear_backward_test PRIVATE caffe)
  add_test(NAME linear_backward_cpu COMMAND linear_backward_test)

  add_executable(linear_bias_test tests/linear_bias_test.cpp)
  target_compile_features(linear_bias_test PRIVATE cxx_std_17)
  target_link_libraries(linear_bias_test PRIVATE caffe)
  add_test(NAME linear_bias_cpu COMMAND linear_bias_test)

  add_executable(mean_squared_error_backward_test
    tests/mean_squared_error_backward_test.cpp)
  target_compile_features(mean_squared_error_backward_test PRIVATE cxx_std_17)
  target_link_libraries(mean_squared_error_backward_test PRIVATE caffe)
  add_test(NAME mean_squared_error_backward_cpu
    COMMAND mean_squared_error_backward_test)

  add_executable(net_test tests/net_test.cpp)
  target_compile_features(net_test PRIVATE cxx_std_17)
  target_link_libraries(net_test PRIVATE caffe)
  add_test(NAME net COMMAND net_test)

  add_executable(net_backward_test tests/net_backward_test.cpp)
  target_compile_features(net_backward_test PRIVATE cxx_std_17)
  target_link_libraries(net_backward_test PRIVATE caffe)
  add_test(NAME net_backward_cpu COMMAND net_backward_test)

  add_executable(net_gelu_test tests/net_gelu_test.cpp)
  target_compile_features(net_gelu_test PRIVATE cxx_std_17)
  target_link_libraries(net_gelu_test PRIVATE caffe)
  add_test(NAME net_gelu_cpu COMMAND net_gelu_test)

  add_executable(net_linear_bias_test tests/net_linear_bias_test.cpp)
  target_compile_features(net_linear_bias_test PRIVATE cxx_std_17)
  target_link_libraries(net_linear_bias_test PRIVATE caffe)
  add_test(NAME net_linear_bias_cpu COMMAND net_linear_bias_test)

  add_executable(net_embedding_test tests/net_embedding_test.cpp)
  target_compile_features(net_embedding_test PRIVATE cxx_std_17)
  target_link_libraries(net_embedding_test PRIVATE caffe)
  add_test(NAME net_embedding_cpu COMMAND net_embedding_test)

  add_executable(net_layer_norm_test tests/net_layer_norm_test.cpp)
  target_compile_features(net_layer_norm_test PRIVATE cxx_std_17)
  target_link_libraries(net_layer_norm_test PRIVATE caffe)
  add_test(NAME net_layer_norm_cpu COMMAND net_layer_norm_test)

  add_executable(net_causal_self_attention_test
    tests/net_causal_self_attention_test.cpp)
  target_compile_features(net_causal_self_attention_test PRIVATE cxx_std_17)
  target_link_libraries(net_causal_self_attention_test PRIVATE caffe)
  add_test(NAME net_causal_self_attention_cpu
    COMMAND net_causal_self_attention_test)

  add_executable(net_cross_entropy_test tests/net_cross_entropy_test.cpp)
  target_compile_features(net_cross_entropy_test PRIVATE cxx_std_17)
  target_link_libraries(net_cross_entropy_test PRIVATE caffe)
  add_test(NAME net_cross_entropy_cpu COMMAND net_cross_entropy_test)

  add_executable(adamw_test tests/adamw_test.cpp)
  target_compile_features(adamw_test PRIVATE cxx_std_17)
  target_link_libraries(adamw_test PRIVATE caffe)
  add_test(NAME adamw_cpu COMMAND adamw_test)

  add_executable(solver_training_test tests/solver_training_test.cpp)
  target_compile_features(solver_training_test PRIVATE cxx_std_17)
  target_link_libraries(solver_training_test PRIVATE caffe)
  add_test(NAME solver_training_cpu COMMAND solver_training_test)

  add_executable(solver_evaluation_test tests/solver_evaluation_test.cpp)
  target_compile_features(solver_evaluation_test PRIVATE cxx_std_17)
  target_link_libraries(solver_evaluation_test PRIVATE caffe)
  add_test(NAME solver_evaluation_cpu COMMAND solver_evaluation_test)

  add_executable(solver_checkpoint_test tests/solver_checkpoint_test.cpp)
  target_compile_features(solver_checkpoint_test PRIVATE cxx_std_17)
  target_link_libraries(solver_checkpoint_test PRIVATE caffe)
  add_test(NAME solver_checkpoint_cpu COMMAND solver_checkpoint_test)

  add_executable(solver_schedule_test tests/solver_schedule_test.cpp)
  target_compile_features(solver_schedule_test PRIVATE cxx_std_17)
  target_link_libraries(solver_schedule_test PRIVATE caffe)
  add_test(NAME solver_schedule_cpu COMMAND solver_schedule_test)

  add_executable(solver_accumulation_test tests/solver_accumulation_test.cpp)
  target_compile_features(solver_accumulation_test PRIVATE cxx_std_17)
  target_link_libraries(solver_accumulation_test PRIVATE caffe)
  add_test(NAME solver_accumulation_cpu COMMAND solver_accumulation_test)

  add_executable(transformer_block_training_test
    tests/transformer_block_training_test.cpp)
  target_compile_features(transformer_block_training_test PRIVATE cxx_std_17)
  target_link_libraries(transformer_block_training_test PRIVATE caffe)
  add_test(NAME transformer_block_training_cpu
    COMMAND transformer_block_training_test)

  add_executable(tiny_gpt_training_test tests/tiny_gpt_training_test.cpp)
  target_compile_features(tiny_gpt_training_test PRIVATE cxx_std_17)
  target_link_libraries(tiny_gpt_training_test PRIVATE caffe)
  add_test(NAME tiny_gpt_training_cpu COMMAND tiny_gpt_training_test)

  add_executable(tiny_gpt_definition_test tests/tiny_gpt_definition_test.cpp)
  target_compile_features(tiny_gpt_definition_test PRIVATE cxx_std_17)
  target_link_libraries(tiny_gpt_definition_test PRIVATE caffe)
  add_test(NAME tiny_gpt_definition COMMAND tiny_gpt_definition_test)

  add_executable(tiny_gpt_canonical_test tests/tiny_gpt_canonical_test.cpp)
  target_compile_features(tiny_gpt_canonical_test PRIVATE cxx_std_17)
  target_link_libraries(tiny_gpt_canonical_test PRIVATE caffe)
  add_test(NAME tiny_gpt_canonical COMMAND tiny_gpt_canonical_test)

  add_executable(tiny_gpt_generation_test tests/tiny_gpt_generation_test.cpp)
  target_compile_features(tiny_gpt_generation_test PRIVATE cxx_std_17)
  target_link_libraries(tiny_gpt_generation_test PRIVATE caffe)
  add_test(NAME tiny_gpt_generation_cpu COMMAND tiny_gpt_generation_test)

  add_executable(tiny_gpt_batcher_test tests/tiny_gpt_batcher_test.cpp)
  target_compile_features(tiny_gpt_batcher_test PRIVATE cxx_std_17)
  target_link_libraries(tiny_gpt_batcher_test PRIVATE caffe)
  add_test(NAME tiny_gpt_batcher_cpu COMMAND tiny_gpt_batcher_test)

  add_executable(tiny_gpt_corpus_file_test
    tests/tiny_gpt_corpus_file_test.cpp)
  target_compile_features(tiny_gpt_corpus_file_test PRIVATE cxx_std_17)
  target_link_libraries(tiny_gpt_corpus_file_test PRIVATE caffe)
  add_test(NAME tiny_gpt_corpus_file COMMAND tiny_gpt_corpus_file_test)

  add_executable(tiny_gpt_corpus_spec_test
    tests/tiny_gpt_corpus_spec_test.cpp)
  target_compile_features(tiny_gpt_corpus_spec_test PRIVATE cxx_std_17)
  target_link_libraries(tiny_gpt_corpus_spec_test PRIVATE caffe)
  add_test(NAME tiny_gpt_corpus_spec COMMAND tiny_gpt_corpus_spec_test)

  add_executable(tiny_gpt_resume_test tests/tiny_gpt_resume_test.cpp)
  target_compile_features(tiny_gpt_resume_test PRIVATE cxx_std_17)
  target_link_libraries(tiny_gpt_resume_test PRIVATE caffe)
  add_test(NAME tiny_gpt_resume_cpu COMMAND tiny_gpt_resume_test)

  add_executable(tiny_gpt_disk_resume_test
    tests/tiny_gpt_disk_resume_test.cpp)
  target_compile_features(tiny_gpt_disk_resume_test PRIVATE cxx_std_17)
  target_link_libraries(tiny_gpt_disk_resume_test PRIVATE caffe)
  add_test(NAME tiny_gpt_disk_resume_cpu COMMAND tiny_gpt_disk_resume_test)

  add_executable(tiny_gpt_evaluation_test tests/tiny_gpt_evaluation_test.cpp)
  target_compile_features(tiny_gpt_evaluation_test PRIVATE cxx_std_17)
  target_link_libraries(tiny_gpt_evaluation_test PRIVATE caffe)
  add_test(NAME tiny_gpt_evaluation_cpu COMMAND tiny_gpt_evaluation_test)

  add_executable(net_json_test tests/net_json_test.cpp)
  target_compile_features(net_json_test PRIVATE cxx_std_17)
  target_link_libraries(net_json_test PRIVATE caffe)
  add_test(NAME net_json_cpu COMMAND net_json_test)

  if(NOT CAFFE_ENABLE_CUDA)
    add_executable(cuda_backend_stub_test tests/cuda_backend_stub_test.cpp)
    target_compile_features(cuda_backend_stub_test PRIVATE cxx_std_17)
    target_link_libraries(cuda_backend_stub_test PRIVATE caffe)
    add_test(NAME cuda_backend_stub COMMAND cuda_backend_stub_test)
  endif()

  add_test(
    NAME cli_version
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_version_test.sh
            $<TARGET_FILE:caffe_cli> ${PROJECT_VERSION})

  add_test(
    NAME cli_inspect
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_inspect_test.sh
            $<TARGET_FILE:caffe_cli>
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/add_graph.json)

  add_test(
    NAME cli_train_tiny_gpt
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_train_tiny_gpt_test.sh
            $<TARGET_FILE:caffe_cli>)

  add_test(
    NAME cli_run_cpu
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_run_test.sh
            $<TARGET_FILE:caffe_cli>
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/add_graph.json
            cpu)

  add_test(
    NAME cli_run_inspect_cpu
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_run_inspect_test.sh
            $<TARGET_FILE:caffe_cli>
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/intermediate_graph.json
            cpu)

  if(CAFFE_ENABLE_CUDA)
    add_executable(cuda_backend_test tests/cuda_backend_test.cpp)
    target_compile_features(cuda_backend_test PRIVATE cxx_std_17)
    target_link_libraries(cuda_backend_test PRIVATE caffe)
    add_test(NAME cuda_backend COMMAND cuda_backend_test)

    add_test(NAME mean_squared_error_backward_cuda
      COMMAND mean_squared_error_backward_test --cuda)

    add_test(NAME linear_backward_cuda
      COMMAND linear_backward_test --cuda)

    add_test(NAME linear_bias_cuda COMMAND linear_bias_test --cuda)

    add_test(NAME embedding_layer_cuda COMMAND embedding_layer_test --cuda)

    add_test(NAME layer_norm_cuda COMMAND layer_norm_test --cuda)

    add_test(NAME gelu_layer_cuda COMMAND gelu_layer_test --cuda)

    add_test(NAME cross_entropy_layer_cuda COMMAND cross_entropy_layer_test --cuda)

    add_test(NAME causal_self_attention_cuda
      COMMAND causal_self_attention_test --cuda)

    add_test(NAME split_heads_cuda COMMAND split_heads_test --cuda)

    add_test(NAME merge_heads_cuda COMMAND merge_heads_test --cuda)

    add_test(NAME net_backward_cuda COMMAND net_backward_test --cuda)

    add_test(NAME net_gelu_cuda COMMAND net_gelu_test --cuda)

    add_test(NAME net_linear_bias_cuda COMMAND net_linear_bias_test --cuda)

    add_test(NAME net_embedding_cuda COMMAND net_embedding_test --cuda)

    add_test(NAME net_layer_norm_cuda COMMAND net_layer_norm_test --cuda)

    add_test(NAME net_causal_self_attention_cuda
      COMMAND net_causal_self_attention_test --cuda)

    add_test(NAME net_cross_entropy_cuda COMMAND net_cross_entropy_test --cuda)

    add_test(NAME adamw_cuda COMMAND adamw_test --cuda)

    add_test(NAME solver_training_cuda COMMAND solver_training_test --cuda)

    add_test(NAME solver_evaluation_cuda COMMAND solver_evaluation_test --cuda)

    add_test(NAME solver_checkpoint_cuda COMMAND solver_checkpoint_test --cuda)

    add_test(NAME solver_schedule_cuda COMMAND solver_schedule_test --cuda)
    add_test(NAME solver_accumulation_cuda COMMAND solver_accumulation_test --cuda)

    add_test(NAME transformer_block_training_cuda
      COMMAND transformer_block_training_test --cuda)

    add_test(NAME tiny_gpt_training_cuda
      COMMAND tiny_gpt_training_test --cuda)

    add_test(NAME tiny_gpt_definition_cuda
      COMMAND tiny_gpt_definition_test --cuda)

    add_test(NAME tiny_gpt_generation_cuda
      COMMAND tiny_gpt_generation_test --cuda)

    add_test(NAME tiny_gpt_batcher_cuda COMMAND tiny_gpt_batcher_test --cuda)

    add_test(NAME tiny_gpt_resume_cuda COMMAND tiny_gpt_resume_test --cuda)
    add_test(NAME tiny_gpt_disk_resume_cuda
      COMMAND tiny_gpt_disk_resume_test --cuda)

    add_test(NAME tiny_gpt_evaluation_cuda
      COMMAND tiny_gpt_evaluation_test --cuda)

    add_test(NAME net_json_cuda COMMAND net_json_test --cuda)

    add_test(
      NAME cli_run_cuda
      COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_run_test.sh
              $<TARGET_FILE:caffe_cli>
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/add_graph.json
              cuda)

    add_test(
      NAME cli_run_inspect_cuda
      COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_run_inspect_test.sh
              $<TARGET_FILE:caffe_cli>
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/intermediate_graph.json
              cuda)

    add_test(
      NAME cuda_probe
      COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_probe_test.sh
              $<TARGET_FILE:caffe_cuda_probe>)
  endif()
endif()

install(TARGETS caffe caffe_cli
  EXPORT CaffeTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES
  include/caffe/backend.hpp
  include/caffe/blob.hpp
  include/caffe/layer.hpp
  include/caffe/net.hpp
  include/caffe/numeric_check.hpp
  include/caffe/safetensors.hpp
  include/caffe/solver.hpp
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/caffe)
install(FILES include/caffe/models/tiny_gpt.hpp include/caffe/models/qwen3.hpp
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/caffe/models)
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
