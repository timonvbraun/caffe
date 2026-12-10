#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "caffe/modern/numeric_check.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

void check_cublas(cublasStatus_t status, const char* operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) +
                             " failed with cuBLAS status " +
                             std::to_string(static_cast<int>(status)));
  }
}

class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t bytes) {
    check_cuda(cudaMalloc(&data_, bytes), "cudaMalloc");
  }

  ~DeviceBuffer() {
    if (data_ != nullptr) {
      cudaFree(data_);
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void* get() { return data_; }

  void release() {
    void* data = data_;
    data_ = nullptr;
    check_cuda(cudaFree(data), "cudaFree");
  }

 private:
  void* data_ = nullptr;
};

class CublasHandle {
 public:
  CublasHandle() { check_cublas(cublasCreate(&handle_), "cublasCreate"); }
  ~CublasHandle() {
    if (handle_ != nullptr) {
      cublasDestroy(handle_);
    }
  }

  CublasHandle(const CublasHandle&) = delete;
  CublasHandle& operator=(const CublasHandle&) = delete;

  operator cublasHandle_t() const { return handle_; }

  void close() {
    cublasHandle_t handle = handle_;
    handle_ = nullptr;
    check_cublas(cublasDestroy(handle), "cublasDestroy");
  }

 private:
  cublasHandle_t handle_ = nullptr;
};

__global__ void add_one(float* values, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) {
    values[index] += 1.0F;
  }
}

template <typename T>
void copy_to_device(DeviceBuffer& destination, const T* source, int count) {
  check_cuda(cudaMemcpy(destination.get(), source,
                        static_cast<std::size_t>(count) * sizeof(T),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy host to device");
}

template <typename T>
void copy_to_host(T* destination, DeviceBuffer& source, int count) {
  check_cuda(cudaMemcpy(destination, source.get(),
                        static_cast<std::size_t>(count) * sizeof(T),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy device to host");
}

void require_matrix(const float* actual, const float* expected,
                    const char* operation) {
  if (!caffe::modern::matrix_is_close(actual, expected, 4, 1.0e-3F)) {
    throw std::runtime_error(std::string(operation) +
                             " produced an incorrect or non-finite result");
  }
}

void run_kernel_probe() {
  constexpr int kCount = 4;
  float host[kCount] = {0.0F, 1.0F, 2.0F, 3.0F};
  const float expected[kCount] = {1.0F, 2.0F, 3.0F, 4.0F};
  DeviceBuffer device(sizeof(host));
  copy_to_device(device, host, kCount);
  add_one<<<1, kCount>>>(static_cast<float*>(device.get()), kCount);
  check_cuda(cudaGetLastError(), "add_one launch");
  check_cuda(cudaDeviceSynchronize(), "add_one synchronize");
  copy_to_host(host, device, kCount);
  require_matrix(host, expected, "CUDA kernel");
  device.release();
  std::cout << "cuda_allocation=PASS\n";
  std::cout << "cuda_kernel=PASS\n";
}

void run_fp32_gemm(cublasHandle_t handle) {
  const float a[4] = {1.0F, 3.0F, 2.0F, 4.0F};
  const float b[4] = {5.0F, 7.0F, 6.0F, 8.0F};
  const float expected[4] = {19.0F, 43.0F, 22.0F, 50.0F};
  float result[4] = {};
  DeviceBuffer device_a(sizeof(a));
  DeviceBuffer device_b(sizeof(b));
  DeviceBuffer device_c(sizeof(result));
  copy_to_device(device_a, a, 4);
  copy_to_device(device_b, b, 4);
  const float alpha = 1.0F;
  const float beta = 0.0F;
  check_cublas(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2,
                           &alpha, static_cast<const float*>(device_a.get()), 2,
                           static_cast<const float*>(device_b.get()), 2, &beta,
                           static_cast<float*>(device_c.get()), 2),
               "cublasSgemm");
  copy_to_host(result, device_c, 4);
  require_matrix(result, expected, "FP32 GEMM");
  device_c.release();
  device_b.release();
  device_a.release();
}

void run_bf16_gemm(cublasHandle_t handle) {
  const __nv_bfloat16 a[4] = {__float2bfloat16(1.0F), __float2bfloat16(3.0F),
                              __float2bfloat16(2.0F), __float2bfloat16(4.0F)};
  const __nv_bfloat16 b[4] = {__float2bfloat16(5.0F), __float2bfloat16(7.0F),
                              __float2bfloat16(6.0F), __float2bfloat16(8.0F)};
  const float expected[4] = {19.0F, 43.0F, 22.0F, 50.0F};
  float result[4] = {};
  DeviceBuffer device_a(sizeof(a));
  DeviceBuffer device_b(sizeof(b));
  DeviceBuffer device_c(sizeof(result));
  copy_to_device(device_a, a, 4);
  copy_to_device(device_b, b, 4);
  const float alpha = 1.0F;
  const float beta = 0.0F;
  check_cublas(
      cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 2, &alpha,
                   device_a.get(), CUDA_R_16BF, 2, device_b.get(), CUDA_R_16BF,
                   2, &beta, device_c.get(), CUDA_R_32F, 2,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
      "cublasGemmEx BF16");
  copy_to_host(result, device_c, 4);
  require_matrix(result, expected, "BF16 GEMM");
  device_c.release();
  device_b.release();
  device_a.release();
}

}  // namespace

int main() {
  try {
    if (2 + 2 != 4) {
      throw std::runtime_error("host arithmetic check failed");
    }
    std::cout << "cpu_check=PASS\n";

    int device = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device),
               "cudaGetDeviceProperties");
    int runtime_version = 0;
    check_cuda(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
    std::cout << "device=" << properties.name << '\n';
    std::cout << "compute_capability=" << properties.major << '.'
              << properties.minor << '\n';
    std::cout << "cuda_runtime=" << runtime_version / 1000 << '.'
              << (runtime_version % 1000) / 10 << '\n';

    run_kernel_probe();
    CublasHandle handle;
    int cublas_version = 0;
    check_cublas(cublasGetVersion(handle, &cublas_version),
                 "cublasGetVersion");
    std::cout << "cublas_version=" << cublas_version << '\n';
    run_fp32_gemm(handle);
    run_bf16_gemm(handle);
    handle.close();
    std::cout << "cublas_fp32=PASS\n";
    std::cout << "cublas_bf16=PASS\n";
    std::cout << "probe_status=PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "probe_status=FAIL\nerror=" << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
