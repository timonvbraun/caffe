# Phase 0 CUDA prerequisite probe

Date: 2026-12-10

This is evidence for the CUDA prerequisite only. It does **not** claim that the
Caffe CUDA backend or any model is supported.

## Source state

- Base commit: `0e4d3a9b5b4bdc1669e91214599fbc015fe09d39`
- Working tree: dirty with the root-build migration being tested
- GPU: NVIDIA RTX A4500, 20,470 MiB
- Driver: 550.144.03
- CUDA compiler: 12.0.76
- Host compiler: GCC/G++ 12.4.0
- CMake: 3.28.3
- Generator: Ninja 1.11.1
- CUDA architecture: 8.6 (`sm_86`)

## Command

```sh
rm -rf build-cuda && \
CC=/usr/bin/gcc-12 \
CXX=/usr/bin/g++-12 \
CUDAHOSTCXX=/usr/bin/g++-12 \
CUDACXX=/usr/local/cuda-12.0/bin/nvcc \
  cmake -S . -B build-cuda -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCAFFE_ENABLE_CUDA=ON \
    -DCAFFE_CUDA_ARCHITECTURES=86 && \
cmake --build build-cuda --verbose && \
ctest --test-dir build-cuda --output-on-failure -V
```

Exit status: 0. CTest: 3/3 passed in 0.11 seconds. The Blob and numerical-check
tests passed before the live CUDA probe executed.

## Numerical probe output

```text
cpu_check=PASS
device=NVIDIA RTX A4500
compute_capability=8.6
cuda_runtime=12.0
cuda_allocation=PASS
cuda_kernel=PASS
cublas_version=120001
cublas_fp32=PASS
cublas_bf16=PASS
probe_status=PASS
```

The CUDA kernel result and both 2x2 GEMM results were copied to the host and
compared element-by-element with expected values. BF16 inputs used FP32 cuBLAS
accumulation and FP32 output.

## Negative configuration evidence

Configuring with `CC`, `CXX`, and `CUDACXX` alone failed because NVCC selected
the default GCC 13 and CUDA 12 rejected it as unsupported. Adding
`CUDAHOSTCXX=/usr/bin/g++-12` selected a supported compiler without using
`--allow-unsupported-compiler`.
