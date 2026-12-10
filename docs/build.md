# Native build

The repository root is the only supported CMake entry point. The default build
is CPU-only and does not discover or require CUDA or any historical Caffe
dependency.

## CPU-only build

```sh
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --verbose
ctest --test-dir build-cpu --output-on-failure
```

## CUDA prerequisite probe

CUDA 12 rejects this host's default GCC 13. Select GCC 12 for C++, CUDA host
compilation, and NVCC without bypassing CUDA's compiler check:

```sh
CC=/usr/bin/gcc-12 \
CXX=/usr/bin/g++-12 \
CUDAHOSTCXX=/usr/bin/g++-12 \
CUDACXX=/usr/local/cuda-12.0/bin/nvcc \
  cmake -S . -B build-cuda -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCAFFE_ENABLE_CUDA=ON \
    -DCAFFE_CUDA_ARCHITECTURES=86
cmake --build build-cuda --verbose
ctest --test-dir build-cuda --output-on-failure -V
```

The CUDA test runs host arithmetic, a CUDA allocation and custom kernel, and
cuBLAS FP32 and BF16 matrix multiplication. Each numerical result is copied
back and checked against an independent host-side expected matrix. Any failed
CUDA or cuBLAS call terminates the probe; there is no CPU fallback.

## Install

```sh
cmake --install build-cpu --prefix /path/to/prefix
```

The install contains the native `caffe` archive, public Blob and numerical-check
headers, a `CaffeConfig.cmake` package exporting `Caffe::caffe`, and the native
`caffe` command. Verify the installed command with:

```sh
/path/to/prefix/bin/caffe --version
```
