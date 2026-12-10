# Modern prerequisite probes

This standalone CMake project verifies the host/toolchain prerequisites for the
modern runtime without configuring historical Caffe or its obsolete dependency
surface. It is an acceptance probe, not yet a reusable backend.

## CUDA 12 / RTX A4500

CUDA 12 rejects the host's default GCC 13. Configure both the C++ compiler and
NVCC host compiler explicitly; do not bypass CUDA's compiler check:

```sh
rm -rf build-modern
CC=/usr/bin/gcc-12 \
CXX=/usr/bin/g++-12 \
CUDAHOSTCXX=/usr/bin/g++-12 \
CUDACXX=/usr/local/cuda-12.0/bin/nvcc \
  cmake -S modern -B build-modern -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-modern --verbose
ctest --test-dir build-modern --output-on-failure -V
```

The test runs host arithmetic, a CUDA allocation and custom kernel, and cuBLAS
FP32 and BF16 matrix multiplication. Each numerical result is copied back and
checked against an independent host-side expected matrix. Any failed CUDA or
cuBLAS call terminates the probe; there is no CPU fallback.
