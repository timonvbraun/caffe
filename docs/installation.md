---
title: Installation
---

# Installation

Prior to installing, have a glance through this guide and take note of the details for your platform.
The historical installation notes cover Ubuntu 16.04–12.04, OS X 10.11–10.8, and AWS.
The supported native build is documented in [Native build](build.html).

**Historical step-by-step instructions**:

- [Ubuntu installation](install_apt.html) *the standard platform*
- [Debian installation](install_apt_debian.html) *install caffe with a single command*
- [OS X installation](install_osx.html)
- [RHEL / CentOS / Fedora installation](install_yum.html)
- [Windows](https://github.com/BVLC/caffe/tree/windows) *see the Windows branch led by Guillaume Dumont*
- [OpenCL](https://github.com/BVLC/caffe/tree/opencl) *see the OpenCL branch led by Fabian Tschopp*
- [AWS AMI](https://aws.amazon.com/marketplace/pp/B01M0AXXQB) *official deep learning amazon machine image from AWS*

**Overview**:

- [Prerequisites](#prerequisites)
- [Compilation](#compilation)
- [Hardware](#hardware)

## Prerequisites

The default CPU build requires CMake 3.24 or newer, a C++17 compiler, and a
supported build tool such as Ninja. It does not discover historical Caffe
dependencies. The CUDA prerequisite probe additionally requires CUDA 12 and
cuBLAS; the exact supported host-toolchain selection is documented in
[Native build](build.html).

## Compilation

The repository-root `CMakeLists.txt` is the only supported build entry point.
Use the configure, build, test, and install commands in
[Native build](build.html). Historical build systems and dependency installers
have been removed rather than retained as compatibility surfaces.

## Hardware

**Laboratory Tested Hardware**: Berkeley Vision runs Caffe with Titan Xs, K80s, GTX 980s, K40s, K20s, Titans, and GTX 770s including models at ImageNet/ILSVRC scale. We have not encountered any trouble in-house with devices with CUDA capability >= 3.0. All reported hardware issues thus-far have been due to GPU configuration, overheating, and the like.

**CUDA compute capability**: devices with compute capability <= 2.0 may have to reduce CUDA thread numbers and batch sizes due to hardware constraints. Brew with caution; we recommend compute capability >= 3.0.

Once installed, check your times against our [reference performance numbers](performance_hardware.html) to make sure everything is configured properly.

Ask hardware questions on the [caffe-users group](https://groups.google.com/forum/#!forum/caffe-users).
