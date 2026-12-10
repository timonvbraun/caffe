# Caffe

This repository is a deliberate modernization of [BVLC Caffe](https://github.com/BVLC/caffe). It preserves Caffe's compact, inspectable vocabulary—`Blob`, `Layer`, `Net`, explicit solvers, and declarative model graphs—while replacing the historical dependency and execution stack.

## Current status

Modernization is in progress. The repository-root CMake build currently provides:

- a small native C++ library with the initial runtime-typed `Blob`;
- a deterministic backend registry with CPU device capability reporting;
- an installable native `caffe` CLI with version reporting, strict JSON graph
  inspection, explicit CPU/CUDA execution of f32 graph inputs, and named
  intermediate-blob output;
- checked numerical helpers;
- CPU-only configuration with no CUDA discovery;
- an optional CUDA 12 prerequisite probe covering allocation, a custom kernel, and cuBLAS FP32/BF16 matrix multiplication;
- focused native tests and installable CMake package metadata.

This list reports only behavior exercised by the current build and tests. The planned runtime, training, model conversion, multimodal inference, plugin interface, and historical AlexNet migration oracle are not support claims until their acceptance commands have run and evidence has been recorded.

## Build

See [docs/build.md](docs/build.md) for the supported CPU and CUDA commands. The repository root is the only supported CMake entry point.

```sh
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu
ctest --test-dir build-cpu --output-on-failure
build-cpu/caffe inspect path/to/graph.json
build-cpu/caffe run path/to/graph.json \
  --input left=1,2,3 --input right=0.5,1.5,-1
# Add --inspect BLOB (repeatable) to print selected intermediate blobs.
```

## Design and acceptance plan

[docs/architecture.md](docs/architecture.md) is the canonical architecture, model-selection, migration, and acceptance plan. [AGENTS.md](AGENTS.md) records the repository operating rules.

## Heritage, license, and citation

Caffe was created by Yangqing Jia during his PhD at UC Berkeley and developed by Berkeley AI Research (BAIR), the Berkeley Vision and Learning Center (BVLC), and community contributors. The project remains available under the [BSD 2-Clause license](LICENSE); see [CONTRIBUTORS.md](CONTRIBUTORS.md) for historical contributors.

If Caffe helps your research, cite:

```bibtex
@article{jia2014caffe,
  Author = {Jia, Yangqing and Shelhamer, Evan and Donahue, Jeff and Karayev, Sergey and Long, Jonathan and Girshick, Ross and Guadarrama, Sergio and Darrell, Trevor},
  Journal = {arXiv preprint arXiv:1408.5093},
  Title = {Caffe: Convolutional Architecture for Fast Feature Embedding},
  Year = {2014}
}
```
