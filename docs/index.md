---
title: Caffe modernization
---

# Caffe

This fork is rebuilding [BVLC Caffe](https://github.com/BVLC/caffe) around its readable core vocabulary: `Blob`, `Layer`, `Net`, declarative graphs, and explicit solvers. Historical wire compatibility and obsolete dependencies are not goals when they conflict with a small, inspectable native runtime.

## Current verified surface

The repository-root CMake project currently builds a small native library, focused native tests, install/package metadata, and an optional CUDA 12 prerequisite probe. The native `caffe inspect GRAPH.json` command validates a strict schema-v1 graph and prints its named inputs, ordered layers, and outputs. `caffe run GRAPH.json --input NAME=VALUE,...` executes f32 inputs on the explicitly selected CPU or CUDA backend and prints named outputs; repeatable `--inspect BLOB` options select named intermediate blobs instead. The CUDA probe executes allocation, a custom kernel, and cuBLAS FP32/BF16 matrix multiplication without CPU fallback.

Everything else in the architecture plan remains planned work until its real acceptance command has run. Tiny fixtures and prerequisite probes are not evidence of pretrained-model or training support.

## Documentation

- [Native build and installation](build.html)
- [Architecture and acceptance plan](architecture.html)
- [Phase 0 CUDA probe evidence](evidence/phase0-cuda-probe.html)
- [Repository operating rules](https://github.com/timonvbraun/caffe/blob/master/AGENTS.md)
- [Contributing](https://github.com/timonvbraun/caffe/blob/master/CONTRIBUTING.md)

## Heritage

Caffe was created by Yangqing Jia and developed by Berkeley AI Research (BAIR), the Berkeley Vision and Learning Center (BVLC), and community contributors. It is released under the [BSD 2-Clause license](https://github.com/timonvbraun/caffe/blob/master/LICENSE). Historical contributors remain credited in the repository.

Please cite the original framework when it supports your work:

```bibtex
@article{jia2014caffe,
  Author = {Jia, Yangqing and Shelhamer, Evan and Donahue, Jeff and Karayev, Sergey and Long, Jonathan and Girshick, Ross and Guadarrama, Sergio and Darrell, Trevor},
  Journal = {arXiv preprint arXiv:1408.5093},
  Title = {Caffe: Convolutional Architecture for Fast Feature Embedding},
  Year = {2014}
}
```
