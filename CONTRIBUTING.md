# Contributing

Caffe modernization changes follow the repository's [operating rules](AGENTS.md) and [architecture and acceptance plan](docs/architecture.md). Read both before changing code or documentation.

## Scope

Preserve Caffe's readable concepts—`Blob`, `Layer`, `Net`, declarative graphs, and explicit solvers—without restoring obsolete dependencies or a parallel compatibility runtime. The repository-root `CMakeLists.txt` is the only supported build entry point.

Do not claim model, backend, training, conversion, or plugin support from synthetic fixtures alone. A feature is supported only after its documented real acceptance command has run and reproducible evidence has been recorded.

## Changes

Keep each change coherent and dependency ordered. For behavior changes:

1. Write one focused failing test and observe the intended failure.
2. Implement the smallest complete behavior that passes it.
3. Run the focused test and relevant CPU/CUDA suites.
4. Refactor only while tests remain green.
5. Review the diff for logic, security, generated artifacts, binaries, credentials, and unsupported claims.

Removal-only changes must leave the root CPU and CUDA builds green and must search for stale references to the deleted surface.

## Build and test

Use the commands in [docs/build.md](docs/build.md). A normal CPU verification is:

```sh
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu
ctest --test-dir build-cpu --output-on-failure
```

When reporting a problem, include a minimal reproducer, the source revision, exact configure/build/test commands, compiler and CMake versions, operating system, relevant CUDA/driver/device information, and complete error output. Never attach credentials, private model access tokens, generated checkpoints, or downloaded weights.

## Attribution

Retain the BSD license, contributor history, and attribution to the original BVLC Caffe project. See [LICENSE](LICENSE) and [CONTRIBUTORS.md](CONTRIBUTORS.md).
