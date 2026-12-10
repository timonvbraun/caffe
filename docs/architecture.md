# Caffe modernization architecture

Status: implementation plan, not a support claim. Planned by `gpt-6-astra` against historical commit `9b8915401`; curated into the repository after host and model checks.

## Goal

Rebuild Caffe around the original readable vocabulary:

- `Blob`: named typed storage and views.
- `Layer`: one inspectable transformation with shape validation and optional backward behavior.
- `Net`: a named declarative DAG with visible intermediate blobs.
- `Solver`: explicit optimizer, schedule, checkpoint, and resume state.
- `Backend`: allocation, transfer, capabilities, and kernels.

Historical API, prototxt, and `.caffemodel` compatibility are optional. The runtime should stay understandable without inheriting Boost, protobuf, glog, gflags, HDF5, LMDB, LevelDB, OpenCV, cuDNN, or a Python execution engine.

A feature is supported only after the corresponding real command runs and its evidence is checked in.

## Verified starting point

- Fork: `timonvbraun/caffe`, direct work on `master`.
- Historical source: BVLC Caffe commit `9b8915401`.
- Host GPU: NVIDIA RTX A4500, compute capability 8.6, 20,470 MiB.
- Driver: 550.144.03.
- CUDA compilers: 12.0 and 11.7 under `/usr/local`; CUDA 12 is the initial target.
- CMake 3.28.3, Ninja 1.11.1.
- Default GCC 13 is too new for CUDA 12's supported host check. Initial CUDA builds use installed GCC/G++ 11 or 12, without `--allow-unsupported-compiler`.
- Free disk at planning time: about 29 GiB.
- Historical CPU-only configuration fails before compilation because mandatory Boost is absent. We will replace the dependency surface rather than restore it.

Phase 0 must compile and execute a CUDA allocation/kernel/cuBLAS probe before CUDA is called usable.

## Selected model targets

### Qwen

- Checkpoint: `Qwen/Qwen2-VL-2B-Instruct`.
- Pinned planning revision: `1860c46f12b7449d0f5b426a7474ab715342bc65`.
- Safetensors payload reported from repository metadata: 4,418,050,768 bytes (4.115 GiB).
- Public, Apache-2.0 model family.

Initial envelope: one still image, batch one, greedy decoding, at most 2,048 combined positions, at most 128 generated tokens, and an explicit image-token cap. Required model behavior includes the vision tower and merger, dynamic-resolution preprocessing within that cap, multimodal RoPE, visual-token insertion, GQA, and KV-cache decode. A text decoder with an image wrapper does not count.

### Gemma

- Checkpoint: `google/gemma-3-4b-it`.
- Pinned planning revision: `093f9f388b31de276ce2de164bdc2081324b9767`.
- Safetensors payload reported from repository metadata: 8,600,277,880 bytes (8.010 GiB).
- Access-gated under Google's Gemma terms. Authorized access is a precondition; credentials must never enter Git, evidence commands, or manifests.

Gemma 3 4B is selected instead of Gemma 3n E2B. The inspected Gemma 3n E2B payload is larger (10.132 GiB) and its effective-size machinery adds first-pass conversion/runtime complexity. Gemma 3 1B is text-only and is not a substitute.

Required behavior includes the SigLIP vision tower, exact preprocessing and projection, image-token insertion and visibility, Gemma RMSNorm and embedding scaling, explicit head dimensions and Q/K normalization, local/global attention and RoPE behavior, and their KV-cache semantics.

Models are processed sequentially. Source and converted copies may not coexist for both families under the current disk budget.

## Public runtime design

### Blob

`Blob` is runtime typed rather than `Blob<Dtype>`.

- Dtypes: FP32, FP16, BF16, I32, I64, U8; CPU FP64 for numerical tests.
- Checked 64-bit dimensions, strides, offsets, element counts, and byte sizes.
- Shared owned storage with explicit device identity.
- Bounded offset views and explicit contiguity.
- No implicit host/device transfer when requesting a pointer.
- No CUDA headers in public tensor headers.
- Gradient storage exists only when a training plan requests it; inference weights do not automatically get `diff` buffers.

### Layer

A layer owns semantic validation, shape/type inference, forward behavior, optional backward behavior, saved-tensor requirements, and explicit parameter references. It requests operations through an execution context. It does not contain device selection, global CPU/GPU mode, or backend-specific preprocessor branches.

### Net

A net parses a versioned strict JSON graph, validates names/attributes/shapes/dtypes/aliases, checks acyclicity, resolves kernels against a backend, plans temporary and backward storage, and executes a fixed topological order. Reverse traversal implements backward; fan-out gradients accumulate explicitly. Shared parameters have one optimizer state.

Autoregressive prefill/decode state is explicit session state, not hidden layer state.

### Solver

The initial solver is AdamW with explicit seeded initialization, learning-rate schedule, clipping, checkpoint, and full resume state. A checkpoint includes optimizer moments, schedule, RNG, data cursor, iteration, and gradient-accumulation state.

## Declarative graphs

Use strict JSON with checked-in schemas. Keep Caffe's familiar naming:

```json
{
  "schema_version": 1,
  "name": "linear-example",
  "inputs": {"x": {"dtype": "f32", "shape": [2, 16]}},
  "layers": [{
    "name": "projection",
    "type": "Linear",
    "bottom": ["x"],
    "top": ["y"],
    "params": {"weight": "projection.weight", "bias": "projection.bias"},
    "attrs": {"out_features": 32}
  }],
  "outputs": ["y"]
}
```

Unknown attributes, unknown schema versions, unresolved aliases, and unsupported dimensions are errors. Linear weights use logical `[out_features, in_features]`. Model graphs are expanded and inspectable. Python may generate a graph; Python is not required to load or execute one.

## Backend boundary

The backend contract exposes:

- Device enumeration and capability records.
- Allocation/free and explicit copies.
- Queue synchronization and completion events.
- Kernel lookup/preparation by operation version, dtype, layout, shapes, mode, and determinism.
- Workspace size and execution.
- An optional `compile_region` path for graph-oriented systems such as NNAPI.

Preparation fails before execution when unsupported. A CUDA request never silently falls back to CPU.

### CPU

CPU is the correctness reference: straightforward kernels, FP64 gradient checks, and small fixtures. A CPU-only build must compile without discovering CUDA.

### CUDA

CUDA is the first production backend. Use cuBLAS for matrix multiplication and small readable kernels for reductions, norms, activations, embeddings, optimizer updates, and attention support. Start unfused. Use FP32 reductions for low-precision inputs. Do not require cuDNN, CUTLASS, FlashAttention, TensorRT, or a compiler stack for acceptance.

### Future backends

Backend implementation directories may contain platform conditionals; `Blob`, `Layer`, `Net`, model definitions, and solvers may not. Vulkan and Metal fit the buffer/queue/kernel interface. NNAPI uses optional region compilation rather than pretending to be a CUDA-style kernel device. Unimplemented backends report `available: false` and advertise no operators.

## Bundle and conversion format

Use safetensors rather than inventing a tensor binary container:

```text
model.json
graph.json
weights.index.json
weights-00001.safetensors
...
tokenizer/
processor.json
manifest.json
```

The manifest records schema versions, model repository and immutable revision, source file SHA-256/size, converter identity and dependency-lock hash, output hashes, tensor name/shape/dtype/layout, aliases/transforms, license source, and supported runtime envelope. Deterministic content excludes timestamps, hostnames, absolute paths, and credentials.

Python converters are offline tools using pinned NumPy and safetensors libraries. They never import torch/Transformers, execute repository code, load pickle, or use `trust_remote_code`. Runtime loading and execution are C++ and need no Python interpreter.

Conversion rules:

1. Validate architecture and every consumed configuration field.
2. Inventory source tensors before writing.
3. Account for every tensor exactly once or as a documented alias.
4. Reject missing, unexpected, duplicate, malformed, unsupported, overlapping, or out-of-bounds tensors.
5. Preserve BF16 payloads initially; no implicit FP32 expansion or lossy quantization.
6. Use stable tensor ordering and shard boundaries, with <=1 GiB shards unless one tensor is larger.
7. Stream or mmap rather than loading a whole checkpoint.
8. Write atomically and reject incomplete bundles.
9. Record every required permutation or layout transformation.
10. Convert twice in different directories and require byte-identical output.

Download and conversion are separate commands. Converters operate offline on local, hash-verified sources.

## Text and image components

Tokenization and preprocessing are model code, not wrappers.

- Qwen: pinned byte-level BPE, exact special tokens, pretokenization, Unicode behavior, and chat format.
- Gemma: pinned SentencePiece C++ plus explicit added tokens and chat formatting.
- Pinned small PNG/JPEG decoder.
- Precisely specified resize coordinates, interpolation, rounding, channel order, normalization, patch ordering, and image-token insertion.
- No arbitrary Jinja evaluation or downloaded Python.
- Reject unsupported tokenizer or processor metadata.

Parity starts at token IDs and normalized image tensors before full-model debugging.

## Plugin interface

Expose a small versioned C ABI, not C++ object layouts:

```c
caffe_status caffe_plugin_init_v1(
    const caffe_host_api_v1* host,
    caffe_plugin_api_v1* plugin);
```

Structures carry ABI version and size. Use fixed-width integers, opaque handles, length-delimited arrays/strings, explicit ownership, host allocators, status codes, and bounded diagnostics. No STL, exceptions, RTTI, or compiler-specific classes cross the boundary.

Plugins may register namespaced layer schemas/implementations, kernels for an existing backend, or a backend capability/provider table. Device resources use versioned backend-specific extensions. Load plugins only from explicit paths; reject duplicate registrations and incompatible versions; keep libraries loaded until all objects and work are destroyed.

Acceptance is an out-of-tree `Scale` layer built against the installed package and executed from a JSON graph, plus a separate small backend/provider registration example. Do not claim stable ABI beyond tested toolchains.

## Tiny GPT training target

Initial model:

- Byte vocabulary 256.
- Six decoder blocks.
- Width 384, six heads.
- MLP width 1,536.
- Context 256.
- Learned positions, pre-LayerNorm, GELU.
- Tied input/output embeddings.
- Dropout disabled.
- FP32 training first.
- AdamW and gradient clipping.
- About 10.84 million parameters.

Use a pinned, checksummed tiny Shakespeare corpus with byte-preserving preprocessing and fixed train/validation split.

Acceptance:

- Train from random initialization for at least 2,000 optimizer updates on the A4500.
- Finite losses and gradients.
- Fixed-minibatch overfit reaches cross-entropy below 0.1.
- Held-out loss improves by at least 20% from initialization.
- Every parameter group receives tested updates.
- Save/reload and exact resume of optimizer, scheduler, RNG, data cursor, and accumulation state.
- Generate a recorded sample from the saved checkpoint.
- Peak VRAM below 18 GiB.
- Record seed, initial/final losses, tokens/s, wall time, peak memory, and generated token IDs/text.

## Phases

### 0. Lock prerequisites

- Host/toolchain and storage report.
- CPU and CUDA compile/run probes, including cuBLAS FP32 and BF16 GEMMs.
- Locked model revisions and dependency hashes.
- Gemma authorized-access decision.

### 1. One graph, two backends

Replacement CMake targets; `Blob`; registries; graph validation; CPU/CUDA `Linear`, `Add`, and simple loss; `caffe inspect` and `caffe run`. Gate on CPU/CUDA parity, intermediate inspection, malformed-graph rejection, and CPU-only build.

### 2. Training

Vertical slices: linear regression and AdamW; embedding/norm/GELU/causal attention/cross-entropy; one transformer block; full tiny GPT; checkpoint/resume and sampling. Each behavior begins with a failing test.

### 3. Qwen image inference

Safetensors loader; synthetic deterministic converter; actual conversion; tokenizer/image parity; vision tower/merger parity; decoder prefill/cache parity; real image-plus-text generation. Require deterministic actual conversion, no delegated inference, image-substitution sensitivity, named intermediate comparisons, repeatable tokens, and measured memory.

### 4. Gemma image inference

Repeat the vertical sequence with authorized pinned weights, including tests that cross local-attention boundaries and exercise global layers and image visibility masks. Qwen passing does not count for Gemma.

### 5. Extension boundary

Installed SDK/CMake package, plugin ABI, out-of-tree layer/backend examples, capability reporting, ABI rejection/lifetime tests, and scan proving core/layers/models/solvers contain no backend-specific preprocessor branches.

### 6. Documentation and reproduction

Build, training, conversion, models, backends, plugins, limitations, and evidence on `gh-pages`. Reproduce from a clean checkout, publish source commit, and fetch/link-check the live site.

## Numerical and evidence gates

Fast tests cover shape/byte overflow, view bounds, graph validation, safetensors corruption, converter determinism, tokenizer cases, and plugin rejection. CPU/CUDA tests cover forward parity, FP64 finite differences, CUDA backward, masked softmax, repeated embedding indices, tied-gradient accumulation, optimizer/resume, BF16 conversion, and KV-cache indexing. Model tests compare token IDs, normalized pixels, vision states, projected embeddings, decoder states/logits, greedy generation, image substitution, and attention-window boundaries.

Starting tolerances:

- FP32 small kernels: `atol=1e-5`, `rtol=1e-4`.
- FP64 finite differences: normalized error <= `1e-4`, excluding documented nondifferentiable points.
- BF16: freeze operation-specific tolerances against independent reference fixtures before acceptance tests; report max absolute error, normalized RMS error, and logit-ranking agreement.

Every acceptance run records Git commit/dirty state, executable hash, compiler/dependency/CUDA/driver versions, device, model revision and bundle hashes, converter identity, input hashes, exact command/configuration, seed, exit status, loss or timing results, peak GPU/host/disk use, token IDs/output, and reference statistics.

## Active historical surface

Retain license/attribution, Git history, conceptual vocabulary, named dataflow, declarative networks, explicit training, gradient-check practice, and CPU/GPU parity. Replace the build, `SyncedMemory`, templated blobs, global mode, CPU/GPU virtual split, static macros, protobuf coupling, solver serialization, Boost.Python, and documentation deployment.

Remove obsolete integrations from the active build immediately. Delete historical source only after replacement gates pass; keep the baseline linked through Git history. Source remaining in the tree is not evidence that behavior is supported.

## Documentation publication

Source documentation stays on `master`; generated static files go to `gh-pages`. Target URL: `https://timonvbraun.github.io/caffe/`. Do not inherit `caffe.berkeleyvision.org` CNAME. Build and link-check before publishing, serialize deployments, include source commit and support status, and verify the public URL after push.

## Completion definition

The project is complete only when tiny GPT genuinely trains from scratch locally, both pinned multimodal checkpoints genuinely perform image-conditioned inference locally, actual conversions are deterministic, runtime needs neither Python nor torch, backend isolation is tested, an out-of-tree plugin runs, and the documentation is live. Access, compiler, storage, or reference failures remain explicit blockers rather than reasons to weaken a milestone.
