---
title: Capabilities
---

# What Caffe can do

This page separates behavior that has actually run from behavior that is being implemented or merely planned. A passing fixture is useful engineering evidence; it is not automatically evidence that a pretrained model works.

## Capability map

| Area | Status | Verified behavior | Current boundary |
|---|---|---|---|
| Native build | <span class="status verified">Verified</span> | One root CMake build, installable library/CLI/package metadata, CPU-only build without CUDA discovery | Linux is the exercised host |
| CPU backend | <span class="status verified">Verified</span> | Allocation, copies, and readable correctness-reference kernels | Performance is not the primary CPU goal |
| CUDA backend | <span class="status verified">Verified</span> | Native allocation, custom kernels, cuBLAS FP32 matrix multiplication, no silent CPU fallback | RTX A4500 / compute capability 8.6 is the acceptance host; the separate prerequisite probe exercised BF16-input/FP32-accumulation, but BF16 is not a runtime-kernel claim |
| Declarative graphs | <span class="status verified">Verified</span> | Strict schema-v1 JSON validation, named DAG execution, named outputs and selected intermediate blobs | The existing generic graph surface does not yet contain all Qwen operations |
| Training | <span class="status verified">Verified</span> | Native CUDA Tiny GPT training, AdamW, finite gradients, all parameter groups changed, exact resume | Tiny GPT proves runtime training—not pretrained Qwen quality |
| Safetensors | <span class="status verified">Verified</span> | Strict F16/BF16/F32/F64/I32/I64/U8 parsing; dtype-preserving load; explicit BF16/F32→FP32 materialization | Other casts fail explicitly |
| Qwen conversion | <span class="status verified">Verified</span> | Pinned Qwen3-0.6B config and 311-tensor BF16 inventory converted into deterministic shards and manifest | Conversion does not execute the model |
| Qwen bundle ingestion | <span class="status verified">Verified</span> | All output hashes/sizes, tensor names/shapes/dtypes, tied payload equality, lazy FP32 binding, shared tied storage | No Qwen logits or generation yet |
| Qwen numerical model | <span class="status building">Building</span> | Dependency path and real weights are available | RMSNorm, RoPE, GQA, SwiGLU composition and full 28-layer execution remain |
| Qwen tokenizer/generation | <span class="status building">Building</span> | Acceptance behavior is specified | Native tokenizer parity, EOS handling, generation, and KV cache remain |
| Qwen3-VL | <span class="status planned">Planned</span> | Pinned target and runtime envelope documented | No image-plus-text model execution claim |
| Gemma multimodal | <span class="status planned">Planned</span> | Pinned target and runtime envelope documented | No model execution claim |
| AlexNet migration | <span class="status planned">Planned</span> | Original artifact hashes and bounded oracle specified | Offline importer and historical-reference comparison remain |
| Plugins | <span class="status planned">Planned</span> | Narrow registry direction documented | No ABI-stability promise |

## Verified numerical layers

The current native layer/runtime surface includes the components used by generic graphs and Tiny GPT, including:

- linear projection and embedding;
- addition and residual paths;
- layer normalization;
- GELU;
- explicit split/merge-head layout transforms;
- causal equal-head self-attention;
- cross-entropy and mean-squared-error losses;
- forward/backward execution and AdamW solver state.

Qwen requires related but materially different semantics—RMSNorm rather than LayerNorm, grouped-query attention rather than equal Q/K/V head counts, rotary position application, and SiLU-gated MLPs. Those differences will be implemented and tested as explicit semantics rather than papered over with configuration flags; they are not yet available in the runtime.

## Evidence standard

Caffe uses five labels for progress:

1. **Synthetic component parity** — a small fixture proves a numerical operation.
2. **Real-weight ingestion** — the pinned model's actual tensors are validated and consumed.
3. **Real-model logits** — a full pretrained forward pass matches an independent reference.
4. **Real generation** — prompt-to-token/text execution runs natively and deterministically.
5. **Full acceptance** — conversion reproducibility, reference parity, accelerator execution, hashes, throughput, memory, and limitations are recorded together.

Qwen is currently at **real-weight ingestion**. Tiny GPT has full acceptance for its bounded native-training milestone.

## Non-goals and explicit limitations

- Passing converter tests is not treated as pretrained-model inference.
- Reading BF16 weights is not treated as calculating Qwen logits.
- Python may prepare deterministic offline artifacts; it does not own runtime graph semantics or model execution.
- A CUDA backend never silently delegates an unsupported operation to CPU.
- Historical protobuf/prototxt compatibility is not the native format.
- Vulkan, Metal, and NNAPI may report capabilities in the future but are not advertised as implemented backends.
- Model weights, generated bundles, build trees, and credentials are not stored in Git.

See [results](results.html) for actual outputs and [architecture](architecture.html) for the complete acceptance plan.
