# Explicit Qwen3 FP32 tensor ingestion

Scope: first ingestion slice only, based on clean master
`1ce2f603e5a9584616d970800893ef2deda5389e`. No Qwen model inference,
tokenizer, attention, KV cache, or text-generation support is claimed.

`SafetensorsFile::load_f32_cpu(name)` accepts F32 and BF16 only. F32
bits are preserved; BF16 bits become the upper half of FP32 without rounding.
The existing `load_cpu` remains dtype-preserving. Unsupported F16, F64,
I32, I64 and U8 materialization throws `std::invalid_argument`; missing
names retain `std::out_of_range`. CPU ownership and shape are retained.
The implementation holds one source BF16 tensor and its FP32 result during
expansion, not the entire checkpoint. CUDA transfer is explicit in the caller.

## Red and green

Commands executed in `/home/timonbraun/caffe`:

```sh
cmake -S . -B build -DCAFFE_ENABLE_CUDA=OFF
cmake --build build --target safetensors_f32_test -j 4
```

With the new tests but before implementation, compilation exited 2:
`const class caffe::SafetensorsFile has no member named load_f32_cpu`.
An initial attempt before CMake regeneration reported no such build target;
that was not counted as the behavioral red. The observed missing-API failure
was followed by the declaration and implementation, not a prewritten stub.

```sh
cmake --build build -j 6
ctest --test-dir build --output-on-failure -j 4
cmake -S . -B build-cuda -DCAFFE_ENABLE_CUDA=ON
cmake --build build-cuda -j 6
ctest --test-dir build-cuda --output-on-failure -j 2
```

All commands after implementation exited 0. CPU-only suite: 53/53 passed
(1.45 seconds). CUDA-enabled suite: 89/89 passed (22.54 seconds in the final rerun).
GPU: NVIDIA RTX A4500; driver 550.144.03.

The focused tests cover all 65,536 BF16 bit patterns (including signed zeros,
subnormals, infinities and NaN payloads), bit-preserving F32 special values,
empty tensors, scalars, missing names, all other loader-supported dtypes,
and unchanged raw BF16 bytes/dtype. Both F32 and BF16 materialized matrices
are consumed by the existing EmbeddingLayer on CPU and CUDA with exact,
independent hand-written output expectations, including repeated row IDs.

## Real source-byte oracle

```sh
for backend in cpu cuda; do
  executable=build/safetensors_f32_test
  if [ "$backend" = cuda ]; then executable=build-cuda/safetensors_f32_test; fi
  python3 tests/qwen3_f32_ingestion.py \
    --source /data/timonbraun/model-cache/Qwen3-0.6B-c1899de289a04d12100db370d81485cdf75e47ca/model.safetensors \
    --bundle /data/timonbraun/model-cache/qwen3-0.6b-caffe-a \
    --bundle /data/timonbraun/model-cache/qwen3-0.6b-caffe-b \
    --executable "$executable" --backend "$backend" || exit
done
```

Both invocations exited 0. Both bundles passed on both backends:

```text
tensor=model.layers.0.self_attn.q_proj.weight elements=2097152 materialization_max_abs_error=0 embedding_max_abs_error=0
```

The shape is `[2048,1024]`. Every materialized element is compared bit-for-bit
against a temporary FP32 reference decoded directly from the pinned source
checkpoint, using Python integer sign/exponent/fraction and `math.ldexp`,
not the C++ loader or converter. The native test also gathers rows 2047, 0,
and 2047 with the existing EmbeddingLayer and compares against source-derived
values. The projection matrix is intentionally treated as an embedding table
for this ingestion check; this is not execution of Qwen attention or a claim
that Qwen uses this projection as its token embedding.

SHA-256 identities from the actual runs:

| Artifact | SHA-256 |
| --- | --- |
| Original checkpoint | `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b` |
| Selected original BF16 tensor bytes | `7592f6e783c400f502653f77d9b483cb03e96c3061af16f538da0d695d21bc53` |
| Independent FP32 reference | `af66f4cd229206bfefa3e460a300322ab951ba161598c132034b5de2cb7fd795` |
| Both bundle indices | `6cfb40a2a5c8ee24e31f56f89fbfcb876d54ceb7d2340f6528ae18e88a265ff4` |
| Both selected shards | `f06ca1c04031975fec8d8bf529b9acb04383a3601c203b2fa8cf579158c0530c` |
| CPU test executable | `e7749fe8eed28dcc9605dd2e086dfcc34107b8ab476e7d78d56bc9054cc9e862` |
| CUDA test executable | `4f0ed7f31834c2df75f892e19b47f63dffbe2715220213417ad4c1894a08f21a` |

Generated references are temporary and removed by the harness. Checkpoints,
bundles, binaries and raw run logs are not checked in. The real-artifact test
is opt-in, so routine CTest does not depend on private cache paths or downloads.
External acceptance is a separate parent-owned gate.

Independent review identified a non-blocking oracle shape gap: equal-size
reshapes could pass the real-tensor comparison. The native real-artifact test
now requires the pinned tensor name and exact `[2048,1024]` shape independently
of the bundle. Both full suites and all four real-bundle/backend combinations
were rerun successfully after this correction; executable hashes above are
from that final run. Final exact-diff review identity is supplied with the
commit handoff rather than recursively modifying the reviewed diff.
