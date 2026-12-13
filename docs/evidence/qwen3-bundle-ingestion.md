# Native Qwen3Bundle ingestion (bounded stage02)

Scope: converter-v1 dense Qwen3 bundle validation and lazy CPU FP32 binding,
not model inference. Implemented on `master` over
`d1675444fc4ee1861c4aa815b52dddee1f4a5274`. The initial delegated execution record
below was produced before review. The continuation subsequently reran both full
suites (54 CPU and 90 CUDA-build tests, all passing) and obtained independent
Astra review in session `20261213_044136_75d765`, with actual provider/model
verified as `openai-codex/gpt-6-astra`. No blocking logic or security defects were
found. External stage admission remains the independent controller's decision.

Session identity: `openai-codex/gpt-6-astra` (Codex OAuth invocation). No additional
workers, downloads, model execution, scheduler/config changes, or frozen-verifier
source edits were performed.

## Native behavior

`caffe::Qwen3Bundle` exposes `open(directory)`, `tensors()`, and
`load_f32_cpu(name)` through the installed `caffe/models/qwen3.hpp` header and
ordinary root-build library. Open validates all JSON schemas and configuration
fields, derives the full inventory (including Q width independent of hidden
width), checks BF16 shapes/dtypes/ranges, index mapping/total size, manifest
descriptors/layout/transforms, and all output SHA-256/size records. Duplicate
JSON keys, unsafe shard filenames, final-component symlinks, unsupported
configuration, missing/extra tensors, and nonempty serialized aliases/transforms
fail closed. Provenance strings do not authorize a bundle or require source
files at runtime.

The existing bounded native JSON parser and SHA-256 implementation are shared;
hashing now reads through a bounded 64 KiB callback. Shard integrity checks and
lazy reads use the same retained file descriptors. Both stored tied BF16
payloads are compared completely in bounded chunks before open succeeds. No
FP32 weights are allocated at open. Loads use existing exact BF16 expansion and
cache one owned CPU FP32 allocation per physical parameter, with both tied
names sharing storage. Repeat loads and bundle copies share that cache; returned
Blobs survive owner destruction. Files must remain immutable during use. The
manifest is unsigned consistency data, not an authentication mechanism.

## Observed red/green sequence

Initial frozen baseline:

```sh
python3 -B /home/timonbraun/.hermes/scripts/caffe_acceptance/stage02/probe.py
```

Exit 0 produced `hermes.progress.v1` with all twelve criteria false. Exit 0 alone
is not acceptance.

Product test command, repeated after each slice:

```sh
cmake --build build --target qwen3_bundle_test -j4
ctest --test-dir build -R '^qwen3_bundle$' --output-on-failure
```

| Added test | Observed intended red | Subsequent green |
| --- | --- | --- |
| Native inventory | `Qwen3Bundle API absent`, CTest exit 8 | API/index/shard inventory |
| Every tiny FP32 binding, unknown name, tied cache/lifetime | Link exit 2: undefined `Qwen3Bundle::load_f32_cpu` | Exact bits, cache/address/mutation/lifetime |
| Unsupported activation | `unsupported GELU was accepted at open`, exit 8 | Strict configuration validation |
| Same-count wrong Q projection shape | `wrong projection shape with equal element count was accepted at open`, exit 8 | Config-derived inventory/shape/dtype/index checks |
| Unhashed model edit | `unhashed model edit was accepted at open`, exit 8 | Model/index/shard output integrity |
| Serialized alias declaration | `unsupported manifest alias was accepted at open`, exit 8 | Manifest schema/descriptors/declarations |
| Rehashed unequal tied payload | `unequal tied payload with valid hash was accepted at open`, exit 8 | Full stored-payload equality at open |

Additional repository regression cases cover configuration types/bounds,
manifest/index mutations, same-width F16, duplicate JSON, path traversal,
symlinks, cross-shard ties larger than a comparison chunk, repeat-load cache
across bundle copies, and SHA-256 padding/64 KiB boundaries against hashlib.
These are synthetic regression tests, not real-model acceptance.

## Frozen execution

The admitted-path post-implementation foreground run exceeded the terminal's
600-second overall limit after progressing into real checks. A separate process
was also executing that admitted path and sharing its log; its output was not
used as the completed result. The contract's unchanged authoring-path probe was
then run to completion with its separate build/log directory:

```sh
python3 -B /home/timonbraun/.hermes/caffe-acceptance/stage02/probe.py --self-test
python3 -B /home/timonbraun/.hermes/caffe-acceptance/stage02/probe.py
```

Self-test exit 0: independent fixture/parser positives and negatives; native
legacy BF16 bytes, missing-name and truncated-header tests passed. The self-test
explicitly reports harness coverage, not Qwen3 acceptance.

The first completed run passed eleven criteria; `real_tied_alias` was false
because its two full bundle opens exceeded the frozen 180-second consumer
timeout. No alias mismatch was reported. Refactoring the shared SHA-256 inner
loop to raw fixed arrays (avoiding unoptimized `std::array` indexing calls)
preserved all hashing and validation. A 64 MiB native hash fell from 4.649 s to
1.293 s; both matched hashlib exactly:
`98dc891b284e4d84ac25b0c0a24fdbe39a7f0dbd643ad5e8aa06e02fc6258254`.
Neither probe deadlines nor compiler options were changed.

The final full probe exited 0 with **all twelve criteria true**:

```json
{
  "criteria": {
    "real_f32_binding": true,
    "real_inventory": true,
    "real_tied_alias": true,
    "reject_config_schema": true,
    "reject_inventory_names": true,
    "reject_manifest_index": true,
    "reject_output_hash_size": true,
    "reject_shapes_dtypes": true,
    "reject_unequal_tied_weights": true,
    "tiny_f32_binding": true,
    "tiny_inventory": true,
    "tiny_tied_alias": true
  },
  "schema": "hermes.progress.v1"
}
```

The frozen oracle verified all 311 real tensor descriptors and pinned
source/bundle hashes; complete source-derived FP32 bytes for layer-0 k_proj,
layer-27 q_norm, k_norm and down_proj, and final norm; and real tied-storage
address/mutation/lifetime plus source-derived sample bytes. Full source embedding
payload equality is independently checked by the oracle. Native commands and
exception diagnostics are retained in its `build/probe.log`.

Real inputs are the existing `qwen3-0.6b-caffe-a` bundle and pinned
`Qwen3-0.6B-c1899de289a04d12100db370d81485cdf75e47ca` source under
`/data/timonbraun/model-cache`. Source weights SHA-256:
`f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.

Artifact SHA-256 values for this run:

| Artifact | SHA-256 |
| --- | --- |
| Frozen stage02 probe.py | `b1d3a368b5eb6295555f7f8bafbc790efaba277a3f436b2c2e31bd83c3e94695` |
| Frozen consumer.cpp | `14ede45dd6729bd593da3b111dcaa6ce19f3d831c8a60cf366e9150aecabc93e` |
| Frozen pins.json | `3eece9ca9c92b51f258a8ea446bb4e97518cea885ca5ad43a5009ed93c4be763` |
| Linked authoring-path native consumer (final pass) | `a344002e34c1f2ae1677e42814f6797b031f293b7743aa731ac0fa9b855c66f6` |

## Full suites and packaging

```sh
cmake -S . -B build
cmake --build build -j4
ctest --test-dir build --output-on-failure -j4
cmake --build build-cuda -j4
ctest --test-dir build-cuda --output-on-failure -j4
cmake --install build --prefix "$PWD/build/stage02-install"
git diff --check
```

All commands exited 0. CPU-only: **54/54** CTests; CUDA build: **90/90** CTests,
including existing safetensors FP32 CPU/CUDA consumption tests and the new
bundle regression. The installed header/library were checked. CPU uses GCC
13.3.0 with the existing default build configuration; CUDA uses GCC 12.4.0,
CUDA 12.0 and Release configuration. GPU: NVIDIA RTX A4500, 20,470 MiB,
driver 550.144.03. Logs: `build/stage02-build.log`, `build/stage02-ctest.log`,
`build-cuda/stage02-build.log`, and `build-cuda/stage02-ctest.log` (untracked).

No Qwen operators, tokenizer, intermediates/logits, generation, or successor
stage were implemented. No inference throughput or model-support claim follows
from successful ingestion.
