# Qwen3 text continuation handoff

This is an implementation mission, not a planning loop. Scope is this repository,
`master`, `timonvbraun/caffe`, native Qwen3-0.6B text only. Read `AGENTS.md` and
`docs/architecture.md`. No Qwen-VL, Gemma, AlexNet, unrelated repositories,
Hermes changes, provider credentials/defaults, email or live deployment.

## Implemented checkpoint

`d28ce6a84fcb230c7c67a37101f5938938beb167` adds explicit
`SafetensorsFile::load_f32_cpu`, preserving dtype-preserving `load_cpu`.
Independent exact-diff Astra review approved SHA256
`06fa3ee01d640e55d1295f7951ed832963c0352120addf4155376d973186b3ea`.
The bootstrap reran all 53 CPU-only and 89 CUDA-build CTests successfully.
See `docs/evidence/qwen3-f32-ingestion.md` for red/green evidence and real
q_proj [2048,1024] source-byte comparison on both bundles/backends. This is
weight ingestion, not Qwen inference.

A separate external native consumer also independently verified BF16 loading
and Linear consumption on CPU/CUDA, including the pinned real k_proj
[1024,1024] tensor and source-to-bundle byte equality. Six stage01 criteria
passed. Synthetic harness tests are not real-model acceptance.

## Authorized continuation and lineage

### Bounded stage02 implementation handoff

The native `Qwen3Bundle` API now validates converter-v1 configuration, complete
BF16 inventory, index/manifest/shard agreement, all output sizes and hashes, and
both stored tied-embedding payloads at open. FP32 binding is lazy and cached;
both tied names and repeated loads share owned storage that survives the bundle.
See [stage02 execution evidence](evidence/qwen3-bundle-ingestion.html) for the
observed red/green sequence, frozen probe result and full CPU/CUDA suites.
All twelve frozen stage02 criteria passed; CPU-only and CUDA-build suites passed
54/54 and 90/90 tests respectively. This establishes ingestion only, not Qwen
model execution.

The implementation originated as a delegated uncommitted handoff over
`d1675444f`. The continuation reconciled that handoff and independently reran the
54-test CPU and 90-test CUDA suites, both passing. Independent Astra review
(session `20261213_044136_75d765`, verified `openai-codex/gpt-6-astra`) found no
blocking logic or security defects. No scheduler or frozen-acceptance source
files were edited, and no successor work was started. The external controller
remains authoritative for stage admission; do not advance it based on this
document.

### Retained operational lineage

Historical job `f93fbe3bda1d` remains disabled. Its stored `fire_claim` is present
and null. Public exact-owner release requires a real matching owner; recovery
only addresses abandoned active ledger attempts, whereas this job's only known
attempt was completed. The CLI refused even a name edit (despite exit code 0).
No claim was deleted, no private store rewrite occurred, and no Hermes release
was changed.

ONE successor: `f1673d3c1012`, pinned to `openai-codex/gpt-6-astra`, every 30m.
It preserves the historical full product prompt and original delivery origin.
The finite ceiling is 188 scheduled attempts plus the supervised bootstrap
implementation attempt: at most the 189 remaining attempts authorized. Stop
much earlier when done. Do not replenish the budget or create recursive jobs.

The independent acceptance controller and all frozen tests are outside the
implementation worker's mutation scope:

- `/home/timonbraun/.hermes/caffe-acceptance/current.json`: current contract.
- `/home/timonbraun/.hermes/caffe-acceptance/stageNN/CONTRACT.md`: producer API,
  numerical expectations, and bounded acceptance facts.
- `/home/timonbraun/.hermes/caffe-acceptance/controller.py`: independent
  foreground-authorized handoff process; not a scheduled worker.
- `lineage.json`, `controller-events.jsonl`: retained operational lineage.
- `/home/timonbraun/.hermes/scripts/caffe_acceptance/stageNN/`: complete
  exact-hash copies of frozen verifier source/fixtures admitted by the scheduler.
  These are not wrappers around mutable repository checkers. Scheduler progress
  scripts must resolve under `~/.hermes/scripts`; authoring paths are not valid
  execution paths. The initial blocked activation consumed one attempt before
  any product agent started; that failed ledger record and budget charge remain.

Implementation workers MAY read contracts and run probes. They MUST NOT edit
external verifier source, expectations, manifests, controller, current contract,
job state, or progress counters. Keep `tools/qwen3_text_progress.py` disabled.
No acceptance-only runtime commands or worker-written pass/fail evidence.

The controller verifies actual native execution after an attempt has ended,
checks prior milestones for regressions and clean pushed source, pauses through
supported public APIs, obtains independently reviewed frozen successor tests,
then updates only this job and resumes. It must not rotate after an incomplete
milestone or stagnation/regression pause. A claimed job cannot be edited; no
bypass is authorized. On failure, leave the mission paused and report concrete
execution evidence. Intermediate success is not full-goal acceptance.

## Dependency order and engineering gates

1. Done: explicit BF16/F32 materialization and existing layer consumption.
2. Implemented and independently reviewed: strict native bundle/model inventory,
   hashes, names/shapes/dtypes and tied embeddings, through the frozen stage02 API.
   See the bounded handoff and execution evidence above; external stage admission
   and immutable release approval are separate gates.
3. RMSNorm and per-head Q/K normalization.
4. RoPE.
5. GQA with 16 Q heads, 8 KV heads, head_dim 128; Q width 2048 differs from hidden
   width 1024. Never infer Q width from hidden width.
6. SiLU and gated multiplication/SwiGLU.
7. All 28 layers, fixed-token real-weight intermediates/logits independently
   compared against a reference. Tokenizer is not a prerequisite for this.
8. Pinned tokenizer assets, native BPE/Unicode/special-token/prompt parity.
9. Real native full-prefix greedy prompt-to-text with deterministic IDs/text.
10. Explicit KV cache/session/prefill/decode and full-prefix/cache parity.
11. Final exact-artifact independent acceptance, real CUDA throughput/memory,
    reproduced deterministic conversion, reviewed/pushed code and accurate docs.

Real artifacts already exist outside Git:
`/data/timonbraun/model-cache/Qwen3-0.6B-c1899de289a04d12100db370d81485cdf75e47ca`
and `qwen3-0.6b-caffe-a`, `qwen3-0.6b-caffe-b` in the same cache.
Pinned weights SHA256:
`f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
Tokenizer assets may need a pinned download. Do not commit weights/builds.

Each behavior requires observed TDD red, minimal implementation, CPU/CUDA
numerical tests, independent exact-diff review, coherent commit/push, and
execution evidence. Fetch `origin` and `upstream` separately, then pull
`--ff-only origin master`. Work long enough to cross the current material
capability boundary. When the current contract passes, finish the reviewed
push and end the attempt so the independent controller can hand off.

Astra reviewers must use explicit `hermes chat --provider openai-codex --model
gpt-6-astra`; verify session identity. `delegate_task` may run a different model.
No API keys or fallback providers. No invented `gpt-6.3-astra` identifier.

Report new executable capability, real evidence, or a concrete blocker only;
otherwise include `[SILENT]`. Do not advertise inference from tensor ingestion,
synthetic tests, manifests, commit counts, or a configured schedule. Running
state requires an actual durable execution and verified model/provider.
