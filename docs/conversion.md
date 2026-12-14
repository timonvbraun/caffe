# Model conversion

Conversion is an offline step. It validates local checkpoint data and writes a deterministic bundle for the native runtime; it never downloads models, imports PyTorch or Transformers, executes model-repository code, or uses `trust_remote_code`.

## Qwen3 text weights

`tools/convert_qwen3.py` validates dense Qwen3 causal-language-model configurations and accepts the pinned `Qwen/Qwen3-0.6B` checkpoint at revision `c1899de289a04d12100db370d81485cdf75e47ca`. The source directory must contain regular, non-symlink `config.json` and `model.safetensors` files. Verify the pinned source weight SHA-256 is:

```text
f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b
```

Run the converter from the repository root:

```bash
python3 tools/convert_qwen3.py \
  --source-dir /path/to/Qwen3-0.6B \
  --output-dir /path/to/qwen3-0.6b-caffe \
  --repository Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --expected-weight-sha256 f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b
```

The converter validates every supported configuration field and derives the complete BF16 tensor inventory from it. The pinned checkpoint requires exactly 311 tensors. Missing, unexpected, malformed, overlapping, incorrectly typed, or incorrectly shaped tensors fail conversion. Source files are copied into private verified snapshots before conversion, and payloads are streamed into lexicographically assigned safetensors shards without numerical transformation. On supported Linux hosts publication uses an atomic no-replace rename, so an existing output path is never replaced. Repository and revision arguments are recorded as caller declarations; the supplied SHA-256 is the verified source identity.

The output contains:

- `model.json`: the validated model configuration;
- `weights.index.json`: deterministic tensor-to-shard assignments;
- `weights-*.safetensors`: identity-preserved BF16 tensor payloads, capped at 1 GiB per shard unless one tensor alone exceeds the cap;
- `manifest.json`: source identity and hashes, converter identity, output hashes, and the complete tensor inventory.

Converting the same source with the same arguments in different directories must produce byte-identical files. Shards can be checked with the native loader:

```bash
build/caffe inspect-safetensors /path/to/qwen3-0.6b-caffe/weights-00001-of-00002.safetensors
```

This conversion capability is not yet a Qwen inference support claim. Native tokenizer parity, Qwen3 operators, prefill/decode cache behavior, reference parity, and deterministic text generation remain required before the model is supported.

## Experimental Qwen3 evidence-checker checkpoint

`tools/qwen3_text_progress.py` preserves unfinished evidence-checking work. It is
**not an approved acceptance checker and must not be used to claim Qwen support**.
Its command-line entry point deliberately emits all seven criteria as false,
without reading evidence, building code, or executing inference. There is no CLI
switch to enable the draft evaluator. Native Qwen work proceeds through separately
reviewed behavioral milestones; this draft checker is not their authority.

Internal functions and their tests are retained for reassessment, not as proof
of native model execution. Known unresolved defects are:

- a CUDA-allocating replay program can satisfy the draft's fixed-output checks;
- the reported GPU model name is not independently bound to the observed UUID;
- the isolated build does not receive authenticated source-commit metadata.

The existing positive evaluator test mocks the runtime report and therefore does
not exercise these trust boundaries. Passing this suite proves only the tested
helper behavior. A separate regression ensures the public CLI cannot publish
success even if the draft evaluator returns all true.

This checkpoint preserves work; it does not advance the Qwen inference milestone.
The product goal remains pinned real-checkpoint conversion followed by native
C++ inference, reference parity, deterministic generation, and measured CUDA
execution. Fixing or replacing this experimental checker is not a prerequisite
to implementing and directly testing the missing runtime behavior.
