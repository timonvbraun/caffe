---
title: Model graphs — the deterministic prototxt idea
---

# Is Qwen a deterministic “prototxt”?

**Conceptually, yes. Literally, no.**

Historical Caffe used protobuf text files—usually called `prototxt`—to describe a network as named layers, their inputs and outputs, parameters, and attributes. That readable, declarative role is worth preserving.

Modern Caffe uses **strict, versioned JSON** for that role instead of protobuf text syntax. A Qwen model can therefore be described as the modern deterministic equivalent of a prototxt: an expanded, inspectable graph whose bytes are reproducible from pinned inputs.

> A more precise phrase is **deterministic declarative model graph**. “Deterministic prototxt” is a useful analogy, but it must not imply that the runtime accepts historical `.prototxt` files or that a graph alone contains the whole model.

## What the graph does—and does not—contain

The graph describes computation:

- ordered, named layers;
- named blobs flowing between layers;
- parameter references;
- exact operation attributes;
- explicit outputs and inspectable intermediate values.

A reproducible Qwen model also needs a pinned **bundle**:

| Artifact | Responsibility |
|---|---|
| `graph.json` | Expanded computation and parameter references |
| `model.json` | Architecture dimensions and supported model envelope |
| `weights.index.json` | Every tensor's shard assignment |
| `weights-*.safetensors` | Immutable tensor payloads |
| `tokenizer/` | Pinned vocabulary, merges, special tokens, and prompt behavior |
| `manifest.json` | Source revision, hashes, inventory, converter identity, and output hashes |

The pair—**declarative graph plus verified bundle**—is the useful modern analogue of historical `prototxt + caffemodel`, with the tokenizer and provenance made explicit rather than implicit.

## Worked Qwen example

The following is an illustrative excerpt of the intended expanded representation for one Qwen3 decoder block. The exact Qwen operation types shown here are still under implementation; this is a design example, not a currently executable support claim.

```json
{
  "schema_version": 1,
  "name": "qwen3-0.6b",
  "inputs": {
    "token_ids": {"dtype": "i64", "shape": [1, "sequence"]},
    "positions": {"dtype": "i64", "shape": [1, "sequence"]}
  },
  "layers": [
    {
      "name": "token_embedding",
      "type": "Embedding",
      "bottom": ["token_ids"],
      "top": ["hidden.0"],
      "params": {"weight": "model.embed_tokens.weight"}
    },
    {
      "name": "block.0.input_norm",
      "type": "RMSNorm",
      "bottom": ["hidden.0"],
      "top": ["block.0.normalized"],
      "params": {"weight": "model.layers.0.input_layernorm.weight"},
      "attrs": {"epsilon": 0.000001}
    },
    {
      "name": "block.0.attention",
      "type": "GroupedQueryAttention",
      "bottom": ["block.0.normalized", "positions"],
      "top": ["block.0.attention_output"],
      "params": {
        "query": "model.layers.0.self_attn.q_proj.weight",
        "key": "model.layers.0.self_attn.k_proj.weight",
        "value": "model.layers.0.self_attn.v_proj.weight",
        "output": "model.layers.0.self_attn.o_proj.weight",
        "query_norm": "model.layers.0.self_attn.q_norm.weight",
        "key_norm": "model.layers.0.self_attn.k_norm.weight"
      },
      "attrs": {
        "query_heads": 16,
        "key_value_heads": 8,
        "head_dimension": 128,
        "rope_theta": 1000000
      }
    },
    {
      "name": "block.0.attention_residual",
      "type": "Add",
      "bottom": ["hidden.0", "block.0.attention_output"],
      "top": ["block.0.post_attention"]
    },
    {
      "name": "block.0.post_attention_norm",
      "type": "RMSNorm",
      "bottom": ["block.0.post_attention"],
      "top": ["block.0.mlp_input"],
      "params": {"weight": "model.layers.0.post_attention_layernorm.weight"},
      "attrs": {"epsilon": 0.000001}
    },
    {
      "name": "block.0.mlp",
      "type": "SwiGLU",
      "bottom": ["block.0.mlp_input"],
      "top": ["block.0.mlp_output"],
      "params": {
        "gate": "model.layers.0.mlp.gate_proj.weight",
        "up": "model.layers.0.mlp.up_proj.weight",
        "down": "model.layers.0.mlp.down_proj.weight"
      }
    },
    {
      "name": "block.0.output",
      "type": "Add",
      "bottom": ["block.0.post_attention", "block.0.mlp_output"],
      "top": ["hidden.1"]
    }
  ],
  "outputs": ["hidden.1"]
}
```

The full graph expands this pattern through all 28 decoder blocks, then applies final RMS normalization and a vocabulary projection tied to the token embedding storage.

## Why “deterministic” matters

A deterministic model description means:

1. The source model repository and revision are pinned.
2. Every consumed config field is validated.
3. Layer and tensor names have one canonical ordering.
4. Numeric attributes use canonical representations.
5. Unknown fields, missing tensors, and unsupported transforms fail closed.
6. Conversion in separate directories produces byte-identical output.
7. The manifest records hashes for every resulting artifact.

It does **not** mean every GPU execution is automatically bit-identical across hardware and toolchains. Runtime determinism has its own contract: fixed kernels, explicit seeds, defined tolerances where bit equality is not available, and checked output evidence.

## Why JSON rather than literal prototxt

- No protobuf runtime is required to inspect or execute a model.
- Strict schemas make unknown versions and attributes explicit errors.
- Deterministic serialization and hashing are straightforward.
- Model converters can generate a fully expanded graph without becoming a runtime dependency.
- Parameters, tokenizer artifacts, and provenance remain separate, inspectable data.

Historical `.prototxt` and `.caffemodel` files are handled only by bounded offline migration tools where required—such as the pinned AlexNet migration oracle. They are not the native runtime format.

## Inspectability in practice

A graph is useful only if the runtime preserves its names. Caffe's native execution model therefore exposes named intermediate blobs and keeps backend selection separate from layer semantics. The intended Qwen debugging workflow is:

```text
fixed token IDs
  → token embedding
  → block.0 normalized input
  → block.0 Q/K/V and attention output
  → selected later block states
  → final normalized state
  → logits
```

Each boundary can be compared with an independent reference before text decoding is added. This is the same practical virtue that made prototxt valuable: the model is a sequence of named, inspectable transformations rather than one opaque engine call.
