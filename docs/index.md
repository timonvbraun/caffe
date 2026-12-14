---
title: Caffe modernization
---

<span class="hero-kicker">Native · inspectable · deterministic</span>

# Caffe, rebuilt for models you can understand

<p class="hero-copy">A compact C++ runtime that keeps Caffe's readable vocabulary—<code>Blob</code>, <code>Layer</code>, <code>Net</code>, and <code>Solver</code>—while replacing the historical dependency stack with explicit CPU/CUDA execution, strict model bundles, and evidence-backed support claims.</p>

<div class="cards">
  <a class="card" href="concepts.html"><strong>The modern prototxt idea</strong><span>See how a pinned Qwen graph becomes a deterministic, expanded, inspectable model specification.</span></a>
  <a class="card" href="usage.html"><strong>Build and run it</strong><span>CPU and CUDA builds, graph inspection, execution, training, and offline conversion.</span></a>
  <a class="card" href="results.html"><strong>See actual outputs</strong><span>Training curves, generated tokens, model-bundle inventory, and recorded execution evidence.</span></a>
</div>

## What works now

- <span class="status verified">Verified</span> Native CPU and CUDA allocation, transfer, kernels, and cuBLAS execution without silent CPU fallback.
- <span class="status verified">Verified</span> Strict JSON graph inspection and execution with named intermediate blobs.
- <span class="status verified">Verified</span> End-to-end native CUDA training of a 10.8M-parameter decoder, exact checkpoint continuation, and deterministic byte generation.
- <span class="status verified">Verified</span> Deterministic conversion and strict native ingestion of the pinned Qwen3-0.6B bundle: all 311 tensors, hashes, shapes, dtypes, tied embeddings, and lazy BF16-to-FP32 loading.
- <span class="status building">Building</span> Qwen numerical operators, real-model logits, tokenizer parity, generation, and KV-cache decoding.

The distinction matters: **Caffe can validate and bind the real Qwen weights today, but it does not yet generate Qwen text.** Support is claimed only after the corresponding real command has run and its evidence is checked in.

<figure class="figure">
  <img src="assets/runtime-flow.svg" alt="Flow from a declarative model graph and pinned bundle through Caffe's native layers and CPU or CUDA backend to named outputs">
  <figcaption>The runtime keeps graph semantics separate from backend kernels. Model files are data; execution stays native C++.</figcaption>
</figure>

## Documentation

| Guide | Use it for |
|---|---|
| [Capabilities](capabilities.html) | The exact verified, under-construction, and planned surface |
| [Model graphs](concepts.html) | “Deterministic prototxt,” worked Qwen representation, and reproducibility boundary |
| [How to use Caffe](usage.html) | Build, inspect, run, train, convert, and consume a native bundle |
| [Results and visualizations](results.html) | Actual outputs and what each one proves |
| [Architecture](architecture.html) | Runtime concepts, backend boundary, formats, and acceptance plan |
| [Model conversion](conversion.html) | Offline Qwen conversion and strict bundle format |
| [Tiny GPT evidence](evidence/tiny-gpt-training.html) | Exact native CUDA training command, hashes, metrics, and sample |
| [Qwen bundle evidence](evidence/qwen3-bundle-ingestion.html) | Real-weight inventory, integrity, binding, and tied-storage evidence |

## Project stance

Caffe was created by Yangqing Jia and developed by BAIR, BVLC, and community contributors. This fork preserves the original framework's strongest design idea—small named concepts that expose what a network does—without preserving obsolete dependencies or promising broad legacy wire compatibility.

The source remains BSD-2-Clause licensed. [Read the repository operating rules](https://github.com/timonvbraun/caffe/blob/master/AGENTS.md) or [browse the code](https://github.com/timonvbraun/caffe).
