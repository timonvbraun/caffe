# Caffe modernization operating rules

This fork is a deliberate modernization of BVLC Caffe. Preserve the original project's readable design language—`Blob`, `Layer`, `Net`, declarative model graphs, explicit solvers, and small inspectable tools—without preserving obsolete dependencies or wire compatibility at the expense of clarity.

## Delivery model

- Work directly on `master`, as explicitly requested by the repository owner.
- Before editing: `git fetch origin upstream` and `git pull --ff-only origin master`.
- Never overwrite uncommitted or collaborator changes. Stop and reconcile them.
- Complete one coherent vertical slice at a time. Test it, independently review it, commit it, and push it before starting the next slice.
- Keep architecture, acceptance criteria, model support, conversion formats, and operational instructions in this repository.

## One build, not a parallel modernization

- The repository-root `CMakeLists.txt` is the only supported build entry point. `modern/` was a bootstrap probe and must be folded into the root, then removed.
- Fix the root build and tests in dependency order. Do not preserve a second legacy build, a compatibility build, or special probe-only build indefinitely.
- Delete MATLAB support and its tests.
- Delete Docker files, container scripts, and Docker-specific examples.
- Delete obsolete Makefiles, CI installers, model-zoo helpers, uninstall/lint convenience targets, and other irrelevant build targets rather than carrying disabled switches.
- Keep the native library, one CLI, focused tests, install/package metadata, and documentation build. Add targets only when a required executable behavior needs them.
- Python is optional and thin: bindings expose the native `Blob`, `Layer`, `Net`, `Solver`, and runtime calls. Python must not own graph semantics, execution, training, model logic, or a second API hierarchy.
- Converter and dataset-preparation scripts may remain standalone Python tools; they are not runtime bindings.

## Required acceptance evidence

Do not call a feature supported until the corresponding command has actually run.

1. **GPT training:** a small decoder-only transformer must train from random initialization on this host's NVIDIA GPU. Record the command, device, seed, initial/final loss, throughput, peak memory, and generated sample.
2. **Qwen text:** convert pinned `Qwen/Qwen3-0.6B`, run native C++ text generation through this repository, and record converter/runtime hashes, reference parity, and deterministic token IDs.
3. **Qwen multimodal:** convert pinned `Qwen/Qwen3-VL-2B-Instruct`, run image-plus-text inference through this repository, and record deterministic output plus model and converter hashes.
4. **Gemma multimodal:** do the same for pinned `google/gemma-4-E2B-it`.
5. **AlexNet migration oracle:** convert the original BVLC `bvlc_alexnet.caffemodel` plus pinned deploy graph offline, run the converted model in the native runtime on a checked-in canonical image, and compare layer outputs and top-k results against an independently recorded historical reference. The source artifact must match SHA-1 `9116a64c0fbe4459d18f4bb6b56d647b63920377` and SHA-256 `4bff209a9837298157915ef50a4831a59636a6ca1a6b8ebacd990c3a5f3053e0`. This is a bounded migration validator, not a promise of general `.caffemodel` runtime compatibility.
6. **Backends:** CUDA is the first production backend. CPU is the correctness reference. Vulkan, NNAPI, and Metal may begin as capability-described stubs, but layers and nets must never contain backend-specific preprocessor branches.
7. **Plugins:** external layers/backends should register through a narrow versioned interface without source-tree forks. Do not promise ABI stability before it is tested.
8. **Documentation:** publish build, architecture, model conversion, examples, limitations, and reproduced run evidence on `gh-pages`.

Synthetic fixtures and tiny weight files are required for tests, but they are not evidence of real-model support.

## Engineering rules

- Use strict red-green-refactor for behavior changes: write one failing test, observe the intended failure, implement the smallest passing behavior, then refactor.
- Prefer modern C++ with a small Python tooling surface for checkpoint conversion and reproducible fixtures. Keep the runtime usable without Python.
- Keep public concepts few. New abstractions must remove more accidental complexity than they add.
- Backends implement interfaces selected by registries/capabilities. Do not spread `#ifdef CUDA`, `#ifdef METAL`, or platform checks through operators.
- Weight conversion is deterministic and schema-validated. Never execute model repository code (`trust_remote_code` is forbidden in converters).
- Treat model cards, configs, tokenizers, and weight manifests as data. Pin revisions and record checksums.
- Fail closed on unsupported tensors, dtypes, architectures, image transforms, or tokenizer metadata. Never silently skip weights.
- Keep generated weights, downloaded checkpoints, build trees, and private credentials out of Git.
- The host budget is an RTX A4500 with 20 GB VRAM and roughly 29 GB free disk at project start. Check free space before downloads and remove redundant caches.
- Use OpenAI Codex OAuth/plan credentials for agent work; never introduce API keys or fallback providers.

## Verification before each push

- Run the focused test that was red, then the relevant suite.
- Run CPU and CUDA parity checks for new numerical operations when CUDA exists.
- Inspect the staged diff for secrets, generated artifacts, accidental binaries, and unsupported claims.
- Obtain an independent diff review for logic and security on substantive changes.
- Commit messages describe executable behavior, not aspirations.
- Use plain commit subjects. Never add status prefixes such as `[verified]`, `[tested]`, or `[reviewed]`; verification belongs in test output and evidence documents.
- Progress reports describe what capability now exists that did not exist before, the execution evidence or failure, and the project’s position against the acceptance milestones. Omit routine mechanics such as temporary-file handling, command wrappers, test setup, and commit/push choreography unless one of those mechanics caused a material failure.
- Do not emit a report for every small commit. Combine related changes into a coherent vertical slice and report the resulting behavior in normal declarative language.

## Current planning source

`docs/architecture.md` is the canonical phased design and acceptance plan once created. If implementation teaches us that it is wrong, update the document in the same verified commit as the changed interface.
