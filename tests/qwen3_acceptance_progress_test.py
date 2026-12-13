#!/usr/bin/env python3
"""Contract tests for Qwen3 text capability progress evidence."""

import copy
import hashlib
import json
import pathlib
import runpy
import subprocess
import sys
import tempfile
import unittest

CRITERIA = {
    "pinned_source_verified",
    "deterministic_conversion",
    "native_cuda_inference",
    "reference_parity",
    "deterministic_token_ids",
    "text_generation_completed",
    "authenticated_evidence_complete",
}
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_bundle(root, weight_sha, config_sha):
    root.mkdir()
    model = root / "model.json"
    model.write_text('{"architecture":"Qwen3ForCausalLM"}\n')
    index = root / "weights.index.json"
    index.write_text('{"weight_map":{"model.embed_tokens.weight":"weights-00001-of-00001.safetensors"}}\n')
    shard = root / "weights-00001-of-00001.safetensors"
    shard.write_bytes(b"converted weights")
    manifest = {
        "schema_version": 1,
        "converter": {"name": "caffe-qwen3-converter", "version": 1},
        "aliases": [],
        "transforms": [],
        "source": {
            "declared_repository": "Qwen/Qwen3-0.6B",
            "declared_revision": REVISION,
            "identity_verification": "caller-provided-weight-sha256",
            "config": {"sha256": config_sha, "size": 14},
            "weights": {"sha256": weight_sha, "size": 14},
        },
        "outputs": [
            {"name": path.name, "sha256": sha256(path), "size": path.stat().st_size}
            for path in (model, index, shard)
        ],
        "tensors": [{
            "dtype": "BF16",
            "layout": "row-major",
            "name": "model.embed_tokens.weight",
            "shape": [2, 2],
            "transform": "identity",
        }],
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    return path


class ProgressProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.probe = pathlib.Path(sys.argv[1]).resolve()

    def run_probe(self, evidence):
        result = subprocess.run(
            [sys.executable, str(self.probe), "--evidence", str(evidence)],
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["schema"], "hermes.progress.v1")
        self.assertEqual(set(payload["criteria"]), CRITERIA)
        return payload["criteria"]

    def test_checkpoint_cli_cannot_publish_experimental_success(self):
        import contextlib
        import io
        from unittest import mock

        module = runpy.run_path(str(self.probe))
        main = module["main"]
        output = io.StringIO()
        # Even a draft evaluator claiming success must not affect the public CLI.
        with mock.patch.dict(main.__globals__, {
            "evaluate": lambda evidence: {name: True for name in CRITERIA},
            "load_json": lambda path: {},
        }), mock.patch.object(sys, "argv", [str(self.probe)]), contextlib.redirect_stdout(output):
            main()
        self.assertEqual(json.loads(output.getvalue())["criteria"],
                         {name: False for name in CRITERIA})

    def test_missing_evidence_is_a_stable_all_false_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            criteria = self.run_probe(pathlib.Path(temporary) / "missing.json")
        self.assertEqual(criteria, {name: False for name in sorted(CRITERIA)})

    def test_authenticated_files_and_live_runtime_cross_every_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            source_weights = root / "model.safetensors"
            source_weights.write_bytes(b"pinned weights")
            observed_weight_sha = sha256(source_weights)
            source_config = root / "config.json"
            source_config.write_text('{"model":"qwen"}\n')
            observed_config_sha = sha256(source_config)
            first_manifest = write_bundle(
                root / "first", observed_weight_sha, observed_config_sha)
            repeat_manifest = write_bundle(
                root / "repeat", observed_weight_sha, observed_config_sha)
            run_log = root / "run.log"
            run_log.write_text("captured command output\n")
            converter = self.probe.parents[1] / "tools" / "convert_qwen3.py"
            evidence = root / "evidence.json"
            document = {
                "schema": "caffe.acceptance.qwen3-text.v1",
                "model": {
                    "repository": "Qwen/Qwen3-0.6B",
                    "revision": REVISION,
                    "weight_sha256": observed_weight_sha,
                    "source_weight_path": str(source_weights),
                    "source_weight_observed_sha256": observed_weight_sha,
                    "config_sha256": observed_config_sha,
                    "source_config_path": str(source_config),
                    "source_config_observed_sha256": observed_config_sha,
                },
                "conversion": {
                    "manifest_path": str(first_manifest),
                    "repeat_manifest_path": str(repeat_manifest),
                    "converter_sha256": sha256(converter),
                },
                "runtime_artifacts": {
                    "binary_sha256": "2" * 64,
                    "input_sha256": "4" * 64,
                    "reference_sha256": "3" * 64,
                    "manifest_sha256": sha256(first_manifest),
                },
                "run_log": {"path": str(run_log), "sha256": sha256(run_log)},
            }
            evidence.write_text(json.dumps(document))
            runtime_report = {
                "schema": "caffe.runtime.qwen3-text.v1",
                "runtime": {
                    "backend": "cuda",
                    "device_name": "NVIDIA RTX A4500",
                    "device_uuid": "GPU-ee20189e-04d1-0b31-2f7a-f909b9837a41",
                    "source_commit": subprocess.run(
                        ["git", "rev-parse", "HEAD"],
                        cwd=self.probe.parents[1],
                        text=True,
                        capture_output=True,
                        check=True,
                    ).stdout.strip(),
                    "binary_sha256": "2" * 64,
                    "input_sha256": "4" * 64,
                    "reference_sha256": "3" * 64,
                    "manifest_sha256": sha256(first_manifest),
                },
                "parity": {
                    "reference_revision": REVISION,
                    "logits": [0.25, -0.5],
                },
                "generation": {
                    "decoding": "greedy",
                    "token_ids": [9707, 11, 220],
                    "text": "Hello, world",
                    "tokens_per_second": 42.0,
                    "peak_gpu_memory_bytes": 123456,
                },
                "_reference": {
                    "logits": [0.25, -0.5],
                    "token_ids": [9707, 11, 220],
                    "text": "Hello, world",
                },
                "_observed_stdout_sha256": sha256(run_log),
                "_observed_binary_sha256": "2" * 64,
                "_observed_input_sha256": "4" * 64,
                "_observed_reference_sha256": "3" * 64,
                "_observed_manifest_sha256": sha256(first_manifest),
                "_observed_cuda_runs": [True, True],
            }
            runtime_report["_repeat_report"] = copy.deepcopy({
                key: runtime_report[key]
                for key in ("schema", "runtime", "parity", "generation")
            })

            # The production CLI is immutably pinned and rejects the tiny fixture.
            criteria = self.run_probe(evidence)
            self.assertFalse(criteria["pinned_source_verified"])

            # Tests replace internal globals directly; evaluate() itself exposes
            # no trust-anchor or runtime-report injection surface.
            namespace = runpy.run_path(str(self.probe))
            evaluate = namespace["evaluate"]
            globals_ = evaluate.__globals__
            globals_["WEIGHT_SHA256"] = observed_weight_sha
            globals_["CONFIG_SHA256"] = observed_config_sha

            def fixture_bundle_hash(path, _commit):
                manifest = pathlib.Path(path)
                parsed = json.loads(manifest.read_text())
                if parsed.get("converter") != {
                        "name": "caffe-qwen3-converter", "version": 1}:
                    return None
                for output in parsed.get("outputs", []):
                    member = manifest.parent / output["name"]
                    if not member.is_file() or sha256(member) != output["sha256"]:
                        return None
                return sha256(manifest)

            globals_["authenticated_bundle_hash"] = fixture_bundle_hash
            globals_["fresh_conversion_check"] = (
                lambda _model, _commit: sha256(first_manifest))
            globals_["live_runtime_report"] = lambda _evidence, _commit: runtime_report
            criteria = evaluate(document)
            self.assertTrue(all(criteria.values()), criteria)

            bad_binary = copy.deepcopy(document)
            bad_binary["runtime_artifacts"]["binary_sha256"] = "9" * 64
            self.assertFalse(evaluate(bad_binary)["native_cuda_inference"])

            bad_reference = copy.deepcopy(runtime_report)
            bad_reference["runtime"]["reference_sha256"] = "8" * 64
            globals_["live_runtime_report"] = lambda _evidence, _commit: bad_reference
            self.assertFalse(evaluate(document)["native_cuda_inference"])

            swapped_bundle = copy.deepcopy(runtime_report)
            swapped_hash = "9" * 64
            swapped_bundle["runtime"]["manifest_sha256"] = swapped_hash
            swapped_bundle["_repeat_report"]["runtime"][
                "manifest_sha256"] = swapped_hash
            swapped_bundle["_observed_manifest_sha256"] = swapped_hash
            swapped_evidence = copy.deepcopy(document)
            swapped_evidence["runtime_artifacts"][
                "manifest_sha256"] = swapped_hash
            globals_["live_runtime_report"] = (
                lambda _evidence, _commit: swapped_bundle)
            swapped_criteria = evaluate(swapped_evidence)
            self.assertTrue(swapped_criteria["deterministic_conversion"])
            self.assertFalse(swapped_criteria["native_cuda_inference"])

            bad_text = copy.deepcopy(runtime_report)
            bad_text["generation"]["text"] = "fabricated"
            bad_text["_repeat_report"]["generation"]["text"] = "fabricated"
            globals_["live_runtime_report"] = lambda _evidence, _commit: bad_text
            self.assertFalse(evaluate(document)["text_generation_completed"])

            sampled_repeat = copy.deepcopy(runtime_report)
            sampled_repeat["_repeat_report"]["generation"]["decoding"] = "sample"
            globals_["live_runtime_report"] = lambda _evidence, _commit: sampled_repeat
            self.assertFalse(evaluate(document)["deterministic_token_ids"])
            globals_["live_runtime_report"] = lambda _evidence, _commit: runtime_report

            unknown_root = copy.deepcopy(document)
            unknown_root["unexpected"] = True
            self.assertFalse(any(evaluate(unknown_root).values()))

            unknown_model = copy.deepcopy(document)
            unknown_model["model"]["unexpected"] = True
            self.assertFalse(any(evaluate(unknown_model).values()))
            for section in ("conversion", "runtime_artifacts", "run_log"):
                unknown_section = copy.deepcopy(document)
                unknown_section[section]["unexpected"] = True
                self.assertFalse(any(evaluate(unknown_section).values()), section)

            for section in ("runtime", "parity", "generation"):
                unknown_runtime = copy.deepcopy(runtime_report)
                unknown_runtime[section]["unexpected"] = True
                globals_["live_runtime_report"] = (
                    lambda _evidence, _commit, value=unknown_runtime: value)
                self.assertFalse(evaluate(document)["native_cuda_inference"], section)
            unknown_report = copy.deepcopy(runtime_report)
            unknown_report["unexpected"] = True
            globals_["live_runtime_report"] = lambda _evidence, _commit: unknown_report
            self.assertFalse(evaluate(document)["native_cuda_inference"])

            boolean_repeat = copy.deepcopy(runtime_report)
            boolean_repeat["_repeat_report"]["generation"]["token_ids"] = [True, 11, 220]
            globals_["live_runtime_report"] = lambda _evidence, _commit: boolean_repeat
            self.assertFalse(evaluate(document)["deterministic_token_ids"])

            malformed_metrics = copy.deepcopy(runtime_report)
            malformed_metrics["_repeat_report"]["generation"]["tokens_per_second"] = {}
            malformed_metrics["_repeat_report"]["generation"]["peak_gpu_memory_bytes"] = None
            globals_["live_runtime_report"] = lambda _evidence, _commit: malformed_metrics
            malformed_result = evaluate(document)
            self.assertFalse(malformed_result["authenticated_evidence_complete"])
            self.assertFalse(malformed_result["native_cuda_inference"])
            globals_["live_runtime_report"] = lambda _evidence, _commit: runtime_report

            same_bundle = copy.deepcopy(document)
            same_bundle["conversion"]["repeat_manifest_path"] = str(first_manifest)
            criteria = evaluate(same_bundle)
            self.assertFalse(criteria["deterministic_conversion"])

            invalid_manifest = json.loads(first_manifest.read_text())
            invalid_manifest["converter"]["name"] = "not-the-qwen-converter"
            invalid_text = json.dumps(invalid_manifest)
            first_manifest.write_text(invalid_text)
            repeat_manifest.write_text(invalid_text)
            criteria = evaluate(document)
            self.assertFalse(criteria["deterministic_conversion"])
            first_manifest = write_bundle(
                root / "first-restored", observed_weight_sha, observed_config_sha)
            repeat_manifest = write_bundle(
                root / "repeat-restored", observed_weight_sha, observed_config_sha)
            document["conversion"]["manifest_path"] = str(first_manifest)
            document["conversion"]["repeat_manifest_path"] = str(repeat_manifest)

            wrong_commit = copy.deepcopy(runtime_report)
            wrong_commit["runtime"]["source_commit"] = "1" * 40
            globals_["live_runtime_report"] = lambda _evidence, _commit: wrong_commit
            criteria = evaluate(document)
            self.assertFalse(criteria["native_cuda_inference"])

            false_parity = copy.deepcopy(runtime_report)
            false_parity["parity"]["max_abs_logit_error"] = 0.0
            false_parity["parity"]["token_ids_match"] = True
            false_parity["parity"]["logits"] = [99.0, 99.0]
            globals_["live_runtime_report"] = lambda _evidence, _commit: false_parity
            criteria = evaluate(document)
            self.assertFalse(criteria["reference_parity"])

            unbound_log = copy.deepcopy(runtime_report)
            unbound_log["_observed_stdout_sha256"] = "0" * 64
            globals_["live_runtime_report"] = lambda _evidence, _commit: unbound_log
            criteria = evaluate(document)
            self.assertFalse(criteria["authenticated_evidence_complete"])

            (root / "first-restored" / "model.json").write_text("tampered\n")
            globals_["live_runtime_report"] = lambda _evidence, _commit: runtime_report
            criteria = evaluate(document)
            self.assertFalse(criteria["deterministic_conversion"])
            self.assertFalse(criteria["authenticated_evidence_complete"])

    def test_git_inputs_stay_bound_to_captured_commit(self):
        namespace = runpy.run_path(str(self.probe))
        trusted_converter_module = namespace["trusted_converter_module"]
        with tempfile.TemporaryDirectory() as temporary:
            repository = pathlib.Path(temporary)
            subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
            subprocess.run(
                ["git", "config", "user.email", "probe@example.invalid"],
                cwd=repository, check=True)
            subprocess.run(
                ["git", "config", "user.name", "Probe Test"],
                cwd=repository, check=True)
            converter = repository / "tools" / "convert_qwen3.py"
            converter.parent.mkdir()
            converter.write_text("MARKER = 'captured'\n")
            subprocess.run(["git", "add", "."], cwd=repository, check=True)
            subprocess.run(["git", "commit", "-qm", "captured"], cwd=repository, check=True)
            captured = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=repository,
                text=True, capture_output=True, check=True).stdout.strip()
            converter.write_text("MARKER = 'replacement'\n")
            subprocess.run(["git", "commit", "-qam", "replacement"], cwd=repository, check=True)
            replacement = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=repository,
                text=True, capture_output=True, check=True).stdout.strip()
            subprocess.run(
                ["git", "replace", captured, replacement], cwd=repository, check=True)

            trusted_converter_module.__globals__["ROOT"] = repository
            module = trusted_converter_module(captured)
            self.assertIsNotNone(module)
            self.assertEqual(module.MARKER, "captured")

    def test_source_export_stays_bound_to_captured_commit(self):
        namespace = runpy.run_path(str(self.probe))
        export_commit = namespace["export_commit"]
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            repository = root / "repository"
            repository.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
            subprocess.run(
                ["git", "config", "user.email", "probe@example.invalid"],
                cwd=repository, check=True)
            subprocess.run(
                ["git", "config", "user.name", "Probe Test"],
                cwd=repository, check=True)
            source = repository / "source.txt"
            source.write_text("captured\n")
            subprocess.run(["git", "add", "."], cwd=repository, check=True)
            subprocess.run(["git", "commit", "-qm", "captured"], cwd=repository, check=True)
            captured = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=repository,
                text=True, capture_output=True, check=True).stdout.strip()
            source.write_text("replacement\n")
            subprocess.run(["git", "commit", "-qam", "replacement"], cwd=repository, check=True)
            replacement = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=repository,
                text=True, capture_output=True, check=True).stdout.strip()
            subprocess.run(
                ["git", "replace", captured, replacement], cwd=repository, check=True)

            destination = root / "export"
            destination.mkdir()
            export_commit.__globals__["ROOT"] = repository
            self.assertTrue(export_commit(captured, destination))
            self.assertEqual((destination / "source.txt").read_text(), "captured\n")

    def test_fresh_conversion_runs_trusted_converter_twice(self):
        namespace = runpy.run_path(str(self.probe))
        fresh_conversion_check = namespace["fresh_conversion_check"]
        converter_source = r'''#!/usr/bin/env python3
import argparse, hashlib, json, pathlib

def validate_config(config): return config

def expected_shapes(config): return {"tensor": [2, 2]}

def read_safetensors_inventory(path):
    return {"tensor": {"dtype": "BF16", "shape": [2, 2], "size": 8}}

def validate_tensors(inventory, expected):
    if {name: value["shape"] for name, value in inventory.items()} != expected:
        raise ValueError("shape mismatch")

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--expected-weight-sha256", required=True)
    parser.add_argument("--max-shard-bytes", required=True)
    args = parser.parse_args()
    source = pathlib.Path(args.source_dir)
    output = pathlib.Path(args.output_dir)
    output.mkdir()
    shard = output / "weights-00001-of-00001.safetensors"
    shard.write_bytes(b"12345678")
    model = output / "model.json"
    model.write_text(json.dumps({"architecture":"Qwen3ForCausalLM","config":{},"schema_version":1}, sort_keys=True)+"\n")
    index = output / "weights.index.json"
    index.write_text(json.dumps({"metadata":{"total_size":8},"weight_map":{"tensor":shard.name}}, sort_keys=True)+"\n")
    outputs = [{"name": p.name, "sha256": digest(p), "size": p.stat().st_size}
               for p in (model, index, shard)]
    weights = source / "model.safetensors"
    config = source / "config.json"
    manifest = {
      "aliases": [], "converter": {"name":"caffe-qwen3-converter","version":1},
      "outputs": outputs, "schema_version": 1,
      "source": {"config":{"sha256":digest(config),"size":config.stat().st_size},
                 "declared_repository":args.repository,"declared_revision":args.revision,
                 "identity_verification":"caller-provided-weight-sha256",
                 "weights":{"sha256":digest(weights),"size":weights.stat().st_size}},
      "tensors":[{"dtype":"BF16","layout":"row-major","name":"tensor","shape":[2,2],"transform":"identity"}],
      "transforms": []}
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True)+"\n")

if __name__ == "__main__": main()
'''
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            repository = root / "repository"
            repository.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
            subprocess.run(["git", "config", "user.email", "probe@example.invalid"], cwd=repository, check=True)
            subprocess.run(["git", "config", "user.name", "Probe Test"], cwd=repository, check=True)
            converter = repository / "tools" / "convert_qwen3.py"
            converter.parent.mkdir()
            converter.write_text(converter_source)
            subprocess.run(["git", "add", "."], cwd=repository, check=True)
            subprocess.run(["git", "commit", "-qm", "converter"], cwd=repository, check=True)
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repository,
                                    text=True, capture_output=True, check=True).stdout.strip()
            source = root / "source"
            source.mkdir()
            weights = source / "model.safetensors"
            weights.write_bytes(b"source weights")
            config = source / "config.json"
            config.write_text("{}\n")
            globals_ = fresh_conversion_check.__globals__
            globals_["ROOT"] = repository
            globals_["WEIGHT_SHA256"] = sha256(weights)
            globals_["CONFIG_SHA256"] = sha256(config)
            result = fresh_conversion_check(
                {"source_weight_path": str(weights), "source_config_path": str(config)},
                commit)
            self.assertRegex(result, r"^[0-9a-f]{64}$")

            converter.write_text(converter_source.replace(
                '"outputs": outputs, "schema_version": 1,',
                '"outputs": outputs, "schema_version": True,'))
            subprocess.run(["git", "commit", "-qam", "malformed schema"],
                           cwd=repository, check=True)
            malformed_commit = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=repository,
                text=True, capture_output=True, check=True).stdout.strip()
            self.assertFalse(fresh_conversion_check(
                {"source_weight_path": str(weights), "source_config_path": str(config)},
                malformed_commit))

            converter.write_text(converter_source.replace(
                "    output.mkdir()\n",
                "    output.mkdir()\n    (output / 'unexpected.bin').write_bytes(b'x')\n"))
            subprocess.run(["git", "commit", "-qam", "unexpected output"],
                           cwd=repository, check=True)
            unexpected_commit = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=repository,
                text=True, capture_output=True, check=True).stdout.strip()
            self.assertFalse(fresh_conversion_check(
                {"source_weight_path": str(weights), "source_config_path": str(config)},
                unexpected_commit))

    def test_cross_bundle_hardlinks_are_detected(self):
        namespace = runpy.run_path(str(self.probe))
        bundle_member_identities = namespace["bundle_member_identities"]
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            first = root / "first"
            second = root / "second"
            first.mkdir()
            second.mkdir()
            member = first / "weights.safetensors"
            member.write_bytes(b"weights")
            (first / "manifest.json").write_text("{}")
            (second / "manifest.json").write_text("{}")
            (second / "weights.safetensors").hardlink_to(member)
            first_ids = bundle_member_identities(first / "manifest.json")
            second_ids = bundle_member_identities(second / "manifest.json")
            self.assertTrue(first_ids & second_ids)

    def test_runtime_input_excludes_reference_outputs(self):
        namespace = runpy.run_path(str(self.probe))
        runtime_input_bytes = namespace["runtime_input_bytes"]
        reference = {
            "schema": "caffe.reference.qwen3-text.v1",
            "revision": namespace["REVISION"],
            "input": {"prompt": "Hello", "max_new_tokens": 4},
            "logits": [1.0, 2.0],
            "token_ids": [1, 2],
            "text": "decoded",
        }
        encoded = runtime_input_bytes(reference)
        parsed = json.loads(encoded)
        self.assertEqual(set(parsed), {"schema", "prompt", "max_new_tokens"})
        self.assertNotIn("logits", encoded.decode())
        self.assertNotIn("token_ids", encoded.decode())

    def test_runtime_sandbox_blocks_repository_and_network(self):
        namespace = runpy.run_path(str(self.probe))
        sandbox_preexec = namespace["sandbox_preexec"]
        sandbox_device_paths = namespace["sandbox_device_paths"]
        with tempfile.TemporaryDirectory() as temporary:
            allowed = pathlib.Path(temporary)
            (allowed / "input.json").write_text("{}")
            forbidden = repr(str(self.probe.parents[1] / "AGENTS.md"))
            script = (
                "import ctypes,pathlib,socket\n"
                "print(pathlib.Path('input.json').read_text())\n"
                f"try:\n pathlib.Path({forbidden}).read_text(); print('LEAK')\n"
                "except PermissionError:\n print('blocked-file')\n"
                "try:\n socket.socket(); print('NET')\n"
                "except PermissionError:\n print('blocked-net')\n"
                "libc=ctypes.CDLL(None,use_errno=True)\n"
                "result=libc.syscall(425,0,0)\n"
                "print('blocked-io-uring' if result == -1 and ctypes.get_errno() == 1 else 'IOURING')\n"
                "result=libc.syscall(0x40000000|41,2,1,0)\n"
                "print('blocked-x32' if result == -1 and ctypes.get_errno() == 1 else 'X32')\n"
                "try:\n open('/proc/1/environ','rb').read(1); print('PROC')\n"
                "except OSError:\n print('blocked-proc')\n"
                "try:\n pathlib.Path('/dev/shm/qwen-shared-state').write_text('leak'); print('SHARED')\n"
                "except PermissionError:\n print('blocked-shared-state')\n"
            )
            result = subprocess.run(
                ["/usr/bin/python3", "-c", script], cwd=allowed,
                env={"PATH": "/usr/bin:/bin"},
                preexec_fn=sandbox_preexec(
                    ("/usr", "/etc/ld.so.cache", allowed),
                    (*sandbox_device_paths(), allowed)),
                text=True, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                result.stdout.splitlines(),
                [
                    "{}", "blocked-file", "blocked-net", "blocked-io-uring",
                    "blocked-x32", "blocked-proc", "blocked-shared-state",
                ])

    def test_duplicate_runtime_json_members_fail_closed(self):
        namespace = runpy.run_path(str(self.probe))
        load_json_bytes = namespace["load_json_bytes"]
        self.assertIsNone(load_json_bytes(b'{"schema":"a","schema":"b"}'))

    def test_pinned_weight_digest_is_not_a_cli_option(self):
        result = subprocess.run(
            [sys.executable, str(self.probe), "--expected-weight-sha256", "0" * 64],
            text=True,
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unrecognized arguments", result.stderr)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
