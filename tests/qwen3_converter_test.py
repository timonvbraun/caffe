#!/usr/bin/env python3
"""End-to-end tests for the strict offline Qwen3 bundle converter."""

import argparse
import hashlib
import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest


def canonical_json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def expected_shapes(config):
    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    query = config["num_attention_heads"] * config["head_dim"]
    key_value = config["num_key_value_heads"] * config["head_dim"]
    shapes = {
        "lm_head.weight": [config["vocab_size"], hidden],
        "model.embed_tokens.weight": [config["vocab_size"], hidden],
        "model.norm.weight": [hidden],
    }
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}"
        shapes.update({
            f"{prefix}.input_layernorm.weight": [hidden],
            f"{prefix}.mlp.down_proj.weight": [hidden, intermediate],
            f"{prefix}.mlp.gate_proj.weight": [intermediate, hidden],
            f"{prefix}.mlp.up_proj.weight": [intermediate, hidden],
            f"{prefix}.post_attention_layernorm.weight": [hidden],
            f"{prefix}.self_attn.k_norm.weight": [config["head_dim"]],
            f"{prefix}.self_attn.k_proj.weight": [key_value, hidden],
            f"{prefix}.self_attn.o_proj.weight": [hidden, query],
            f"{prefix}.self_attn.q_norm.weight": [config["head_dim"]],
            f"{prefix}.self_attn.q_proj.weight": [query, hidden],
            f"{prefix}.self_attn.v_proj.weight": [key_value, hidden],
        })
    return shapes


def write_safetensors(path, shapes, *, wrong_dtype_name=None):
    # Reverse insertion order proves converter output does not depend on source order.
    header = {}
    payload = bytearray()
    payload_by_name = {}
    for index, name in enumerate(reversed(sorted(shapes))):
        count = 1
        for dimension in shapes[name]:
            count *= dimension
        data = b"".join(struct.pack("<H", 0x3F00 + ((index + item) % 127))
                        for item in range(count))
        begin = len(payload)
        payload.extend(data)
        payload_by_name[name] = data
        header[name] = {
            "dtype": "F32" if name == wrong_dtype_name else "BF16",
            "shape": shapes[name],
            "data_offsets": [begin, len(payload)],
        }
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
    return payload_by_name


def read_safetensors(path):
    raw = path.read_bytes()
    header_size = struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8:8 + header_size])
    payload = raw[8 + header_size:]
    tensors = {}
    for name, descriptor in header.items():
        if name == "__metadata__":
            continue
        begin, end = descriptor["data_offsets"]
        tensors[name] = (descriptor["dtype"], descriptor["shape"], payload[begin:end])
    return tensors


class ConverterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.converter = pathlib.Path(ARGS.converter).resolve()
        cls.caffe = pathlib.Path(ARGS.caffe).resolve()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="caffe-qwen3-converter-")
        self.root = pathlib.Path(self.temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.config = {
            "architectures": ["Qwen3ForCausalLM"],
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 11,
            "eos_token_id": 12,
            "head_dim": 4,
            "hidden_act": "silu",
            "hidden_size": 8,
            "initializer_range": 0.02,
            "intermediate_size": 12,
            "max_position_embeddings": 64,
            "max_window_layers": 2,
            "model_type": "qwen3",
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_scaling": None,
            "rope_theta": 1000000,
            "sliding_window": None,
            "tie_word_embeddings": True,
            "torch_dtype": "bfloat16",
            "transformers_version": "4.51.0",
            "use_cache": True,
            "use_sliding_window": False,
            "vocab_size": 16,
        }
        (self.source / "config.json").write_bytes(canonical_json(self.config))
        self.shapes = expected_shapes(self.config)
        self.payloads = write_safetensors(self.source / "model.safetensors", self.shapes)

    def tearDown(self):
        self.temporary.cleanup()

    def convert(self, output, *, expected_hash=None, max_shard_bytes=700):
        weights = self.source / "model.safetensors"
        if expected_hash is None:
            expected_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
        return subprocess.run([
            sys.executable, str(self.converter),
            "--source-dir", str(self.source),
            "--output-dir", str(output),
            "--repository", "Qwen/Qwen3-0.6B",
            "--revision", "c1899de289a04d12100db370d81485cdf75e47ca",
            "--expected-weight-sha256", expected_hash,
            "--max-shard-bytes", str(max_shard_bytes),
        ], text=True, capture_output=True)

    def test_conversion_is_deterministic_complete_and_natively_readable(self):
        first = self.root / "bundle-a"
        second = self.root / "bundle-b"
        for output in (first, second):
            result = self.convert(output)
            self.assertEqual(result.returncode, 0, result.stderr)

        first_files = sorted(path.relative_to(first) for path in first.iterdir())
        second_files = sorted(path.relative_to(second) for path in second.iterdir())
        self.assertEqual(first_files, second_files)
        self.assertIn(pathlib.Path("manifest.json"), first_files)
        self.assertIn(pathlib.Path("model.json"), first_files)
        self.assertIn(pathlib.Path("weights.index.json"), first_files)
        for relative in first_files:
            self.assertEqual((first / relative).read_bytes(), (second / relative).read_bytes())

        index = json.loads((first / "weights.index.json").read_text())
        self.assertEqual(sorted(index["weight_map"]), sorted(self.shapes))
        self.assertEqual(index["metadata"]["total_size"],
                         sum(len(data) for data in self.payloads.values()))
        self.assertGreater(len(set(index["weight_map"].values())), 1)

        converted = {}
        for shard_name in sorted(set(index["weight_map"].values())):
            self.assertLessEqual((first / shard_name).stat().st_size, 700)
            native = subprocess.run([str(self.caffe), "inspect-safetensors",
                                     str(first / shard_name)],
                                    text=True, capture_output=True)
            self.assertEqual(native.returncode, 0, native.stderr)
            converted.update(read_safetensors(first / shard_name))
        self.assertEqual(sorted(converted), sorted(self.shapes))
        for name, shape in self.shapes.items():
            self.assertEqual(converted[name], ("BF16", shape, self.payloads[name]))

        manifest = json.loads((first / "manifest.json").read_text())
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["source"]["declared_revision"],
                         "c1899de289a04d12100db370d81485cdf75e47ca")
        self.assertEqual(manifest["source"]["weights"]["size"],
                         (self.source / "model.safetensors").stat().st_size)
        self.assertEqual(sorted(tensor["name"] for tensor in manifest["tensors"]),
                         sorted(self.shapes))
        self.assertNotIn(str(self.root), (first / "manifest.json").read_text())

    def test_rejects_wrong_hash_without_publishing_output(self):
        output = self.root / "bundle"
        result = self.convert(output, expected_hash="0" * 64)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA-256", result.stderr)
        self.assertFalse(output.exists())

    def test_rejects_missing_unexpected_and_malformed_tensors(self):
        cases = []
        missing = dict(self.shapes)
        missing.pop(next(iter(missing)))
        cases.append(("missing", missing, None, "missing tensor"))
        unexpected = dict(self.shapes)
        unexpected["surprise.weight"] = [1]
        cases.append(("unexpected", unexpected, None, "unexpected tensor"))
        wrong_shape = dict(self.shapes)
        name = next(iter(wrong_shape))
        wrong_shape[name] = [1]
        cases.append(("shape", wrong_shape, None, "shape"))
        wrong_dtype = next(iter(self.shapes))
        cases.append(("dtype", self.shapes, wrong_dtype, "dtype"))

        for label, shapes, dtype_name, expected in cases:
            with self.subTest(label=label):
                source = self.root / f"source-{label}"
                source.mkdir()
                (source / "config.json").write_bytes(canonical_json(self.config))
                write_safetensors(source / "model.safetensors", shapes,
                                  wrong_dtype_name=dtype_name)
                original_source = self.source
                self.source = source
                try:
                    output = self.root / f"bundle-{label}"
                    result = self.convert(output)
                finally:
                    self.source = original_source
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected, result.stderr.lower())
                self.assertFalse(output.exists())

    def test_rejects_unsupported_or_unknown_configuration(self):
        mutations = [
            ("architecture", {"architectures": ["OtherModel"]}),
            ("attention bias", {"attention_bias": True}),
            ("integer boolean", {"attention_bias": 0}),
            ("rope scaling", {"rope_scaling": {"type": "linear"}}),
            ("unknown", {"unrecognized_option": 1}),
        ]
        for label, update in mutations:
            with self.subTest(label=label):
                config = dict(self.config)
                config.update(update)
                (self.source / "config.json").write_bytes(canonical_json(config))
                output = self.root / f"bundle-{label.replace(' ', '-')}"
                result = self.convert(output)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(output.exists())

    def test_rejects_nonstandard_numbers_and_source_symlinks(self):
        config_path = self.source / "config.json"
        config_path.write_text(config_path.read_text().replace("0.02", "NaN"))
        result = self.convert(self.root / "nan-bundle")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "nan-bundle").exists())

        config_path.write_bytes(canonical_json(self.config))
        weights = self.source / "model.safetensors"
        target = self.source / "real-model.safetensors"
        weights.rename(target)
        weights.symlink_to(target)
        result = self.convert(self.root / "symlink-bundle")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("symbolic link", result.stderr.lower())
        self.assertFalse((self.root / "symlink-bundle").exists())

    def test_rejects_layer_count_beyond_native_inventory_limit(self):
        config = dict(self.config)
        config["num_hidden_layers"] = 373
        config["max_window_layers"] = 373
        (self.source / "config.json").write_bytes(canonical_json(config))
        result = self.convert(self.root / "excessive-layers")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("member limit", result.stderr.lower())
        self.assertFalse((self.root / "excessive-layers").exists())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--converter", required=True)
    parser.add_argument("--caffe", required=True)
    ARGS, remaining = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *remaining])
