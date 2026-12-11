#!/usr/bin/env python3
from __future__ import annotations

"""Strict offline converter for dense Qwen3 causal-language-model weights."""

import argparse
import ctypes
import errno
import hashlib
import json
import math
import os
import pathlib
import shutil
import stat
import struct
import sys
import tempfile

SCHEMA_VERSION = 1
CONVERTER_VERSION = 1
MAX_CONFIG_BYTES = 1024 * 1024
MAX_HEADER_BYTES = 16 * 1024 * 1024
MAX_HEADER_MEMBERS = 4096
MAX_RANK = 32
SUPPORTED_CONFIG_KEYS = {
    "architectures", "attention_bias", "attention_dropout", "bos_token_id",
    "eos_token_id", "head_dim", "hidden_act", "hidden_size",
    "initializer_range", "intermediate_size", "max_position_embeddings",
    "max_window_layers", "model_type", "num_attention_heads",
    "num_hidden_layers", "num_key_value_heads", "rms_norm_eps",
    "rope_scaling", "rope_theta", "sliding_window", "tie_word_embeddings",
    "torch_dtype", "transformers_version", "use_cache",
    "use_sliding_window", "vocab_size",
}


class ConversionError(RuntimeError):
    pass


def reject_duplicate_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConversionError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def load_json(path):
    try:
        with path.open("r", encoding="utf-8") as source:
            return json.load(
                source, object_pairs_hook=reject_duplicate_pairs,
                parse_constant=lambda value: (_ for _ in ()).throw(
                    ConversionError(f"non-standard JSON number: {value}")))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ConversionError(f"cannot read {path.name}: {error}") from error


def require_integer(config, name, minimum=0):
    value = config[name]
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConversionError(f"config member {name} must be an integer >= {minimum}")
    return value


def validate_config(config):
    if not isinstance(config, dict):
        raise ConversionError("config root must be an object")
    missing = sorted(SUPPORTED_CONFIG_KEYS - set(config))
    unknown = sorted(set(config) - SUPPORTED_CONFIG_KEYS)
    if missing:
        raise ConversionError("missing config member: " + ", ".join(missing))
    if unknown:
        raise ConversionError("unknown config member: " + ", ".join(unknown))

    fixed = {
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "hidden_act": "silu",
        "model_type": "qwen3",
        "rope_scaling": None,
        "sliding_window": None,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
        "use_cache": True,
        "use_sliding_window": False,
    }
    for name, supported in fixed.items():
        if type(config[name]) is not type(supported) or config[name] != supported:
            raise ConversionError(
                f"unsupported config member {name}: expected {supported!r}")

    positive = (
        "head_dim", "hidden_size", "intermediate_size",
        "max_position_embeddings", "num_attention_heads",
        "num_hidden_layers", "num_key_value_heads", "vocab_size",
    )
    for name in positive:
        require_integer(config, name, 1)
    if 3 + 11 * config["num_hidden_layers"] > MAX_HEADER_MEMBERS - 1:
        raise ConversionError(
            "configured tensor inventory exceeds safetensors member limit")
    require_integer(config, "bos_token_id", 0)
    require_integer(config, "eos_token_id", 0)
    max_window_layers = require_integer(config, "max_window_layers", 0)
    if max_window_layers != config["num_hidden_layers"]:
        raise ConversionError("max_window_layers must equal num_hidden_layers")
    if config["num_attention_heads"] % config["num_key_value_heads"] != 0:
        raise ConversionError(
            "num_attention_heads must be divisible by num_key_value_heads")
    for name in ("initializer_range", "rms_norm_eps", "rope_theta"):
        value = config[name]
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                not math.isfinite(value) or value <= 0):
            raise ConversionError(f"config member {name} must be positive")
    if (isinstance(config["transformers_version"], bool) or
            not isinstance(config["transformers_version"], str) or
            not config["transformers_version"]):
        raise ConversionError("transformers_version must be a nonempty string")
    if config["bos_token_id"] >= config["vocab_size"]:
        raise ConversionError("bos_token_id is outside vocabulary")
    if config["eos_token_id"] >= config["vocab_size"]:
        raise ConversionError("eos_token_id is outside vocabulary")
    return config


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


def checked_element_count(shape, name):
    count = 1
    if not isinstance(shape, list):
        raise ConversionError(f"tensor {name} shape must be an array")
    if len(shape) > MAX_RANK:
        raise ConversionError(f"tensor {name} rank exceeds {MAX_RANK}")
    for dimension in shape:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 0:
            raise ConversionError(f"tensor {name} has invalid shape")
        count *= dimension
        if count > (1 << 63) - 1:
            raise ConversionError(f"tensor {name} shape overflows")
    return count


def read_safetensors_inventory(path):
    try:
        file_size = path.stat().st_size
        with path.open("rb") as source:
            prefix = source.read(8)
            if len(prefix) != 8:
                raise ConversionError("safetensors header length is truncated")
            header_size = struct.unpack("<Q", prefix)[0]
            if header_size == 0 or header_size > MAX_HEADER_BYTES:
                raise ConversionError("safetensors header length is invalid")
            if header_size > file_size - 8:
                raise ConversionError("safetensors header exceeds file size")
            encoded = source.read(header_size)
            if len(encoded) != header_size:
                raise ConversionError("safetensors header is truncated")
    except OSError as error:
        raise ConversionError(f"cannot read model.safetensors: {error}") from error
    try:
        header = json.loads(encoded, object_pairs_hook=reject_duplicate_pairs)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ConversionError(f"invalid safetensors header: {error}") from error
    if not isinstance(header, dict):
        raise ConversionError("safetensors header root must be an object")
    if len(header) > MAX_HEADER_MEMBERS:
        raise ConversionError("safetensors header exceeds member limit")

    payload_size = file_size - 8 - header_size
    tensors = {}
    ranges = []
    for name, descriptor in header.items():
        if name == "__metadata__":
            if not isinstance(descriptor, dict) or any(
                    not isinstance(key, str) or not isinstance(value, str)
                    for key, value in descriptor.items()):
                raise ConversionError("invalid safetensors metadata")
            continue
        if not isinstance(name, str) or not name:
            raise ConversionError("tensor name must be nonempty")
        if not isinstance(descriptor, dict) or set(descriptor) != {
                "dtype", "shape", "data_offsets"}:
            raise ConversionError(f"tensor {name} descriptor is invalid")
        dtype = descriptor["dtype"]
        if dtype != "BF16":
            raise ConversionError(f"tensor {name} has unsupported dtype {dtype!r}")
        shape = descriptor["shape"]
        count = checked_element_count(shape, name)
        offsets = descriptor["data_offsets"]
        if (not isinstance(offsets, list) or len(offsets) != 2 or
                any(isinstance(value, bool) or not isinstance(value, int)
                    for value in offsets)):
            raise ConversionError(f"tensor {name} has invalid data offsets")
        begin, end = offsets
        if begin < 0 or end < begin or end > payload_size:
            raise ConversionError(f"tensor {name} data offsets are out of bounds")
        if end - begin != count * 2:
            raise ConversionError(f"tensor {name} byte size does not match shape")
        tensors[name] = {
            "dtype": dtype,
            "shape": shape,
            "offset": 8 + header_size + begin,
            "size": end - begin,
        }
        ranges.append((begin, end, name))
    cursor = 0
    for begin, end, name in sorted(ranges):
        if begin != cursor:
            relation = "overlap" if begin < cursor else "uncovered bytes"
            raise ConversionError(f"tensor {name} creates payload {relation}")
        cursor = end
    if cursor != payload_size:
        raise ConversionError("safetensors payload has uncovered bytes")
    return tensors


def sha256_file(path):
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source:
            while True:
                block = source.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
    except OSError as error:
        raise ConversionError(f"cannot hash {path.name}: {error}") from error
    return digest.hexdigest()


def validate_tensors(actual, expected):
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    if missing:
        raise ConversionError("missing tensor: " + ", ".join(missing))
    if unexpected:
        raise ConversionError("unexpected tensor: " + ", ".join(unexpected))
    for name in sorted(expected):
        if actual[name]["shape"] != expected[name]:
            raise ConversionError(
                f"tensor {name} shape {actual[name]['shape']} does not match "
                f"expected {expected[name]}")


def shard_header(names, tensors):
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    cursor = 0
    for name in names:
        tensor = tensors[name]
        header[name] = {
            "dtype": tensor["dtype"],
            "shape": tensor["shape"],
            "data_offsets": [cursor, cursor + tensor["size"]],
        }
        cursor += tensor["size"]
    encoded = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    if len(encoded) > MAX_HEADER_BYTES:
        raise ConversionError("output safetensors header exceeds 16 MiB")
    return encoded, cursor


def shard_file_size(names, tensors):
    encoded, payload_size = shard_header(names, tensors)
    return 8 + len(encoded) + payload_size


def assign_shards(tensors, limit):
    shards = []
    current = []
    for name in sorted(tensors):
        candidate = [*current, name]
        if (current and
                (len(candidate) + 1 > MAX_HEADER_MEMBERS or
                 shard_file_size(candidate, tensors) > limit)):
            shards.append(current)
            current = []
        current.append(name)
    if current:
        shards.append(current)
    return shards


def write_shard(path, names, tensors, source_path):
    encoded, _ = shard_header(names, tensors)
    with source_path.open("rb") as source, path.open("wb") as output:
        output.write(struct.pack("<Q", len(encoded)))
        output.write(encoded)
        for name in names:
            tensor = tensors[name]
            source.seek(tensor["offset"])
            remaining = tensor["size"]
            while remaining:
                block = source.read(min(1024 * 1024, remaining))
                if not block:
                    raise ConversionError(f"tensor {name} payload is truncated")
                output.write(block)
                remaining -= len(block)
        output.flush()
        os.fsync(output.fileno())


def write_json(path, value):
    encoded = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    with path.open("wb") as output:
        output.write(encoded)
        output.flush()
        os.fsync(output.fileno())


def snapshot_regular_file(source_path, destination_path, maximum_size=None):
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(source_path, flags)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ConversionError(
                f"source {source_path.name} must not be a symbolic link") from error
        raise ConversionError(f"cannot open {source_path.name}: {error}") from error
    digest = hashlib.sha256()
    try:
        information = os.fstat(descriptor)
        if not stat.S_ISREG(information.st_mode):
            raise ConversionError(f"source {source_path.name} is not a regular file")
        if maximum_size is not None and information.st_size > maximum_size:
            raise ConversionError(
                f"source {source_path.name} exceeds {maximum_size} bytes")
        with os.fdopen(descriptor, "rb", closefd=False) as source, \
                destination_path.open("wb") as destination:
            while True:
                block = source.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
                destination.write(block)
            destination.flush()
            os.fsync(destination.fileno())
        return digest.hexdigest(), information.st_size
    finally:
        os.close(descriptor)


def publish_without_replacement(staging, output_dir):
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise ConversionError("atomic no-replace directory publication is unsupported")
    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p,
                          ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    renameat2.restype = ctypes.c_int
    result = renameat2(-100, os.fsencode(staging), -100,
                       os.fsencode(output_dir), 1)
    if result != 0:
        error_number = ctypes.get_errno()
        if error_number == errno.EEXIST:
            raise ConversionError(f"output destination already exists: {output_dir}")
        raise ConversionError(
            f"cannot publish output bundle: {os.strerror(error_number)}")


def convert(args):
    source_dir = pathlib.Path(args.source_dir)
    output_dir = pathlib.Path(args.output_dir)
    config_path = source_dir / "config.json"
    weights_path = source_dir / "model.safetensors"
    if not source_dir.is_dir():
        raise ConversionError(f"source directory does not exist: {source_dir}")
    if not config_path.is_file() or not weights_path.is_file():
        raise ConversionError("source must contain config.json and model.safetensors")
    if len(args.expected_weight_sha256) != 64 or any(
            character not in "0123456789abcdef"
            for character in args.expected_weight_sha256):
        raise ConversionError("expected weight SHA-256 must be 64 lowercase hex digits")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = pathlib.Path(tempfile.mkdtemp(
        prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent))
    try:
        snapshot_config = staging / ".source-config.json"
        snapshot_weights = staging / ".source-model.safetensors"
        config_hash, config_size = snapshot_regular_file(
            config_path, snapshot_config, MAX_CONFIG_BYTES)
        actual_hash, weights_size = snapshot_regular_file(
            weights_path, snapshot_weights)
        if actual_hash != args.expected_weight_sha256:
            raise ConversionError(
                f"weight SHA-256 mismatch: expected {args.expected_weight_sha256}, "
                f"got {actual_hash}")
        config = validate_config(load_json(snapshot_config))
        tensors = read_safetensors_inventory(snapshot_weights)
        validate_tensors(tensors, expected_shapes(config))
        shards = assign_shards(tensors, args.max_shard_bytes)

        shard_names = []
        weight_map = {}
        width = max(5, len(str(len(shards))))
        for index, names in enumerate(shards, 1):
            shard_name = (f"weights-{index:0{width}d}-of-"
                          f"{len(shards):0{width}d}.safetensors")
            shard_names.append(shard_name)
            write_shard(staging / shard_name, names, tensors, snapshot_weights)
            for name in names:
                weight_map[name] = shard_name

        model = {
            "architecture": "Qwen3ForCausalLM",
            "config": config,
            "schema_version": SCHEMA_VERSION,
        }
        index = {
            "metadata": {"total_size": sum(tensor["size"] for tensor in tensors.values())},
            "weight_map": weight_map,
        }
        write_json(staging / "model.json", model)
        write_json(staging / "weights.index.json", index)

        output_files = ["model.json", "weights.index.json", *shard_names]
        manifest = {
            "aliases": [],
            "converter": {
                "name": "caffe-qwen3-converter",
                "version": CONVERTER_VERSION,
            },
            "outputs": [
                {
                    "name": name,
                    "sha256": sha256_file(staging / name),
                    "size": (staging / name).stat().st_size,
                }
                for name in output_files
            ],
            "schema_version": SCHEMA_VERSION,
            "source": {
                "config": {
                    "sha256": config_hash,
                    "size": config_size,
                },
                "declared_repository": args.repository,
                "declared_revision": args.revision,
                "identity_verification": "caller-provided-weight-sha256",
                "weights": {
                    "sha256": actual_hash,
                    "size": weights_size,
                },
            },
            "tensors": [
                {
                    "dtype": tensors[name]["dtype"],
                    "layout": "row-major",
                    "name": name,
                    "shape": tensors[name]["shape"],
                    "transform": "identity",
                }
                for name in sorted(tensors)
            ],
            "transforms": [],
        }
        write_json(staging / "manifest.json", manifest)
        snapshot_config.unlink()
        snapshot_weights.unlink()
        directory_descriptor = os.open(staging, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
        publish_without_replacement(staging, output_dir)
        parent_descriptor = os.open(output_dir.parent, os.O_RDONLY)
        try:
            os.fsync(parent_descriptor)
        finally:
            os.close(parent_descriptor)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert a local dense Qwen3 checkpoint into a Caffe bundle")
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--expected-weight-sha256", required=True)
    parser.add_argument("--max-shard-bytes", type=int, default=1024 * 1024 * 1024)
    args = parser.parse_args()
    if args.max_shard_bytes <= 0 or args.max_shard_bytes > 1024 * 1024 * 1024:
        parser.error("--max-shard-bytes must be between 1 and 1073741824")
    if not args.repository or not args.revision:
        parser.error("repository and revision must be nonempty")
    return args


def main():
    try:
        convert(parse_args())
    except ConversionError as error:
        print(f"convert_qwen3: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
