#!/usr/bin/env python3
"""Opt-in real Qwen3 tensor ingestion; no downloads or inference delegation.

Build safetensors_f32_test first. Expectations decode the original checkpoint's
BF16 bytes arithmetically, independently of C++'s bit-expansion implementation.
The projection matrix is used as an Embedding table to exercise an existing
operator; this is not Qwen attention or full-model execution.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

SOURCE_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
TENSOR = "model.layers.0.self_attn.q_proj.weight"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, action="append", required=True)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    source_hash = sha256(args.source)
    if source_hash != SOURCE_SHA256:
        raise ValueError("source is not the pinned Qwen3-0.6B checkpoint")
    with args.source.open("rb") as source:
        header_size = struct.unpack("<Q", source.read(8))[0]
        descriptor = json.loads(source.read(header_size))[TENSOR]
        if descriptor["dtype"] != "BF16" or descriptor["shape"] != [2048, 1024]:
            raise ValueError("unexpected Qwen3 tensor schema")
        start, end = descriptor["data_offsets"]
        source.seek(8 + header_size + start)
        payload = source.read(end - start)
    expected = bytearray()
    for (word,) in struct.iter_unpack("<H", payload):
        sign = -1 if word & 0x8000 else 1
        exponent, fraction = (word >> 7) & 255, word & 127
        if exponent == 255:
            raise ValueError("non-finite real checkpoint value")
        value = sign * (math.ldexp(fraction, -133) if exponent == 0 else
                        math.ldexp(128 + fraction, exponent - 134))
        expected.extend(struct.pack("<f", value))
    print(f"source_sha256={source_hash} tensor={TENSOR} shape={descriptor['shape']}", flush=True)
    print(f"source_tensor_sha256={hashlib.sha256(payload).hexdigest()} "
          f"expected_f32_sha256={hashlib.sha256(expected).hexdigest()}", flush=True)
    print(f"executable_sha256={sha256(args.executable)}", flush=True)
    with tempfile.TemporaryDirectory(prefix="caffe-qwen3-f32-") as temporary:
        reference = Path(temporary) / "expected.f32"
        reference.write_bytes(expected)
        for bundle in args.bundle:
            index = bundle / "weights.index.json"
            shard = bundle / json.loads(index.read_text())["weight_map"][TENSOR]
            print(f"bundle={bundle} index_sha256={sha256(index)} "
                  f"shard_sha256={sha256(shard)}", flush=True)
            subprocess.run([str(args.executable.resolve()), args.backend,
                            str(shard), TENSOR, str(reference)], check=True)


if __name__ == "__main__":
    main()
