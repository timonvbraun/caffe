#!/usr/bin/env python3
"""Experimental Qwen3 evidence-checker checkpoint, NOT an acceptance authority.

The CLI emits only false criteria. Internal evaluation functions are retained
for development and have known replay, GPU-identity, and build-provenance flaws.
Do not use them to establish model support or drive continuation progress.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
GIT = "/usr/bin/git"
CMAKE = "/usr/bin/cmake"
TAR = "/usr/bin/tar"
SAFE_ENV = {
    "PATH": "/usr/local/cuda-12.0/bin:/usr/bin:/bin",
    "LANG": "C",
    "LC_ALL": "C",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_NO_REPLACE_OBJECTS": "1",
}
SCHEMA = "caffe.acceptance.qwen3-text.v1"
RUNTIME_SCHEMA = "caffe.runtime.qwen3-text.v1"
REPOSITORY = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
WEIGHT_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
CONFIG_SHA256 = "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd"
DEVICE_NAME = "NVIDIA RTX A4500"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
UUID = re.compile(
    r"^GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
CRITERION_NAMES = (
    "authenticated_evidence_complete",
    "deterministic_conversion",
    "deterministic_token_ids",
    "native_cuda_inference",
    "pinned_source_verified",
    "reference_parity",
    "text_generation_completed",
)
EVIDENCE_KEYS = {"schema", "model", "conversion", "runtime_artifacts", "run_log"}
MODEL_KEYS = {
    "repository", "revision", "weight_sha256", "source_weight_path",
    "source_weight_observed_sha256", "config_sha256", "source_config_path",
    "source_config_observed_sha256",
}
CONVERSION_KEYS = {"manifest_path", "repeat_manifest_path", "converter_sha256"}
ARTIFACT_KEYS = {
    "binary_sha256", "input_sha256", "reference_sha256", "manifest_sha256",
}
RUN_LOG_KEYS = {"path", "sha256"}
RAW_REPORT_KEYS = {"schema", "runtime", "parity", "generation"}
RUNTIME_KEYS = {
    "backend", "device_name", "device_uuid", "source_commit", "binary_sha256",
    "input_sha256", "reference_sha256", "manifest_sha256",
}
PARITY_KEYS = {"reference_revision", "logits"}
GENERATION_KEYS = {
    "decoding", "token_ids", "text", "tokens_per_second",
    "peak_gpu_memory_bytes",
}
INTERNAL_REPORT_KEYS = RAW_REPORT_KEYS | {
    "_repeat_report", "_reference", "_observed_stdout_sha256",
    "_observed_binary_sha256", "_observed_input_sha256",
    "_observed_reference_sha256", "_observed_manifest_sha256",
    "_observed_cuda_runs",
}


def exact_keys(value, expected):
    return isinstance(value, dict) and set(value) == expected


def load_json(path: pathlib.Path):
    def reject_duplicates(pairs):
        value = {}
        for key, member in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON member: {key}")
            value[key] = member
        return value

    try:
        with path.open("r", encoding="utf-8") as source:
            return json.load(source, object_pairs_hook=reject_duplicates)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        return None


def load_json_bytes(encoded):
    def reject_duplicates(pairs):
        value = {}
        for key, member in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON member: {key}")
            value[key] = member
        return value

    try:
        return json.loads(encoded, object_pairs_hook=reject_duplicates)
    except (UnicodeError, ValueError, json.JSONDecodeError):
        return None


def head_file(relative, commit):
    if not isinstance(commit, str) or not COMMIT.fullmatch(commit):
        return None
    try:
        result = subprocess.run(
            [GIT, "show", f"{commit}:{relative}"], cwd=ROOT,
            env=SAFE_ENV, capture_output=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def trusted_converter_module(commit):
    encoded = head_file("tools/convert_qwen3.py", commit)
    if encoded is None:
        return None
    try:
        spec = importlib.util.spec_from_loader(
            "_caffe_qwen3_head_converter", loader=None)
        if spec is None:
            return None
        module = importlib.util.module_from_spec(spec)
        exec(compile(encoded, "HEAD:tools/convert_qwen3.py", "exec"), module.__dict__)
        return module
    except Exception:
        return None


def repository_head():
    try:
        result = subprocess.run(
            [GIT, "rev-parse", "HEAD"], cwd=ROOT, env=SAFE_ENV,
            text=True, capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    value = result.stdout.strip()
    return value if result.returncode == 0 and COMMIT.fullmatch(value) else None


def file_sha256(path: pathlib.Path):
    try:
        if path.is_symlink() or not path.is_file():
            return None
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def snapshot_regular_file(source_path, destination_path):
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(source_path, flags)
    digest = hashlib.sha256()
    try:
        information = os.fstat(descriptor)
        if not stat.S_ISREG(information.st_mode):
            raise OSError("source is not a regular file")
        with os.fdopen(descriptor, "rb", closefd=False) as source, \
                destination_path.open("xb") as destination:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
                destination.write(block)
            destination.flush()
            os.fsync(destination.fileno())
        return digest.hexdigest()
    finally:
        os.close(descriptor)


def bundle_member_identities(manifest_path_value):
    if not isinstance(manifest_path_value, (str, pathlib.Path)):
        return set()
    manifest_path = pathlib.Path(manifest_path_value)
    if manifest_path.name != "manifest.json":
        return set()
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    directory_flags = flags | getattr(os, "O_DIRECTORY", 0)
    directory_descriptor = None
    try:
        directory_descriptor = os.open(manifest_path.parent, directory_flags)
        members = os.listdir(directory_descriptor)
        if "manifest.json" not in members or len(members) != len(set(members)):
            return set()
        identities = set()
        for name in members:
            if pathlib.PurePath(name).name != name:
                return set()
            descriptor = os.open(name, flags, dir_fd=directory_descriptor)
            try:
                information = os.fstat(descriptor)
                if not stat.S_ISREG(information.st_mode):
                    return set()
                identities.add((information.st_dev, information.st_ino))
            finally:
                os.close(descriptor)
        return identities if len(identities) == len(members) else set()
    except OSError:
        return set()
    finally:
        if directory_descriptor is not None:
            os.close(directory_descriptor)


def snapshot_bundle(manifest_path_value, destination, commit):
    if not isinstance(manifest_path_value, str):
        return None
    manifest_path = pathlib.Path(manifest_path_value)
    if manifest_path.name != "manifest.json":
        return None
    flags = (os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) |
             getattr(os, "O_NOFOLLOW", 0))
    directory_flags = flags | getattr(os, "O_DIRECTORY", 0)
    directory_descriptor = None
    try:
        directory_descriptor = os.open(manifest_path.parent, directory_flags)
        members = os.listdir(directory_descriptor)
        if "manifest.json" not in members or len(members) != len(set(members)):
            return None
        destination.mkdir()
        for name in members:
            if pathlib.PurePath(name).name != name:
                return None
            descriptor = os.open(name, flags, dir_fd=directory_descriptor)
            try:
                information = os.fstat(descriptor)
                if not stat.S_ISREG(information.st_mode):
                    return None
                target = destination / name
                with os.fdopen(descriptor, "rb", closefd=False) as source, \
                        target.open("xb") as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
                    output.flush()
                    os.fsync(output.fileno())
            finally:
                os.close(descriptor)
        snapshot_manifest = destination / "manifest.json"
        return (
            snapshot_manifest
            if valid_bundle(str(snapshot_manifest), commit)
            else None
        )
    except OSError:
        return None
    finally:
        if directory_descriptor is not None:
            os.close(directory_descriptor)


def authenticated_bundle_hash(manifest_path_value, commit):
    try:
        with tempfile.TemporaryDirectory(prefix="caffe-qwen-bundle-check-") as temporary:
            manifest = snapshot_bundle(
                manifest_path_value, pathlib.Path(temporary) / "bundle", commit)
            return file_sha256(manifest) if manifest is not None else None
    except OSError:
        return None


def regular_file_hash(path_value, expected):
    if not isinstance(path_value, str) or not SHA256.fullmatch(str(expected or "")):
        return False
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path_value, flags)
        digest = hashlib.sha256()
        try:
            information = os.fstat(descriptor)
            if not stat.S_ISREG(information.st_mode):
                return False
            with os.fdopen(descriptor, "rb", closefd=False) as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
            return digest.hexdigest() == expected
        finally:
            os.close(descriptor)
    except OSError:
        return False

def valid_bundle(manifest_path_value, commit):
    if not isinstance(manifest_path_value, str):
        return None
    manifest_path = pathlib.Path(manifest_path_value)
    if manifest_path.name != "manifest.json" or manifest_path.is_symlink():
        return None
    manifest = load_json(manifest_path)
    converter_impl = trusted_converter_module(commit)
    if not isinstance(manifest, dict) or converter_impl is None:
        return None
    if set(manifest) != {
            "aliases", "converter", "outputs", "schema_version", "source",
            "tensors", "transforms"}:
        return None
    source = manifest.get("source")
    outputs = manifest.get("outputs")
    tensors = manifest.get("tensors")
    converter = manifest.get("converter")
    if not all((
        type(manifest.get("schema_version")) is int and
        manifest.get("schema_version") == 1,
        isinstance(converter, dict) and set(converter) == {"name", "version"},
        isinstance(converter, dict) and
        converter.get("name") == "caffe-qwen3-converter",
        isinstance(converter, dict) and
        type(converter.get("version")) is int and converter.get("version") == 1,
        manifest.get("aliases") == [],
        manifest.get("transforms") == [],
        isinstance(source, dict) and set(source) == {
            "config", "declared_repository", "declared_revision",
            "identity_verification", "weights"},
        isinstance(outputs, list) and bool(outputs),
        isinstance(tensors, list) and bool(tensors),
    )):
        return None
    weights = source.get("weights")
    config_source = source.get("config")
    if not isinstance(weights, dict) or set(weights) != {"sha256", "size"}:
        return None
    if not isinstance(config_source, dict) or set(config_source) != {"sha256", "size"}:
        return None
    if not all((
        source.get("declared_repository") == REPOSITORY,
        source.get("declared_revision") == REVISION,
        source.get("identity_verification") == "caller-provided-weight-sha256",
        weights.get("sha256") == WEIGHT_SHA256,
        type(weights.get("size")) is int and weights["size"] > 0,
        config_source.get("sha256") == CONFIG_SHA256,
        type(config_source.get("size")) is int and config_source["size"] > 0,
    )):
        return None

    names = set()
    file_identities = set()
    for output in outputs:
        if not isinstance(output, dict) or set(output) != {"name", "sha256", "size"}:
            return None
        name = output.get("name")
        expected_hash = output.get("sha256")
        size = output.get("size")
        if (not isinstance(name, str) or pathlib.PurePath(name).name != name or
                name in names or type(size) is not int or size < 1 or
                not SHA256.fullmatch(str(expected_hash or ""))):
            return None
        path = manifest_path.parent / name
        try:
            information = path.stat()
            identity = (information.st_dev, information.st_ino)
            if (path.is_symlink() or not path.is_file() or
                    information.st_size != size or identity in file_identities or
                    file_sha256(path) != expected_hash):
                return None
        except OSError:
            return None
        names.add(name)
        file_identities.add(identity)

    shard_names = sorted(
        name for name in names
        if re.fullmatch(r"weights-[0-9]{5}-of-[0-9]{5}\.safetensors", name))
    if (not shard_names or
            names != {"model.json", "weights.index.json", *shard_names}):
        return None
    expected_shards = [
        f"weights-{index:05d}-of-{len(shard_names):05d}.safetensors"
        for index in range(1, len(shard_names) + 1)]
    if shard_names != expected_shards:
        return None

    model = load_json(manifest_path.parent / "model.json")
    index = load_json(manifest_path.parent / "weights.index.json")
    if (not isinstance(model, dict) or
            set(model) != {"architecture", "config", "schema_version"} or
            model.get("architecture") != "Qwen3ForCausalLM" or
            type(model.get("schema_version")) is not int or
            model.get("schema_version") != 1 or
            not isinstance(model.get("config"), dict)):
        return None
    if (not isinstance(index, dict) or set(index) != {"metadata", "weight_map"} or
            not isinstance(index.get("metadata"), dict) or
            set(index["metadata"]) != {"total_size"} or
            type(index["metadata"].get("total_size")) is not int or
            index["metadata"]["total_size"] <= 0 or
            not isinstance(index.get("weight_map"), dict)):
        return None
    try:
        config = converter_impl.validate_config(model["config"])
        expected_shapes = converter_impl.expected_shapes(config)
        inventory = {}
        total_size = 0
        observed_map = {}
        for shard_name in shard_names:
            shard_inventory = converter_impl.read_safetensors_inventory(
                manifest_path.parent / shard_name)
            if set(inventory).intersection(shard_inventory):
                return None
            inventory.update(shard_inventory)
            for name, descriptor in shard_inventory.items():
                observed_map[name] = shard_name
                total_size += descriptor["size"]
        converter_impl.validate_tensors(inventory, expected_shapes)
    except Exception:
        return None
    if index["weight_map"] != observed_map or index["metadata"]["total_size"] != total_size:
        return None

    manifest_tensors = {}
    for tensor in tensors:
        if (not isinstance(tensor, dict) or set(tensor) != {
                "dtype", "layout", "name", "shape", "transform"}):
            return None
        name = tensor.get("name")
        shape = tensor.get("shape")
        if (not isinstance(name, str) or not name or name in manifest_tensors or
                not isinstance(shape, list) or not shape or
                any(type(dimension) is not int or dimension <= 0 for dimension in shape) or
                tensor.get("dtype") != "BF16" or
                tensor.get("layout") != "row-major" or
                tensor.get("transform") != "identity"):
            return None
        manifest_tensors[name] = (tensor["dtype"], tensor["shape"])
    observed_tensors = {
        name: (descriptor["dtype"], descriptor["shape"])
        for name, descriptor in inventory.items()}
    if manifest_tensors != observed_tensors:
        return None

    try:
        expected_members = {"manifest.json", *names}
        actual_members = set()
        for member in manifest_path.parent.iterdir():
            if member.is_symlink() or not member.is_file():
                return None
            actual_members.add(member.name)
        if actual_members != expected_members:
            return None
        return file_sha256(manifest_path)
    except OSError:
        return None



def fresh_conversion_check(model, commit):
    """Run the pinned converter twice; do not trust pre-existing conversion receipts."""
    weight_value = model.get("source_weight_path") if isinstance(model, dict) else None
    config_value = model.get("source_config_path") if isinstance(model, dict) else None
    if not isinstance(weight_value, str) or not isinstance(config_value, str):
        return False
    weight = pathlib.Path(weight_value)
    config = pathlib.Path(config_value)
    try:
        if (weight.name != "model.safetensors" or config.name != "config.json" or
                weight.parent.resolve(strict=True) != config.parent.resolve(strict=True)):
            return False
        source_dir = weight.parent.resolve(strict=True)
    except OSError:
        return False
    converter_bytes = head_file("tools/convert_qwen3.py", commit)
    if converter_bytes is None:
        return False
    try:
        with tempfile.TemporaryDirectory(prefix="caffe-qwen3-acceptance-") as temporary:
            temporary_path = pathlib.Path(temporary)
            converter = temporary_path / "convert_qwen3.py"
            converter.write_bytes(converter_bytes)
            hashes = []
            for label in ("first", "repeat"):
                output = temporary_path / label
                command = [
                    sys.executable,
                    str(converter),
                    "--source-dir", str(source_dir),
                    "--output-dir", str(output),
                    "--repository", REPOSITORY,
                    "--revision", REVISION,
                    "--expected-weight-sha256", WEIGHT_SHA256,
                    "--max-shard-bytes", str(1024 * 1024 * 1024),
                ]
                result = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=SAFE_ENV,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=900,
                    check=False,
                )
                if result.returncode != 0:
                    return False
                manifest_hash = valid_bundle(
                    str(output / "manifest.json"), commit)
                if not manifest_hash:
                    return False
                hashes.append(manifest_hash)
            return hashes[0] if hashes[0] == hashes[1] else None
    except (OSError, subprocess.SubprocessError):
        return False


def tracked_file_hash(path: pathlib.Path, commit):
    try:
        relative = path.resolve().relative_to(ROOT.resolve()).as_posix()
        tracked = subprocess.run(
            [GIT, "show", f"{commit}:{relative}"],
            cwd=ROOT,
            env=SAFE_ENV,
            capture_output=True,
            check=True,
        ).stdout
        current = path.read_bytes()
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None
    return hashlib.sha256(current).hexdigest() if current == tracked else None


def repository_is_clean():
    try:
        result = subprocess.run(
            [GIT, "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            env=SAFE_ENV,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return not result.stdout.strip()


def export_commit(commit, destination):
    if not isinstance(commit, str) or not COMMIT.fullmatch(commit):
        return False
    try:
        archive = subprocess.run(
            [GIT, "archive", "--format=tar", commit], cwd=ROOT, env=SAFE_ENV,
            capture_output=True, timeout=60, check=False)
        if archive.returncode != 0:
            return False
        extracted = subprocess.run(
            [TAR, "-xf", "-", "-C", str(destination)], input=archive.stdout,
            env=SAFE_ENV, capture_output=True, timeout=60, check=False)
        return extracted.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def runtime_input_bytes(reference):
    if not isinstance(reference, dict) or set(reference) != {
            "schema", "revision", "input", "logits", "token_ids", "text"}:
        return None
    runtime_input = reference.get("input")
    logits = reference.get("logits")
    token_ids = reference.get("token_ids")
    if not (
        reference.get("schema") == "caffe.reference.qwen3-text.v1" and
        reference.get("revision") == REVISION and
        isinstance(runtime_input, dict) and
        set(runtime_input) == {"prompt", "max_new_tokens"} and
        nonempty(runtime_input.get("prompt")) and
        type(runtime_input.get("max_new_tokens")) is int and
        0 < runtime_input["max_new_tokens"] <= 256 and
        isinstance(logits, list) and bool(logits) and
        all(not isinstance(value, bool) and isinstance(value, (int, float)) and
            math.isfinite(value) for value in logits) and
        isinstance(token_ids, list) and bool(token_ids) and
        all(type(token) is int and token >= 0 for token in token_ids) and
        nonempty(reference.get("text"))
    ):
        return None
    return (json.dumps({
        "schema": "caffe.runtime-input.qwen3-text.v1",
        "prompt": runtime_input["prompt"],
        "max_new_tokens": runtime_input["max_new_tokens"],
    }, sort_keys=True, separators=(",", ":")) + "\n").encode()


def sandbox_system_paths():
    """Bound host metadata to loader, CUDA, hardware, and this process only."""
    candidates = (
        "/usr",
        "/etc/ld.so.cache",
        "/proc/self",
        "/proc/cpuinfo",
        "/proc/meminfo",
        "/proc/modules",
        "/proc/version",
        "/proc/driver/nvidia",
        "/sys/devices",
        "/sys/bus/pci",
        "/sys/class/drm",
    )
    return tuple(path for path in candidates if pathlib.Path(path).exists())


def sandbox_device_paths():
    """Return only stateless/CUDA device nodes; never shared writable storage."""
    candidates = [
        pathlib.Path("/dev/null"), pathlib.Path("/dev/zero"),
        pathlib.Path("/dev/random"), pathlib.Path("/dev/urandom"),
        pathlib.Path("/dev/nvidia0"), pathlib.Path("/dev/nvidiactl"),
        pathlib.Path("/dev/nvidia-uvm"), pathlib.Path("/dev/nvidia-uvm-tools"),
    ]
    dri = pathlib.Path("/dev/dri")
    if dri.is_dir() and not dri.is_symlink():
        candidates.extend(sorted(dri.glob("card*")))
        candidates.extend(sorted(dri.glob("renderD*")))
    accepted = []
    for candidate in candidates:
        try:
            mode = candidate.lstat().st_mode
        except OSError:
            continue
        if candidate.is_symlink() or not (stat.S_ISCHR(mode) or stat.S_ISBLK(mode)):
            continue
        accepted.append(str(candidate))
    required = {"/dev/null", "/dev/urandom", "/dev/nvidia0", "/dev/nvidiactl"}
    return tuple(accepted) if required.issubset(accepted) else ()


def sandbox_preexec(read_only_paths, writable_paths):
    read_only = tuple(str(path) for path in read_only_paths)
    writable = tuple(str(path) for path in writable_paths)

    def apply_sandbox():
        if os.uname().machine != "x86_64":
            raise OSError("unsupported sandbox architecture")
        libc = ctypes.CDLL(None, use_errno=True)

        class RulesetAttr(ctypes.Structure):
            _fields_ = [("handled_access_fs", ctypes.c_uint64)]

        class PathBeneathAttr(ctypes.Structure):
            _fields_ = [
                ("allowed_access", ctypes.c_uint64),
                ("parent_fd", ctypes.c_int32),
            ]

        class SockFilter(ctypes.Structure):
            _fields_ = [
                ("code", ctypes.c_ushort),
                ("jt", ctypes.c_ubyte),
                ("jf", ctypes.c_ubyte),
                ("k", ctypes.c_uint32),
            ]

        class SockFprog(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ushort),
                ("filters", ctypes.POINTER(SockFilter)),
            ]

        handled = (1 << 15) - 1  # Landlock ABI 3 rights through TRUNCATE.
        abi = libc.syscall(444, 0, 0, 1)
        if abi < 3:
            raise OSError("Landlock ABI 3 is required")
        ruleset_attr = RulesetAttr(handled)
        ruleset_fd = libc.syscall(
            444, ctypes.byref(ruleset_attr), ctypes.sizeof(ruleset_attr), 0)
        if ruleset_fd < 0:
            raise OSError(ctypes.get_errno(), "landlock_create_ruleset")
        try:
            read_rights = (1 << 0) | (1 << 2) | (1 << 3)
            write_rights = handled
            for path, rights in tuple((item, read_rights) for item in read_only) + tuple(
                    (item, write_rights) for item in writable):
                path_fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    # READ_DIR and EXECUTE are invalid on regular-file rules.
                    # Keep file allowlist entries (for example ld.so.cache)
                    # strictly read-only without directory-only rights.
                    effective_rights = rights
                    if not stat.S_ISDIR(os.fstat(path_fd).st_mode):
                        # Files and device nodes admit file operations only.
                        effective_rights &= (1 << 1) | (1 << 2) | (1 << 14)
                    rule = PathBeneathAttr(effective_rights, path_fd)
                    if libc.syscall(445, ruleset_fd, 1, ctypes.byref(rule), 0) != 0:
                        raise OSError(ctypes.get_errno(), "landlock_add_rule")
                finally:
                    os.close(path_fd)
            if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
                raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS")
            if libc.syscall(446, ruleset_fd, 0) != 0:
                raise OSError(ctypes.get_errno(), "landlock_restrict_self")
        finally:
            os.close(ruleset_fd)

        blocked_syscalls = (41, 425, 426, 427)  # socket and io_uring setup/enter/register
        deny = 0x00050001  # SECCOMP_RET_ERRNO | EPERM
        instructions = [
            SockFilter(0x20, 0, 0, 4),  # seccomp_data.arch
            SockFilter(0x15, 1, 0, 0xC000003E),  # AUDIT_ARCH_X86_64
            SockFilter(0x06, 0, 0, deny),
            SockFilter(0x20, 0, 0, 0),  # seccomp_data.nr
            SockFilter(0x45, 0, 1, 0x40000000),  # reject x32-tagged syscalls
            SockFilter(0x06, 0, 0, deny),
        ]
        for syscall_number in blocked_syscalls:
            instructions.extend((
                SockFilter(0x15, 0, 1, syscall_number),
                SockFilter(0x06, 0, 0, deny),
            ))
        instructions.append(SockFilter(0x06, 0, 0, 0x7FFF0000))  # allow
        filters = (SockFilter * len(instructions))(*instructions)
        program = SockFprog(len(filters), filters)
        if libc.prctl(22, 2, ctypes.byref(program), 0, 0) != 0:  # seccomp filter
            raise OSError(ctypes.get_errno(), "PR_SET_SECCOMP")

    return apply_sandbox


def valid_raw_runtime_report(report):
    if not (
            exact_keys(report, RAW_REPORT_KEYS) and
            report.get("schema") == RUNTIME_SCHEMA and
            exact_keys(report.get("runtime"), RUNTIME_KEYS) and
            exact_keys(report.get("parity"), PARITY_KEYS) and
            exact_keys(report.get("generation"), GENERATION_KEYS)):
        return False
    runtime = report["runtime"]
    parity = report["parity"]
    generation = report["generation"]
    return bool(
        all(nonempty(runtime.get(key)) for key in RUNTIME_KEYS) and
        all(SHA256.fullmatch(runtime[key]) for key in (
            "binary_sha256", "input_sha256", "reference_sha256", "manifest_sha256")) and
        COMMIT.fullmatch(runtime["source_commit"]) and
        UUID.fullmatch(runtime["device_uuid"]) and
        nonempty(parity.get("reference_revision")) and
        isinstance(parity.get("logits"), list) and bool(parity["logits"]) and
        all(type(value) in (int, float) and math.isfinite(value)
            for value in parity["logits"]) and
        generation.get("decoding") == "greedy" and
        isinstance(generation.get("token_ids"), list) and bool(generation["token_ids"]) and
        all(type(token) is int and token >= 0 for token in generation["token_ids"]) and
        nonempty(generation.get("text")) and
        type(generation.get("tokens_per_second")) in (int, float) and
        math.isfinite(generation["tokens_per_second"]) and
        generation["tokens_per_second"] > 0 and
        type(generation.get("peak_gpu_memory_bytes")) is int and
        generation["peak_gpu_memory_bytes"] > 0
    )


def run_runtime_with_cuda_observation(command, *, cwd, env, preexec_fn):
    """Run one runtime process and independently observe its CUDA allocation."""
    process = subprocess.Popen(
        command, cwd=cwd, env=env, preexec_fn=preexec_fn,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    observed_uuids = set()
    deadline = time.monotonic() + 300
    try:
        while process.poll() is None:
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(command, 300)
            observation = subprocess.run(
                [
                    "/usr/bin/nvidia-smi",
                    "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                env=SAFE_ENV, stdin=subprocess.DEVNULL,
                capture_output=True, text=True, timeout=5, check=False)
            if observation.returncode == 0:
                for line in observation.stdout.splitlines():
                    fields = [field.strip() for field in line.split(",")]
                    if len(fields) != 3 or fields[0] != str(process.pid):
                        continue
                    try:
                        used_memory = int(fields[2])
                    except ValueError:
                        continue
                    if used_memory > 0 and UUID.fullmatch(fields[1]):
                        observed_uuids.add(fields[1])
            time.sleep(0.01)
        stdout, stderr = process.communicate(timeout=5)
    except BaseException:
        process.kill()
        process.communicate()
        raise
    return process.returncode, stdout, stderr, observed_uuids


def live_runtime_report(evidence, commit):
    if not isinstance(evidence, dict) or not repository_is_clean():
        return None
    if not tracked_file_hash(pathlib.Path(__file__), commit):
        return None
    conversion = evidence.get("conversion")
    artifacts = evidence.get("runtime_artifacts")
    if not isinstance(conversion, dict) or not isinstance(artifacts, dict):
        return None
    manifest_value = conversion.get("manifest_path")
    if not isinstance(manifest_value, str):
        return None
    reference_bytes = head_file(
        "tests/fixtures/qwen3-text-reference.json", commit)
    if reference_bytes is None:
        return None
    reference_data = load_json_bytes(reference_bytes)
    input_bytes = runtime_input_bytes(reference_data)
    if input_bytes is None:
        return None
    reference_hash = hashlib.sha256(reference_bytes).hexdigest()
    converter_bytes = head_file("tools/convert_qwen3.py", commit)
    if converter_bytes is None:
        return None
    if (artifacts.get("reference_sha256") != reference_hash or
            conversion.get("converter_sha256") !=
            hashlib.sha256(converter_bytes).hexdigest()):
        return None

    try:
        with tempfile.TemporaryDirectory(prefix="caffe-qwen-runtime-") as temporary:
            temporary_path = pathlib.Path(temporary)
            source = temporary_path / "source"
            source.mkdir()
            if not export_commit(commit, source):
                return None
            # Expected outputs are verifier-only.  They must never enter the
            # source tree observed by configure, compiler, linker, or runtime.
            exported_reference = source / "tests/fixtures/qwen3-text-reference.json"
            if exported_reference.exists():
                exported_reference.unlink()

            runtime_directory = temporary_path / "runtime"
            runtime_directory.mkdir()
            runtime_input = runtime_directory / "input.json"
            runtime_input.write_bytes(input_bytes)
            input_hash = hashlib.sha256(input_bytes).hexdigest()
            bundle_manifest = snapshot_bundle(
                manifest_value, temporary_path / "bundle", commit)
            if bundle_manifest is None:
                return None
            manifest_hash = file_sha256(bundle_manifest)
            if artifacts.get("manifest_sha256") != manifest_hash:
                return None

            build = temporary_path / "build"
            build.mkdir()
            build_home = build / "home"
            build_tmp = build / "tmp"
            build_home.mkdir()
            build_tmp.mkdir()
            build_env = dict(SAFE_ENV)
            build_env.update({
                "HOME": str(build_home),
                "TMPDIR": str(build_tmp),
                "XDG_CACHE_HOME": str(build_home),
                "CUDA_CACHE_PATH": str(build_home),
            })
            devices = sandbox_device_paths()
            system_paths = sandbox_system_paths()
            if not devices or "/usr" not in system_paths:
                return None
            build_sandbox = sandbox_preexec(
                (*system_paths, source),
                (*devices, build),
            )
            configure = subprocess.run(
                [
                    CMAKE, "-S", str(source), "-B", str(build),
                    "-G", "Unix Makefiles",
                    "-DCMAKE_MAKE_PROGRAM=/usr/bin/make",
                    "-DCAFFE_ENABLE_CUDA=ON", "-DCAFFE_BUILD_TESTS=OFF",
                    "-DCMAKE_CUDA_ARCHITECTURES=86",
                    "-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.0/bin/nvcc",
                    "-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12",
                    "-DCMAKE_C_COMPILER=/usr/bin/gcc-12",
                    "-DCMAKE_CXX_COMPILER=/usr/bin/g++-12",
                ],
                cwd=build, env=build_env, preexec_fn=build_sandbox,
                capture_output=True, timeout=300, check=False)
            if configure.returncode != 0:
                return None
            compiled = subprocess.run(
                [CMAKE, "--build", str(build), "--target", "caffe_cli", "-j2"],
                cwd=build, env=build_env, preexec_fn=build_sandbox,
                capture_output=True, timeout=600, check=False)
            built_binary = build / "caffe"
            if (compiled.returncode != 0 or built_binary.is_symlink() or
                    not built_binary.is_file()):
                return None
            binary = runtime_directory / "caffe"
            shutil.copyfile(built_binary, binary)
            binary.chmod(0o500)
            binary_hash = file_sha256(binary)
            if not binary_hash:
                return None
            shutil.rmtree(source)
            shutil.rmtree(build)
            command = [
                str(binary), "qwen3-text-acceptance",
                "--bundle", str(bundle_manifest.parent),
                "--input", str(runtime_input), "--json",
            ]
            results = []
            for attempt in range(2):
                scratch = temporary_path / f"scratch-{attempt}"
                scratch.mkdir()
                runtime_env = dict(SAFE_ENV)
                runtime_env.update({
                    "HOME": str(scratch),
                    "TMPDIR": str(scratch),
                    "XDG_CACHE_HOME": str(scratch),
                    "CUDA_CACHE_PATH": str(scratch),
                })
                sandbox_paths = (
                    (
                        *system_paths, runtime_directory, bundle_manifest.parent,
                    ),
                    (*devices, scratch),
                )
                returncode, stdout, stderr, observed_uuids = (
                    run_runtime_with_cuda_observation(
                        command, cwd=runtime_directory, env=runtime_env,
                        preexec_fn=sandbox_preexec(*sandbox_paths)))
                if returncode != 0 or not observed_uuids:
                    return None
                results.append((stdout, stderr, observed_uuids))
            if not all((
                file_sha256(binary) == binary_hash,
                file_sha256(runtime_input) == input_hash,
                valid_bundle(str(bundle_manifest), commit) == manifest_hash,
            )):
                return None
            report = load_json_bytes(results[0][0])
            repeat_report = load_json_bytes(results[1][0])
            if not (valid_raw_runtime_report(report) and
                    valid_raw_runtime_report(repeat_report)):
                return None
            assert isinstance(report, dict)
            assert isinstance(repeat_report, dict)
            observed_runtime = report.get("runtime")
            observed_repeat_runtime = repeat_report.get("runtime")
            assert isinstance(observed_runtime, dict)
            assert isinstance(observed_repeat_runtime, dict)
            report["_repeat_report"] = repeat_report
            report["_observed_stdout_sha256"] = hashlib.sha256(
                results[0][0]).hexdigest()
            report["_observed_binary_sha256"] = binary_hash
            report["_observed_input_sha256"] = input_hash
            report["_observed_reference_sha256"] = reference_hash
            report["_observed_manifest_sha256"] = manifest_hash
            report["_observed_cuda_runs"] = [
                observed_runtime["device_uuid"] in results[0][2],
                observed_repeat_runtime["device_uuid"] in results[1][2],
            ]
            report["_reference"] = reference_data
            return report
    except (OSError, TypeError, UnicodeError, subprocess.TimeoutExpired):
        return None



def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def finite_positive(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float)) and
            math.isfinite(value) and value > 0)


def evaluate(evidence):
    criteria = {name: False for name in CRITERION_NAMES}
    if (not exact_keys(evidence, EVIDENCE_KEYS) or
            evidence.get("schema") != SCHEMA):
        return criteria
    commit = repository_head()
    if commit is None:
        return criteria
    model = evidence.get("model")
    conversion = evidence.get("conversion")
    run_log = evidence.get("run_log")
    artifacts = evidence.get("runtime_artifacts")
    if not all((
            exact_keys(model, MODEL_KEYS),
            exact_keys(conversion, CONVERSION_KEYS),
            exact_keys(run_log, RUN_LOG_KEYS),
            exact_keys(artifacts, ARTIFACT_KEYS),
    )):
        return criteria
    assert isinstance(model, dict)
    assert isinstance(conversion, dict)
    assert isinstance(run_log, dict)
    assert isinstance(artifacts, dict)

    criteria["pinned_source_verified"] = all((
        model.get("repository") == REPOSITORY,
        model.get("revision") == REVISION,
        model.get("weight_sha256") == WEIGHT_SHA256,
        model.get("source_weight_observed_sha256") == WEIGHT_SHA256,
        regular_file_hash(model.get("source_weight_path"), WEIGHT_SHA256),
        model.get("config_sha256") == CONFIG_SHA256,
        model.get("source_config_observed_sha256") == CONFIG_SHA256,
        regular_file_hash(model.get("source_config_path"), CONFIG_SHA256),
    ))

    manifest_path = conversion.get("manifest_path")
    repeat_manifest_path = conversion.get("repeat_manifest_path")
    distinct_bundles = False
    if isinstance(manifest_path, str) and isinstance(repeat_manifest_path, str):
        try:
            distinct_bundles = (
                pathlib.Path(manifest_path).resolve(strict=True) !=
                pathlib.Path(repeat_manifest_path).resolve(strict=True))
        except OSError:
            pass
    first_identities = bundle_member_identities(manifest_path)
    repeat_identities = bundle_member_identities(repeat_manifest_path)
    independent_bundles = bool(
        first_identities and repeat_identities and
        first_identities.isdisjoint(repeat_identities))
    manifest_hash = authenticated_bundle_hash(manifest_path, commit)
    repeat_hash = authenticated_bundle_hash(repeat_manifest_path, commit)
    converter_bytes = head_file("tools/convert_qwen3.py", commit)
    converter_hash = conversion.get("converter_sha256")
    fresh_manifest_hash = (
        fresh_conversion_check(model, commit)
        if criteria["pinned_source_verified"] else None)
    criteria["deterministic_conversion"] = bool(
        distinct_bundles and independent_bundles and manifest_hash and
        manifest_hash == repeat_hash and
        manifest_hash == fresh_manifest_hash and
        SHA256.fullmatch(str(converter_hash or "")) and
        converter_bytes is not None and
        hashlib.sha256(converter_bytes).hexdigest() == converter_hash
    )

    report = live_runtime_report(evidence, commit)
    repeat_report = report.get("_repeat_report") if isinstance(report, dict) else None
    runtime = report.get("runtime") if isinstance(report, dict) else None
    parity = report.get("parity") if isinstance(report, dict) else None
    generation = report.get("generation") if isinstance(report, dict) else None
    repeat_generation = (
        repeat_report.get("generation") if isinstance(repeat_report, dict) else None)
    if not (
            exact_keys(report, INTERNAL_REPORT_KEYS) and
            report.get("schema") == RUNTIME_SCHEMA and
            exact_keys(runtime, RUNTIME_KEYS) and exact_keys(parity, PARITY_KEYS) and
            exact_keys(generation, GENERATION_KEYS) and
            valid_raw_runtime_report({key: report[key] for key in RAW_REPORT_KEYS}) and
            valid_raw_runtime_report(repeat_report) and
            exact_keys(repeat_generation, GENERATION_KEYS)):
        return criteria
    assert isinstance(report, dict)
    assert isinstance(repeat_report, dict)
    assert isinstance(runtime, dict)
    assert isinstance(parity, dict)
    assert isinstance(generation, dict)
    assert isinstance(repeat_generation, dict)

    criteria["native_cuda_inference"] = bool(
        criteria["deterministic_conversion"] and
        report.get("_observed_cuda_runs") == [True, True] and
        runtime.get("backend") == "cuda" and runtime.get("device_name") == DEVICE_NAME and
        isinstance(runtime.get("device_uuid"), str) and
        UUID.fullmatch(runtime["device_uuid"]) and
        isinstance(runtime.get("source_commit"), str) and
        COMMIT.fullmatch(runtime["source_commit"]) and
        runtime.get("source_commit") == commit and
        runtime.get("binary_sha256") == artifacts.get("binary_sha256") ==
        report.get("_observed_binary_sha256") and
        isinstance(runtime.get("binary_sha256"), str) and
        SHA256.fullmatch(runtime["binary_sha256"]) and
        runtime.get("input_sha256") == artifacts.get("input_sha256") ==
        report.get("_observed_input_sha256") and
        runtime.get("reference_sha256") == artifacts.get("reference_sha256") ==
        report.get("_observed_reference_sha256") and
        manifest_hash is not None and
        runtime.get("manifest_sha256") == artifacts.get("manifest_sha256") ==
        report.get("_observed_manifest_sha256") == manifest_hash and
        repeat_report.get("runtime") == runtime
    )

    token_ids = generation.get("token_ids")
    repeat_ids = repeat_generation.get("token_ids")
    valid_ids = (
        isinstance(token_ids, list) and bool(token_ids) and
        isinstance(repeat_ids, list) and
        all(type(token) is int and token >= 0 for token in token_ids + repeat_ids) and
        token_ids == repeat_ids
    )
    reference = report.get("_reference")
    expected_logits = reference.get("logits") if isinstance(reference, dict) else None
    expected_ids = reference.get("token_ids") if isinstance(reference, dict) else None
    expected_text = reference.get("text") if isinstance(reference, dict) else None
    actual_logits = parity.get("logits")
    repeat_parity = repeat_report.get("parity")
    assert isinstance(repeat_parity, dict)
    repeat_logits = repeat_parity.get("logits")
    valid_logits = (
        isinstance(expected_logits, list) and bool(expected_logits) and
        isinstance(actual_logits, list) and isinstance(repeat_logits, list) and
        len(actual_logits) == len(expected_logits) == len(repeat_logits) and
        all(not isinstance(value, bool) and isinstance(value, (int, float)) and
            math.isfinite(value)
            for value in expected_logits + actual_logits + repeat_logits)
    )
    computed_error = math.inf
    repeat_error = math.inf
    if valid_logits:
        assert isinstance(actual_logits, list)
        assert isinstance(repeat_logits, list)
        assert isinstance(expected_logits, list)
        computed_error = max(abs(float(actual) - float(expected))
                             for actual, expected in zip(actual_logits, expected_logits))
        repeat_error = max(abs(float(actual) - float(expected))
                           for actual, expected in zip(repeat_logits, expected_logits))
    criteria["reference_parity"] = bool(
        criteria["native_cuda_inference"] and
        parity.get("reference_revision") == REVISION and
        repeat_parity.get("reference_revision") == REVISION and
        computed_error <= 0.01 and repeat_error <= 0.01 and
        token_ids == expected_ids
    )

    criteria["deterministic_token_ids"] = bool(
        criteria["native_cuda_inference"] and
        generation.get("decoding") == repeat_generation.get("decoding") == "greedy" and
        valid_ids
    )
    criteria["text_generation_completed"] = bool(
        criteria["deterministic_token_ids"] and nonempty(expected_text) and
        generation.get("text") == repeat_generation.get("text") == expected_text and
        finite_positive(generation.get("tokens_per_second")) and
        type(generation.get("peak_gpu_memory_bytes")) is int and
        generation["peak_gpu_memory_bytes"] > 0
    )
    criteria["authenticated_evidence_complete"] = bool(
        all(criteria[name] for name in CRITERION_NAMES
            if name != "authenticated_evidence_complete") and
        regular_file_hash(run_log.get("path"), run_log.get("sha256")) and
        report.get("_observed_stdout_sha256") == run_log.get("sha256")
    )
    return criteria


def main():
    parser = argparse.ArgumentParser()
    default = ROOT / "docs" / "evidence" / "qwen3-text.json"
    parser.add_argument("--evidence", type=pathlib.Path, default=default)
    args = parser.parse_args()
    # Experimental checkpoint only: the draft evaluator below has unresolved
    # provenance defects. Never use its result as a scheduler acceptance signal.
    # Keep the CLI inert until a separately reviewed implementation replaces it.
    criteria = {name: False for name in CRITERION_NAMES}
    print(json.dumps({"schema": "hermes.progress.v1", "criteria": criteria},
                     sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
