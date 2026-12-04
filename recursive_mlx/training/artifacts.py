"""File-bound unfused adapters and their exact pinned-loader admission seam."""

import hashlib
import json
import math
import os
import re
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

from recursive_mas.contracts import canonical, identity

from ..results import StorageUncertain
from .config import ROLES, _unique

WEIGHTS = "adapters.safetensors"
LOADER = "adapter_config.json"
RECEIPT = "training_receipt.json"
MANIFEST = "adapter_manifest.json"
_FILES = (WEIGHTS, LOADER, RECEIPT)
_KEY = re.compile(r"model\.layers\.(0|[1-9][0-9]*)\.[a-zA-Z_][a-zA-Z_0-9]*(?:\.[a-zA-Z_][a-zA-Z_0-9]*)*")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_HEADER_LIMIT = 1024 * 1024


@dataclass(frozen=True, slots=True)
class BaseIdentity:
    model_sha256: str
    tokenizer_sha256: str


def is_sha256(value):
    return type(value) is str and _DIGEST.fullmatch(value) is not None


def file_sha256(path, *, budget=None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            if budget is not None:
                budget.check()
            digest.update(chunk)
    return digest.hexdigest()


def _base_kind(name):
    weights = name.startswith("model") and name.endswith(".safetensors")
    config = name in {"config.json", "generation_config.json", "model.safetensors.index.json"}
    tokenizer = Path(name).suffix in {".json", ".jinja", ".model", ".txt", ".tiktoken"} and not (
        config or name == "conversion.json"
    )
    return weights, config, tokenizer


def base_identity_from_files(files):
    model, tokenizer = {}, {}
    has_weights = False
    for name, digest in files.items():
        weights, config, tokenizer_input = _base_kind(name)
        if not (weights or config or tokenizer_input):
            continue
        if not is_sha256(digest) or Path(name).name != name:
            raise ValueError("base identity requires flat hashed files")
        model[name] = digest
        if tokenizer_input or name == "config.json":
            tokenizer[name] = digest
        has_weights |= weights
    if not has_weights or "config.json" not in model:
        raise ValueError("local base must contain config.json and model safetensors")
    return BaseIdentity(identity({"domain": "role-base-v1", "files": model}),
                        identity({"domain": "role-tokenizer-v1", "files": tokenizer}))


def base_identity(directory, *, budget=None):
    """Hash local built-in model configuration, weights and tokenizer inputs."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("base model must be a pre-acquired local directory")
    files = {}
    for path in sorted(directory.iterdir()):
        if not any(_base_kind(path.name)):
            continue
        if not path.is_file():
            raise ValueError("base file inventory requires regular local files")
        files[path.name] = file_sha256(path, budget=budget)
    return base_identity_from_files(files)


def loader_config(model, *, targets, num_layers, rank, scale, dropout):
    count = min(16, len(model.layers)) if num_layers is None else num_layers
    if not 1 <= count <= len(model.layers):
        raise ValueError("num_layers cannot exceed the base layer count or select zero blocks")
    keys = sorted(f"model.layers.{i}.{target}" for i in range(len(model.layers) - count, len(model.layers))
                  for target in targets)
    return {"fine_tune_type": "lora", "num_layers": count,
            "lora_parameters": {"keys": keys, "rank": rank, "scale": scale, "dropout": dropout}}


def _loader_parameters(loader):
    if type(loader) is not dict or loader.keys() != {"fine_tune_type", "num_layers", "lora_parameters"}:
        raise ValueError("invalid unfused adapter loader metadata")
    count, params = loader["num_layers"], loader["lora_parameters"]
    if loader["fine_tune_type"] != "lora" or type(count) is not int or not 1 <= count <= 1024:
        raise ValueError("unsupported adapter type or layer selection")
    if type(params) is not dict or params.keys() != {"keys", "rank", "scale", "dropout"}:
        raise ValueError("invalid adapter LoRA parameters")
    keys, rank, scale, dropout = (params[k] for k in ("keys", "rank", "scale", "dropout"))
    if (type(keys) is not list or not keys or len(keys) > count * 16
            or any(type(key) is not str or len(key) > 256 or not _KEY.fullmatch(key) for key in keys)
            or keys != sorted(set(keys))):
        raise ValueError("adapter targets must be distinct exact full block module paths")
    if (type(rank) is not int or not 1 <= rank <= 256
            or type(scale) not in (int, float) or not math.isfinite(scale) or not 0 < scale <= 1e4
            or type(dropout) not in (int, float) or not math.isfinite(dropout) or not 0 <= dropout < 1):
        raise ValueError("invalid adapter rank, scale or dropout")
    return params


def expected_tensors(model, loader):
    """Validate exact built-in block targets before constructing or loading adapters."""
    import mlx.nn as nn

    params = _loader_parameters(loader)
    keys, rank = params["keys"], params["rank"]
    count = loader["num_layers"]
    if count > len(model.layers):
        raise ValueError("adapter layer count exceeds the base layer count")
    modules = dict(model.named_modules())
    expected = {}
    targets = {key.split(".", 3)[-1] for key in keys}
    aligned = {f"model.layers.{i}.{target}" for i in range(len(model.layers) - count, len(model.layers))
               for target in targets}
    if set(keys) != aligned:
        raise ValueError("adapter keys do not match its declared target/layer selection")
    for key in keys:
        base = modules.get(key)
        if not isinstance(base, (nn.Linear, nn.QuantizedLinear)):
            raise ValueError(f"LoRA target did not match an eligible base linear: {key}")
        out_width, in_width = base.weight.shape
        if isinstance(base, nn.QuantizedLinear):
            in_width *= 32 // base.bits
        for name, shape in (("lora_a", [in_width, rank]), ("lora_b", [rank, out_width])):
            expected[f"{key}.{name}"] = {"dtype": "F32", "shape": shape}
    return expected


def _read_json(path):
    if path.stat().st_size > _HEADER_LIMIT:
        raise ValueError("adapter metadata is too large")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)


def _header(path):
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8 or not 2 <= (size := struct.unpack("<Q", prefix)[0]) <= _HEADER_LIMIT:
            raise ValueError("invalid adapter safetensors header size")
        header = json.loads(stream.read(size), object_pairs_hook=_unique)
        end = os.fstat(stream.fileno()).st_size - size - 8
    if type(header) is not dict:
        raise ValueError("invalid adapter safetensors header")
    metadata = header.pop("__metadata__", None)
    tensors, spans = {}, []
    for key, info in header.items():
        if type(info) is not dict or info.keys() != {"dtype", "shape", "data_offsets"}:
            raise ValueError("invalid adapter safetensors entry")
        dtype, shape, offsets = (info[k] for k in ("dtype", "shape", "data_offsets"))
        if (dtype != "F32" or type(shape) is not list or len(shape) != 2
                or any(type(x) is not int or not 0 < x <= 2**32 for x in shape)
                or type(offsets) is not list or len(offsets) != 2
                or any(type(x) is not int for x in offsets)
                or offsets[1] - offsets[0] != 4 * math.prod(shape)):
            raise ValueError("invalid adapter safetensors shape, dtype or offsets")
        tensors[key] = {"dtype": dtype, "shape": shape}
        spans.append(offsets)
    previous = 0
    for start, stop in sorted(spans):
        if start != previous:
            raise ValueError("adapter safetensors payload must be contiguous")
        previous = stop
    if previous != end:
        raise ValueError("adapter safetensors payload size mismatch")
    return metadata, tensors


def _binding(role, base_sha256, files):
    return {"format": "mlx", "schema": "recursive-mas-role-adapter-v1", "role": role,
            "base_sha256": base_sha256, "loader_sha256": files[LOADER], "receipt_sha256": files[RECEIPT]}


def verify_adapter(directory, *, base_sha256, role, budget=None):
    """Verify hashes, header and base/role binding without importing MLX."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("adapter must be a published local directory")
    for name in (*_FILES, MANIFEST):
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("adapter requires complete regular local files")
    manifest = _read_json(directory / MANIFEST)
    if (type(manifest) is not dict or manifest.keys() != {
        "schema_version", "role", "base_sha256", "adapter_sha256", "files", "loader", "tensors",
    } or type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1):
        raise ValueError("unsupported adapter manifest")
    if role not in ROLES or manifest["role"] != role:
        raise ValueError("adapter role mismatch")
    if not is_sha256(base_sha256) or manifest["base_sha256"] != base_sha256:
        raise ValueError("adapter base hash mismatch")
    files = manifest["files"]
    if (type(files) is not dict or files.keys() != set(_FILES) or manifest["adapter_sha256"] != files[WEIGHTS]
            or any(not is_sha256(digest) for digest in files.values())):
        raise ValueError("invalid adapter hash inventory")
    for name, digest in files.items():
        if file_sha256(directory / name, budget=budget) != digest:
            raise ValueError(f"adapter file hash mismatch: {name}")
    loader = _read_json(directory / LOADER)
    params = _loader_parameters(loader)
    if loader != manifest["loader"]:
        raise ValueError("adapter loader metadata mismatch")
    metadata, tensors = _header(directory / WEIGHTS)
    if metadata != _binding(role, base_sha256, files) or tensors != manifest["tensors"]:
        raise ValueError("adapter safetensors header binding mismatch")
    if tensors.keys() != {f"{key}.{leaf}" for key in params["keys"] for leaf in ("lora_a", "lora_b")}:
        raise ValueError("adapter safetensors keys do not match its exact declared targets")
    return manifest


def attach_adapter(model, directory, manifest):
    """Attach an already verified artifact only after checking exact array specs."""
    from mlx_lm.tuner.utils import load_adapters

    if expected_tensors(model, manifest["loader"]) != manifest["tensors"]:
        raise ValueError("adapter tensor keys, shapes or dtypes do not match the base model")
    return load_adapters(model, str(directory))


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_directory(staged, output):
    """Publish once while the caller holds the private output root's RunLock."""
    if os.path.lexists(output):
        raise FileExistsError(f"immutable training output already exists: {output.name}")
    sync_directory(staged)
    os.rename(staged, output)
    try:
        sync_directory(output.parent)
    except OSError as exc:
        raise StorageUncertain("training artifact is visible but directory sync failed") from exc


def _json_file(path, record):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(canonical(record) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def publish_adapter(output, *, base, role, loader, receipt, weights, budget):
    """Stage and verify all bytes, then publish the complete directory once."""
    import mlx.core as mx

    with tempfile.TemporaryDirectory(prefix=".pending-adapter-", dir=output.parent) as temp:
        stage = Path(temp)
        _json_file(stage / LOADER, loader)
        _json_file(stage / RECEIPT, receipt)
        files = {name: file_sha256(stage / name, budget=budget) for name in (LOADER, RECEIPT)}
        binding = _binding(role, base.model_sha256, files)
        with (stage / WEIGHTS).open("xb") as stream:
            mx.save_safetensors(stream, weights, metadata=binding)
            stream.flush()
            os.fsync(stream.fileno())
        files[WEIGHTS] = file_sha256(stage / WEIGHTS, budget=budget)
        header_metadata, tensors = _header(stage / WEIGHTS)
        params = _loader_parameters(loader)
        expected_keys = {f"{key}.{leaf}" for key in params["keys"] for leaf in ("lora_a", "lora_b")}
        if header_metadata != binding or tensors.keys() != expected_keys:
            raise ValueError("staged adapter safetensors header does not match the export")
        manifest = {"schema_version": 1, "role": role, "base_sha256": base.model_sha256,
                    "adapter_sha256": files[WEIGHTS], "files": files, "loader": loader, "tensors": tensors}
        _json_file(stage / MANIFEST, manifest)
        budget.check()
        publish_directory(stage, output)
    return manifest
