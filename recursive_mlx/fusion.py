"""Local, one-shot fusion for verified full-history role adapters."""

import ctypes
import os
import shutil
import stat
import tempfile
from importlib.metadata import version
from math import prod
from pathlib import Path

from recursive_mas.artifacts import FULL_HISTORY_FAMILIES
from recursive_mas.contracts import identity

from .admission import CapacityError
from .quantization import (
    _FLOAT_DTYPES, _GROUP_SIZE, _INDEX, _SHARD, _TOKENIZER, _coverage, _inventory,
    _read_object, _smoke, _tensors, _tokenizer_probe, _validate_metadata,
)
from .results import StorageUncertain, atomic_json, sync_directory
from .training import artifacts
from .training.config import ROLES

MANIFEST = "fusion.json"
_CONVERSION = "conversion.json"
_ADAPTER_PAYLOADS = (artifacts.LOADER, artifacts.RECEIPT, artifacts.WEIGHTS)
_MAX_REPORT_BYTES = 8 * 1024**2


def _local(value, name):
    path = Path(value)
    if "://" in str(value) or path.is_symlink() or not path.is_dir():
        raise ValueError(f"{name} must be an explicit local directory, not a symlink")
    return path.resolve(strict=True)


def _overlap(source, other):
    return (any(p.exists() and p.samefile(source) for p in (other, *other.parents))
            or other.exists() and any(p.samefile(other) for p in source.parents))


def _report_file(path):
    if not stat.S_ISREG(path.lstat().st_mode) or path.stat().st_size > _MAX_REPORT_BYTES:
        raise ValueError(f"invalid {path.name} provenance file")
    return _read_object(path)


def _affine(bits):
    return {"mode": "affine", "bits": bits, "group_size": _GROUP_SIZE}


def _check_profile(profile):
    if (type(profile) is not dict or set(profile) - {"bits", "group_size", "mode"}
            or type(profile.get("bits")) is not int or profile["bits"] not in (4, 8)
            or type(profile.get("group_size")) is not int or profile["group_size"] != _GROUP_SIZE
            or profile.get("mode", "affine") != "affine"):
        raise ValueError("fusion requires native affine4/8 group64 base weights")
    return profile["bits"]


def _source_profile(config):
    quant = config.get("quantization")
    if ("quantization" in config and quant is None
            or "quantization_config" in config and (quant is None or config["quantization_config"] != quant)
            or any(k in config.get("text_config", {}) for k in ("quantization", "quantization_config"))):
        raise ValueError("fusion does not admit legacy or nested quantization metadata")
    if quant is None:
        return None, {}
    if type(quant) is not dict:
        raise ValueError("invalid base quantization metadata")
    default = _check_profile({k: v for k, v in quant.items() if k in ("bits", "group_size", "mode")})
    return default, {k: _check_profile(v) for k, v in quant.items() if k not in ("bits", "group_size", "mode")}


def _model_initializer(config, bits):
    dims = tuple(config.get(k) for k in ("hidden_size", "num_hidden_layers", "intermediate_size",
                                         "num_attention_heads", "vocab_size"))
    if any(type(n) is not int or n <= 0 for n in dims):
        raise ValueError("fusion requires complete positive decoder dimensions")
    width, layers, ff, heads, vocab = dims
    if "layer_types" in config and config["layer_types"] is not None:
        layout = config["layer_types"]
        if type(layout) is not list or len(layout) != layers or any(t != "full_attention" for t in layout):
            raise ValueError("fusion requires full-history attention in every decoder layer")
    kv = config.get("num_key_value_heads")
    if kv is None and config["model_type"] == "llama":
        kv = heads
    dim = config.get("head_dim") if config["model_type"] != "qwen2" else None
    if dim is None and config["model_type"] != "qwen3":
        dim = width // heads
    if (type(kv) is not int or not 0 < kv <= heads or heads % kv
            or type(dim) is not int or dim <= 0 or dim % 2):
        raise ValueError("fusion requires complete decoder head dimensions")
    if bits is not None and width % _GROUP_SIZE:
        raise ValueError("logical embedding width must be divisible by affine group size 64")
    tied = config.get("tie_word_embeddings", True)
    # Float32 constructors before weight replacement. Also charge all possible
    # projection biases, normalization vectors and a small reload/smoke working set.
    attention = 2 * width * dim * (heads + kv) + dim * (heads + 2 * kv + 2) + width
    mlp = 3 * width * ff + 2 * ff + width
    return 4 * (layers * (attention + mlp + 2 * width) + (2 - tied) * vocab * width + width + 8 * (width + ff + vocab))


def _weight_plan(directory, files, config, bits, budget):
    """Inspect local safetensors headers, never opening a tensor into MLX."""
    from safetensors import SafetensorError, safe_open

    default, overrides = _source_profile(config)
    shards = [(name, _SHARD.fullmatch(name)) for name in files if name.endswith(".safetensors")]
    if not shards or ((len(shards) != 1 or shards[0][1] is not None) and (
        _INDEX not in files or any(match is None or (int(match[1]), int(match[2])) != (i, len(shards))
                                   for i, (_, match) in enumerate(shards, 1))
    )):
        raise ValueError("mixed, incomplete or unindexed base safetensors shards")
    locations, headers = {}, {}
    for filename, _ in shards:
        budget.check()
        try:
            with safe_open(directory / filename, framework="np") as payload:
                names = payload.keys()
                if not names:
                    raise ValueError(f"empty model weight shard: {filename}")
                for name in names:
                    if name in headers:
                        raise ValueError(f"duplicate model weight: {name}")
                    tensor = payload.get_slice(name)
                    dtype, shape = tensor.get_dtype(), tuple(tensor.get_shape())
                    if dtype not in _FLOAT_DTYPES and not (dtype == "U32" and default is not None):
                        raise ValueError(f"unsupported model tensor dtype: {name}")
                    if not shape or any(n <= 0 for n in shape):
                        raise ValueError(f"invalid model tensor shape: {name}")
                    headers[name] = (dtype, shape)
                    locations[name] = filename
        except SafetensorError as exc:
            raise ValueError(f"invalid model safetensors payload: {filename}") from exc
    if _INDEX in files and _read_object(directory / _INDEX).get("weight_map") != locations:
        raise ValueError("model safetensors index does not match actual weights")
    if "model.embed_tokens.weight" not in headers or (
        config.get("tie_word_embeddings") is False and "lm_head.weight" not in headers
    ):
        raise ValueError("source is missing its embedding or required untied lm_head")
    source_bytes = float_bytes = output_bytes = 0
    packed = {}
    metadata = set()
    for name, (dtype, shape) in headers.items():
        source_bytes += prod(shape) * _FLOAT_DTYPES.get(dtype, 4)
        if dtype != "U32":
            continue
        module, _, leaf = name.rpartition(".")
        if leaf != "weight" or len(shape) != 2:
            raise ValueError(f"invalid packed base weight: {name}")
        packing = overrides.get(module, default)
        cols = shape[-1] * 32 // packing
        keys = (module + ".scales", module + ".biases")
        layout = headers.get(keys[0])
        if (cols % _GROUP_SIZE or layout is None or layout[0] not in _FLOAT_DTYPES
                or layout[1] != (shape[0], cols // _GROUP_SIZE) or headers.get(keys[1]) != layout):
            raise ValueError(f"invalid affine scale/bias layout: {module}")
        metadata.update(keys)
        packed[module] = (packing, layout[0], (shape[0], cols))
    if bool(packed) != (default is not None) or not set(overrides) <= packed.keys():
        raise ValueError("declared quantization does not match the packed model weights")
    if any(name.endswith((".scales", ".biases")) and name not in metadata for name in headers):
        raise ValueError("unpaired affine scale/bias tensor")
    for name, (dtype, shape) in headers.items():
        if name in metadata:
            continue
        if dtype == "U32":
            _, dtype, shape = packed[name.rpartition(".")[0]]
        itemsize = _FLOAT_DTYPES[dtype]
        float_bytes += prod(shape) * itemsize
        if bits is not None and name.endswith(".weight") and len(shape) == 2 and not shape[-1] % _GROUP_SIZE:
            output_bytes += shape[0] * (shape[1] * bits // 8 + 2 * itemsize * (shape[1] // _GROUP_SIZE))
        else:
            output_bytes += prod(shape) * itemsize
    return locations, packed, source_bytes, float_bytes, output_bytes


def _adapter_record(directory, base_sha256, budget):
    required = {*_ADAPTER_PAYLOADS, artifacts.MANIFEST}
    files = {path.name: path.lstat().st_mode for path in directory.iterdir()}
    if files.keys() != required or any(not stat.S_ISREG(mode) or mode & 0o111 for mode in files.values()):
        raise ValueError("fusion requires a complete verified adapter directory with regular local files")
    manifest = artifacts._read_json(directory / artifacts.MANIFEST)
    if type(manifest) is not dict or manifest.get("role") not in ROLES:
        raise ValueError("invalid fusion adapter role")
    role = manifest["role"]
    proof = artifacts.verify_adapter(directory, base_sha256=base_sha256, role=role, budget=budget)
    return proof, artifacts.file_sha256(directory / artifacts.MANIFEST, budget=budget)


def _copy_checked(source, staged, digest, budget):
    with source.open("rb") as src, staged.open("xb") as dest:
        while chunk := src.read(1024**2):
            budget.check()
            dest.write(chunk)
    if artifacts.file_sha256(staged, budget=budget) != digest:
        raise ValueError("fusion input changed during staging")


def _geometry(backend, *, bits=None, weights=None, directory=None):
    import mlx.core as mx
    import mlx.nn as nn

    model = backend.model
    tied, vocab, width = model.args.tie_word_embeddings, model.args.vocab_size, backend.width
    embedding = model.model.embed_tokens
    if (type(tied) is not bool or hasattr(model, "lm_head") == tied
            or not isinstance(embedding, (nn.Embedding, nn.QuantizedEmbedding))):
        raise ValueError("invalid logical embedding or tied/untied projection")
    for module in (embedding,) if tied else (embedding, model.lm_head):
        cols = module.weight.shape[-1]
        if isinstance(module, (nn.QuantizedEmbedding, nn.QuantizedLinear)):
            cols = cols * 32 // module.bits
        if (module.weight.shape[0], cols) != (vocab, width):
            raise ValueError("invalid logical model vocabulary or projection width")
    if tied and weights is not None and "lm_head.weight" in weights:
        # Pinned built-in sanitizers drop lm_head.weight for a tied model.
        # Reject conflicting bytes rather than silently choosing one head.
        duplicate = mx.load(str(directory / weights["lm_head.weight"]))["lm_head.weight"]
        if (isinstance(embedding, nn.QuantizedEmbedding) or duplicate.dtype != embedding.weight.dtype
                or duplicate.shape != embedding.weight.shape or not mx.array_equal(duplicate, embedding.weight).item()):
            raise ValueError("tied lm_head disagrees with the source embedding")
    if bits is not None and not isinstance(embedding, nn.QuantizedEmbedding):
        raise ValueError("requested affine fusion output did not quantize its embedding")
    return width, vocab, tied


def _merge(model, adapter, proof, packed, budget):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_unflatten
    from mlx_lm.tuner.lora import LoRALinear
    from mlx_lm.utils import dequantize_model

    source_packed = {name: module.bits for name, module in model.named_modules()
                     if isinstance(module, (nn.QuantizedEmbedding, nn.QuantizedLinear))}
    if source_packed != {k: v[0] for k, v in packed.items()}:
        raise ValueError("packed weights do not match the loaded native module layout")
    artifacts.attach_adapter(model, adapter, proof)
    model.eval()
    targets = proof["loader"]["lora_parameters"]["keys"]
    layers = [(name, module) for name, module in model.named_modules() if type(module) is LoRALinear]
    if sorted(name for name, _ in layers) != targets:
        raise ValueError("loaded LoRA layers do not match the adapter's exact targets")
    for name, module in layers:
        budget.check()
        # Pinned LoRALinear.fuse defaults to immediately repacking a packed
        # target. Request its float result before dequantizing non-targets.
        fused = module.fuse(dequantize=True)
        if type(fused) is not nn.Linear or not mx.all(mx.isfinite(fused.weight)).item():
            raise ValueError(f"invalid merged LoRA weight: {name}")
        model.update_modules(tree_unflatten([(name, fused)]))
    del layers
    if packed:
        budget.check()
        dequantize_model(model)
        mx.eval(model.parameters())


def _float_layout(model):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    if any(isinstance(module, (nn.QuantizedEmbedding, nn.QuantizedLinear)) for _, module in model.named_modules()):
        raise ValueError("float fusion left a packed model module")
    if any(tensor.dtype not in (mx.float16, mx.bfloat16, mx.float32) for _, tensor in tree_flatten(model.parameters())):
        raise ValueError("float fusion left a non-floating parameter")
    return {name: (type(module).__name__, _tensors(module)) for name, module in model.named_modules() if "weight" in module}


def _float_coverage(model, layout):
    if _float_layout(model) != layout:
        raise ValueError("fused float model layout changed during reload")
    modules = {}
    stored = total = 0
    for name, (kind, tensors) in layout.items():
        weight = tensors["weight"]
        size = sum(row["bytes"] for row in tensors.values())
        modules[name] = {"class": kind, "logical_shape": weight["shape"], "stored_shape": weight["shape"],
                         "stored_dtype": weight["dtype"], "source_bytes": size, "stored_bytes": size,
                         "tensors": tensors, "mode": "float"}
        stored += size
        total += sum(prod(row["shape"]) for row in tensors.values())
    return modules, {"source_bytes": stored, "stored_bytes": stored, "logical_parameters": total,
                     "quantized_weights": 0, "quantized_modules": 0, "excluded_modules": list(modules),
                     "effective_bits_per_weight": 8 * stored / total}


def _publish(staged, destination, files, budget):
    for name in files:
        budget.check()
        with (staged / name).open("rb") as stream:
            os.fsync(stream.fileno())
    sync_directory(staged)
    # Darwin native workers: atomically publish the full directory, never
    # replacing even an empty destination created by another process.
    rename = ctypes.CDLL(None, use_errno=True).renamex_np
    rename.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    budget.check()
    if rename(os.fsencode(staged), os.fsencode(destination), 0x00000004):  # RENAME_EXCL
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), destination)
    try:
        sync_directory(destination.parent)
    except OSError as exc:
        raise StorageUncertain("fused model is visible but directory sync failed") from exc


def verify_fused(directory, files, config):
    """Check fusion lineage against a caller-verified model file inventory."""
    path = Path(directory) / MANIFEST
    report = _report_file(path)
    if (type(report.get("schema")) is not int or report["schema"] != 1 or report.get("kind") != "fused_base"
            or report.get("qualification") != "unqualified" or report.get("role") not in ROLES
            or report.get("model_type") != config.get("model_type") or report["model_type"] not in FULL_HISTORY_FAMILIES
            or report.get("logical_width") != config.get("hidden_size") or report.get("vocab_size") != config.get("vocab_size")
            or report.get("tie_word_embeddings") is not config.get("tie_word_embeddings", True)
            or "quantization" not in report or report["quantization"] != config.get("quantization")):
        raise ValueError("fusion provenance does not match model metadata")
    bits, overrides = _source_profile(config)
    if overrides or bits is not None and report["quantization"] != _affine(bits):
        raise ValueError("fused weight policy must be float or affine4/8 group64")
    payloads = {key: digest for key, digest in files.items() if key != MANIFEST}
    if report.get("files") != payloads or files.get(MANIFEST) != artifacts.file_sha256(path):
        raise ValueError("fusion provenance does not match model file inventory")
    adapter_files, source_files = report.get("adapter_files"), report.get("source_files")
    targets = report.get("targets")
    if (type(adapter_files) is not dict or adapter_files.keys() != set(_ADAPTER_PAYLOADS)
            or report.get("adapter_sha256") != adapter_files[artifacts.WEIGHTS]
            or type(source_files) is not dict
            or any(not artifacts.is_sha256(digest) for digest in (*adapter_files.values(), *source_files.values()))
            or any(not artifacts.is_sha256(report.get(name)) for name in (
                "base_sha256", "base_tokenizer_sha256", "adapter_manifest_sha256", "tokenizer_sha256", "fuser_sha256",
            )) or type(targets) is not list or not targets
            or any(type(target) is not str or not artifacts._KEY.fullmatch(target) for target in targets)
            or targets != sorted(set(targets))):
        raise ValueError("invalid source or adapter fusion provenance")
    base = artifacts.base_identity_from_files(source_files)
    if (base.model_sha256, base.tokenizer_sha256) != (report["base_sha256"], report["base_tokenizer_sha256"]):
        raise ValueError("fusion base identity does not match source file provenance")
    if {k: v for k, v in payloads.items() if k in _TOKENIZER} != {k: v for k, v in source_files.items() if k in _TOKENIZER}:
        raise ValueError("fusion tokenizer files do not match source provenance")
    return report


def fuse_base(base, adapter, destination, *, bits, budget, emit):
    """Publish a fused float model, or an independently requantized affine model."""
    if bits is not None and (type(bits) is not int or bits not in (4, 8)):
        raise ValueError("fusion requires bits=None, 4 or 8")
    budget.check()
    base, adapter = _local(base, "base"), _local(adapter, "adapter")
    if "://" in str(destination):
        raise ValueError("fusion destination must be a local path")
    destination = Path(destination)
    if destination.is_symlink():
        raise FileExistsError("fusion destination already exists")
    destination = destination.resolve()
    if _overlap(base, adapter) or _overlap(base, destination) or _overlap(adapter, destination):
        raise ValueError("fusion inputs and destination must not overlap")
    if destination.exists():
        raise FileExistsError("fusion destination already exists")
    if version("mlx-lm") != "0.31.3":
        raise ValueError("fusion requires pinned mlx-lm 0.31.3")
    source_files = _inventory(base, budget, extra_files=(_CONVERSION,))
    config = _validate_metadata(base, source_files, allow_quantized=True)
    initializer = _model_initializer(config, bits)
    source_quant = config.get("quantization")
    if _CONVERSION in source_files:
        conversion = _report_file(base / _CONVERSION)
        if (source_quant is None or conversion.get("kind") != "quantized_base"
                or conversion.get("quantization") != source_quant or conversion.get("model_type") != config["model_type"]
                or conversion.get("files") != {k: v for k, v in source_files.items() if k != _CONVERSION}):
            raise ValueError("base conversion provenance does not match the source inventory")
    base_id = artifacts.base_identity_from_files(source_files)
    proof, adapter_manifest_sha256 = _adapter_record(adapter, base_id.model_sha256, budget)
    weight_map, packed, source_bytes, float_bytes, output_bytes = _weight_plan(base, source_files, config, bits, budget)
    tensors = proof["tensors"]
    targets = proof["loader"]["lora_parameters"]["keys"]
    adapter_bytes = 4 * sum(prod(row["shape"]) for row in tensors.values())
    largest = max(tensors[key + ".lora_a"]["shape"][0] * tensors[key + ".lora_b"]["shape"][1] for key in targets)
    duplicate = config.get("tie_word_embeddings", True) and "lm_head.weight" in weight_map
    memory_floor = max(initializer + source_bytes * (1 + bool(packed or duplicate)),
                       source_bytes + adapter_bytes * 2 + float_bytes + 16 * largest,
                       float_bytes + (output_bytes if bits is not None else 0),
                       initializer + output_bytes * (1 + (bits is not None)))
    memory_limit = getattr(budget, "memory_budget_bytes", None)
    if memory_limit is not None and memory_floor > memory_limit:
        raise CapacityError("estimated fusion footprint exceeds the admitted memory budget")
    host_dir = next(parent for parent in destination.parents if parent.exists())
    metadata_bytes = sum((base / name).stat().st_size for name in source_files if not name.endswith(".safetensors"))
    adapter_disk_bytes = sum((adapter / name).stat().st_size for name in proof["files"])
    if output_bytes + metadata_bytes + adapter_disk_bytes > shutil.disk_usage(host_dir).free:
        raise CapacityError("estimated fusion footprint exceeds available destination disk space")
    budget.check()
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fusion-", dir=destination.parent) as temp:
        work = Path(temp)
        stage, local_adapter = work / "model", work / "adapter"
        stage.mkdir(mode=0o700)
        local_adapter.mkdir(mode=0o700)
        shards = set(weight_map.values())
        for name, digest in source_files.items():
            budget.check()
            if name in shards:
                (stage / name).symlink_to(base / name)
            elif name not in (_INDEX, _CONVERSION):
                _copy_checked(base / name, stage / name, digest, budget)
        for name, digest in proof["files"].items():
            _copy_checked(adapter / name, local_adapter / name, digest, budget)
        if _validate_metadata(stage, source_files, allow_quantized=True) != config:
            raise ValueError("base configuration changed during fusion staging")

        import mlx.core as mx
        from mlx_lm.utils import quantize_model, save_model

        from .backend import load_backend

        budget.check()
        loaded = load_backend(stage)
        width, vocab, tied = _geometry(loaded, weights=weight_map, directory=stage)
        vocab_probe = _tokenizer_probe(loaded.tokenizer)
        if "rope_parameters" in config:
            config.update(rope_theta=loaded.model.args.rope_theta, rope_scaling=loaded.model.args.rope_scaling)
        _merge(loaded.model, local_adapter, proof, packed, budget)
        layout = _float_layout(loaded.model)
        config.pop("quantization", None)
        config.pop("quantization_config", None)
        if bits is not None:
            budget.check()
            _, config = quantize_model(loaded.model, config, group_size=_GROUP_SIZE, bits=bits, mode="affine")
        for name in shards:
            (stage / name).unlink()
        budget.check()
        save_model(stage, loaded.model, donate_model=True)
        del loaded
        atomic_json(stage / "config.json", config)
        budget.check()
        reloaded = load_backend(stage)
        if _geometry(reloaded, bits=bits) != (width, vocab, tied):
            raise ValueError("logical model geometry changed during fusion reload")
        if _tokenizer_probe(reloaded.tokenizer) != vocab_probe:
            raise ValueError("tokenizer behavior changed during fusion")
        modules, coverage = (_float_coverage(reloaded.model, layout) if bits is None
                             else _coverage(reloaded.model, layout, bits))
        smoke = _smoke(reloaded, vocab_probe, budget)
        del reloaded
        peak = mx.get_peak_memory()
        if memory_limit is not None and peak > memory_limit:
            raise MemoryError("observed fusion MLX peak bytes exceed the memory budget")
        emit({"type": "fusion", "phase": "reloaded", "peak_mlx_bytes": peak,
              "stored_bytes": coverage["stored_bytes"]})
        if source_files != _inventory(base, budget, extra_files=(_CONVERSION,)):
            raise ValueError("base changed during fusion")
        if (proof, adapter_manifest_sha256) != _adapter_record(adapter, base_id.model_sha256, budget):
            raise ValueError("adapter changed during fusion")
        files = _inventory(stage, budget)
        tokenizer_files = {name: digest for name, digest in files.items() if name in _TOKENIZER}
        if tokenizer_files != {name: digest for name, digest in source_files.items() if name in _TOKENIZER}:
            raise ValueError("tokenizer files changed during fusion")
        report = {
            "schema": 1, "kind": "fused_base", "qualification": "unqualified", "role": proof["role"],
            "model_type": config["model_type"], "quantization": config.get("quantization"),
            "logical_width": width, "vocab_size": vocab, "tie_word_embeddings": tied,
            "base_sha256": base_id.model_sha256, "base_tokenizer_sha256": base_id.tokenizer_sha256,
            "adapter_sha256": proof["adapter_sha256"], "adapter_manifest_sha256": adapter_manifest_sha256,
            "adapter_files": proof["files"], "source_files": source_files, "files": files,
            "tokenizer_sha256": identity({"files": tokenizer_files, "eos_ids": vocab_probe["eos_ids"]}),
            "source_tensor_bytes": source_bytes, "adapter_tensor_bytes": adapter_bytes,
            "float_tensor_bytes": coverage["source_bytes"],
            "memory_floor_bytes": memory_floor, "peak_mlx_bytes": peak,
            "fuser_sha256": artifacts.file_sha256(__file__, budget=budget),
            "versions": {name: version(name) for name in ("mlx", "mlx-lm", "safetensors", "transformers", "tokenizers")},
            "targets": targets, "source_quantization": source_quant,
            "smoke": smoke, "modules": modules, "coverage": coverage,
        }
        atomic_json(stage / MANIFEST, report)
        _publish(stage, destination, (*files, MANIFEST), budget)
    return report
