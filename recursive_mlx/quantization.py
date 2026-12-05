"""Local, built-in-only affine base conversion inside an admitted worker."""

import ctypes
import json
import os
import re
import shutil
import stat
import tempfile
from importlib.metadata import version
from math import prod
from pathlib import Path

from recursive_mas.artifacts import FULL_HISTORY_FAMILIES, builtin_model_config
from recursive_mas.contracts import identity

from .admission import CapacityError
from .bundle import sha256
from .results import StorageUncertain, atomic_json, sync_directory

_GROUP_SIZE = 64
_MANIFEST = "conversion.json"
_INDEX = "model.safetensors.index.json"
_SHARD = re.compile(r"model-(\d{5})-of-(\d{5})\.safetensors")
_TOKENIZER = frozenset({
    "tokenizer.json", "tokenizer_config.json", "tokenizer.model", "special_tokens_map.json",
    "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt", "chat_template.jinja",
})
_METADATA = _TOKENIZER | {
    "config.json", "generation_config.json", _INDEX, ".gitattributes", "README.md",
    "LICENSE", "LICENSE.md", "LICENSE.txt", "NOTICE", "NOTICE.txt",
}
_FLOAT_DTYPES = {"F32": 4, "F16": 2, "BF16": 2}


def _inventory(directory, budget, *, extra_files=()):
    files = {}
    for path in sorted(directory.iterdir()):
        budget.check()
        mode = path.lstat().st_mode
        if not stat.S_ISREG(mode) or mode & 0o111 or not (
            path.name in _METADATA or path.name in extra_files or path.name == "model.safetensors"
            or _SHARD.fullmatch(path.name)
        ):
            raise ValueError(f"unsupported model payload: {path.name}")
        files[path.name] = sha256(path)
    return files


def _read_object(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return data


def _validate_metadata(directory, files, *, allow_quantized=False):
    config = builtin_model_config(directory)
    if config["model_type"] not in FULL_HISTORY_FAMILIES:
        raise ValueError("affine weight conversion requires an admitted full-history decoder family")
    for row in (config, config.get("text_config")):
        if isinstance(row, dict) and (
            any(k in row for k in ("quantize_activations", "compression_config"))
            or (not allow_quantized and any(k in row for k in ("quantization", "quantization_config")))
        ):
            raise ValueError("source must be an unquantized float base model")
    if "tie_word_embeddings" in config and type(config["tie_word_embeddings"]) is not bool:
        raise ValueError("tie_word_embeddings must be a boolean")
    if not ({"tokenizer.json", "tokenizer.model", "vocab.txt"} & files.keys()
            or {"vocab.json", "merges.txt"} <= files.keys()):
        raise ValueError("source requires a local tokenizer payload")
    if "tokenizer_config.json" in files:
        tokenizer = _read_object(directory / "tokenizer_config.json")
        for name in ("auto_map", "trust_remote_code", "chat_template_type", "tool_parser_type", "init_inputs"):
            if name in tokenizer:
                raise ValueError(f"built-in tokenizer config cannot declare {name}")
        for name, value in tokenizer.items():
            if name.endswith("_file") and value is not None and (
                not isinstance(value, str) or value not in _TOKENIZER or value not in files
            ):
                raise ValueError(f"tokenizer config requires local {name}")
        if "fast_tokenizer_files" in tokenizer:
            versions = tokenizer["fast_tokenizer_files"]
            if not isinstance(versions, list) or any(
                not isinstance(name, str) or name not in _TOKENIZER or name not in files
                for name in versions
            ):
                raise ValueError("fast tokenizer files must be inventoried local tokenizer payloads")
    if "generation_config.json" in files:
        _read_object(directory / "generation_config.json")
    return config


def _weight_map(directory, files, budget):
    from safetensors import SafetensorError, safe_open

    shards = [(name, _SHARD.fullmatch(name)) for name in files if name.endswith(".safetensors")]
    if not shards:
        raise ValueError("source requires model safetensors")
    if len(shards) != 1 or shards[0][1] is not None:
        count = len(shards)
        if _INDEX not in files or any(
            match is None or (int(match[1]), int(match[2])) != (i, count)
            for i, (_, match) in enumerate(shards, 1)
        ):
            raise ValueError("mixed, incomplete or unindexed model safetensors shards")
    actual = {}
    payload_bytes = 0
    for filename, _ in shards:
        budget.check()
        try:
            with safe_open(directory / filename, framework="np") as payload:
                names = payload.keys()
                if not names:
                    raise ValueError(f"empty model weight shard: {filename}")
                for name in names:
                    if name in actual:
                        raise ValueError(f"duplicate model weight: {name}")
                    tensor = payload.get_slice(name)
                    itemsize = _FLOAT_DTYPES.get(tensor.get_dtype())
                    if itemsize is None:
                        raise ValueError(f"source model weights must be float16, bfloat16 or float32: {name}")
                    payload_bytes += prod(tensor.get_shape()) * itemsize
                    actual[name] = filename
        except SafetensorError as exc:
            raise ValueError(f"invalid model safetensors payload: {filename}") from exc
    if _INDEX in files and _read_object(directory / _INDEX).get("weight_map") != actual:
        raise ValueError("model safetensors index does not match actual weights")
    if "model.embed_tokens.weight" not in actual:
        raise ValueError("source model embedding is missing")
    return actual, payload_bytes


def _float_layout(backend, directory, weight_map):
    import mlx.core as mx
    import mlx.nn as nn

    model = backend.model
    tied = model.args.tie_word_embeddings
    embedding = model.model.embed_tokens
    if (type(tied) is not bool or not isinstance(embedding, nn.Embedding)
            or embedding.weight.shape != (model.args.vocab_size, backend.width)):
        raise ValueError("invalid logical model embedding and tied/untied configuration")
    if backend.width % _GROUP_SIZE:
        raise ValueError("logical embedding width must be divisible by affine group size 64")
    if tied and "lm_head.weight" in weight_map:
        # The upstream sanitizer drops this tensor. Only an actual duplicate is safe to drop.
        stored_head = mx.load(str(directory / weight_map["lm_head.weight"]))["lm_head.weight"]
        if (stored_head.shape != embedding.weight.shape or stored_head.dtype != embedding.weight.dtype
                or not mx.array_equal(stored_head, embedding.weight).item()):
            raise ValueError("tied lm_head disagrees with the source embedding")
    if not tied and (
        not isinstance(model.lm_head, nn.Linear) or model.lm_head.weight.shape != embedding.weight.shape
    ):
        raise ValueError("untied lm_head does not match the logical vocabulary and width")
    return {
        name: (type(module).__name__, _tensors(module))
        for name, module in model.named_modules() if "weight" in module
    }


def _tensors(module):
    import mlx.core as mx

    return {
        name: {"shape": list(val.shape), "dtype": str(val.dtype), "bytes": val.nbytes}
        for name, val in module.items() if isinstance(val, mx.array)
    }


def _coverage(model, source_layout, bits, keep_float=()):
    import mlx.core as mx
    import mlx.nn as nn

    modules = {}
    source_bytes = stored_bytes = logical_parameters = quantized_weights = 0
    for name, module in model.named_modules():
        if "weight" not in module:
            continue
        if name not in source_layout:
            raise ValueError(f"unexpected module after reload: {name}")
        source_kind, original = source_layout[name]
        tensors = _tensors(module)
        shape = original["weight"]["shape"]
        bytes_before = sum(tensor["bytes"] for tensor in original.values())
        bytes_after = sum(tensor["bytes"] for tensor in tensors.values())
        row = {
            "class": type(module).__name__, "logical_shape": shape,
            "stored_shape": tensors["weight"]["shape"], "stored_dtype": tensors["weight"]["dtype"],
            "source_bytes": bytes_before, "stored_bytes": bytes_after, "tensors": tensors,
        }
        if source_kind in ("Linear", "Embedding") and shape[-1] % _GROUP_SIZE == 0 and name not in keep_float:
            quantized_class = nn.QuantizedEmbedding if source_kind == "Embedding" else nn.QuantizedLinear
            cols = shape[-1]
            packed_shape = (*shape[:-1], cols * bits // 32)
            metadata_shape = (*shape[:-1], cols // _GROUP_SIZE)
            if (not isinstance(module, quantized_class)
                    or (module.mode, module.bits, module.group_size) != ("affine", bits, _GROUP_SIZE)
                    or (module.weight.dtype, module.weight.shape) != (mx.uint32, packed_shape)
                    or any(a.shape != metadata_shape or str(a.dtype) != original["weight"]["dtype"]
                           for a in (module.scales, module.biases))
                    or any(tensors.get(k) != v for k, v in original.items() if k != "weight")):
                raise ValueError(f"invalid packed affine module: {name}")
            quantized_weights += prod(shape)
            row.update(mode=module.mode, bits=module.bits, group_size=module.group_size,
                       packed_dtype=str(module.weight.dtype))
        else:
            if row["class"] != source_kind or tensors != original:
                raise ValueError(f"excluded weights changed shape or dtype: {name}")
            row.update(mode="float", exclusion="requested_float" if name in keep_float else (
                "non_group_divisible" if source_kind in ("Linear", "Embedding") else "not_quantizable"
            ))
        modules[name] = row
        source_bytes += bytes_before
        stored_bytes += bytes_after
        logical_parameters += sum(prod(tensor["shape"]) for tensor in original.values())
    if modules.keys() != source_layout.keys():
        raise ValueError("module coverage changed during reload")
    exclusions = [name for name, row in modules.items() if row["mode"] == "float"]
    return modules, {
        "source_bytes": source_bytes, "stored_bytes": stored_bytes,
        "logical_parameters": logical_parameters, "quantized_weights": quantized_weights,
        "quantized_modules": len(modules) - len(exclusions), "excluded_modules": exclusions,
        "effective_bits_per_weight": 8 * stored_bytes / logical_parameters,
    }


def _tokenizer_probe(tokenizer):
    text = "hello"
    plain = tokenizer.encode(text, add_special_tokens=False)
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    ) if tokenizer.has_chat_template else None
    return {
        "vocab_size": tokenizer.vocab_size, "special_ids": tokenizer.all_special_ids,
        "added_vocab": tokenizer.get_added_vocab(),
        "eos_ids": sorted(token for token in tokenizer.eos_token_ids if token is not None),
        "ids": plain,
        "decoded": tokenizer.decode(plain), "chat_template": tokenizer.chat_template,
        "rendered": rendered,
        "rendered_ids": None if rendered is None else tokenizer.encode(rendered, add_special_tokens=False),
    }


def _smoke(backend, tokenizer_probe, budget):
    import mlx.core as mx

    budget.check(1)
    vocab = backend.model.args.vocab_size
    ids = tokenizer_probe["ids"] or tokenizer_probe["eos_ids"]
    checked_ids = (*ids, *tokenizer_probe["special_ids"], *tokenizer_probe["eos_ids"],
                   *(tokenizer_probe["rendered_ids"] or ()), *tokenizer_probe["added_vocab"].values())
    if tokenizer_probe["vocab_size"] > vocab or any(not 0 <= token < vocab for token in checked_ids):
        raise ValueError("tokenizer probe exceeds the logical model vocabulary")
    embeddings = backend.embed(ids[:1] or [0])
    states = backend.hidden(embeddings)
    logits = backend.logits(states)
    if (embeddings.shape != (1, 1, backend.width) or states.shape != embeddings.shape
            or logits.shape != (1, 1, vocab)
            or not mx.all(mx.isfinite(embeddings)).item()
            or not mx.all(mx.isfinite(states)).item()
            or not mx.all(mx.isfinite(logits)).item()):
        raise ValueError("reloaded model failed logical embedding/hidden/logits smoke")
    return {"embedding_shape": list(embeddings.shape), "logits_shape": list(logits.shape)}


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
        raise StorageUncertain("published model is visible but directory sync failed") from exc


def convert_base(source, output, *, bits, budget, emit, keep_float=()):
    """Publish and return a checksummed conversion report; the caller owns admission."""
    if type(bits) is not int or bits not in (4, 8):
        raise ValueError("affine conversion requires bits=4 or bits=8")
    budget.check()
    source, output = Path(source), Path(output)
    if source.is_symlink() or not source.is_dir():
        raise ValueError("source must be a local base-model directory, not a symlink")
    if output.is_symlink():
        raise FileExistsError("destination already exists")
    source, output = source.resolve(), output.resolve()
    occupied = output.exists()
    if (
        any(parent.exists() and parent.samefile(source) for parent in output.parents)
        or occupied and any(path.samefile(output) for path in (source, *source.parents))
    ):
        raise ValueError("source and destination must not overlap")
    if occupied:
        raise FileExistsError("destination already exists")
    source_files = _inventory(source, budget)
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".quantization-", dir=output.parent) as work:
        stage = Path(work) / "model"
        stage.mkdir(mode=0o700)
        for filename, digest in source_files.items():
            budget.check()
            if not filename.endswith(".safetensors") and filename != _INDEX:
                shutil.copyfile(source / filename, stage / filename)
                if sha256(stage / filename) != digest:
                    raise ValueError("source changed during conversion")
        config = _validate_metadata(stage, source_files)
        weight_map, source_tensor_bytes = _weight_map(source, source_files, budget)
        memory_limit = getattr(budget, "memory_budget_bytes", None)
        if memory_limit is not None and source_tensor_bytes > memory_limit:
            raise CapacityError("source weights alone exceed the conversion memory budget")
        # Pin the validated metadata in private staging without copying source weight shards.
        shards = set(weight_map.values())
        for filename in shards:
            (stage / filename).symlink_to(source / filename)
        if config.get("tie_word_embeddings") is False and "lm_head.weight" not in weight_map:
            raise ValueError("untied model requires lm_head.weight")

        import mlx.core as mx
        from mlx_lm.utils import quantize_model, save_model

        from .backend import load_backend

        budget.check()
        original = load_backend(stage)
        source_layout = _float_layout(original, stage, weight_map)
        if not isinstance(keep_float, (tuple, list)) or any(type(name) is not str for name in keep_float):
            raise ValueError("float exceptions must name exact module paths")
        requested = frozenset(keep_float)
        eligible = {name for name, (kind, tensors) in source_layout.items()
                    if kind in ("Linear", "Embedding") and tensors["weight"]["shape"][-1] % _GROUP_SIZE == 0}
        if len(requested) != len(keep_float) or not requested <= eligible or not eligible - requested:
            raise ValueError("float exceptions must be unique eligible module paths and leave quantized weights; "
                             "keep tied logits float by preserving model.embed_tokens")
        tokenizer_probe = _tokenizer_probe(original.tokenizer)
        args = original.model.args
        width, vocab, tied = original.width, args.vocab_size, args.tie_word_embeddings
        if config.get("rope_parameters") is not None:
            # Keep the Transformers representation and also persist what the pinned
            # mlx-lm decoder actually used so standalone reload needs no overrides.
            config.update(rope_theta=args.rope_theta, rope_scaling=args.rope_scaling)
        budget.check()
        predicate = (lambda path, _: path not in requested) if requested else None
        model, config = quantize_model(original.model, config, group_size=_GROUP_SIZE, bits=bits,
                                       mode="affine", quant_predicate=predicate)
        del original
        for filename in shards:
            (stage / filename).unlink()
        budget.check()
        save_model(stage, model, donate_model=True)
        del model
        atomic_json(stage / "config.json", config)
        budget.check()
        reloaded = load_backend(stage)
        if (reloaded.width, reloaded.model.args.vocab_size, reloaded.model.args.tie_word_embeddings) != (
            width, vocab, tied,
        ) or hasattr(reloaded.model, "lm_head") == tied:
            raise ValueError("logical model width, vocabulary or tied/untied projection changed")
        if _tokenizer_probe(reloaded.tokenizer) != tokenizer_probe:
            raise ValueError("tokenizer behavior changed during conversion")
        modules, coverage = _coverage(reloaded.model, source_layout, bits, requested)
        smoke = _smoke(reloaded, tokenizer_probe, budget)
        del reloaded
        peak = mx.get_peak_memory()
        if memory_limit is not None and peak > memory_limit:
            raise MemoryError("observed MLX conversion peak bytes exceed the memory budget")
        emit({"type": "quantization", "phase": "reloaded", "peak_mlx_bytes": peak,
              "stored_bytes": coverage["stored_bytes"]})
        if source_files != _inventory(source, budget):
            raise ValueError("source changed during conversion")
        files = _inventory(stage, budget)
        tokenizer_files = {name: digest for name, digest in files.items() if name in _TOKENIZER}
        if tokenizer_files != {name: digest for name, digest in source_files.items() if name in _TOKENIZER}:
            raise ValueError("tokenizer files changed during conversion")
        report = {
            "schema": 1, "kind": "quantized_base", "qualification": "unqualified",
            "model_type": config["model_type"], "quantization": config["quantization"],
            "logical_width": width, "vocab_size": vocab, "tie_word_embeddings": tied,
            "source_files": source_files, "source_sha256": identity(source_files),
            "files": files, "tokenizer_sha256": identity({"files": tokenizer_files, "eos_ids": tokenizer_probe["eos_ids"]}),
            "source_tensor_bytes": source_tensor_bytes, "peak_mlx_bytes": peak,
            "float_exceptions": sorted(requested),
            "converter_sha256": sha256(__file__), "versions": {
                package: version(package)
                for package in ("mlx", "mlx-lm", "safetensors", "transformers", "tokenizers")
            },
            "modules": modules, "coverage": coverage, "smoke": smoke,
        }
        atomic_json(stage / _MANIFEST, report)
        _publish(stage, output, (*files, _MANIFEST), budget)
    return report
