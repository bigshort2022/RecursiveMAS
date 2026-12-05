"""Pinned local Torch comparison for the plain sequential-light decoder profile."""

import json
import math
import os
import re
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from recursive_mas.answers import ANSWER_RETRY_MAX_NEW_TOKENS, ANSWER_RETRY_SUFFIXES, needs_answer_retry
from recursive_mas.artifacts import builtin_model_config
from recursive_mas.contracts import chat_date as validate_chat_date
from recursive_mas.prompts import native_prompt
from recursive_mlx.bundle import checked_file, manifest_v2, sha256

_PINS = {"torch": "2.14.0", "transformers": "5.16.1", "safetensors": "0.8.0", "tokenizers": "0.23.2"}
_FAMILIES = {"planner": "qwen3", "critic": "llama", "solver": "qwen2"}
_EDGES = {"outer_12": ("planner", "critic"), "outer_23": ("critic", "solver"),
          "outer_31": ("solver", "planner")}
_SHARD = re.compile(r"model-(\d{5})-of-(\d{5})\.safetensors")
_INDEX = "model.safetensors.index.json"
_DTYPES = {"F32": "float32", "F16": "float16", "BF16": "bfloat16"}
_TOKENIZER_CLASSES = {"Qwen2Tokenizer", "Qwen2TokenizerFast", "LlamaTokenizer", "LlamaTokenizerFast",
                      "PreTrainedTokenizerFast", "TokenizersBackend"}
_TOKENIZER_FILES = {"tokenizer.json", "tokenizer.model", "vocab.json", "vocab.txt", "merges.txt",
                    "added_tokens.json", "special_tokens_map.json", "chat_template.jinja"}


def reference_runtime(device="cpu"):
    """The exact runtime policy; CPU is the default, MPS is explicit and never falls back."""
    if device not in ("cpu", "mps"):
        raise ValueError("reference device must be explicitly cpu or mps")
    if device == "mps" and any(os.environ.get(name, "0") != "0" for name in (
        "PYTORCH_ENABLE_MPS_FALLBACK", "PYTORCH_MPS_FAST_MATH", "PYTORCH_MPS_PREFER_METAL",
    )):
        raise ValueError("reference MPS requires default kernels, no fast math and no CPU fallback")
    for package, expected in _PINS.items():
        try:
            actual = version(package)
        except PackageNotFoundError as exc:
            raise ValueError(f"reference requires {package}=={expected}") from exc
        if actual != expected:
            raise ValueError(f"reference requires {package}=={expected}; found {actual}")
    return {**_PINS, "device": device, "num_threads": 1, "num_interop_threads": 1,
            "attention": "eager", "cache_policy": "uncached", "precision": "artifact",
            "implementation_sha256": sha256(__file__)}


def _object(path, maximum=8 * 1024**2):
    def unique(pairs):
        row = dict(pairs)
        if len(row) != len(pairs):
            raise ValueError(f"duplicate field in {path.name}")
        return row

    def invalid_constant(value):
        raise ValueError(f"non-finite JSON constant {value} in {path.name}")

    if path.stat().st_size > maximum:
        raise ValueError(f"oversized reference metadata: {path.name}")
    row = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique, parse_constant=invalid_constant)
    if not isinstance(row, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return row


def _bundle_paths(root, data, budget):
    """Only schema-2 plain roles with the exact directed dense topology are admitted."""
    if (not isinstance(data, dict) or type(data.get("schema")) is not int or data["schema"] != 2
            or data.get("style") != "sequential_light"
            or not isinstance(data.get("roles"), dict) or set(data["roles"]) != set(_FAMILIES)
            or not isinstance(data.get("outer"), dict) or set(data["outer"]) != set(_EDGES)
            or not isinstance(data.get("files"), dict) or not data["files"]):
        raise ValueError("reference requires a schema 2 sequential_light bundle")
    paths = {}
    for name, digest in data["files"].items():
        budget.check()
        if not isinstance(name, str) or not name or Path(name).as_posix() != name:
            raise ValueError("invalid reference inventory path")
        paths[name] = checked_file(root, name, digest)

    configs, directories = {}, {}
    for role, family in _FAMILIES.items():
        row = data["roles"][role]
        if (not isinstance(row, dict) or row.get("weight_policy") != "float"
                or any(key in row for key in ("adapter", "adapter_base_sha256"))
                or any(not isinstance(row.get(key), str) or not row[key]
                       for key in ("model", "inner", "revision"))
                or row["inner"] not in paths or paths[row["inner"]].suffix != ".safetensors"):
            raise ValueError("reference requires plain float roles and dense safetensors links")
        directory = root / row["model"]
        if (Path(row["model"]).is_absolute() or not directory.is_relative_to(root)
                or directory.resolve() != directory or not directory.is_dir()):
            raise ValueError("reference model directory must be local to the bundle")
        entries = list(directory.iterdir())
        if any(p.is_symlink() or not p.is_file() or p.relative_to(root).as_posix() not in paths for p in entries):
            raise ValueError("reference requires a flat inventoried model directory")
        for name in ("config.json", "tokenizer_config.json"):
            if (directory / name).relative_to(root).as_posix() not in paths:
                raise ValueError(f"reference missing local {name}")
        builtin_model_config(directory, expected_family=family)
        configs[role] = _object(directory / "config.json", 1024**2)
        directories[role] = directory
    for path in data["outer"].values():
        if not isinstance(path, str) or path not in paths or paths[path].suffix != ".safetensors":
            raise ValueError("reference requires dense safetensors links")
    if manifest_v2(data, root, configs=configs) != data:
        raise ValueError("reference bundle has inconsistent model or link lineage")
    return paths, directories, configs


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _rope(raw, family):
    nested = raw.get("rope_parameters")
    if nested is None:
        scaling = raw.get("rope_scaling")
        if scaling is not None and (not isinstance(scaling, dict) or "rope_theta" in scaling):
            raise ValueError("invalid reference RoPE scaling")
        default = {"qwen3": None, "llama": 10000.0, "qwen2": 1000000.0}[family]
        rope = {**(scaling or {}), "rope_theta": raw.get("rope_theta", default)}
    else:
        if (not isinstance(nested, dict) or raw.get("rope_scaling") is not None
                or raw.get("rope_theta", nested.get("rope_theta")) != nested.get("rope_theta")):
            raise ValueError("ambiguous reference RoPE configuration")
        rope = dict(nested)
    legacy = rope.pop("type", None)
    rope.setdefault("rope_type", legacy or "default")
    kind = rope["rope_type"]
    common = {"rope_type", "rope_theta", "partial_rotary_factor"}
    if (legacy not in (None, kind) or not _positive(rope.get("rope_theta"))
            or type(rope.get("partial_rotary_factor", 1.0)) not in (int, float)
            or rope.get("partial_rotary_factor", 1.0) != 1.0):
        raise ValueError("reference requires full-dimension built-in RoPE")
    if kind == "default" and set(rope) <= common:
        return rope
    llama3 = {"factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings"}
    if (family == "llama" and kind == "llama3" and set(rope) - common == llama3
            and all(_positive(rope[k]) for k in llama3)
            and type(rope["original_max_position_embeddings"]) is int
            and rope["factor"] >= 1 and rope["high_freq_factor"] > rope["low_freq_factor"]):
        return rope
    raise ValueError("unsupported reference RoPE configuration")


def _config(raw, family, config_cls, model_cls):
    if (any(k in raw for k in ("quantization", "quantization_config", "quantize_activations",
                               "compression_config", "text_config", "model_file"))
            or raw.get("hidden_act", "silu") != "silu" or raw.get("is_encoder_decoder", False) is not False
            or raw.get("rope_traditional", False) is not False
            or raw.get("use_sliding_window", False) is not False):
        raise ValueError("reference requires ordinary float full-attention decoders")
    architectures = raw.get("architectures")
    if architectures is not None and architectures != [model_cls.__name__]:
        raise ValueError("reference model architecture differs from the declared built-in family")
    args = {k: raw.get(k) for k in ("hidden_size", "intermediate_size", "num_attention_heads",
                                   "num_hidden_layers", "vocab_size", "max_position_embeddings")}
    if any(type(value) is not int or value < 1 for value in args.values()) or args["num_hidden_layers"] > 256:
        raise ValueError("reference decoder dimensions and context must be positive, with at most 256 layers")
    layers = raw.get("layer_types")
    if layers is not None and (not isinstance(layers, list) or len(layers) != args["num_hidden_layers"]
                               or any(layer != "full_attention" for layer in layers)):
        raise ValueError("reference requires full attention in every decoder layer")
    heads = args["num_attention_heads"]
    kv_heads = raw.get("num_key_value_heads")
    if kv_heads is None and family == "llama":
        kv_heads = heads
    natural_head_dim, remainder = divmod(args["hidden_size"], heads)
    head_dim = raw.get("head_dim")
    if head_dim is None and family != "qwen3" and not remainder:
        head_dim = natural_head_dim
    tied = raw.get("tie_word_embeddings", None if family == "qwen3" else True)
    eps = raw.get("rms_norm_eps")
    if (type(kv_heads) is not int or kv_heads < 1 or heads % kv_heads or type(head_dim) is not int
            or head_dim < 2 or head_dim % 2 or (family == "qwen2" and (remainder or head_dim != natural_head_dim))
            or type(tied) is not bool or not _positive(eps)):
        raise ValueError("reference decoder head layout, tied weights or norm cannot be matched")
    attention_bias = raw.get("attention_bias", family == "qwen2")
    mlp_bias = raw.get("mlp_bias", False)
    if (type(attention_bias) is not bool or type(mlp_bias) is not bool
            or (family != "llama" and (mlp_bias or attention_bias != (family == "qwen2")))):
        raise ValueError("unsupported reference decoder projection biases")
    padding = raw.get("pad_token_id")
    if padding is not None and (type(padding) is not int or not 0 <= padding < args["vocab_size"]):
        raise ValueError("reference decoder padding token is outside the embedding")
    args.update(num_key_value_heads=kv_heads, rms_norm_eps=eps, tie_word_embeddings=tied,
                rope_parameters=_rope(raw, family), use_cache=False, pad_token_id=padding)
    if family != "qwen2":
        args.update(head_dim=head_dim, attention_bias=attention_bias)
    if family == "llama":
        args.update(mlp_bias=mlp_bias)
    cfg = config_cls(**args)
    cfg._attn_implementation = "eager"
    return cfg


def _weights(path, expected, torch, check):
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as handle:
        names = handle.keys()
        if not names:
            raise ValueError(f"empty reference weight file: {path.name}")
        for name in names:
            check()
            view = handle.get_slice(name)
            dtype = _DTYPES.get(view.get_dtype())
            if name not in expected or list(expected[name].shape) != view.get_shape():
                raise ValueError(f"unexpected reference weight name or shape: {name}")
            if dtype is None:
                raise ValueError(f"reference requires ordinary floating weights: {name}")
            tensor = handle.get_tensor(name)
            # Validate large mapped tensors with bounded temporary space.
            for block in tensor.view(-1).split(1024**2):
                check()
                if not torch.isfinite(block).all().item():
                    raise ValueError(f"reference weights must be finite: {name}")
            yield name, dtype, tensor


def _model_files(directory):
    files = sorted(directory.glob("*.safetensors"))
    index_path = directory / _INDEX
    if [p.name for p in files] == ["model.safetensors"] and not index_path.exists():
        return files, None
    for number, file in enumerate(files, 1):
        match = _SHARD.fullmatch(file.name)
        if match is None or tuple(map(int, match.groups())) != (number, len(files)):
            raise ValueError("reference model has mixed or incomplete safetensors shards")
    if not files or not index_path.is_file():
        raise ValueError("reference requires canonical model safetensors and index")
    weight_map = _object(index_path).get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError("reference model safetensors index requires a weight map")
    return files, weight_map


def _load_model(directory, raw, family, width, torch, device, check):
    from transformers import (LlamaConfig, LlamaForCausalLM, Qwen2Config,
                              Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM)

    config_cls, model_cls = {"qwen3": (Qwen3Config, Qwen3ForCausalLM), "llama": (LlamaConfig, LlamaForCausalLM),
                             "qwen2": (Qwen2Config, Qwen2ForCausalLM)}[family]
    cfg = _config(raw, family, config_cls, model_cls)
    if cfg.hidden_size != width:
        raise ValueError("reference decoder width disagrees with its bundle")
    with torch.device("meta"):
        model = model_cls(cfg)
    expected = model.state_dict()
    files, weight_map = _model_files(directory)
    actual, weights = {}, {}
    dtypes = set()
    embedding, head = "model.embed_tokens.weight", "lm_head.weight"
    duplicate_head = embed_tensor = None
    for file in files:
        for name, dtype, tensor in _weights(file, expected, torch, check):
            if name in actual:
                raise ValueError(f"duplicate reference model weight: {name}")
            actual[name] = file.name
            dtypes.add(dtype)
            if cfg.tie_word_embeddings and name == head:
                duplicate_head = tensor
            else:
                weights[name] = tensor.to(device)
                if cfg.tie_word_embeddings and name == embedding:
                    embed_tensor = tensor
    if weight_map is not None and weight_map != actual:
        raise ValueError("reference safetensors index does not match actual weights")
    if cfg.tie_word_embeddings and embed_tensor is not None:
        if duplicate_head is not None and (duplicate_head.dtype != embed_tensor.dtype
                                           or not torch.equal(duplicate_head, embed_tensor)):
            raise ValueError("reference tied output head disagrees with its embedding")
        weights[head] = weights[embedding]
    if set(weights) != set(expected):
        raise ValueError("reference model weights do not match all decoder parameters")
    if len(dtypes) != 1 or any(raw.get(k) not in (None, *dtypes) for k in ("dtype", "torch_dtype")):
        raise ValueError("reference requires one exact artifact dtype per model")
    model.load_state_dict(weights, strict=True, assign=True)
    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
    # RoPE buffers are derived from config, not stored in safetensors.
    with torch.device(device):
        model.model.rotary_emb = type(model.model.rotary_emb)(cfg)
    return model.eval().requires_grad_(False)


def _load_tokenizer(directory, raw, vocab_size):
    from transformers import AutoTokenizer

    config = _object(directory / "tokenizer_config.json", 1024**2)
    for row in (config, raw):
        cls = row.get("tokenizer_class")
        if cls is not None and (type(cls) is not str or cls not in _TOKENIZER_CLASSES):
            raise ValueError("reference requires a built-in local tokenizer class")
        if row.get("backend") not in (None, "tokenizers"):
            raise ValueError("reference requires the built-in local tokenizers backend")
        for name, value in row.items():
            # The loader discovers paths itself. Do not pass asset-supplied paths or backend overrides.
            if value is not None and (name.endswith("_file") or name in (
                "fast_tokenizer_files", "tokenizer_type", "mistral_format", "tokenizer_object",
                "tokenizer_config", "configuration_files", "init_kwargs", "subfolder", "cache_dir", "token",
            )):
                raise ValueError("reference tokenizer config requires local tokenizer discovery")
    if not ((directory / "tokenizer.json").is_file() or (directory / "tokenizer.model").is_file()
            or all((directory / name).is_file() for name in ("vocab.json", "merges.txt"))):
        raise ValueError("reference requires a local tokenizer payload")
    for name in _TOKENIZER_FILES - {"tokenizer.json", "tokenizer.model"}:
        path = directory / name
        if path.exists() and path.stat().st_size > 16 * 1024**2:
            raise ValueError(f"oversized reference tokenizer asset: {name}")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    if not isinstance(tokenizer.chat_template, str) or not tokenizer.chat_template.strip():
        raise ValueError("reference requires an explicit local tokenizer chat template")
    if any(type(index) is not int or not 0 <= index < vocab_size for index in tokenizer.get_vocab().values()):
        raise ValueError("reference tokenizer vocabulary exceeds its decoder embedding")
    return tokenizer


def _load_link(path, source, target, torch, device, check):
    nn = torch.nn
    with torch.device("meta"):
        layer = nn.Module()
        if target is None:
            layer.pre_ln = nn.LayerNorm(source, eps=1e-5)
            layer.post_ln = nn.LayerNorm(source, eps=1e-5)
            layer.proj1 = nn.Linear(source, source)
            layer.proj2 = nn.Linear(source, source)
        else:
            layer.ln_source = nn.LayerNorm(source, eps=1e-5)
            layer.ln_target = nn.LayerNorm(target, eps=1e-5)
            layer.proj1 = nn.Linear(source, target * 2)
            layer.proj2 = nn.Linear(target * 2, target)
            layer.residual_proj = nn.Linear(source, target)
    expected = layer.state_dict()
    weights = {name: tensor.to(device) for name, _, tensor in _weights(path, expected, torch, check)}
    if set(weights) != set(expected) or len({w.dtype for w in weights.values()}) != 1:
        raise ValueError("reference DenseLink requires all parameters and one floating dtype")
    layer.load_state_dict(weights, strict=True, assign=True)
    layer.requires_grad_(False).eval()

    def apply(value, dtype):
        x = value.to(layer.proj1.weight.dtype)
        if target is None:
            y = layer.post_ln(x + layer.proj2(nn.functional.gelu(layer.proj1(layer.pre_ln(x)))))
        else:
            y = layer.ln_target(layer.proj2(nn.functional.gelu(layer.proj1(layer.ln_source(x))))
                                + layer.residual_proj(x))
        return _finite(torch, y.to(dtype), "non-finite link output after dtype conversion")

    return apply


def _finite(torch, value, error):
    if not torch.isfinite(value).all().item():
        raise ValueError(error)
    return value


class _Role:
    def __init__(self, torch, model, tokenizer):
        self.torch, self.model, self.tokenizer = torch, model, tokenizer
        self.embedding = model.get_input_embeddings()
        self.device = self.embedding.weight.device

    def apply_chat_template(self, *args, **kwargs):
        # Canonical prompts consume list[int], not Transformers' v5 BatchEncoding.
        return self.tokenizer.apply_chat_template(*args, return_dict=False, **kwargs)

    def encode(self, text, **kwargs):
        return self.tokenizer.encode(text, **kwargs)

    def embed(self, ids):
        if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < self.model.config.vocab_size for i in ids):
            raise ValueError("reference got invalid token IDs for the role vocabulary")
        return self.embedding(self.torch.tensor([ids], dtype=self.torch.long, device=self.device))

    def context_check(self, positions, budget):
        budget.check(positions)
        if positions > self.model.config.max_position_embeddings:
            raise ValueError("reference model context exceeded; input was not truncated")

    def prompt(self, role, question, incoming, date, choice_prompt):
        ids = native_prompt(self, role, question, has_latent=incoming is not None, date=date,
                            choice_prompt=choice_prompt)
        left = self.embed(ids.prefix)
        if ids.suffix is None:
            return left
        return self.torch.cat((left, incoming.to(left.dtype), self.embed(ids.suffix)), dim=1)


class _UncachedStage:
    def __init__(self, role, prompt, max_steps, budget):
        if prompt.shape[1] == 0:
            raise ValueError("empty reference decoder prompt")
        role.context_check(prompt.shape[1] + max_steps - 1, budget)
        self.role, self.budget = role, budget
        self.prefix = prompt
        self.consumed = self.positions = 0

    def last_hidden(self, append=None):
        if append is not None:
            self.prefix = self.role.torch.cat((self.prefix, append), dim=1)
        self.consumed = self.prefix.shape[1]
        self.role.context_check(self.consumed, self.budget)
        self.positions += self.consumed
        decoded = self.role.model.model(inputs_embeds=self.prefix, use_cache=False)
        return decoded.last_hidden_state[:, -1:, :]

    def record(self, label, round_number, started, **extra):
        self.budget.check()
        return {"type": "stage_completed", "role": label, "round": round_number,
                "elapsed_s": time.monotonic() - started, "consumed_positions": self.consumed,
                "decoder_positions": self.positions, "prefix_hit": False, "prefill_chunks": 0,
                "kv_bits": None, "cache_bytes": 0, **extra}


def _greedy(role, prompt, max_tokens, eos, budget):
    stage = _UncachedStage(role, prompt, max_tokens, budget)
    tokens, pending = [], None
    for index in range(max_tokens):
        hidden = stage.last_hidden(pending)
        logits = role.model.get_output_embeddings()(hidden)[0, -1]
        _finite(role.torch, logits, "non-finite solver logits")
        token = int(logits.argmax().item())
        tokens.append(token)
        if token == eos or index + 1 == max_tokens:
            break
        pending = role.embed([token])
    return stage, tokens


def _run(torch, roles, inner, outer, question, budget, *, chat_date, task, choice_prompt):
    if not isinstance(question, str) or not 1 <= len(question) <= 100000:
        raise ValueError("reference requires a bounded nonempty question")
    if task not in ANSWER_RETRY_SUFFIXES:
        raise ValueError("unsupported reference task")
    date = validate_chat_date(chat_date)
    budget.check()
    started, stages = time.monotonic(), []
    rounds = budget.limits.rounds
    steps = budget.limits.latent_steps

    def rollout(role_name, label, incoming, edge, round_number):
        t = time.monotonic()
        role = roles[role_name]
        prompt = role.prompt(role_name, question, incoming, date, choice_prompt)
        stage = _UncachedStage(role, prompt, steps, budget)
        pending, states = None, []
        for _ in range(steps):
            last = _finite(torch, stage.last_hidden(pending), "non-finite decoder state")
            # Save only the last position and let the recomputed prefix be freed.
            states.append(last.clone())
            pending = inner[role_name](last, prompt.dtype)
        own = inner[role_name](torch.cat(states, dim=1), prompt.dtype)
        result = outer[edge](own, torch.float32 if label == "solver_feedback" else prompt.dtype)
        stages.append(stage.record(label, round_number, t, latent_steps=steps))
        return result

    feedback = None
    for round_number in range(1, rounds + 1):
        plan = rollout("planner", "planner", feedback, "outer_12", round_number)
        refined = rollout("critic", "critic", plan, "outer_23", round_number)
        if round_number < rounds:
            feedback = rollout("solver", "solver_feedback", refined, "outer_31", round_number)

    solver = roles["solver"]
    prompt = solver.prompt("solver", question, refined, date, choice_prompt)
    eos = solver.tokenizer.eos_token_id
    t = time.monotonic()
    stage, tokens = _greedy(solver, prompt, budget.limits.max_tokens, eos, budget)
    text = solver.tokenizer.decode(tokens, skip_special_tokens=True).strip()
    retry = needs_answer_retry(text, task)
    stages.append(stage.record("solver", rounds, t, output_tokens=len(tokens), answer_retry=retry))
    retry_tokens = []
    if retry:
        t = time.monotonic()
        prefix = f"{text.rstrip()}\n{ANSWER_RETRY_SUFFIXES[task]}"
        ids = solver.tokenizer.encode(prefix, add_special_tokens=True)
        stage, retry_tokens = _greedy(solver, solver.embed(ids), ANSWER_RETRY_MAX_NEW_TOKENS, eos, budget)
        text = prefix + solver.tokenizer.decode(retry_tokens, skip_special_tokens=True)
        stages.append(stage.record("solver_answer_retry", rounds, t, output_tokens=len(retry_tokens)))
    return {"backend": "torch", "cache_policy": "uncached", "prefill_chunk_size": None,
            "compiled_selection": False, "solver_only": False, "rounds": rounds, "token_ids": tokens,
            "text": text, "answer_retry": retry, "retry_token_ids": retry_tokens, "stages": stages,
            "elapsed_s": time.monotonic() - started}


def cap_mps_allocations(torch, memory_budget_bytes):
    """Make the MPS allocator itself refuse allocations beyond the declared budget."""
    if type(memory_budget_bytes) is not int or memory_budget_bytes <= 0:
        raise ValueError("reference MPS requires a positive memory budget")
    fraction = memory_budget_bytes / torch.mps.recommended_max_memory()
    if not 0 < fraction <= 2:
        raise ValueError("reference MPS budget cannot be expressed as an allocator limit")
    torch.mps.set_per_process_memory_fraction(fraction)


def mps_memory(torch, mx):
    """Current Torch-MPS tensor bytes and Metal bytes Torch holds, excluding MLX's own allocations.

    The Metal driver total counts every allocation on the process's device, MLX's included, plus
    Torch's pooled heaps; subtracting MLX's active and cached bytes leaves Torch's reservation.
    """
    torch.mps.synchronize()
    mx.synchronize()
    driver = torch.mps.driver_allocated_memory()
    return torch.mps.current_allocated_memory(), max(0, driver - mx.get_active_memory() - mx.get_cache_memory())


def load_reference(root, data, budget, *, device="cpu", memory_budget_bytes=None):
    """Load one verified bundle into the benchmark worker; return a batch-one callable."""
    budget.check()
    runtime = reference_runtime(device)
    import torch

    if device == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("reference MPS was requested but is not available")
        cap_mps_allocations(torch, memory_budget_bytes)
    if torch.get_num_threads() != runtime["num_threads"]:
        torch.set_num_threads(runtime["num_threads"])
    if torch.get_num_interop_threads() != runtime["num_interop_threads"]:
        torch.set_num_interop_threads(runtime["num_interop_threads"])
    paths, directories, configs = _bundle_paths(Path(root).resolve(strict=True), data, budget)
    roles, inner, outer = {}, {}, {}
    for role, family in _FAMILIES.items():
        budget.check()
        row = data["roles"][role]
        width = row["hidden_size"]
        model = _load_model(directories[role], configs[role], family, width, torch, device, budget.check)
        tokenizer = _load_tokenizer(directories[role], configs[role], model.config.vocab_size)
        roles[role] = _Role(torch, model, tokenizer)
        inner[role] = _load_link(paths[row["inner"]], width, None, torch, device, budget.check)
    for edge, (source, target) in _EDGES.items():
        outer[edge] = _load_link(paths[data["outer"][edge]], roles[source].model.config.hidden_size,
                                 roles[target].model.config.hidden_size, torch, device, budget.check)
    eos = roles["solver"].tokenizer.eos_token_id
    if type(eos) is not int or not 0 <= eos < roles["solver"].model.config.vocab_size:
        raise ValueError("reference solver tokenizer must have a single valid EOS token ID")
    if device == "mps":
        torch.mps.synchronize()
    budget.check()

    def run(question, budget, *, chat_date, task, choice_prompt="standard"):
        if (torch.get_num_threads(), torch.get_num_interop_threads()) != (runtime["num_threads"], runtime["num_interop_threads"]):
            raise ValueError("reference Torch thread policy changed after model load")
        with torch.inference_mode(), torch.autocast(device, enabled=False):
            return {**_run(torch, roles, inner, outer, question, budget, chat_date=chat_date, task=task,
                                 choice_prompt=choice_prompt),
                    "device": device}

    return run
