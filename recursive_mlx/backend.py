"""Qualified API seams for unquantized MLX-LM Qwen3/Qwen2/Llama decoders."""

import inspect
from dataclasses import dataclass
import mlx.core as mx

from recursive_mas.artifacts import BUILTIN_FAMILIES, builtin_model_config
from .telemetry import wall


@dataclass
class StageCache:
    owner: "Backend"
    layers: tuple
    offset: int = 0
    failed: bool = False
    prefill_chunks: int = 0

    @property
    def nbytes(self):
        return sum(layer.nbytes for layer in self.layers)


_GEMMA = ("gemma3", "gemma3_text")


def _gemma_supplied_hidden(model, embeds, cache):
    """Pinned Gemma3Model.__call__ without its input rescale.

    The reference scales only token embeddings (Gemma3TextScaledWordEmbedding) and feeds
    ``inputs_embeds`` unscaled, so supplied latents must not be multiplied by sqrt(hidden_size).
    """
    from mlx_lm.models.base import create_attention_mask

    if cache is None:
        cache = [None] * len(model.layers)
    pattern = model.sliding_window_pattern
    global_mask = create_attention_mask(embeds, cache[pattern - 1])
    sliding = create_attention_mask(embeds, cache[0], window_size=model.window_size) if pattern > 1 else None
    hidden = embeds
    for index, (layer, state) in enumerate(zip(model.layers, cache, strict=True)):
        hidden = layer(hidden, global_mask if index % pattern == pattern - 1 else sliding, state)
    return model.norm(hidden)


class Backend:
    def __init__(self, model, tokenizer=None):
        if model.model_type not in BUILTIN_FAMILIES:
            raise ValueError("unsupported model family")
        self.family = model.model_type
        self.text_model = getattr(model, "language_model", model)
        self.args = self.text_model.args
        if "input_embeddings" not in inspect.signature(self.text_model.model.__call__).parameters:
            raise ValueError("MLX-LM version lacks embedding input support")
        self.model, self.tokenizer = model, tokenizer
        self.width = self.args.hidden_size

    def embed(self, token_ids):
        return self.embed_rows([token_ids])

    def embed_rows(self, rows):
        embeds = self.text_model.model.embed_tokens(mx.array(rows, dtype=mx.int32))
        if self.family in _GEMMA:
            # Reference rule: float32 sqrt(hidden_size) cast to the embedding weight dtype.
            embeds = embeds * mx.array(self.width**0.5, dtype=mx.float32).astype(self.embedding_dtype)
        return embeds

    @property
    def embedding_dtype(self):
        layer = self.text_model.model.embed_tokens
        scales = getattr(layer, "scales", None)
        return (scales if scales is not None else layer.weight).dtype

    def _hidden(self, embeds, cache):
        if embeds.ndim != 3 or embeds.shape[0] != 1 or embeds.shape[-1] != self.width:
            raise ValueError("only batch one with matching hidden width is supported")
        if embeds.shape[1] == 0:
            raise ValueError("empty decoder input")
        return self.supplied_hidden(embeds, cache)

    def supplied_hidden(self, embeds, cache):
        """Decode already-embedded rows (any batch) exactly as the reference consumes inputs_embeds."""
        if self.family == "mistral":
            return self.model.supplied_hidden(embeds, cache)
        if self.family in _GEMMA:
            return _gemma_supplied_hidden(self.text_model.model, embeds, cache)
        dummy = mx.zeros(embeds.shape[:2], dtype=mx.int32)
        return self.text_model.model(dummy, cache=cache, input_embeddings=embeds)

    def hidden(self, embeds):
        return self._hidden(embeds, None)

    def new_cache(self, *, kv_bits=None):
        from mlx_lm.models.cache import ArraysCache, KVCache, QuantizedKVCache, RotatingKVCache, make_prompt_cache

        layers = tuple(make_prompt_cache(self.model))
        admitted = {
            "gemma3": (KVCache, RotatingKVCache), "gemma3_text": (KVCache, RotatingKVCache),
            "qwen3_5": (KVCache, ArraysCache), "mistral": (KVCache, RotatingKVCache),
        }.get(self.family, (KVCache,))
        if len(layers) != len(self.model.layers) or not layers or any(type(layer) not in admitted for layer in layers):
            raise ValueError("model cache layout cannot use its declared ordinary KV or native cache profile")
        if kv_bits is not None:
            if any(type(layer) is not KVCache for layer in layers):
                raise ValueError("affine KV requires an exact full-history KV layout")
            args = self.args
            head_dim = getattr(args, "head_dim", None) or args.hidden_size // args.num_attention_heads
            if kv_bits not in (4, 8) or head_dim % 64:
                raise ValueError("affine KV requires 4/8-bit and a head dimension divisible by 64")
            layers = tuple(QuantizedKVCache(group_size=64, bits=kv_bits) for _ in layers)
        return StageCache(self, layers)

    def _validate_cache(self, cache, expected_offset):
        if not isinstance(cache, StageCache) or cache.owner is not self:
            raise ValueError("invalid stage cache owner")
        if cache.failed or cache.offset != expected_offset or len(cache.layers) != len(self.model.layers):
            raise ValueError("invalid stage cache state")
        if not all(getattr(layer, "offset", expected_offset) == expected_offset for layer in cache.layers):
            raise ValueError("stage cache layer offset mismatch")

    def _consume(self, embeds, cache, budget, *, prefill=False):
        end = cache.offset + embeds.shape[1]
        budget.check(end)
        try:
            with wall(budget, "prefill_graph_wall" if prefill else "append_graph_wall"):
                last = self._hidden(embeds, cache.layers)[:, -1:, :]
            if any(getattr(layer, "offset", end) != end for layer in cache.layers):
                raise ValueError("model did not consume the expected positions")
        except Exception:
            cache.failed = True
            raise
        cache.offset = end
        return last

    def prefill_embeddings(self, embeds, *, cache, chunk_size, budget, expected_offset=0):
        self._validate_cache(cache, expected_offset)
        if embeds.ndim != 3 or not embeds.shape[1]:
            raise ValueError("empty or invalid prefill input")
        length = embeds.shape[1]
        if chunk_size is None:
            chunk_size = min(length, 128) if hasattr(cache.layers[0], "bits") else length
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("prefill chunk size must be positive")
        budget.check(expected_offset + length)
        for start in range(0, length, chunk_size):
            stop = start + chunk_size
            piece = embeds if chunk_size >= length else embeds[:, start:stop, :]
            last = self._consume(piece, cache, budget, prefill=True)
            cache.prefill_chunks += 1
            if stop < length:
                # Bound lazy graph growth between chunks (the final chunk is
                # evaluated by the consumer together with selections/checks).
                with wall(budget, "prefill_wait_wall"):
                    mx.eval(last, *(item for layer in cache.layers for item in layer.state))
        return last

    def append_embeddings(self, embeds, *, cache, expected_offset, budget):
        self._validate_cache(cache, expected_offset)
        if not expected_offset or embeds.ndim != 3 or embeds.shape[1] != 1:
            raise ValueError("append requires a prefetched stage and exactly one position")
        return self._consume(embeds, cache, budget)

    def logits(self, hidden):
        tied = getattr(self.text_model, "tie_word_embeddings", getattr(self.args, "tie_word_embeddings", False))
        if tied:
            return self.text_model.model.embed_tokens.as_linear(hidden)
        return self.text_model.lm_head(hidden)

    def enable_input_gradients(self):
        if self.family == "qwen3_5":
            # Pinned recurrent inference kernel has no VJP. Its differentiable
            # fallback changes only this owned model's recurrent layers.
            for layer in self.text_model.layers:
                if layer.is_linear:
                    layer.linear_attn.train()


def tiny_backend(family="qwen3", hidden_size=8):
    from importlib import import_module

    if family not in BUILTIN_FAMILIES:
        raise ValueError("unsupported tiny family")
    mod = import_module("recursive_mlx.mistral" if family == "mistral" else "mlx_lm.models." + family)
    cfg = dict(
        model_type=family,
        hidden_size=hidden_size,
        num_hidden_layers=1,
        intermediate_size=hidden_size * 2,
        num_attention_heads=2,
        num_key_value_heads=1,
        rms_norm_eps=1e-6,
        vocab_size=32,
        max_position_embeddings=128,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )
    if family == "qwen3":
        cfg["head_dim"] = hidden_size // 2
    elif family in ("gemma3", "gemma3_text"):
        cfg.update(num_hidden_layers=2, head_dim=hidden_size // 2, sliding_window=8,
                   sliding_window_pattern=2, query_pre_attn_scalar=hidden_size // 2)
        if family == "gemma3":
            cfg = {"model_type": family, "text_config": {**cfg, "model_type": "gemma3_text"}, "vocab_size": cfg["vocab_size"]}
    elif family == "qwen3_5":
        cfg.update(num_hidden_layers=2, full_attention_interval=2, linear_num_value_heads=2,
                   linear_num_key_heads=1, linear_key_head_dim=32, linear_value_head_dim=32,
                   rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 1.0})
    elif family == "mistral":
        cfg["sliding_window"] = 8
    model = mod.Model(mod.ModelArgs.from_dict(cfg))
    model.eval()
    mx.eval(model.parameters())
    return Backend(model)


_LAYER_ROPE = {"full_attention", "sliding_attention"}


def legacy_rope(rope, family):
    """Translate Transformers 5 ``rope_parameters`` into the legacy fields MLX-LM 0.31.3 reads.

    Gemma3 nests one block per layer type: full attention gives ``rope_theta``/``rope_scaling``
    and the default-only sliding block gives ``rope_local_base_freq``. Other layouts fail closed.
    """
    if not isinstance(rope, dict):
        raise ValueError("rope_parameters must be an object")
    if family in _GEMMA and _LAYER_ROPE <= rope.keys():
        extra = {key: value for key, value in rope.items() if key not in _LAYER_ROPE}
        local = rope["sliding_attention"]
        if (extra not in ({}, {"rope_type": "default", "rope_theta": None}) or not isinstance(local, dict)
                or set(local) != {"rope_type", "rope_theta"} or local["rope_type"] != "default"):
            raise ValueError("unsupported Gemma3 per-layer RoPE layout")
        return {**legacy_rope(rope["full_attention"], None), "rope_local_base_freq": local["rope_theta"]}
    theta = rope.get("rope_theta")
    if type(theta) not in (int, float) or not theta > 0:
        raise ValueError("rope_parameters requires a flat object with a positive rope_theta")
    scaling = {key: value for key, value in rope.items() if key != "rope_theta"}
    return {"rope_theta": theta, "rope_scaling": None if scaling.get("rope_type") == "default" else scaling}


_TOKENIZER_CONFIG = {"trust_remote_code": False, "local_files_only": True,
                     "chat_template_type": False, "tool_parser_type": None}


def renders_chat_date(directory):
    """Whether the role's chat template prints its date_string, judged by rendering two different dates."""
    from pathlib import Path

    from mlx_lm.utils import load_tokenizer

    from .styles import apply_chat_template

    tokenizer = load_tokenizer(Path(directory), dict(_TOKENIZER_CONFIG))
    messages = [{"role": "system", "content": "probe"}, {"role": "user", "content": "probe"}]
    rendered = {apply_chat_template(tokenizer, messages, {"tokenize": False, "add_generation_prompt": True,
                                                          "enable_thinking": False, "date_string": date})
                for date in ("01 Jan 2000", "02 Feb 2001")}
    return len(rendered) > 1


def load_backend(directory, *, adapter_path=None, adapter_base_sha256=None, role=None, budget=None):
    from pathlib import Path

    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("model must be a pre-acquired local directory")
    config = builtin_model_config(directory)
    if adapter_path is not None:
        from .training.artifacts import attach_adapter, verify_adapter

        adapter = verify_adapter(adapter_path, base_sha256=adapter_base_sha256,
                                 role=role, budget=budget)
    from mlx_lm import load
    family = config["model_type"]
    text = config.get("text_config")
    overrides = None
    if family != "qwen3_5" and config.get("rope_parameters") is not None:
        overrides = legacy_rope(config["rope_parameters"], family)
    elif family == "gemma3" and isinstance(text, dict) and text.get("rope_parameters") is not None:
        overrides = {"text_config": {**text, **legacy_rope(text["rope_parameters"], family)}}
    tokenizer_config = dict(_TOKENIZER_CONFIG)
    if config["model_type"] == "mistral":
        from mlx_lm.utils import load_model, load_tokenizer
        from .mistral import classes

        model, effective = load_model(directory, model_config=overrides, get_model_classes=classes)
        tokenizer = load_tokenizer(directory, tokenizer_config, eos_token_ids=effective.get("eos_token_id"))
    else:
        model, tokenizer = load(directory, model_config=overrides, tokenizer_config=tokenizer_config)
    if adapter_path is not None:
        attach_adapter(model, adapter_path, adapter)
        model.eval()
        mx.eval(model.parameters())
    return Backend(model, tokenizer)
