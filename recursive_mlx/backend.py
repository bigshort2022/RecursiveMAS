"""Qualified API seams for unquantized MLX-LM Qwen3/Qwen2/Llama decoders."""

import inspect
from dataclasses import dataclass
import mlx.core as mx

from recursive_mas.artifacts import BUILTIN_FAMILIES, builtin_model_config


@dataclass
class StageCache:
    owner: "Backend"
    layers: tuple
    offset: int = 0
    failed: bool = False

    @property
    def nbytes(self):
        return sum(layer.nbytes for layer in self.layers)


class Backend:
    def __init__(self, model, tokenizer=None):
        if model.model_type not in BUILTIN_FAMILIES:
            raise ValueError("unsupported model family")
        if "input_embeddings" not in inspect.signature(model.model.__call__).parameters:
            raise ValueError("MLX-LM version lacks embedding input support")
        self.model, self.tokenizer = model, tokenizer
        self.width = model.args.hidden_size

    def embed(self, token_ids):
        return self.model.model.embed_tokens(mx.array([token_ids], dtype=mx.int32))

    def _hidden(self, embeds, cache):
        if embeds.ndim != 3 or embeds.shape[0] != 1 or embeds.shape[-1] != self.width:
            raise ValueError("only batch one with matching hidden width is supported")
        if embeds.shape[1] == 0:
            raise ValueError("empty decoder input")
        dummy = mx.zeros(embeds.shape[:2], dtype=mx.int32)
        return self.model.model(dummy, cache=cache, input_embeddings=embeds)

    def hidden(self, embeds):
        return self._hidden(embeds, None)

    def new_cache(self):
        from mlx_lm.models.cache import KVCache, make_prompt_cache

        layers = tuple(make_prompt_cache(self.model))
        if len(layers) != len(self.model.layers) or not layers or any(
            type(layer) is not KVCache for layer in layers
        ):
            raise ValueError("model does not support exact ordinary KV for every layer")
        return StageCache(self, layers)

    def _validate_cache(self, cache, expected_offset):
        if not isinstance(cache, StageCache) or cache.owner is not self:
            raise ValueError("invalid stage cache owner")
        if cache.failed or cache.offset != expected_offset or len(cache.layers) != len(self.model.layers):
            raise ValueError("invalid stage cache state")
        if not all(layer.offset == expected_offset for layer in cache.layers):
            raise ValueError("stage cache layer offset mismatch")

    def _consume(self, embeds, cache, budget):
        end = cache.offset + embeds.shape[1]
        budget.check(end)
        try:
            last = self._hidden(embeds, cache.layers)[:, -1:, :]
            if any(layer.offset != end for layer in cache.layers):
                raise ValueError("model did not consume the expected positions")
        except Exception:
            cache.failed = True
            raise
        cache.offset = end
        return last

    def prefill_embeddings(self, embeds, *, cache, chunk_size, budget):
        self._validate_cache(cache, 0)
        if embeds.ndim != 3 or not embeds.shape[1]:
            raise ValueError("empty or invalid prefill input")
        length = embeds.shape[1]
        if chunk_size is None:
            chunk_size = length
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("prefill chunk size must be positive")
        budget.check(length)
        for start in range(0, length, chunk_size):
            stop = start + chunk_size
            piece = embeds if chunk_size >= length else embeds[:, start:stop, :]
            last = self._consume(piece, cache, budget)
            if stop < length:
                # Bound lazy graph growth between chunks (the final chunk is
                # evaluated by the consumer together with selections/checks).
                mx.eval(last, *(item for layer in cache.layers for item in layer.state))
        return last

    def append_embeddings(self, embeds, *, cache, expected_offset, budget):
        self._validate_cache(cache, expected_offset)
        if not expected_offset or embeds.ndim != 3 or embeds.shape[1] != 1:
            raise ValueError("append requires a prefetched stage and exactly one position")
        return self._consume(embeds, cache, budget)

    def logits(self, hidden):
        if self.model.args.tie_word_embeddings:
            return self.model.model.embed_tokens.as_linear(hidden)
        return self.model.lm_head(hidden)


def tiny_backend(family="qwen3", hidden_size=8):
    from importlib import import_module

    if family not in BUILTIN_FAMILIES:
        raise ValueError("unsupported tiny family")
    mod = import_module("mlx_lm.models." + family)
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
    model = mod.Model(mod.ModelArgs.from_dict(cfg))
    model.eval()
    mx.eval(model.parameters())
    return Backend(model)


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
    rope = config.get("rope_parameters")
    overrides = None
    if rope is not None:
        # Transformers 5 nests these fields; MLX-LM 0.31.3 reads the legacy names.
        if not isinstance(rope, dict) or "rope_theta" not in rope:
            raise ValueError("rope_parameters requires a flat object with rope_theta")
        scaling = {key: value for key, value in rope.items() if key != "rope_theta"}
        overrides = {
            "rope_theta": rope["rope_theta"],
            "rope_scaling": None if scaling.get("rope_type") == "default" else scaling,
        }
    model, tokenizer = load(
        directory,
        model_config=overrides,
        tokenizer_config={"trust_remote_code": False, "local_files_only": True,
                          "chat_template_type": False, "tool_parser_type": None},
    )
    if adapter_path is not None:
        attach_adapter(model, adapter_path, adapter)
        model.eval()
        mx.eval(model.parameters())
    return Backend(model, tokenizer)
