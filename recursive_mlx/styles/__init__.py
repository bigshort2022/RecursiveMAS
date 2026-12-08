"""Experimental batch-one, greedy stage primitives. No model loading or capability admission."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, Literal, TypeVar
from time import monotonic

from recursive_mas.contracts import AFFINE_KV, CACHE_POLICIES, Budget

if TYPE_CHECKING:
    import mlx.core as mx

    from ..backend import Backend
    from ..links import InnerLink, OuterLink


Array = TypeVar("Array")


class UnsupportedStyleError(NotImplementedError):
    """This experimental seam cannot execute the requested profile or operation."""


@dataclass(frozen=True)
class Stage:
    role: str
    round: int  # one-based
    phase: Literal["latent", "feedback", "decode"]


@dataclass(frozen=True)
class Prompt(Generic[Array]):
    system: str
    user: str
    slots: tuple[tuple[str, Array], ...] = ()
    assistant_prefix: str = ""


@dataclass(frozen=True)
class Decoded:
    """Emitted tokens (including EOS); replayed results are present only in text."""

    token_ids: tuple[int, ...]
    text: str
    stopped_on_tool: bool = False  # decode-chunk stop, not evidence that a request was parsed
    finished: bool = False  # the chunk holds a tokenizer or generation_config EOS id


@dataclass(frozen=True)
class StyleNumerics(Generic[Array]):
    """All callbacks are worker-local. Each latent/decode call starts a fresh stage.

    ``latent`` exports inner-aligned states; ``map_latent`` exports an edge's
    float32 tensor. ``embed`` casts slot tensors to the *recipient's* embedding
    dtype. ``decode`` returns unstripped text and all emitted token IDs. Its last
    argument requests the reference tool-tag stop, never execution of a tool.
    The returned chunk marks that stop even when its text contains no complete call.
    """

    embed: Callable[[Stage, Prompt[Array], Budget], Array]
    latent: Callable[[Stage, Array, Budget], Array]
    map_latent: Callable[[Stage, str, Array], Array]
    decode: Callable[[Stage, Array, int, Budget, bool], Decoded]


def _start(
    question: str, mas_task: str, markers: tuple[str, ...], budget: Budget,
    numerics: StyleNumerics[Array] | None,
) -> StyleNumerics[Array]:
    if mas_task not in ("math", "choice"):
        raise UnsupportedStyleError("experimental style inference supports only math and choice tasks")
    if any(marker in question for marker in markers):
        raise ValueError("question contains a reserved latent-slot marker")
    if numerics is None:
        raise UnsupportedStyleError("style requires explicitly bound numerical callbacks")
    budget.check()
    return numerics


def _edge(
    ops: StyleNumerics[Array], stage: Stage, prompt: Prompt[Array], edge: str, budget: Budget,
) -> Array:
    budget.check()
    own = ops.latent(stage, ops.embed(stage, prompt, budget), budget)
    return ops.map_latent(stage, edge, own)


def _decode(
    ops: StyleNumerics[Array], stage: Stage, embeds: Array, max_tokens: int, budget: Budget,
    *, stop_on_tool: bool = False,
) -> Decoded:
    budget.check()
    output = ops.decode(stage, embeds, max_tokens, budget, stop_on_tool)
    if not 1 <= len(output.token_ids) <= max_tokens:
        raise ValueError("style decoder did not emit within its token budget")
    budget.check()
    return output


def apply_chat_template(tokenizer, messages, options, *, strip_merged=False):
    """Render a system/user[/assistant] chat like the reference.

    Templates without enable_thinking are retried without it. A template that rejects a
    system turn receives it merged into the user turn; reference training strips that
    merged text while reference inference does not.
    """
    options = dict(options)

    def apply(messages):
        try:
            return tokenizer.apply_chat_template(messages, **options)
        except TypeError as exc:
            if "enable_thinking" not in str(exc):
                raise
            options.pop("enable_thinking")
            return tokenizer.apply_chat_template(messages, **options)

    try:
        return apply(messages)
    except Exception as exc:
        if "Conversation roles must alternate" not in str(exc):
            raise
        system, user, *rest = messages
        merged = system["content"] + "\n\n" + user["content"]
        return apply([{"role": "user", "content": merged.strip() if strip_merged else merged}, *rest])


def _render(tokenizer, prompt, date):
    messages = [{"role": "system", "content": prompt.system}, {"role": "user", "content": prompt.user}]
    options = dict(tokenize=not prompt.slots, add_generation_prompt=True, enable_thinking=False)
    if date is not None:
        options["date_string"] = date
    return apply_chat_template(tokenizer, messages, options)


def _prompt_ids(tokenizer, prompt, date):
    rendered = _render(tokenizer, prompt, date)
    if not prompt.slots:
        if isinstance(rendered, Mapping):
            rendered = rendered.get("input_ids")
        return [_token_ids(rendered)]

    if not isinstance(rendered, str):
        raise ValueError("chat template must render text for embedding slots")
    segments = []
    cursor = 0
    for marker, _ in prompt.slots:
        pos = rendered.find(marker, cursor)
        if pos < 0 or rendered.count(marker) != 1:
            raise ValueError("chat template must preserve latent slots exactly once and in order")
        segments.append(rendered[cursor:pos])
        cursor = pos + len(marker)
    segments.append(rendered[cursor:])
    return [
        _token_ids(tokenizer.encode(segment, add_special_tokens=False)) if segment else []
        for segment in segments
    ]


def _token_ids(ids):
    if not isinstance(ids, list) or not all(type(token) is int and token >= 0 for token in ids):
        raise ValueError("unsupported style tokenizer token result")
    return ids


def native_numerics(
    roles: Mapping[str, Backend], inner: Mapping[str, InnerLink], outer: Mapping[str, OuterLink],
    *, cache: str = "uncached",
    chunk_size: int | None = None, chat_date: str | None = None,
    observe: Callable[[Stage, dict[str, int]], None] | None = None,
    compile_selection: bool = False,
) -> StyleNumerics[mx.array]:
    """Bind prepared adapters inside an admitted worker; this does not qualify a family.

    Roles use the released loader names (e.g. ``expert``); outer links use the
    released edge names (e.g. ``outer_el``). Input arrays are batch-one [1, S, H].
    """
    import mlx.core as mx

    from ..engine import _compiled_select_token, _eos_token_id, _greedy, _select_token, latent_rollout
    from ..links import apply_link
    from .deliberation import _stop_at_tool_tag

    if cache not in CACHE_POLICIES:
        raise ValueError("unsupported stage cache policy")
    kv_bits = AFFINE_KV.get(cache)
    cache_latent = kv_bits is not None or cache in ("latent", "ordinary")
    cache_decode = kv_bits is not None or cache in ("decode", "ordinary")
    select_token = _compiled_select_token if compile_selection else _select_token

    def embed(stage, prompt, budget):
        model = roles[stage.role]
        tokenizer = model.tokenizer
        if tokenizer is None:
            raise UnsupportedStyleError("style requires a role tokenizer")
        segments = _prompt_ids(tokenizer, prompt, chat_date)
        # The reference encodes the transcript separately from the rendered prompt suffix.
        if prompt.assistant_prefix:
            segments.append(_token_ids(tokenizer.encode(prompt.assistant_prefix, add_special_tokens=False)))
        slots = tuple(value for _, value in prompt.slots)
        for value in slots:
            if value.ndim != 3 or value.shape[0] != 1 or value.shape[2] != model.width:
                raise ValueError("style latent slot must match the recipient's batch and hidden width")
        budget.check(sum(map(len, segments)) + sum(value.shape[1] for value in slots))
        text_parts = [model.embed(ids) if ids else None for ids in segments]
        first = next((part for part in text_parts if part is not None), None)
        if first is None:
            raise ValueError("style prompt contains no text tokens")
        if not slots and len(text_parts) == 1:
            return first
        parts = []
        for part, value in zip(text_parts, slots):
            if part is not None:
                parts.append(part)
            if value.dtype != first.dtype:
                value = value.astype(first.dtype)
                if not mx.all(mx.isfinite(value)).item():
                    raise ValueError("non-finite latent slot after recipient dtype conversion")
            parts.append(value)
        parts.extend(part for part in text_parts[len(slots):] if part is not None)
        return mx.concatenate(parts, axis=1)

    def latent(stage, embeds, budget):
        started = monotonic()
        adapter = inner[stage.role]
        reporter = (lambda row: observe(stage, {**row, "elapsed_s": monotonic() - started,
                                                "latent_steps": budget.limits.latent_steps})) if observe is not None else None
        raw = latent_rollout(
            roles[stage.role], adapter, embeds, budget.limits.latent_steps, budget,
            cached=cache_latent, chunk_size=chunk_size, observe=reporter,
            kv_bits=kv_bits,
        )
        return apply_link(adapter, raw, embeds.dtype)

    def map_latent(stage, edge, own):
        return apply_link(outer[edge], own, mx.float32)

    def decode(stage, embeds, max_tokens, budget, stop_on_tool):
        model = roles[stage.role]
        budget.check(embeds.shape[1] + max_tokens - 1)
        eos = _eos_token_id(model.tokenizer)
        started = monotonic()
        counts = {}
        reporter = counts.update if observe is not None else None
        if stop_on_tool:
            tokens, stopped_on_tool = _stop_at_tool_tag(
                model, embeds, max_tokens, eos, budget,
                cached=cache_decode, chunk_size=chunk_size, observe=reporter,
                kv_bits=kv_bits, select_token=select_token,
            )
        else:
            tokens = _greedy(
                model, embeds, max_tokens, eos, budget,
                cached=cache_decode, chunk_size=chunk_size, observe=reporter,
                kv_bits=kv_bits, select_token=select_token,
            )
            stopped_on_tool = False
        if observe is not None:
            observe(stage, {**counts, "elapsed_s": monotonic() - started, "output_tokens": len(tokens)})
        text = model.tokenizer.decode(tokens, skip_special_tokens=True)
        finish = {eos, *(getattr(model.tokenizer, "eos_token_ids", None) or ())}
        return Decoded(tuple(tokens), text, stopped_on_tool, not finish.isdisjoint(tokens))

    return StyleNumerics(embed, latent, map_latent, decode)
