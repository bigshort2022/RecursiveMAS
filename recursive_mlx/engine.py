"""Batch-one sequential RecursiveMAS with stage-local native latent exchange."""

import time
import mlx.core as mx

from recursive_mas.answers import ANSWER_RETRY_MAX_NEW_TOKENS, extract_boxed_answer

from recursive_mas.prompts import native_prompt

from recursive_mas.contracts import Budget, Limits
from .links import InnerLink, OuterLink, apply_link

# Reference run.py always passes --ans; non-code retry generates 16 tokens after this suffix.
ANSWER_RETRY_SUFFIX = "Final Answer: \\boxed{"


class _Stage:
    def __init__(self, backend, budget, cached, chunk_size):
        self.backend, self.budget, self.chunk_size = backend, budget, chunk_size
        self.cache = backend.new_cache() if cached else None
        self.prefix = None
        self.consumed = self.positions = 0

    def hidden(self, supplied):
        length = supplied.shape[1]
        self.budget.check(self.consumed + length)
        if self.cache is None:
            prefix = supplied if self.prefix is None else mx.concatenate([self.prefix, supplied], axis=1)
            hidden = self.backend.hidden(prefix)[:, -1:, :]
            self.prefix = prefix
            self.positions += prefix.shape[1]
        elif self.consumed == 0:
            hidden = self.backend.prefill_embeddings(
                supplied, cache=self.cache, chunk_size=self.chunk_size, budget=self.budget
            )
            self.positions += length
        else:
            hidden = self.backend.append_embeddings(
                supplied, cache=self.cache, expected_offset=self.consumed, budget=self.budget
            )
            self.positions += length
        self.consumed += length
        return hidden

    def observation(self):
        return {
            "consumed_positions": self.consumed,
            "decoder_positions": self.positions,
            "cache_bytes": self.cache.nbytes if self.cache is not None else 0,
        }


def latent_rollout(backend, inner, embeds, steps, budget, *, cached=False, chunk_size=None, observe=None):
    if type(steps) is not int or steps < 1:
        raise ValueError("latent steps must be positive")
    budget.check(embeds.shape[1] + steps)
    stage = _Stage(backend, budget, cached, chunk_size)
    states = []
    pending = embeds
    for _ in range(steps):
        last = stage.hidden(pending)
        if not mx.all(mx.isfinite(last)).item():
            raise ValueError("non-finite decoder state")
        states.append(last)
        # Preserve the final link's finite check without consuming its embedding.
        pending = apply_link(inner, last, embeds.dtype)
    if observe is not None:
        observe(stage.observation())
    return mx.concatenate(states, axis=1)


def prompt_embeds(backend, role, question, incoming, chat_date=None):
    segments = native_prompt(
        backend.tokenizer, role, question, has_latent=incoming is not None, date=chat_date
    )
    left = backend.embed(segments.prefix)
    if segments.suffix is None:
        return left
    right = backend.embed(segments.suffix)
    return mx.concatenate([left, incoming.astype(left.dtype), right], axis=1)


def _eos_token_id(tokenizer):
    """The single stop id the reference passes to HF generate (eos_token_id=tokenizer.eos_token_id).

    Not mlx_lm's ``eos_token_ids`` set, which also holds generation_config ids the reference
    never stops on. TokenizerWrapper forwards ``eos_token_id`` to the wrapped HF tokenizer.
    """
    if tokenizer is None:
        return None  # tokenizer-less synthetic backends decode to max_tokens
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError(
            "solver tokenizer has no eos_token_id; refusing to decode without a stop id"
        )
    if type(eos) is not int:
        raise ValueError("solver tokenizer eos_token_id must be a single integer id")
    return eos


def _select_token(logits):
    return mx.all(mx.isfinite(logits)), mx.argmax(logits)


_compiled_select_token = mx.compile(_select_token)


def _greedy(backend, embeds, max_new_tokens, eos, budget, *, cached=False, chunk_size=None,
            observe=None, select_token=_select_token, token_event=None):
    """Keep EOS in the result, but never append the last emitted token."""
    stage = _Stage(backend, budget, cached, chunk_size)
    tokens = []
    pending = embeds
    for index in range(max_new_tokens):
        logits = backend.logits(stage.hidden(pending))[0, -1]
        finite, selected = select_token(logits)
        mx.eval(finite, selected)
        if not finite.item():
            raise ValueError("non-finite solver logits")
        token = int(selected.item())
        tokens.append(token)
        if token_event is not None:
            token_event(index, token)
        if token == eos or index + 1 == max_new_tokens:
            break
        budget.check(stage.consumed + 1)
        pending = backend.embed([token])
    if observe is not None:
        observe(stage.observation())
    return tokens


def _needs_answer_retry(text):
    return extract_boxed_answer(text) is None


def _answer_retry(backend, output, eos, budget, **decoder_options):
    """Mirror of reference ``run_answer_retry_stage`` for math (``--ans``, 16 new tokens).

    Plain solver language model: no chat template, latents, or links.
    """
    prompt = f"{output.rstrip()}\n{ANSWER_RETRY_SUFFIX}"
    # HF ``tokenizer(prompt)`` default: add_special_tokens=True; encode() has the same default.
    ids = backend.tokenizer.encode(prompt)
    if not ids:
        raise ValueError("answer-retry prompt tokenized to nothing")
    budget.check(len(ids) + ANSWER_RETRY_MAX_NEW_TOKENS)
    tokens = _greedy(
        backend, backend.embed(ids), ANSWER_RETRY_MAX_NEW_TOKENS, eos, budget,
        **decoder_options,
    )
    return prompt + backend.tokenizer.decode(tokens, skip_special_tokens=True), tokens


def run_sequential(
    roles,
    inner,
    outer,
    question,
    budget,
    emit=lambda event: None,
    build_prompt=prompt_embeds,
    *,
    cache="uncached",
    compile_selection=False,
    chunk_size=None,
    stream_tokens=False,
):
    """Greedy-only reference path. All latent tensors stay within this worker."""
    started, stages = time.monotonic(), []
    feedback = None
    if cache not in ("uncached", "latent", "decode", "ordinary"):
        raise ValueError("unsupported stage cache policy")
    cache_latents = cache in ("latent", "ordinary")
    cache_decode = cache in ("decode", "ordinary")
    select_token = _compiled_select_token if compile_selection else _select_token

    def observe_tokens(stage):
        if not stream_tokens:
            return None
        return lambda index, token: emit({
            "type": "token", "stage": stage, "index": index, "token_id": token,
        })

    def stage(role, incoming, edge, label):
        t = time.monotonic()
        backend = roles[role]
        embeds = build_prompt(backend, role, question, incoming)
        consumption = {}
        raw = latent_rollout(
            backend, inner[role], embeds, budget.limits.latent_steps, budget,
            cached=cache_latents, chunk_size=chunk_size, observe=consumption.update,
        )
        own = apply_link(inner[role], raw, embeds.dtype)
        # Reference solver feedback stores float32, other edges preserve source embedding dtype.
        dtype = mx.float32 if label == "solver_feedback" else embeds.dtype
        mapped = apply_link(outer[edge], own, dtype)
        mx.eval(mapped)
        event = {
            "type": "stage_completed",
            "role": label,
            "round": round_index + 1,
            "latent_steps": budget.limits.latent_steps,
            "elapsed_s": time.monotonic() - t,
            **consumption,
        }
        stages.append(event)
        emit(event)
        return mapped

    for round_index in range(budget.limits.rounds):
        plan = stage("planner", feedback, "outer_12", "planner")
        refined = stage("critic", plan, "outer_23", "critic")
        if round_index + 1 < budget.limits.rounds:
            feedback = stage("solver", refined, "outer_31", "solver_feedback")
    backend = roles["solver"]
    embeds = build_prompt(backend, "solver", question, refined)
    budget.check(embeds.shape[1] + budget.limits.max_tokens)
    eos = _eos_token_id(backend.tokenizer)
    t = time.monotonic()
    consumption = {}
    tokens = _greedy(
        backend, embeds, budget.limits.max_tokens, eos, budget, cached=cache_decode,
        chunk_size=chunk_size, observe=consumption.update,
        select_token=select_token,
        token_event=observe_tokens("solver"),
    )
    budget.check()
    text = None
    if backend.tokenizer is not None:
        # Reference solver output: batch_decode(skip_special_tokens=True), then strip().
        text = backend.tokenizer.decode(tokens, skip_special_tokens=True).strip()
    retry = text is not None and _needs_answer_retry(text)
    event = {
        "type": "stage_completed",
        "role": "solver",
        "round": budget.limits.rounds,
        "output_tokens": len(tokens),
        "answer_retry": retry,
        "elapsed_s": time.monotonic() - t,
        **consumption,
    }
    stages.append(event)
    emit(event)
    retry_tokens = []
    if retry:
        t = time.monotonic()
        consumption = {}
        text, retry_tokens = _answer_retry(
            backend, text, eos, budget, cached=cache_decode, chunk_size=chunk_size,
            observe=consumption.update,
            select_token=select_token,
            token_event=observe_tokens("solver_answer_retry"),
        )
        budget.check()
        event = {
            "type": "stage_completed",
            "role": "solver_answer_retry",
            "round": budget.limits.rounds,
            "output_tokens": len(retry_tokens),
            "elapsed_s": time.monotonic() - t,
            **consumption,
        }
        stages.append(event)
        emit(event)
    return {
        "backend": "mlx",
        "cache_policy": cache,
        "compiled_selection": compile_selection,
        "rounds": budget.limits.rounds,
        "token_ids": tokens,
        "text": text,
        "answer_retry": retry,
        "retry_token_ids": retry_tokens,
        "stages": stages,
        "elapsed_s": time.monotonic() - started,
    }


def smoke(*, budget=None, emit=lambda _: None, cache="uncached", compile_selection=False,
          chunk_size=None, stream_tokens=False):
    """Tiny random MLX-LM models: proves execution plumbing, never answer quality."""
    from .backend import tiny_backend

    if budget is None:
        budget = Budget(Limits(rounds=2, latent_steps=2, max_tokens=3, max_context=64))
    budget.check()

    mx.random.seed(7)
    roles = {
        r: tiny_backend(f, 8)
        for r, f in (("planner", "qwen3"), ("critic", "llama"), ("solver", "qwen2"))
    }
    inner = {r: InnerLink(8) for r in roles}
    outer = {e: OuterLink(8, 8) for e in ("outer_12", "outer_23", "outer_31")}

    def synthetic_prompt(backend, role, question, incoming):
        prefix, suffix = backend.embed([1, 2]), backend.embed([3])
        return (
            mx.concatenate([prefix, incoming.astype(prefix.dtype), suffix], axis=1)
            if incoming is not None
            else prefix
        )

    result = run_sequential(
        roles,
        inner,
        outer,
        "synthetic",
        budget,
        emit=emit,
        build_prompt=synthetic_prompt,
        cache=cache,
        compile_selection=compile_selection,
        chunk_size=chunk_size,
        stream_tokens=stream_tokens,
    )
    result["qualification"] = "synthetic_only"
    result["peak_mlx_bytes"] = mx.get_peak_memory()
    return result
