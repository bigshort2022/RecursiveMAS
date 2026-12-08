"""Batch-one sequential RecursiveMAS with stage-local native latent exchange."""

import time
import mlx.core as mx

from recursive_mas.answers import ANSWER_RETRY_MAX_NEW_TOKENS, ANSWER_RETRY_SUFFIXES, needs_answer_retry

from recursive_mas.prompts import native_prompt, render_native_chat

from recursive_mas.contracts import AFFINE_KV, CACHE_POLICIES, Budget, Limits
from .links import InnerLink, OuterLink, apply_link
from .prefix_cache import TextPrefill, TextPrefixKey
from .telemetry import note_python_trace, wall


class _Stage:
    def __init__(self, backend, budget, cached, chunk_size, *, kv_bits=None):
        self.backend, self.budget, self.chunk_size = backend, budget, chunk_size
        self.cached, self.kv_bits = cached, kv_bits
        self.cache = self.prefix = None
        self.prefix_hit = False
        self.consumed = self.positions = 0

    def hidden(self, supplied):
        length = supplied.shape[1]
        self.budget.check(self.consumed + length)
        if isinstance(supplied, TextPrefill):
            if self.consumed or not self.cached or self.kv_bits is not None:
                raise ValueError("prefix reuse requires a fresh ordinary cached stage")
            self.cache, hidden, self.prefix_hit, rebuilt = supplied.start(
                self.backend, self.budget, self.chunk_size,
            )
            self.positions += rebuilt
        elif not self.cached:
            prefix = supplied if self.prefix is None else mx.concatenate([self.prefix, supplied], axis=1)
            with wall(self.budget, "uncached_decoder_graph_wall"):
                hidden = self.backend.hidden(prefix)[:, -1:, :]
            self.prefix = prefix
            self.positions += prefix.shape[1]
        elif self.consumed == 0:
            self.cache = (self.backend.new_cache() if self.kv_bits is None
                          else self.backend.new_cache(kv_bits=self.kv_bits))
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
            "prefix_hit": self.prefix_hit,
            "prefill_chunks": self.cache.prefill_chunks if self.cache is not None else 0,
            "kv_bits": getattr(self.cache.layers[0], "bits", None) if self.cache is not None else None,
            "cache_bytes": self.cache.nbytes if self.cache is not None else 0,
        }


def latent_rollout(backend, inner, embeds, steps, budget, *, cached=False, chunk_size=None, observe=None,
                   kv_bits=None):
    if type(steps) is not int or steps < 1:
        raise ValueError("latent steps must be positive")
    budget.check(embeds.shape[1] + steps - 1)
    stage = _Stage(backend, budget, cached, chunk_size, kv_bits=kv_bits)
    states = []
    pending = embeds
    for _ in range(steps):
        last = stage.hidden(pending)
        with wall(budget, "latent_wait_wall"):
            finite = mx.all(mx.isfinite(last)).item()
        if not finite:
            raise ValueError("non-finite decoder state")
        states.append(last)
        # Preserve the final link's finite check without consuming its embedding.
        with wall(budget, "inner_link_synchronized_wall"):
            pending = apply_link(inner, last, embeds.dtype)
    if observe is not None:
        observe(stage.observation())
    return mx.concatenate(states, axis=1)


def prompt_embeds(backend, role, question, incoming, chat_date=None, choice_prompt="standard"):
    segments = native_prompt(
        backend.tokenizer, role, question, has_latent=incoming is not None, date=chat_date,
        choice_prompt=choice_prompt,
    )
    left = backend.embed(segments.prefix)
    if segments.suffix is None:
        return left
    right = backend.embed(segments.suffix)
    return mx.concatenate([left, incoming.astype(left.dtype), right], axis=1)


def prompt_prefill(backend, role, question, incoming, *, date, pool, model_identity, prompt_identity,
                   choice_prompt="standard"):
    segments = native_prompt(
        backend.tokenizer, role, question, has_latent=incoming is not None, date=date,
        choice_prompt=choice_prompt,
    )
    if not segments.prefix:
        return prompt_embeds(backend, role, question, incoming, chat_date=date, choice_prompt=choice_prompt)
    dtype = backend.embedding_dtype
    key = TextPrefixKey(
        model_identity, role, prompt_identity, range(len(segments.prefix)),
        dtype, "text-before-latent", tuple(segments.prefix),
    )
    tail = None
    if segments.suffix is not None:
        right = backend.embed(segments.suffix)
        tail = mx.concatenate([incoming.astype(dtype), right], axis=1)
    return TextPrefill(pool, key, tail, backend.width)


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


@mx.compile
def _compiled_select_token(logits):
    note_python_trace()
    return _select_token(logits)


def select_greedy(logits, selector, budget):
    trace = getattr(budget, "trace", None)
    if trace is None:
        finite, selected = selector(logits)
        mx.eval(finite, selected)
    else:
        (finite, selected), signature, started = trace.select(
            selector, logits, compiled=selector is _compiled_select_token,
        )
        with trace.time("selection_wait_wall"):
            mx.eval(finite, selected)
        trace.observe_selection_wait(signature, started)
    if not finite.item():
        raise ValueError("non-finite solver logits")
    return int(selected.item())


def _greedy(backend, embeds, max_new_tokens, eos, budget, *, cached=False, chunk_size=None,
            observe=None, select_token=_select_token, token_event=None, kv_bits=None):
    """Keep EOS in the result, but never append the last emitted token."""
    stage = _Stage(backend, budget, cached, chunk_size, kv_bits=kv_bits)
    tokens = []
    pending = embeds
    for index in range(max_new_tokens):
        hidden = stage.hidden(pending)
        with wall(budget, "logits_graph_wall"):
            logits = backend.logits(hidden)[0, -1]
        token = select_greedy(logits, select_token, budget)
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


def _answer_retry(backend, output, eos, budget, *, task, **decoder_options):
    """Mirror of reference ``run_answer_retry_stage`` for math/choice (``--ans``, 16 new tokens).

    Plain solver language model: no chat template, latents, or links.
    """
    prompt = f"{output.rstrip()}\n{ANSWER_RETRY_SUFFIXES[task]}"
    # HF ``tokenizer(prompt)`` default: add_special_tokens=True; encode() has the same default.
    with wall(budget, "prompt_tokenizer_wall"):
        ids = backend.tokenizer.encode(prompt)
    if not ids:
        raise ValueError("answer-retry prompt tokenized to nothing")
    budget.check(len(ids) + ANSWER_RETRY_MAX_NEW_TOKENS - 1)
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
    chat_date=None,
    solver_only=False,
    task="math",
):
    """Greedy-only reference path. All latent tensors stay within this worker."""
    started, stages = time.monotonic(), []
    feedback = None
    if cache not in CACHE_POLICIES:
        raise ValueError("unsupported stage cache policy")
    if task not in ANSWER_RETRY_SUFFIXES:
        raise ValueError("unsupported sequential task")
    kv_bits = AFFINE_KV.get(cache)
    cache_latents = kv_bits is not None or cache in ("latent", "ordinary")
    cache_decode = kv_bits is not None or cache in ("decode", "ordinary")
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
        with wall(budget, "prompt_pack_wall"):
            embeds = build_prompt(backend, role, question, incoming)
        consumption = {}
        raw = latent_rollout(
            backend, inner[role], embeds, budget.limits.latent_steps, budget,
            cached=cache_latents, chunk_size=chunk_size, observe=consumption.update,
            kv_bits=kv_bits,
        )
        with wall(budget, "link_transfer_synchronized_wall"):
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

    refined = None
    if not solver_only:
        for round_index in range(budget.limits.rounds):
            plan = stage("planner", feedback, "outer_12", "planner")
            refined = stage("critic", plan, "outer_23", "critic")
            if round_index + 1 < budget.limits.rounds:
                feedback = stage("solver", refined, "outer_31", "solver_feedback")
    backend = roles["solver"]
    with wall(budget, "prompt_pack_wall"):
        if solver_only:
            ids = render_native_chat(
                backend.tokenizer, question + "\nGive the final answer in \\boxed{...}.",
                tokenize=True, date=chat_date,
            )
            if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
                raise ValueError("single-solver control requires a nonempty tokenized prompt")
            embeds = backend.embed(ids)
        else:
            embeds = build_prompt(backend, "solver", question, refined)
    budget.check(embeds.shape[1] + budget.limits.max_tokens - 1)
    eos = _eos_token_id(backend.tokenizer)
    t = time.monotonic()
    consumption = {}
    tokens = _greedy(
        backend, embeds, budget.limits.max_tokens, eos, budget, cached=cache_decode,
        chunk_size=chunk_size, observe=consumption.update,
        select_token=select_token,
        token_event=observe_tokens("solver"),
        kv_bits=kv_bits,
    )
    budget.check()
    text = None
    if backend.tokenizer is not None:
        # Reference solver output: batch_decode(skip_special_tokens=True), then strip().
        text = backend.tokenizer.decode(tokens, skip_special_tokens=True).strip()
    retry = text is not None and needs_answer_retry(text, task)
    rounds = 0 if solver_only else budget.limits.rounds
    event = {
        "type": "stage_completed",
        "role": "solver",
        "round": rounds,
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
            backend, text, eos, budget, task=task, cached=cache_decode, chunk_size=chunk_size,
            observe=consumption.update,
            select_token=select_token,
            token_event=observe_tokens("solver_answer_retry"),
            kv_bits=kv_bits,
        )
        budget.check()
        event = {
            "type": "stage_completed",
            "role": "solver_answer_retry",
            "round": rounds,
            "output_tokens": len(retry_tokens),
            "elapsed_s": time.monotonic() - t,
            **consumption,
        }
        stages.append(event)
        emit(event)
    return {
        "backend": "mlx",
        "cache_policy": cache,
        "prefill_chunk_size": chunk_size,
        "compiled_selection": compile_selection,
        "solver_only": solver_only,
        "rounds": rounds,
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
    width = 128 if cache in AFFINE_KV else 8
    roles = {
        r: tiny_backend(f, width)
        for r, f in (("planner", "qwen3"), ("critic", "llama"), ("solver", "qwen2"))
    }
    inner = {r: InnerLink(width) for r in roles}
    outer = {e: OuterLink(width, width) for e in ("outer_12", "outer_23", "outer_31")}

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
