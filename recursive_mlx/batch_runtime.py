"""Bounded synchronized batches for the ordinary sequential-light cache profile."""
import time

import mlx.core as mx

from .batching import BatchStage, greedy_batch
from recursive_mas.answers import ANSWER_RETRY_SUFFIXES, needs_answer_retry

from .engine import _answer_retry, _eos_token_id, prompt_embeds
from .links import apply_link


def run_batch(roles, inner, outer, questions, budget, *, chat_date, chunk_size, emit, task,
              choice_prompt='standard'):
    if task not in ANSWER_RETRY_SUFFIXES:
        raise ValueError('unsupported sequential task')
    started = time.monotonic()
    rows = len(questions)
    stages = [[] for _ in questions]
    nothing = (None,) * rows

    def prompts(role, incoming):
        backend = roles[role]
        return [prompt_embeds(backend, role, q, slot, chat_date=chat_date, choice_prompt=choice_prompt)
                for q, slot in zip(questions, incoming, strict=True)]

    def record(label, number, observations, start, lanes=None, **metadata):
        for lane, work in enumerate(observations['rows']):
            event = {'type': 'stage_completed', 'role': label, 'round': number,
                     'elapsed_s': time.monotonic() - start,
                     # Shared physical cache is charged once per stage, not once per row.
                     'cache_bytes': observations['cache_bytes'] if lane == 0 else 0,
                     'prefix_hit': False, 'kv_bits': None,
                     'batch_lane': lane, **work, **metadata, **(lanes[lane] if lanes else {})}
            stages[lane].append(event)
            emit(lane, event)

    def latent(role, incoming, link_name, label, number):
        start = time.monotonic()
        inputs = prompts(role, incoming)
        count = budget.limits.latent_steps
        budget.check(max(x.shape[1] for x in inputs) + count - 1)
        stage = BatchStage(roles[role], budget, chunk_size=chunk_size)
        hidden = stage.prefill(inputs)
        states = []
        for step in range(count):
            if not mx.all(mx.isfinite(hidden)).item():
                raise ValueError('non-finite batched decoder state')
            states.append(hidden)
            pending = apply_link(inner[role], hidden, inputs[0].dtype)
            if step + 1 < count:
                hidden = stage.append(pending)
        own = apply_link(inner[role], mx.concatenate(states, axis=1), inputs[0].dtype)
        mapped = apply_link(outer[link_name], own,
                            mx.float32 if label == 'solver_feedback' else inputs[0].dtype)
        record(label, number, stage.observation(), start, latent_steps=count)
        return [mapped[i:i+1] for i in range(rows)]

    feedback = nothing
    for number in range(1, budget.limits.rounds + 1):
        plans = latent('planner', feedback, 'outer_12', 'planner', number)
        refined = latent('critic', plans, 'outer_23', 'critic', number)
        if number < budget.limits.rounds:
            feedback = latent('solver', refined, 'outer_31', 'solver_feedback', number)
    backend = roles['solver']
    eos = _eos_token_id(backend.tokenizer)
    start = time.monotonic()
    decoded = {}
    tokens = greedy_batch(backend, prompts('solver', refined), budget.limits.max_tokens, eos, budget,
                          chunk_size=chunk_size, observe=decoded.update)
    texts = [backend.tokenizer.decode(ids, skip_special_tokens=True).strip() for ids in tokens]
    retries = [needs_answer_retry(text, task) for text in texts]
    record('solver', number, decoded, start,
           lanes=[{'output_tokens': len(ids), 'answer_retry': retry} for ids, retry in zip(tokens, retries)])
    results = []
    for lane, (ids, text, retry) in enumerate(zip(tokens, texts, retries)):
        budget.check()
        retry_tokens = []
        if retry:
            before = time.monotonic()
            stats = {}
            # Retry is a new stage with its own 16-token reference bound. It does
            # not advance the finished rows of the first batched decode.
            text, retry_tokens = _answer_retry(backend, text, eos, budget, task=task, cached=True,
                                               chunk_size=chunk_size, observe=stats.update)
            event = {'type': 'stage_completed', 'role': 'solver_answer_retry',
                     'round': number, 'output_tokens': len(retry_tokens),
                     'elapsed_s': time.monotonic() - before, **stats}
            stages[lane].append(event)
            emit(lane, event)
        results.append({'backend': 'mlx', 'cache_policy': 'ordinary', 'rounds': number,
                        'batch_size': rows, 'prefill_chunk_size': chunk_size,
                        'compiled_selection': False, 'solver_only': False, 'token_ids': ids,
                        'retry_token_ids': retry_tokens, 'answer_retry': retry, 'text': text,
                        'stages': stages[lane], 'elapsed_s': time.monotonic() - started})
    return results
