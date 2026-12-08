"""Deliberation numerics plus exact-match replay of frozen tool-result fixtures."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Literal

from recursive_mas.contracts import Budget
from recursive_mas.prompts import (
    DELIBERATION_FEEDBACK_SLOT,
    DELIBERATION_REFLECTOR_SLOT,
    build_deliberation_reflector_prompt,
    build_deliberation_reflector_prompt_with_feedback_slot,
    build_deliberation_toolcaller_prompt_with_slot,
    get_system_prompt,
)

from . import Array, Decoded, Prompt, Stage, StyleNumerics, UnsupportedStyleError, _decode, _edge, _start


_TOOL = re.compile(r"<(python|search)>\s*(.*?)\s*</\1>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_TOOL = re.compile(r"<(python|search)>(?!.*</\1>)", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class FrozenToolResult:
    """Pre-recorded data only, with the literal request and already bounded result text."""

    name: Literal["python", "search"]
    request: str
    result: str


def _stop_at_tool_tag(backend, embeds, max_new_tokens, eos, budget, *, cached, chunk_size, observe,
                      select_token, kv_bits=None):
    """Decode one chunk with a fresh stage and the reference's 16-token tag window.

    Mirrors the pinned reference rather than its evident intent: generating from embeddings,
    Transformers gives ToolTagStoppingCriteria only the generated ids, yet it slices them from
    the prompt length. Only a closing tag among generated tokens at or after that index stops
    the chunk early; otherwise decoding runs to EOS or the budget and every token is charged.
    """

    from ..engine import _Stage, select_greedy

    stage = _Stage(backend, budget, cached, chunk_size, kv_bits=kv_bits)
    start = embeds.shape[1]
    tokens = []
    stopped_on_tool = False
    pending = embeds
    for index in range(max_new_tokens):
        logits = backend.logits(stage.hidden(pending))[0, -1]
        token = select_greedy(logits, select_token, budget)
        tokens.append(token)
        if token == eos or index + 1 == max_new_tokens:
            break
        window = tokens[start:][-16:]
        tail = backend.tokenizer.decode(window, skip_special_tokens=False).lower() if window else ""
        if "</python>" in tail or "</search>" in tail:
            stopped_on_tool = True
            break
        budget.check(stage.consumed + 1)
        pending = backend.embed([token])
    if observe is not None:
        observe(stage.observation())
    return tokens, stopped_on_tool


def _replay(
    ops: StyleNumerics[Array], stage: Stage, prompt: Prompt[Array], budget: Budget,
    frozen_results: tuple[FrozenToolResult, ...], max_tool_rounds: int,
) -> Decoded:
    tokens = []
    assistant = ""
    cursor = consumed = 0
    while len(tokens) < budget.limits.max_tokens:
        budget.check()
        embeds = ops.embed(stage, replace(prompt, assistant_prefix=assistant), budget)
        chunk = _decode(ops, stage, embeds, budget.limits.max_tokens - len(tokens), budget,
                        stop_on_tool=True)
        tokens.extend(chunk.token_ids)
        assistant += chunk.text
        match = _TOOL.search(assistant, cursor)
        if match is None:
            if chunk.stopped_on_tool and not chunk.finished or _UNCLOSED_TOOL.search(assistant, cursor):
                continue
            break

        if consumed == max_tool_rounds:
            # This is the reference's terminal limit notice, not an executed tool result.
            assistant = (
                assistant[:match.end()] + f" <result> [tool limit reached after {max_tool_rounds} calls] </result>"
            )
            break
        if consumed == len(frozen_results):
            raise UnsupportedStyleError("no frozen result for the generated tool call; no live broker")
        fixture = frozen_results[consumed]
        if (match[1].lower(), match[2].strip()) != (fixture.name, fixture.request):
            raise UnsupportedStyleError("generated tool call does not match the next frozen result")
        consumed += 1
        result = fixture.result.replace("</result>", "< /result>")
        assistant = assistant[:match.end()] + f" <result> {result} </result>"
        cursor = len(assistant)

    if consumed != len(frozen_results):
        raise ValueError("unused frozen tool results")
    return Decoded(tuple(tokens), assistant.strip())


def run_deliberation(
    question: str, budget: Budget, *, numerics: StyleNumerics[Array] | None = None,
    mas_task: str = "math", frozen_results: tuple[FrozenToolResult, ...] | None = None,
    max_tool_rounds: int = 5,
) -> Decoded:
    """Run only an explicit fixture replay; ``None`` can never run live tools."""
    if frozen_results is None:
        raise UnsupportedStyleError("live deliberation requires a qualified broker; only frozen results can be replayed")
    if type(max_tool_rounds) is not int or max_tool_rounds < 0:
        raise ValueError("max_tool_rounds must be a non-negative integer")
    if len(frozen_results) > max_tool_rounds:
        raise ValueError("frozen tool results exceed max_tool_rounds")
    ops = _start(question, mas_task, (DELIBERATION_FEEDBACK_SLOT, DELIBERATION_REFLECTOR_SLOT), budget, numerics)
    system = get_system_prompt("deliberation")
    toolcaller_user = build_deliberation_toolcaller_prompt_with_slot(question, mas_task=mas_task)
    reflector_prompt: Prompt[Array] = Prompt(system, build_deliberation_reflector_prompt(question, mas_task=mas_task))
    for round_id in range(1, budget.limits.rounds + 1):
        signal = _edge(ops, Stage("reflector", round_id, "latent"), reflector_prompt, "outer_rt", budget)
        toolcaller_prompt = Prompt(system, toolcaller_user, ((DELIBERATION_REFLECTOR_SLOT, signal),))
        if round_id < budget.limits.rounds:
            feedback = _edge(ops, Stage("toolcaller", round_id, "feedback"), toolcaller_prompt, "outer_tr", budget)
            reflector_prompt = Prompt(system, build_deliberation_reflector_prompt_with_feedback_slot(question, mas_task=mas_task),
                                     ((DELIBERATION_FEEDBACK_SLOT, feedback),))

    stage = Stage("toolcaller", budget.limits.rounds, "decode")
    return _replay(ops, stage, toolcaller_prompt, budget, frozen_results, max_tool_rounds)
