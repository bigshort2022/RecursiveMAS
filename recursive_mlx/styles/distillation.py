"""Recursive distillation is two-model inference, not a standalone learner."""

from __future__ import annotations

from recursive_mas.contracts import Budget
from recursive_mas.prompts import (
    DISTILL_EXPERT_SLOT,
    DISTILL_FEEDBACK_SLOT,
    build_distill_expert_prompt,
    build_distill_expert_prompt_with_feedback_slot,
    build_distill_learner_prompt_with_slot,
    get_system_prompt,
)

from . import Array, Decoded, Prompt, Stage, StyleNumerics, _decode, _edge, _start


def run_distillation(
    question: str, budget: Budget, *, numerics: StyleNumerics[Array] | None = None,
    mas_task: str = "math",
) -> Decoded:
    ops = _start(question, mas_task, (DISTILL_EXPERT_SLOT, DISTILL_FEEDBACK_SLOT), budget, numerics)
    system = get_system_prompt("distillation")
    learner_user = build_distill_learner_prompt_with_slot(question, mas_task=mas_task)
    expert_prompt: Prompt[Array] = Prompt(system, build_distill_expert_prompt(question, mas_task=mas_task))
    for round_id in range(1, budget.limits.rounds + 1):
        expert = _edge(ops, Stage("expert", round_id, "latent"), expert_prompt, "outer_el", budget)
        learner_prompt = Prompt(system, learner_user, ((DISTILL_EXPERT_SLOT, expert),))
        if round_id < budget.limits.rounds:
            feedback = _edge(ops, Stage("learner", round_id, "feedback"), learner_prompt, "outer_le", budget)
            expert_prompt = Prompt(system, build_distill_expert_prompt_with_feedback_slot(question, mas_task=mas_task),
                                   ((DISTILL_FEEDBACK_SLOT, feedback),))

    stage = Stage("learner", budget.limits.rounds, "decode")
    budget.check()
    embeds = ops.embed(stage, learner_prompt, budget)
    output = _decode(ops, stage, embeds, budget.limits.max_tokens, budget)
    return Decoded(output.token_ids, output.text.strip())
