"""Three distinct specialists, one summarizer and per-specialist feedback."""

from __future__ import annotations

from recursive_mas.contracts import Budget
from recursive_mas.prompts import (
    HIE_CODE_EXPERT_SLOT,
    HIE_FEEDBACK_SLOT,
    HIE_MATH_EXPERT_SLOT,
    HIE_SCIENCE_EXPERT_SLOT,
    build_hie_expert_prompt,
    build_hie_expert_prompt_with_feedback_slot,
    build_hie_summarizer_prompt_with_slots,
    get_system_prompt,
)

from . import Array, Decoded, Prompt, Stage, StyleNumerics, _decode, _edge, _start


_SPECIALISTS = (
    ("math", "hie_math_expert", HIE_MATH_EXPERT_SLOT, "outer_1s", "outer_s1"),
    ("code", "hie_code_expert", HIE_CODE_EXPERT_SLOT, "outer_2s", "outer_s2"),
    ("science", "hie_science_expert", HIE_SCIENCE_EXPERT_SLOT, "outer_3s", "outer_s3"),
)
_MARKERS = (HIE_FEEDBACK_SLOT, HIE_MATH_EXPERT_SLOT, HIE_CODE_EXPERT_SLOT, HIE_SCIENCE_EXPERT_SLOT)


def run_mixture(
    question: str, budget: Budget, *, numerics: StyleNumerics[Array] | None = None,
    mas_task: str = "math",
) -> Decoded:
    ops = _start(question, mas_task, _MARKERS, budget, numerics)
    system = get_system_prompt("mixture")
    summary_user = build_hie_summarizer_prompt_with_slots(question, mas_task=mas_task)
    feedback: tuple[Array, ...] | None = None
    for round_id in range(1, budget.limits.rounds + 1):
        signals = []
        for index, (role, expert, marker, outgoing, _) in enumerate(_SPECIALISTS):
            if feedback is None:
                prompt = Prompt(system, build_hie_expert_prompt(question, expert, mas_task=mas_task))
            else:
                prompt = Prompt(
                    system, build_hie_expert_prompt_with_feedback_slot(question, expert, mas_task=mas_task),
                    ((HIE_FEEDBACK_SLOT, feedback[index]),),
                )
            signal = _edge(ops, Stage(role, round_id, "latent"), prompt, outgoing, budget)
            signals.append((marker, signal))

        # Unlike distillation and deliberation, the reference decodes every round.
        stage = Stage("summarizer", round_id, "decode")
        budget.check()
        embeds = ops.embed(stage, Prompt(system, summary_user, tuple(signals)), budget)
        output = _decode(ops, stage, embeds, budget.limits.max_tokens, budget)
        if round_id < budget.limits.rounds:
            stage = Stage("summarizer", round_id, "feedback")
            own = ops.latent(stage, embeds, budget)
            feedback = tuple(ops.map_latent(stage, edge, own) for _, _, _, _, edge in _SPECIALISTS)
            del own, embeds

    return Decoded(output.token_ids, output.text.strip())
