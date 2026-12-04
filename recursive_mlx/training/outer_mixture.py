"""Differentiable specialist → summarizer → specialist teacher forcing."""

import mlx.core as mx

from recursive_mas.catalog import FAMILY_ROLES

from .outer import _solver_ce
from .outer_distillation import _assistant_inner, _finish


def mixture_objective(models, inner_links, outer_links, pack, *, rounds, latent_steps, nonfinal_loss_weight, recompute):
    specialists = FAMILY_ROLES["mixture"][:-1]
    summarizer = models["summarizer"]
    run_summary = mx.checkpoint(summarizer.hidden) if recompute else summarizer.hidden
    summary_inner = inner_links["summarizer"] if rounds > 1 else None
    forward = tuple(outer_links[edge] for edge in ("outer_1s", "outer_2s", "outer_3s"))
    backward = tuple(outer_links[edge] for edge in ("outer_s1", "outer_s2", "outer_s3")) if rounds > 1 else ()
    run_experts = tuple(mx.checkpoint(models[role].hidden) if recompute else models[role].hidden
                        for role in specialists) if rounds > 1 else ()
    specialist_inners = tuple(inner_links[role] for role in specialists)
    losses = []
    feedback_states = None
    for index in range(rounds):
        signals = []
        for i, (inner, send) in enumerate(zip(specialist_inners, forward, strict=True)):
            if feedback_states is None:
                stage = pack.initial[i]
                hidden = mx.stop_gradient(models[specialists[i]].hidden(stage.inputs_embeds))
            else:
                stage = pack.feedback[i](backward[i](feedback_states))
                hidden = run_experts[i](stage.inputs_embeds)
            signals.append(send(_assistant_inner(inner, hidden, stage, latent_steps)))

        summary = pack.final(*signals)
        hidden = run_summary(summary.inputs_embeds)
        losses.append(_solver_ce(summarizer, hidden, summary))
        if index + 1 < rounds:
            feedback_states = _assistant_inner(summary_inner, hidden, summary, latent_steps)
    return _finish(losses, nonfinal_loss_weight)
