"""Differentiable expert → learner → expert teacher forcing."""

import mlx.core as mx

from .outer import _solver_ce


def _assistant_inner(link, hidden, stage, cap):
    positions = stage.assistant_indices
    if not positions:
        raise ValueError("teacher-forced stage has no assistant tokens")
    if cap:
        positions = positions[:cap]
    # Both reference adapter types are tokenwise, so select before projecting.
    first, end = positions[0], positions[-1] + 1
    states = (hidden[0, first:end] if end - first == len(positions)
              else mx.take(hidden[0], mx.array(positions, dtype=mx.int32), axis=0))
    # Link application enters its own parameter dtype. Match the frozen base
    # activation dtype between links; the receiving pack casts to its own dtype.
    return link(states).astype(hidden.dtype)


def _finish(losses, nonfinal_loss_weight):
    loss = losses[-1]
    if len(losses) > 1 and nonfinal_loss_weight:
        loss = loss + nonfinal_loss_weight * mx.mean(mx.stack(losses[:-1]))
    return {"loss": loss, "round_losses": tuple(losses)}


def _two_role_objective(source, target, inner_source, inner_target, send, receive, pack, *,
                        rounds, latent_steps, nonfinal_loss_weight, recompute):
    initial, = pack.initial
    source_stage = initial
    # Only round zero is detached: the frozen model and inner adapter must
    # propagate gradients through the teacher-forced feedback rounds.
    source_hidden = mx.stop_gradient(source.hidden(initial.inputs_embeds))
    run_target = mx.checkpoint(target.hidden) if recompute else target.hidden
    run_source = mx.checkpoint(source.hidden) if recompute and rounds > 1 else source.hidden
    losses = []
    for index in range(rounds):
        target_stage = pack.final(send(_assistant_inner(inner_source, source_hidden, source_stage, latent_steps)))
        target_hidden = run_target(target_stage.inputs_embeds)
        losses.append(_solver_ce(target, target_hidden, target_stage))
        if index + 1 < rounds:
            feedback = receive(_assistant_inner(inner_target, target_hidden, target_stage, latent_steps))
            source_stage = pack.feedback[0](feedback)
            source_hidden = run_source(source_stage.inputs_embeds)
    return _finish(losses, nonfinal_loss_weight)


def distillation_objective(models, inner_links, outer_links, pack, *, rounds, latent_steps, nonfinal_loss_weight,
                           recompute):
    return _two_role_objective(
        models["expert"], models["learner"], inner_links["expert"], inner_links["learner"] if rounds > 1 else None,
        outer_links["outer_el"], outer_links["outer_le"] if rounds > 1 else None, pack,
        rounds=rounds, latent_steps=latent_steps, nonfinal_loss_weight=nonfinal_loss_weight, recompute=recompute,
    )
