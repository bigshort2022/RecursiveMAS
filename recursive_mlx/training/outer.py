"""Sequential-light teacher-forced recursion, independent of inference rollout."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, TypedDict

import mlx.core as mx

from .inner import HiddenModel, Link
from .losses import masked_cross_entropy


@dataclass(frozen=True)
class StagePack:
    """Unpadded [1,T,H] embeddings, [1,T] labels and gold assistant positions.

    Assistant indices are the increasing positions of nonignored labels (including
    position zero if present). The packer computes them from token metadata, not
    by converting a device mask into Python inside the differentiated graph.
    """

    inputs_embeds: mx.array
    labels: mx.array
    assistant_indices: tuple[int, ...]

    def __post_init__(self):
        if (self.inputs_embeds.ndim != 3 or self.inputs_embeds.shape[0] != 1
                or self.inputs_embeds.shape[1] == 0
                or self.labels.shape != self.inputs_embeds.shape[:2]):
            raise ValueError("stage pack requires unpadded [1,T,H] embeddings and [1,T] labels")


StageWithSlot = Callable[[mx.array], StagePack]


@dataclass(frozen=True)
class TeacherForcedPack:
    """Round-zero planner plus pure role packers for incoming [L,H] latents.

    Each callback inserts the latents in its role slot and casts them to the
    destination embedding dtype as needed. Feedback arrives in FP32. Callbacks
    retain all derivatives with respect to the inserted latents.
    """

    planner: StagePack
    refiner: StageWithSlot
    solver: StageWithSlot
    feedback_planner: StageWithSlot | None = None


class SolverModel(HiddenModel, Protocol):
    def logits(self, hidden: mx.array, /) -> mx.array: ...


class OuterLoss(TypedDict):
    loss: mx.array
    round_losses: tuple[mx.array, ...]


def active_outer_edges(rounds: int) -> tuple[str, ...]:
    """Structural activity for optimizer filtering, independent of gradient values."""
    if rounds < 1:
        raise ValueError("recursion rounds must be positive")
    return ("outer_12", "outer_23") if rounds == 1 else ("outer_12", "outer_23", "outer_31")


def _solver_ce(model: SolverModel, hidden: mx.array, stage: StagePack) -> mx.array:
    positions = stage.assistant_indices
    if positions and positions[0] == 0:
        positions = positions[1:]  # First token has no preceding hidden state.
    if not positions:
        raise ValueError("solver stage has no supervised next-token positions")
    # Project only the hidden rows used by CE, not the prompt/slot vocabulary logits.
    first, end = positions[0], positions[-1] + 1
    if end - first == len(positions):
        predictions = hidden[:, first - 1:end - 1]
        targets = stage.labels[:, first:end]
    else:
        ids = mx.array(positions, dtype=mx.int32)
        predictions = mx.take(hidden, ids - 1, axis=1)
        targets = mx.take(stage.labels, ids, axis=1)
    return masked_cross_entropy(model.logits(predictions), targets)


def outer_objective(
    models: Mapping[str, SolverModel],
    inner_links: Mapping[str, Link],
    outer_links: Mapping[str, Link],
    pack: TeacherForcedPack,
    *,
    rounds: int,
    max_latent_tokens: int = 0,
    supervise_final_only: bool = True,
    non_last_loss_weight: float = 0.1,
    recompute: bool = False,
) -> OuterLoss:
    """Compute one valid sample; the caller averages valid samples per update.

    Differentiate only outer link parameters. Model/inner method closures are
    constants, but must propagate input derivatives. All links are tokenwise;
    trimming selected positions before the links is equivalent to trimming after.
    Optional recomputation wraps only these bound decoder calls, never their classes.
    """
    active_outer_edges(rounds)
    if rounds > 1 and pack.feedback_planner is None:
        raise ValueError("multiple rounds require a teacher-forced feedback planner packer")

    def project(role: str, edge: str, hidden: mx.array, stage: StagePack) -> mx.array:
        positions = stage.assistant_indices
        if not positions:
            raise ValueError(f"{role} stage has no assistant tokens")
        if max_latent_tokens > 0:
            positions = positions[:max_latent_tokens]
        states = mx.take(hidden[0], mx.array(positions, dtype=mx.int32), axis=0)
        aligned = inner_links[role](states).astype(hidden.dtype)
        return outer_links[edge](aligned)

    planner = pack.planner
    # Round zero has no trainable input. Subsequent planner calls must remain
    # differentiable because their input contains the previous solver feedback.
    planner_hidden = mx.stop_gradient(models["planner"].hidden(planner.inputs_embeds))
    run_planner = models["planner"].hidden
    run_refiner = models["critic"].hidden
    solver_model = models["solver"]
    run_solver = solver_model.hidden
    if recompute:
        if rounds > 1:
            run_planner = mx.checkpoint(run_planner)
        run_refiner = mx.checkpoint(run_refiner)
        run_solver = mx.checkpoint(run_solver)
    losses: list[mx.array] = []
    for index in range(rounds):
        refined = pack.refiner(project("planner", "outer_12", planner_hidden, planner))
        refiner_hidden = run_refiner(refined.inputs_embeds)
        solver = pack.solver(project("critic", "outer_23", refiner_hidden, refined))
        solver_hidden = run_solver(solver.inputs_embeds)
        losses.append(_solver_ce(solver_model, solver_hidden, solver))
        if index + 1 < rounds and pack.feedback_planner is not None:
            feedback = project("solver", "outer_31", solver_hidden, solver).astype(mx.float32)
            planner = pack.feedback_planner(feedback)
            planner_hidden = run_planner(planner.inputs_embeds)

    loss = losses[-1]
    if not supervise_final_only and len(losses) > 1:
        loss = loss + non_last_loss_weight * mx.mean(mx.stack(losses[:-1]))
    return {"loss": loss, "round_losses": tuple(losses)}
