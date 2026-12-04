"""Reference AdamW and update-boundary math for native link training."""

from collections.abc import Mapping
import math
from typing import Literal, NamedTuple

import mlx.core as mx


class AdamWMoments(NamedTuple):
    step: int
    mean: mx.array
    variance: mx.array


def learning_rate_at(
    base_lr: float,
    completed_updates: int,
    *,
    schedule: Literal["constant", "cosine"],
    warmup_steps: int,
    total_steps: int,
) -> float:
    """HF schedule rate for the next update (the reference steps it afterward)."""
    if completed_updates < warmup_steps:
        return base_lr * completed_updates / max(1, warmup_steps)
    if schedule == "constant":
        return base_lr
    if schedule != "cosine":
        raise ValueError(f"unsupported learning-rate schedule: {schedule}")
    progress = (completed_updates - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def inner_gradient_scale(accumulation_steps: int) -> float:
    """Single-process reference: explicit divisor and Accelerator backward divisor.

    The configured count is used even when an epoch ends with a short window.
    Token normalization happens inside each microbatch, before this scaling.
    """
    if accumulation_steps < 1:
        raise ValueError("accumulation steps must be positive")
    return 1.0 / (accumulation_steps ** 2)


def accumulate_gradients(
    total: Mapping[str, mx.array], gradients: Mapping[str, mx.array]
) -> dict[str, mx.array]:
    """Sum microbatches without creating gradients for absent leaves."""
    result = dict(total)
    for name, value in gradients.items():
        result[name] = result[name] + value if name in result else value
    return result


def adamw_step(
    parameters: Mapping[str, mx.array],
    gradients: Mapping[str, mx.array],
    state: Mapping[str, AdamWMoments],
    *,
    learning_rate: float,
    weight_decay: float,
    inner: bool = False,
    max_grad_norm: float = 0.0,
    gradient_scale: float = 1.0,
) -> tuple[dict[str, mx.array], dict[str, AdamWMoments]]:
    """Apply biased moments (betas .9/.95), corrected for each active leaf's age.

    Use flat parameter names from the native link tree, and omit inactive leaves
    from gradients entirely. A present zero gradient still advances moments and
    applies decay where enabled. Scale summed microbatch gradients before clipping.
    """
    params, moments = dict(parameters), dict(state)
    if not gradients:
        return params, moments
    grads = gradients if gradient_scale == 1.0 else {
        name: grad * gradient_scale for name, grad in gradients.items()
    }
    clip = None
    if max_grad_norm > 0:
        sum_sq = sum(mx.sum(mx.square(g.astype(mx.float32))) for g in grads.values())
        clip = mx.minimum(max_grad_norm / (mx.sqrt(sum_sq) + 1e-6), 1.0)

    for name, grad in grads.items():
        param = parameters[name]
        grad = (grad if clip is None else grad * clip).astype(param.dtype)
        previous = state.get(name)
        if previous is None:
            step = 1
            mean, variance = 0.1 * grad, 0.05 * mx.square(grad)
        else:
            step = previous.step + 1
            mean = 0.9 * previous.mean + 0.1 * grad
            variance = 0.95 * previous.variance + 0.05 * mx.square(grad)
        moments[name] = AdamWMoments(step, mean, variance)
        decay = weight_decay if not inner or (param.ndim != 1 and name.rsplit(".", 1)[-1] != "bias") else 0.0
        if decay:
            param = param * (1.0 - learning_rate * decay)
        denom = mx.sqrt(variance) / math.sqrt(1.0 - 0.95 ** step) + 1e-8
        params[name] = param - (learning_rate / (1.0 - 0.9 ** step)) * mean / denom
    return params, moments
