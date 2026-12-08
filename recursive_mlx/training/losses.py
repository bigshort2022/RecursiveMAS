"""Differentiable FP32 reductions for the reference RecursiveLink objectives."""

import mlx.core as mx


IGNORE_INDEX = -100
_COSINE_EPSILON = 1e-8


def _cosine_norm(x: mx.array) -> mx.array:
    squared = mx.sum(mx.square(x), axis=-1, keepdims=True)
    positive = squared > 0
    # Vector-norm backward at exactly zero is zero, not sqrt's singular derivative.
    norm = mx.where(positive, mx.sqrt(mx.where(positive, squared, 1.0)), 0.0)
    # PyTorch clamps each norm under no_grad in forward. The norm still supplies
    # its unclamped derivative below epsilon, with the clamped value in division.
    return mx.stop_gradient(mx.maximum(norm, _COSINE_EPSILON)) + (
        norm - mx.stop_gradient(norm)
    )


def alignment_sums(
    predictions: mx.array, targets: mx.array, pair_mask: mx.array | None
) -> tuple[mx.array, mx.array, mx.array]:
    """Return cosine loss sum, mean-square loss sum, and weight across token pairs."""
    p, t = predictions.astype(mx.float32), targets.astype(mx.float32)
    cosine = 1.0 - mx.sum((p / _cosine_norm(p)) * (t / _cosine_norm(t)), axis=-1)
    mse = mx.mean(mx.square(p - t), axis=-1)
    if pair_mask is None:
        return mx.sum(cosine), mx.sum(mse), mx.array(cosine.size, dtype=mx.float32)
    weights = pair_mask.astype(mx.float32)
    return mx.sum(cosine * weights), mx.sum(mse * weights), mx.sum(weights)


def masked_cross_entropy(logits: mx.array, labels: mx.array) -> mx.array:
    """Token-mean CE for already aligned logits/IDs, with a finite empty reduction."""
    x = logits.astype(mx.float32)
    if labels.size == 0:
        return mx.sum(x)
    valid = labels != IGNORE_INDEX
    safe_labels = mx.where(valid, labels, 0)
    shifted = x - mx.stop_gradient(mx.max(x, axis=-1, keepdims=True))
    selected = mx.take_along_axis(shifted, safe_labels[..., None], axis=-1)[..., 0]
    ce = mx.logsumexp(shifted, axis=-1) - selected
    return mx.sum(mx.where(valid, ce, 0.0)) / mx.maximum(mx.sum(valid), 1)
