"""Reference next-token alignment on frozen, unpadded teacher-forced states."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypedDict

import mlx.core as mx

from ..links import InnerLink, OuterLink
from .losses import alignment_sums


Link = Callable[[mx.array], mx.array]


class HiddenModel(Protocol):
    def hidden(self, embeds: mx.array, /) -> mx.array: ...


class InnerModel(HiddenModel, Protocol):
    def embed(self, token_ids: Sequence[int], /) -> mx.array: ...


@dataclass(frozen=True)
class InnerExample:
    """Unpadded token IDs with optional [1, T] latent and fallback loss masks."""

    token_ids: tuple[int, ...]
    latent_mask: mx.array | None = None
    loss_mask: mx.array | None = None


class InnerLoss(TypedDict):
    loss: mx.array
    adapter_cosine_loss: mx.array
    adapter_mse_loss: mx.array
    adapter_cosine_weighted: mx.array
    adapter_mse_weighted: mx.array


def apply_link(module: InnerLink | OuterLink, x: mx.array) -> mx.array:
    """Apply a native link in parameter dtype, without inference's device checks."""
    return module(x.astype(module.proj1.weight.dtype))


def inner_objective(
    base: InnerModel,
    inner_link: Link,
    examples: Sequence[InnerExample],
    *,
    cosine_weight: float = 1.0,
    mse_weight: float = 0.0,
) -> InnerLoss:
    """One reference microbatch: sums over selected pairs, not over sample means.

    Decode each example independently so a causal-only backend never sees padding.
    The head predicts from position t only when the mask selects target t+1. The
    unpadded input attention mask is all ones, including at every source t.
    """
    zero = mx.array(0.0, dtype=mx.float32)
    cos_sum = mse_sum = pair_count = zero
    if cosine_weight > 0 or mse_weight > 0:
        for example in examples:
            length = len(example.token_ids)
            if length == 0:
                raise ValueError("inner example must contain token IDs")
            mask = example.latent_mask if example.latent_mask is not None else example.loss_mask
            if mask is not None and mask.shape != (1, length):
                raise ValueError("inner mask must have shape [1, number of input tokens]")
            if length == 1:
                continue
            embeds = mx.stop_gradient(base.embed(example.token_ids))
            h = mx.stop_gradient(base.hidden(embeds))
            pairs = None if mask is None else mask[:, 1:]
            c, m, n = alignment_sums(inner_link(h[:, :-1]), embeds[:, 1:], pairs)
            cos_sum, mse_sum, pair_count = cos_sum + c, mse_sum + m, pair_count + n
    denom = mx.maximum(pair_count, 1.0)
    cosine, mse = cos_sum / denom, mse_sum / denom
    cosine_weighted, mse_weighted = cosine_weight * cosine, mse_weight * mse
    return {
        "loss": cosine_weighted + mse_weighted,
        "adapter_cosine_loss": mx.stop_gradient(cosine),
        "adapter_mse_loss": mx.stop_gradient(mse),
        "adapter_cosine_weighted": mx.stop_gradient(cosine_weighted),
        "adapter_mse_weighted": mx.stop_gradient(mse_weighted),
    }
