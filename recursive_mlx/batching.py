"""Exact left-padded MLX-LM stages for the built-in ordinary-KV decoder families."""

from collections.abc import Sequence
from importlib import import_module

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache

from recursive_mas.artifacts import FULL_HISTORY_FAMILIES


class _PaddedKVCache(BatchKVCache):
    """Keep padded queries finite without exposing padded keys to real queries."""

    def __init__(self, padding):
        super().__init__(padding)
        self._last_padding = max(padding)

    def make_mask(self, N, return_array=False, **kwargs):
        offset = self.size()
        if offset >= self._last_padding:
            return super().make_mask(N, return_array, **kwargs)
        keys = mx.arange(offset + N)
        queries = keys[offset:, None]
        starts = self.left_padding[:, None, None, None]
        # Give each synthetic query only its own key instead of an all-masked
        # softmax. Its K/V stay masked for all real tokens, including later layers.
        return (keys <= queries) & (keys >= mx.minimum(starts, queries))


class BatchStage:
    """One model's independent cache rows, in the original input order.

    ``prefill`` accepts a nonempty sequence of token-ID sequences or homogeneous
    floating-point embeddings shaped [1, length, hidden]. ``append`` consumes
    one embedding per active row, [batch, 1, hidden]. Both return the last
    normalized hidden state, [batch, 1, hidden], without a dtype conversion.
    """

    def __init__(self, backend, budget, *, chunk_size=None):
        budget.check()
        if chunk_size is not None and (
            type(chunk_size) is not int or not 1 <= chunk_size <= budget.limits.max_context
        ):
            raise ValueError("batch prefill chunk size exceeds context limits or is not positive")
        model = backend.model
        family = model.model_type
        if (family not in FULL_HISTORY_FAMILIES
                or type(model) is not import_module(f"mlx_lm.models.{family}").Model):
            raise ValueError("unsupported batch model family")
        # Reject sliding/rotating or other special caches through the same seam
        # as scalar exact decode; replacing them with ordinary KV changes semantics.
        backend.new_cache()
        self._backend = backend
        self._budget = budget
        self._chunk_size = chunk_size
        self._caches = None
        self._active = []
        self._consumed = []
        self._positions = []
        self._prefill_chunks = 0
        self._peak_cache_bytes = 0

    def _prompt_lengths(self, prompts):
        if not isinstance(prompts, Sequence) or not prompts:
            raise ValueError("empty or invalid batch of prompts")
        if len(prompts) > self._budget.limits.max_samples:
            raise ValueError("batch row count exceeds the sample limit")
        first = prompts[0]
        lengths = []
        if isinstance(first, mx.array):
            dtype = first.dtype
            if not mx.issubdtype(dtype, mx.floating):
                raise ValueError("batch prompt embeddings must have a floating dtype")
            for row in prompts:
                if (not isinstance(row, mx.array) or row.ndim != 3
                        or row.shape[0] != 1 or row.shape[2] != self._backend.width
                        or row.dtype != dtype):
                    raise ValueError("batch prompt embeddings require [1, length, hidden] of one dtype")
                lengths.append(row.shape[1])
        else:
            for row in prompts:
                if not isinstance(row, Sequence) or isinstance(row, (str, bytes, bytearray)):
                    raise ValueError("batch prompts must all be sequences of integer token ids")
                lengths.append(len(row))
        if not min(lengths):
            raise ValueError("empty batch prompt row")
        return lengths

    def _embed(self, ids):
        return self._backend.model.model.embed_tokens(mx.array(ids, dtype=mx.int32))

    def prefill(self, prompts):
        return self._prefill(prompts, 0)

    def _prefill(self, prompts, reserve):
        if self._caches is not None:
            raise ValueError("batch stage is already prefetched")
        lengths = self._prompt_lengths(prompts)
        width = max(lengths)
        self._budget.check(width + reserve)
        padding = [width - length for length in lengths]
        if isinstance(prompts[0], mx.array):
            if len(prompts) == 1:
                embeds = prompts[0]
            else:
                embeds = mx.concatenate([
                    mx.pad(row, ((0, 0), (pad, 0), (0, 0))) if pad else row
                    for row, pad in zip(prompts, padding)
                ], axis=0)
        else:
            vocab_size = self._backend.model.args.vocab_size
            if any(type(token) is not int or not 0 <= token < vocab_size
                   for row in prompts for token in row):
                raise ValueError("batch prompt contains an invalid token id")
            embeds = self._embed([[0] * pad + list(row) for row, pad in zip(prompts, padding)])

        # The pinned attention modules read each cache's vector offset for RoPE.
        # At the first non-padding token the logical position is always zero.
        caches = [_PaddedKVCache(padding) for _ in self._backend.model.layers]
        self._dtype = embeds.dtype
        chunk = self._chunk_size or width
        for start in range(0, width, chunk):
            self._budget.check()
            stop = min(start + chunk, width)
            piece = embeds if chunk >= width else embeds[:, start:stop, :]
            last = self._consume(piece, caches)
            self._prefill_chunks += 1
            if stop < width:
                mx.eval(last, *(value for cache in caches for value in cache.state))
        self._caches = caches
        self._active = list(range(len(lengths)))
        self._consumed = lengths
        self._positions = [width] * len(lengths)
        return last

    def _consume(self, embeds, caches):
        last = self._backend.model.model(None, cache=caches, input_embeddings=embeds)[:, -1:, :]
        self._peak_cache_bytes = max(self._peak_cache_bytes, sum(c.nbytes for c in caches))
        return last

    def append(self, embeds):
        if self._caches is None or not self._active:
            raise ValueError("append requires a prefetched batch stage")
        if (not isinstance(embeds, mx.array)
                or embeds.shape != (len(self._active), 1, self._backend.width)
                or embeds.dtype != self._dtype):
            raise ValueError("batch append requires one embedding of the prefill dtype per active row")
        self._budget.check(max(self._consumed[i] for i in self._active) + 1)
        last = self._consume(embeds, self._caches)
        for i in self._active:
            self._consumed[i] += 1
            self._positions[i] += 1
        return last

    def _retain(self, indices):
        kept = mx.array(indices, dtype=mx.int32)
        for cache in self._caches:
            cache.filter(kept)
        self._active = [self._active[i] for i in indices]

    def observation(self):
        """Report logical and padded decoder positions per row, shared KV bytes once.

        ``cache_bytes`` is the peak sum of K/V backing capacities across layers,
        not allocator peak memory; transient arrays and masks are not included.
        """
        return {
            "rows": [{"consumed_positions": logical, "decoder_positions": physical,
                      "prefill_chunks": self._prefill_chunks}
                     for logical, physical in zip(self._consumed, self._positions)],
            "cache_bytes": self._peak_cache_bytes,
        }


def greedy_batch(backend, prompts, max_new_tokens, eos, budget, *, observe=None, chunk_size=None):
    """Return greedy token IDs per input row, including each selected EOS.

    Terminal tokens (EOS or the last token at the limit) are never consumed.
    When supplied, ``observe`` receives one ``BatchStage.observation()`` at the end.
    """
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= budget.limits.max_tokens:
        raise ValueError("batch decode token limit exceeded or not positive")
    stage = BatchStage(backend, budget, chunk_size=chunk_size)
    if eos is not None and (type(eos) is not int or not 0 <= eos < backend.model.args.vocab_size):
        raise ValueError("batch EOS must be a single valid token id or None")
    hidden = stage._prefill(prompts, max_new_tokens)
    results = [[] for _ in prompts]
    for step in range(max_new_tokens):
        logits = backend.logits(hidden)[:, -1, :]
        finite = mx.all(mx.isfinite(logits))
        selected = mx.argmax(logits, axis=-1)
        mx.eval(finite, selected)
        budget.check()
        if not finite.item():
            raise ValueError("non-finite solver logits")
        next_ids, keep = [], []
        may_append = step + 1 < max_new_tokens
        for index, (row, token) in enumerate(zip(stage._active, selected.tolist())):
            results[row].append(token)
            if may_append and token != eos:
                keep.append(index)
                next_ids.append([token])
        if not keep:
            break
        if len(keep) != len(stage._active):
            stage._retain(keep)
        hidden = stage.append(stage._embed(next_ids))
    if observe is not None:
        observe(stage.observation())
    return results
