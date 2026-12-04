"""Opt-in textual prefill adapter for a sequential native inference worker."""

from collections import OrderedDict
from dataclasses import dataclass
from weakref import ref

import mlx.core as mx
from mlx_lm.models.cache import KVCache

from recursive_mas.contracts import Budget
from .backend import Backend, StageCache


@dataclass(frozen=True, slots=True)
class TextPrefixKey:
    """Exact rendered token prefix and the identities under which it is causal.

    The caller supplies immutable artifact identities (``None`` means no active
    adapter), prompt/tokenizer policy identity, and execution layout identity
    including the runtime and mask policy. Only zero-based ordinary causal
    positions are supported by the stage adapter.
    """

    model: str
    effective_adapter: str | None
    role: str
    prompt: str
    positions: range
    dtype: mx.Dtype
    layout: str
    tokens: tuple[int, ...]

    def __post_init__(self):
        names = (self.model, self.role, self.prompt, self.layout)
        if any(type(value) is not str or not value for value in names) or (
            self.effective_adapter is not None
            and (type(self.effective_adapter) is not str or not self.effective_adapter)
        ):
            raise ValueError("prefix identities must be nonempty strings")
        if type(self.tokens) is not tuple or not self.tokens or any(
            type(token) is not int or not 0 <= token < 2**31 for token in self.tokens
        ):
            raise ValueError("prefix must contain a nonempty tuple of integer token IDs")
        if type(self.positions) is not range or self.positions != range(len(self.tokens)):
            raise ValueError("ordinary prefix positions must be zero-based and contiguous")
        if not isinstance(self.dtype, mx.Dtype):
            raise ValueError("prefix dtype must be an MLX dtype")


@dataclass(frozen=True, slots=True)
class PrefixStage:
    cache: StageCache
    last_hidden: mx.array
    hit: bool


@dataclass(frozen=True, slots=True)
class TextPrefill:
    pool: "PrefixSnapshotPool"
    key: TextPrefixKey
    tail: mx.array | None
    width: int

    @property
    def shape(self):
        return (1, len(self.key.tokens) + (0 if self.tail is None else self.tail.shape[1]), self.width)

    @property
    def dtype(self):
        return self.key.dtype

    def start(self, backend, budget, chunk_size):
        prefix = self.pool.prefill_text(backend, self.key, budget=budget, chunk_size=chunk_size)
        hidden = prefix.last_hidden
        rebuilt = 0 if prefix.hit else len(self.key.tokens)
        if self.tail is not None:
            hidden = backend.prefill_embeddings(
                self.tail, cache=prefix.cache, chunk_size=chunk_size,
                budget=budget, expected_offset=len(self.key.tokens),
            )
            rebuilt += self.tail.shape[1]
        return prefix.cache, hidden, prefix.hit, rebuilt


@dataclass(frozen=True, slots=True)
class _Snapshot:
    layers: tuple[tuple[mx.array, mx.array], ...]
    last_hidden: mx.array
    nbytes: int


def _copy_payload(layers, last_hidden):
    # In pinned MLX the array constructor copies another array's storage;
    # copy.copy/deepcopy and contiguous() can retain the original allocation.
    copied = tuple((mx.array(keys), mx.array(values)) for keys, values in layers)
    hidden = mx.array(last_hidden)
    mx.eval(hidden, *(array for layer in copied for array in layer))
    return copied, hidden


class PrefixSnapshotPool:
    """LRU tensor-byte cap over resident snapshots and in-flight copies.

    Use from one worker's sequential stage loop. The caller's live prefill and
    any returned stage branches are caller-owned; account for them separately
    in worker admission. The pool does not retain those branches or the backend.
    """

    def __init__(self, max_bytes: int):
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("prefix pool requires a positive byte cap")
        self._max_bytes = max_bytes
        self._resident_bytes = 0
        self._entries = OrderedDict()

    @property
    def resident_bytes(self):
        return self._resident_bytes

    def _make_room(self, extra_bytes):
        while self._resident_bytes + extra_bytes > self._max_bytes:
            _, evicted = self._entries.popitem(last=False)
            self._resident_bytes -= evicted.nbytes

    def prefill_text(
        self, backend: Backend, key: TextPrefixKey, *, budget: Budget, chunk_size: int | None = None,
    ) -> PrefixStage:
        """Return a fresh stage at the prefix offset, including its last hidden.

        Embeddings are derived exclusively from the key's tokens. To use a
        prefix before a latent slot, pass only the leading text tokens, then
        consume the continuous input normally on the returned cache. Never
        represent a latent slot with token IDs or include later tokens across it.
        """
        if type(key) is not TextPrefixKey:
            raise TypeError("prefill_text requires a TextPrefixKey, not supplied embeddings")
        length = len(key.tokens)
        budget.check(length)
        if chunk_size is None:
            chunk_size = length
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("prefill chunk size must be positive")
        chunk_size = min(length, chunk_size)
        # Bind to the loaded decoder instance as well as the semantic identity.
        slot = (ref(backend), key, chunk_size)
        cache = backend.new_cache()
        if not cache.layers or any(type(layer) is not KVCache for layer in cache.layers):
            raise ValueError("prefix snapshots require exact ordinary KV layers")

        snapshot = self._entries.get(slot)
        if snapshot is not None:
            self._entries.move_to_end(slot)
            # Entries are admitted only if there's room for a simultaneous
            # branch; moving this entry last protects it from older evictions.
            self._make_room(snapshot.nbytes)
            layers, last_hidden = _copy_payload(snapshot.layers, snapshot.last_hidden)
            for layer, (keys, values) in zip(cache.layers, layers, strict=True):
                layer.keys, layer.values, layer.offset = keys, values, length
            cache.offset = length
            budget.check(length)
            return PrefixStage(cache, last_hidden, hit=True)

        embeds = backend.embed(key.tokens)
        if embeds.dtype != key.dtype:
            raise ValueError("text embedding dtype does not match prefix identity")
        last_hidden = backend.prefill_embeddings(embeds, cache=cache, chunk_size=chunk_size, budget=budget)
        if cache.failed or cache.offset != length or any(layer.offset != length for layer in cache.layers):
            raise ValueError("invalid stage cache offset after textual prefill")
        size = cache.nbytes + last_hidden.nbytes
        if 2 * size <= self._max_bytes:
            # layer.state exposes only valid positions, not allocated capacity.
            self._make_room(size)
            layers, hidden = _copy_payload(((layer.keys, layer.values) for layer in cache.layers), last_hidden)
            budget.check(length)
            self._entries[slot] = _Snapshot(layers, hidden, size)
            self._resident_bytes += size
        return PrefixStage(cache, last_hidden, hit=False)
