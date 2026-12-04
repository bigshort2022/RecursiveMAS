import unittest
from dataclasses import replace

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache, QuantizedKVCache

from recursive_mas.contracts import Budget, Cancelled, Limits
from recursive_mlx.backend import StageCache
from recursive_mlx.prefix_cache import PrefixSnapshotPool, TextPrefixKey


class ArrayDecoder:
    """Exercise the ordinary KV contract on CPU without loading a model."""

    def __init__(self, dtype=mx.float32, layer_type=KVCache):
        self.dtype = dtype
        self.layer_type = layer_type

    def embed(self, tokens):
        return mx.array([[[token, -token] for token in tokens]], dtype=self.dtype)

    def new_cache(self):
        return StageCache(self, (self.layer_type(),))

    def prefill_embeddings(self, embeds, *, cache, chunk_size, budget):
        return self.append_embeddings(embeds, cache=cache, expected_offset=0, budget=budget)

    def append_embeddings(self, embeds, *, cache, expected_offset, budget):
        assert cache.owner is self and cache.offset == expected_offset
        budget.check(expected_offset + embeds.shape[1])
        layer, = cache.layers
        keys, _ = layer.update_and_fetch(embeds[:, None], -embeds[:, None])
        cache.offset = layer.offset
        return mx.cumsum(keys[:, 0], axis=1)[:, -1:, :]


class PrefixSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mx.stream(mx.cpu))
        self.backend = ArrayDecoder()
        self.key = TextPrefixKey(
            model="base-revision", effective_adapter=None, role="proposer",
            prompt="template-v1", positions=range(2), dtype=mx.float32,
            layout="ordinary-batch-one/runtime-v1", tokens=(2, 3),
        )
        self.budget = Budget(Limits())
        self.bytes_per_entry = (2 * KVCache.step * 2 + 2) * mx.float32.size

    def prefill(self, pool, key=None, *, backend=None, chunk_size=None, budget=None):
        return pool.prefill_text(
            self.backend if backend is None else backend, self.key if key is None else key,
            chunk_size=chunk_size, budget=self.budget if budget is None else budget,
        )

    def test_hits_restore_owned_capacity_and_exact_last_hidden_without_extra_consumption(self):
        pool = PrefixSnapshotPool(3 * self.bytes_per_entry)
        cold = self.prefill(pool)
        self.assertFalse(cold.hit)
        self.assertEqual(pool.resident_bytes, self.bytes_per_entry)
        cold.cache.layers[0].keys[..., 0, :] = -11
        cold.cache.layers[0].values[..., 1, :] = 99
        cold.last_hidden[...] = 17

        first, second = self.prefill(pool), self.prefill(pool)
        for branch in (first, second):
            layer, = branch.cache.layers
            self.assertTrue(branch.hit)
            self.assertIs(branch.cache.owner, self.backend)
            self.assertEqual((branch.cache.offset, layer.offset), (2, 2))
            self.assertEqual(layer.keys.shape[-2], KVCache.step)
            self.assertEqual(layer.state[0].tolist(), [[[[2.0, -2.0], [3.0, -3.0]]]])
            self.assertEqual(layer.state[1].tolist(), [[[[-2.0, 2.0], [-3.0, 3.0]]]])
            self.assertEqual(branch.last_hidden.tolist(), [[[5.0, -5.0]]])

        for a, b in zip((*first.cache.layers[0].state, first.last_hidden),
                        (*second.cache.layers[0].state, second.last_hidden)):
            self.assertFalse(np.shares_memory(np.asarray(a), np.asarray(b)))
        next_hidden = self.backend.append_embeddings(
            mx.array([[[11.25, 7.5]]]), cache=first.cache, expected_offset=2, budget=self.budget,
        )
        self.assertEqual(next_hidden.tolist(), [[[16.25, 2.5]]])
        first.cache.layers[0].keys[..., 0, :] = 73
        first.last_hidden[...] = 24
        self.assertEqual(second.cache.offset, 2)
        self.assertEqual(second.cache.layers[0].state[0].tolist(), [[[[2.0, -2.0], [3.0, -3.0]]]])
        self.assertEqual(second.last_hidden.tolist(), [[[5.0, -5.0]]])
        self.assertEqual(self.prefill(pool).last_hidden.tolist(), [[[5.0, -5.0]]])

    def test_semantic_changes_miss_and_unsupported_positions_are_rejected(self):
        pool = PrefixSnapshotPool(12 * self.bytes_per_entry)
        self.prefill(pool)
        for field, value in (
            ("model", "different-revision"), ("effective_adapter", "applied-lora-digest"),
            ("role", "solver"), ("prompt", "template-v2"), ("layout", "runtime-v2"),
            ("tokens", (2, 4)),
        ):
            with self.subTest(field=field):
                self.assertFalse(self.prefill(pool, replace(self.key, **{field: value})).hit)
        self.assertFalse(self.prefill(pool, chunk_size=1).hit)
        self.assertTrue(self.prefill(pool, chunk_size=2).hit)
        self.assertFalse(self.prefill(pool, backend=ArrayDecoder()).hit)
        self.backend.dtype = mx.float16
        half = self.prefill(pool, replace(self.key, dtype=mx.float16))
        self.assertFalse(half.hit)
        self.assertEqual(half.last_hidden.dtype, mx.float16)
        with self.assertRaisesRegex(ValueError, "positions"):
            self.prefill(pool, replace(self.key, positions=range(1, 3)))

    def test_snapshot_budget_reserves_the_entire_simultaneous_restore_copy(self):
        size = self.bytes_per_entry
        too_small = PrefixSnapshotPool(2 * size - 1)
        self.assertFalse(self.prefill(too_small).hit)
        self.assertEqual(too_small.resident_bytes, 0)
        exact = PrefixSnapshotPool(2 * size)
        self.prefill(exact)
        self.assertTrue(self.prefill(exact).hit)

        pool = PrefixSnapshotPool(3 * size)
        second = replace(self.key, tokens=(3, 4))
        third = replace(self.key, tokens=(4, 5))
        fourth = replace(self.key, tokens=(5, 6))
        for key in (self.key, second, third):
            self.assertFalse(self.prefill(pool, key).hit)
        self.assertEqual(pool.resident_bytes, 3 * size)
        self.assertTrue(self.prefill(pool, third).hit)  # Needs one full copy; evicts oldest.
        self.assertEqual(pool.resident_bytes, 2 * size)
        self.assertTrue(self.prefill(pool, second).hit)
        self.prefill(pool, fourth)
        self.assertTrue(self.prefill(pool, fourth).hit)  # Evicts third, not second.
        self.assertTrue(self.prefill(pool, second).hit)
        self.assertFalse(self.prefill(pool, third).hit)
        self.assertFalse(self.prefill(pool).hit)

    def test_token_key_cannot_supply_continuous_input_or_quantized_cache(self):
        pool = PrefixSnapshotPool(3 * self.bytes_per_entry)
        continuous = mx.array([[[1.5, 2.5], [3.5, 4.5]]])
        for key in (continuous, None):
            with self.assertRaises((TypeError, ValueError)):
                pool.prefill_text(self.backend, key, budget=self.budget)
        with self.assertRaisesRegex(ValueError, "token"):
            replace(self.key, tokens=(1, 2.5))
        with self.assertRaises(TypeError):
            pool.prefill_text(self.backend, self.key, embeddings=continuous, budget=self.budget)
        with self.assertRaisesRegex(ValueError, "ordinary KV"):
            self.prefill(pool, backend=ArrayDecoder(layer_type=QuantizedKVCache))
        self.assertEqual(pool.resident_bytes, 0)

    def test_cache_hit_respects_stage_budget(self):
        pool = PrefixSnapshotPool(2 * self.bytes_per_entry)
        self.prefill(pool)
        with self.assertRaises(Cancelled):
            self.prefill(pool, budget=Budget(Limits(), cancelled=lambda: True))
        self.assertTrue(self.prefill(pool).hit)
