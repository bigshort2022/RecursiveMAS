import unittest

import mlx.core as mx

from recursive_mas.contracts import Budget, Cancelled, Limits
from recursive_mlx.backend import tiny_backend
from recursive_mlx.engine import _greedy, latent_rollout, smoke
from recursive_mlx.links import InnerLink


class CacheTests(unittest.TestCase):
    def close(self, actual, expected):
        self.assertTrue(mx.allclose(actual, expected, atol=1e-5, rtol=1e-4).item())

    def test_prefill_chunks_and_growth_preserve_last_hidden(self):
        for family in ("qwen3", "qwen2", "llama"):
            backend = tiny_backend(family)
            prompt = backend.embed([1, 2, 3, 4, 5])
            expected = backend.hidden(prompt)[:, -1:, :]
            for chunk in (1, 2, 4, 5, 6):
                with self.subTest(family=family, chunk=chunk):
                    cache = backend.new_cache()
                    budget = Budget(Limits())
                    got = backend.prefill_embeddings(prompt, cache=cache, chunk_size=chunk, budget=budget)
                    self.close(got, expected)
                    self.assertEqual(cache.offset, 5)
        backend = tiny_backend()
        prompt = backend.embed([i % 32 for i in range(257)])
        cache = backend.new_cache()
        budget = Budget(Limits(max_context=300))
        backend.prefill_embeddings(prompt[:, :255], cache=cache, chunk_size=53, budget=budget)
        for offset in (255, 256):
            next_embed = prompt[:, offset:offset + 1]
            got = backend.append_embeddings(next_embed, cache=cache, expected_offset=offset, budget=budget)
            self.close(got, backend.hidden(prompt[:, :offset + 1])[:, -1:, :])
            self.assertEqual(cache.offset, offset + 1)

    def test_rollout_and_terminal_decode_offsets(self):
        for family in ("qwen3", "qwen2", "llama"):
            backend = tiny_backend(family)
            inner = InnerLink(8)
            embeds = backend.embed([1, 2, 3])
            budget = Budget(Limits())
            for steps in (1, 2, 4):
                records = []
                cached = latent_rollout(backend, inner, embeds, steps, budget, cached=True,
                                        observe=records.append)
                self.close(cached, latent_rollout(backend, inner, embeds, steps, budget))
                self.assertEqual(records[0]["consumed_positions"], 3 + steps - 1)
            baseline = _greedy(backend, embeds, 4, None, budget)
            for samples, eos in ((4, baseline[0]), (1, None), (4, None)):
                with self.subTest(family=family, samples=samples, eos=eos):
                    records = []
                    cached = _greedy(backend, embeds, samples, eos, budget, cached=True,
                                     observe=records.append)
                    self.assertEqual(cached, _greedy(backend, embeds, samples, eos, budget))
                    self.assertEqual(records[0]["consumed_positions"], 3 + len(cached) - 1)

    def test_admission_reserves_exactly_the_positions_a_stage_consumes(self):
        from recursive_mlx.batching import greedy_batch

        backend, inner = tiny_backend(), InnerLink(8)
        embeds = backend.embed([1, 2, 3])
        # A latent stage of L steps consumes P + L - 1 positions: the last state is never appended.
        for steps in (1, 3):
            with self.subTest(steps=steps):
                latent_rollout(backend, inner, embeds, steps, Budget(Limits(max_context=3 + steps - 1)))
                with self.assertRaisesRegex(ValueError, "context budget exceeded"):
                    latent_rollout(backend, inner, embeds, steps, Budget(Limits(max_context=3 + steps - 2)))
        with self.assertRaisesRegex(ValueError, "latent steps must be positive"):
            latent_rollout(backend, inner, embeds, 0, Budget(Limits()))
        # A batched decode of N tokens consumes P + N - 1 positions: the last token is never appended.
        for tokens in (1, 4):
            with self.subTest(tokens=tokens):
                greedy_batch(backend, [[1, 2, 3]], tokens, None, Budget(Limits(max_context=3 + tokens - 1)))
                with self.assertRaisesRegex(ValueError, "context budget exceeded"):
                    greedy_batch(backend, [[1, 2, 3]], tokens, None, Budget(Limits(max_context=3 + tokens - 2)))

    def test_owner_and_cancelled_append_do_not_advance_offset(self):
        backend, other = tiny_backend(), tiny_backend()
        embed = backend.embed([1])
        cache = backend.new_cache()
        budget = Budget(Limits())
        with self.assertRaisesRegex(ValueError, "owner"):
            other.prefill_embeddings(embed, cache=cache, chunk_size=1, budget=budget)
        backend.prefill_embeddings(embed, cache=cache, chunk_size=1, budget=budget)
        with self.assertRaises(Cancelled):
            backend.append_embeddings(embed, cache=cache, expected_offset=1,
                                      budget=Budget(Limits(), cancelled=lambda: True))
        self.assertEqual(cache.offset, 1)

    def test_three_round_smoke_ordinary_matches_oracle(self):
        limits = Limits(rounds=3, latent_steps=4, max_tokens=5, max_context=64)
        uncached = smoke(budget=Budget(limits))
        cached = smoke(budget=Budget(limits), cache="ordinary")
        self.assertEqual(uncached["token_ids"], cached["token_ids"])
        self.assertEqual([r["consumed_positions"] for r in uncached["stages"]],
                         [r["consumed_positions"] for r in cached["stages"]])
        self.assertGreater(cached["stages"][0]["cache_bytes"], 0)
        compiled = smoke(budget=Budget(limits), cache="ordinary", compile_selection=True)
        self.assertEqual(compiled["token_ids"], cached["token_ids"])
        self.assertTrue(compiled["compiled_selection"])

    def test_affine_cache_uses_packed_backing_storage_and_exact_positions(self):
        from mlx_lm.models.cache import QuantizedKVCache

        budget = Budget(Limits(max_context=512))
        model = tiny_backend("qwen3", 128)
        float_cache = model.new_cache()
        prompt = model.embed([1, 2] * 128)
        reference = model.prefill_embeddings(prompt, cache=float_cache, chunk_size=16, budget=budget)
        for bits in (4, 8):
            packed = model.new_cache(kv_bits=bits)
            result = model.prefill_embeddings(prompt, cache=packed, chunk_size=16, budget=budget)
            self.assertEqual(packed.offset, 256)
            self.assertIsInstance(packed.layers[0], QuantizedKVCache)
            self.assertLess(packed.nbytes, float_cache.nbytes)
            self.assertTrue(mx.all(mx.isfinite(result)).item())
            self.assertLess(mx.mean(mx.abs(result - reference)).item(), 0.4)
            model.append_embeddings(model.embed([1]), cache=packed, expected_offset=256, budget=budget)
            self.assertEqual(packed.offset, 257)
            self.assertEqual(packed.layers[0].keys[0].shape[-2], 512)
        with self.assertRaisesRegex(ValueError, "head dimension"):
            tiny_backend().new_cache(kv_bits=4)
