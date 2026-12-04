import unittest

import mlx.core as mx

from recursive_mas.contracts import Budget, Limits
from recursive_mlx.backend import tiny_backend


class HybridTests(unittest.TestCase):
    def test_sliding_and_recurrent_positions_match_fresh_history(self):
        for family in ('gemma3_text', 'qwen3_5', 'mistral'):
            with self.subTest(family=family):
                mx.random.seed(13)
                model = tiny_backend(family, 16)
                prefix = model.embed([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
                eager = model.hidden(prefix)[:, -1:]
                cache = model.new_cache()
                budget = Budget(Limits(max_context=64))
                actual = model.prefill_embeddings(prefix, cache=cache, chunk_size=3, budget=budget)
                self.assertTrue(mx.allclose(eager, actual, atol=1e-5, rtol=1e-4).item())
                for token in (11, 12, 13, 14):
                    item = model.embed([token])
                    actual = model.append_embeddings(item, cache=cache, expected_offset=token - 1, budget=budget)
                    prefix = mx.concatenate((prefix, item), axis=1)
                    eager = model.hidden(prefix)[:, -1:]
                    self.assertTrue(mx.allclose(eager, actual, atol=1e-5, rtol=1e-4).item())
                self.assertEqual(cache.offset, 14)
                self.assertGreater(cache.nbytes, 0)
                with self.assertRaisesRegex(ValueError, 'full-history'):
                    model.new_cache(kv_bits=4)

    def test_frozen_hybrid_models_preserve_continuous_input_gradients(self):
        for family in ('gemma3_text', 'qwen3_5', 'mistral'):
            with self.subTest(family=family):
                model = tiny_backend(family, 16)
                model.enable_input_gradients()
                value = model.embed([1, 2, 3, 4, 5])
                grads = mx.grad(lambda x: mx.sum(model.logits(model.hidden(x))[:, -1, :3]))(value)
                self.assertTrue(mx.all(mx.isfinite(grads)).item())
                self.assertGreater(mx.sum(mx.abs(grads[:, :1])).item(), 0)
