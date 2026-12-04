import unittest
from importlib import import_module

import mlx.core as mx
from mlx.utils import tree_flatten

from recursive_mas.contracts import Budget, Cancelled, Limits
from recursive_mlx.backend import Backend
from recursive_mlx.batching import BatchStage, greedy_batch
from recursive_mlx.engine import _greedy


FAMILIES = ("qwen3", "qwen2", "llama")


def _backend(family, *, identity=False, sliding=False):
    mod = import_module(f"mlx_lm.models.{family}")
    config = dict(
        model_type=family, hidden_size=8, num_hidden_layers=2, intermediate_size=16,
        num_attention_heads=2, rms_norm_eps=1e-6, vocab_size=32, head_dim=4,
        num_key_value_heads=1, max_position_embeddings=128, rope_theta=10000.0,
        tie_word_embeddings=identity or family == "qwen3",
    )
    if sliding:
        config.update(layer_types=["full_attention", "sliding_attention"], sliding_window=4)
    model = mod.Model(mod.ModelArgs.from_dict(config))
    weights = []
    for i, (name, value) in enumerate(tree_flatten(model.parameters())):
        if identity and name == "model.embed_tokens.weight":
            value = mx.concatenate((mx.eye(8), mx.zeros((24, 8))))
        elif identity and name.endswith(("o_proj.weight", "down_proj.weight")):
            value = mx.zeros_like(value)
        elif not name.endswith("norm.weight"):
            value = mx.random.uniform(-0.45, 0.45, value.shape, key=mx.random.key(i))
        weights.append((name, value))
    model.load_weights(weights)
    model.eval()
    mx.eval(model.parameters())
    return Backend(model)


def _budget(**limits):
    return Budget(Limits(**({"max_samples": 3, "max_tokens": 4, "max_context": 32} | limits)))


class BatchTests(unittest.TestCase):
    def test_padded_latent_stages_match_unpadded_oracle(self):
        for family in FAMILIES:
            backend = _backend(family)
            prompts = [backend.embed(ids) for ids in ([1, 5, 2, 7, 4], [6], [0, 4, 2])]
            # Continuous data, not a token prefix that can be re-embedded or reused.
            prompts[2] = prompts[2] + mx.linspace(-0.25, 0.4, 24).reshape(1, 3, 8)
            for order, chunk in (((0, 1, 2), None), ((2, 0, 1), 2)):
                with self.subTest(family=family, order=order, chunk=chunk):
                    stage = BatchStage(backend, _budget(), chunk_size=chunk)
                    inputs = [prompts[i] for i in order]
                    lengths = [row.shape[1] for row in inputs]
                    actual = stage.prefill(inputs)
                    for step in range(3):
                        expected = mx.concatenate([backend.hidden(row)[:, -1:] for row in inputs])
                        self.assertEqual(actual.dtype, inputs[0].dtype)
                        self.assertTrue(mx.allclose(actual, expected, atol=1e-5, rtol=1e-4).item())
                        if step < 2:
                            pending = mx.tanh(actual + step)
                            inputs = [mx.concatenate((row, pending[i:i + 1]), axis=1)
                                      for i, row in enumerate(inputs)]
                            actual = stage.append(pending)
                    # Padded width 5 runs as one prefill pass, or ceil(5 / 2) = 3 chunks.
                    self.assertEqual(stage.observation()["rows"], [
                        {"consumed_positions": length + 2, "decoder_positions": 7,
                         "prefill_chunks": 1 if chunk is None else 3}
                        for length in lengths
                    ])

    def test_greedy_batch_one_and_vectors_match_scalar(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                backend = _backend(family)
                prompts = [[6, 1, 7, 5], [3, 2]]
                oracle = [_greedy(backend, backend.embed(ids), 4, None, _budget())
                          for ids in prompts]
                self.assertEqual(greedy_batch(backend, prompts[:1], 4, None, _budget()), oracle[:1])
                self.assertEqual(greedy_batch(backend, prompts, 4, None, _budget()), oracle)

    def test_finished_rows_do_not_consume_eos_or_perturb_other_rows(self):
        for family in FAMILIES:
            backend = _backend(family, identity=True)
            prompts = [[0, 7, 6, 5, 2], [0, 3], [4]]
            expected = [[2], [3] * 4, [4] * 4]
            for order in ((0, 1, 2), (2, 0, 1), (1, 2, 0)):
                with self.subTest(family=family, order=order):
                    batch = [prompts[i] for i in order]
                    reports = []
                    tokens = greedy_batch(backend, batch, 4, 2, _budget(), observe=reports.append)
                    oracle = [_greedy(backend, backend.embed(ids), 4, 2, _budget()) for ids in batch]
                    self.assertEqual(tokens, [expected[i] for i in order])
                    self.assertEqual(tokens, oracle)
                    self.assertEqual(reports[0]["rows"], [
                        {"consumed_positions": len(ids) + len(row) - 1,
                         "decoder_positions": 5 + len(row) - 1, "prefill_chunks": 1}
                        for ids, row in zip(batch, tokens)
                    ])
                    # Two layers, K and V, three rows, 256 backing positions,
                    # one KV head of width four and float32 cache elements.
                    self.assertEqual(reports[0]["cache_bytes"], 2 * 2 * 3 * 256 * 4 * 4)

    def test_row_dropped_at_first_token_keeps_attention_rows_on_scalar_path(self):
        # Real attention: after a row emits EOS and the cache filters it out, the
        # remaining rows must still match independent per-row greedy decoding.
        prompts = [[0, 7, 6, 5, 2], [0, 3], [4, 9, 1]]
        for family in FAMILIES:
            backend = _backend(family)
            free = [_greedy(backend, backend.embed(ids), 4, None, _budget()) for ids in prompts]
            choices = [(row, free[row][0]) for row in range(len(prompts))
                       if all(free[row][0] not in free[other] for other in range(len(prompts)) if other != row)]
            self.assertTrue(choices, family)
            for dropped, eos in choices:
                oracle = [_greedy(backend, backend.embed(ids), 4, eos, _budget()) for ids in prompts]
                self.assertEqual(oracle[dropped], [eos])
                self.assertTrue(all(len(oracle[row]) == 4 for row in range(len(prompts)) if row != dropped))
                for order in ((0, 1, 2), (2, 0, 1), (1, 2, 0)):
                    with self.subTest(family=family, dropped=dropped, order=order):
                        batch = [prompts[i] for i in order]
                        self.assertEqual(greedy_batch(backend, batch, 4, eos, _budget()),
                                         [oracle[i] for i in order])

    def test_batched_edges_keep_the_scalar_source_dtype_and_overflow_check(self):
        import tempfile
        from pathlib import Path

        from recursive_mlx.batch_runtime import run_batch
        from recursive_mlx.bundle import validate_bundle
        from recursive_mlx.runner import execute_sample, load_roles
        from test_runner import make_bundle

        limits = Limits(rounds=2, latent_steps=2, max_tokens=3, max_context=256, max_samples=2)
        with tempfile.TemporaryDirectory() as folder:
            data, root, _ = validate_bundle(make_bundle(Path(folder)), schema=2)
            roles, inner, outer = load_roles(root, data, Budget(limits), 256 * 1024**2)
        # Scalar reference rule: non-feedback edges emit the source embedding dtype (float16 here),
        # so an edge whose values exceed float16 must be refused at the link on both paths.
        roles["planner"].model.set_dtype(mx.float16)
        link = outer["outer_12"]
        link.ln_target.weight = link.ln_target.weight * 1e6
        with self.assertRaisesRegex(ValueError, "non-finite link output"):
            execute_sample(roles, inner, outer, "hello", Budget(limits), cache="ordinary")
        with self.assertRaisesRegex(ValueError, "non-finite link output"):
            run_batch(roles, inner, outer, ["hello", "hello hello"], Budget(limits), chat_date=None,
                      chunk_size=None, emit=lambda *_: None, task="math")

    def test_empty_over_limit_and_unsupported_batches_fail(self):
        backend = _backend("qwen3")
        cases = (
            ([], 4, _budget(), "empty"),
            ([[1], []], 4, _budget(), "empty"),
            ([[1], [2]], 4, _budget(max_samples=1), "batch"),
            ([[1, 2, 3]], 4, _budget(max_context=6), "context"),
            ([[1]], 5, _budget(), "token"),
            ([[1]], 0, _budget(), "token"),
            ([[32]], 4, _budget(), "token"),
        )
        for prompts, tokens, budget, error in cases:
            with self.subTest(prompts=prompts, tokens=tokens, error=error):
                with self.assertRaisesRegex(ValueError, error):
                    greedy_batch(backend, prompts, tokens, None, budget)
        with self.assertRaisesRegex(ValueError, "ordinary KV"):
            greedy_batch(_backend("llama", sliding=True), [[1], [2, 3]], 4, None, _budget())

    def test_nonfinite_logits_in_one_row_abort_the_batch(self):
        backend = _backend("qwen3", identity=True)
        bad = backend.embed([3]) * mx.inf
        with self.assertRaisesRegex(ValueError, "non-finite.*logits"):
            greedy_batch(backend, [backend.embed([1, 2]), bad], 4, None, _budget())

    def test_cancellation_before_prefill_and_during_selection(self):
        backend = _backend("qwen3")
        with self.assertRaises(Cancelled):
            greedy_batch(backend, [[1], [2, 3]], 4, None,
                         Budget(_budget().limits, cancelled=lambda: True))

        cancelled = False
        real_logits = backend.logits

        def logits(hidden):
            nonlocal cancelled
            cancelled = True
            return real_logits(hidden)

        backend.logits = logits
        with self.assertRaises(Cancelled):
            greedy_batch(backend, [[1], [2, 3]], 1, None,
                         Budget(_budget().limits, cancelled=lambda: cancelled))
