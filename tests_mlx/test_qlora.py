import json
import math
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path

from recursive_mas.contracts import Budget, Cancelled, Limits


def _row(i, *, source_id=None, question=None):
    return {
        "source_id": source_id or f"problem-{i}",
        "question": question or f"Compute problem {i}.",
        "task": "math",
        "provenance": {"source": "synthetic", "row": i},
        "plan": "Count then combine",
        "refined_plan": "Count the values carefully",
        "answer": "The answer is seven",
    }


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _chat_tokenizer():
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers.models.qwen2 import Qwen2Tokenizer

    vocab = {word: i for i, word in enumerate(["<|endoftext|>", *sorted(ByteLevel.alphabet())])}
    tokenizer = Qwen2Tokenizer(vocab=vocab, merges=[])
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}"
        "{% if add_generation_prompt %}assistant {{ 'thinking' if enable_thinking else 'nonthinking' }} {% endif %}"
    )
    return tokenizer


class RoleDataTests(unittest.TestCase):
    def test_source_groups_are_disjoint_reproducible_and_role_expansion_is_local(self):
        from recursive_mlx.training.data import load_splits

        rows = [_row(i) for i in range(8)]
        rows += [
            _row(8, source_id="problem-0", question="A different wording for the same underlying problem."),
            _row(9, question="  COMPUTE  problem 0! "),
            _row(10, question="Take the total of the first ten terms in this series please"),
            _row(11, question="Take the total of the first ten terms in this series now"),
        ]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "source.jsonl"
            _write_jsonl(path, rows)
            original = load_splits(path, role="critic", seed=7)
            _write_jsonl(path, reversed(rows))
            reverse = load_splits(path, role="critic", seed=7)
            planner = load_splits(path, role="planner", seed=7).examples

        splits, reordered = original.examples, reverse.examples
        self.assertNotEqual(original.sha256, reverse.sha256)
        def assignment(rows):
            return {item.source_id: split for split, items in rows.items() for item in items}
        self.assertEqual(assignment(splits), assignment(reordered))
        self.assertEqual(assignment(splits), assignment(planner))
        self.assertEqual(set(splits), {"train", "valid", "test"})
        self.assertTrue(all(splits.values()))
        split_of = assignment(splits)
        self.assertEqual(split_of["problem-0"], split_of["problem-9"])
        self.assertEqual(split_of["problem-10"], split_of["problem-11"])
        example = splits[split_of["problem-0"]][0]
        self.assertEqual(example.target, "Count the values carefully")
        self.assertEqual(example.predecessor, "Count then combine")
        self.assertEqual(example.provenance["source"], "synthetic")

    def test_tokenization_preserves_native_generation_prefix_and_rejects_erased_target(self):
        from recursive_mas.prompts import native_prompt
        from mlx_lm.tokenizer_utils import TokenizerWrapper
        from recursive_mlx.training.data import role_example, tokenize_example

        tokenizer = TokenizerWrapper(_chat_tokenizer())
        example = role_example(_row(0), role="planner")
        result = tokenize_example(example, tokenizer, max_length=512, vocab_size=320)
        prefix = native_prompt(tokenizer, "planner", example.question, has_latent=False).prefix
        self.assertEqual(tuple(prefix), result.ids[:result.offset])
        content = tokenizer.encode(example.target, add_special_tokens=False)
        self.assertEqual(result.ids[result.offset:], tuple(content + [tokenizer.eos_token_id]))
        with self.assertRaisesRegex(ValueError, "truncation.*target"):
            tokenize_example(example, tokenizer, max_length=result.offset, vocab_size=320)
        shortened = tokenize_example(example, tokenizer, max_length=result.offset + 1, vocab_size=320)
        self.assertEqual(shortened.ids[-1], content[0])
        self.assertEqual(shortened.truncated, len(content))
        solver = role_example(_row(0), role="solver", solver_pre_question=True)
        self.assertLess(solver.prompt.index(solver.question), solver.prompt.index(solver.predecessor))

    def test_preflight_rejects_trailing_accumulation_and_paths_that_are_not_local(self):
        from recursive_mlx.training.config import RoleConfig

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "role.json"
            base = {"role": "planner", "model_dir": ".", "dataset": "data.jsonl", "microsteps": 3}
            (path.parent / "data.jsonl").touch()
            path.write_text(json.dumps({**base, "accumulation_steps": 2}))
            with self.assertRaisesRegex(ValueError, "accumulation"):
                RoleConfig.read(path)
            path.write_text(json.dumps({**base, "model_dir": "https://example.invalid/model"}))
            with self.assertRaisesRegex(ValueError, "local"):
                RoleConfig.read(path)

    def test_executable_config_overrides_are_rejected_before_model_load(self):
        from recursive_mlx.training.role import train_role

        with tempfile.TemporaryDirectory() as staging:
            root = Path(staging)
            base = root / "base"
            base.mkdir()
            (root / "data.jsonl").touch()
            config = root / "trial.json"
            config.write_text(json.dumps({"role": "planner", "model_dir": "base",
                                          "dataset": "data.jsonl", "microsteps": 1}))
            args = {"budget": Budget(Limits()), "emit": lambda event: None}
            model_config = base / "config.json"
            model_config.write_text(json.dumps({"model_type": "qwen2", "model_file": "untrusted.py"}))
            with self.assertRaisesRegex(ValueError, "model_file"):
                train_role(config, root / "output", **args)
            model_config.write_text(json.dumps({"model_type": "qwen2"}))
            (base / "tokenizer_config.json").write_text(json.dumps({"chat_template_type": "untrusted"}))
            with self.assertRaisesRegex(ValueError, "chat_template_type"):
                train_role(config, root / "output", **args)

    def test_role_dataset_is_validated_before_allocating_base(self):
        from recursive_mlx.training.role import train_role

        with tempfile.TemporaryDirectory() as staging:
            root = Path(staging)
            base = root / "base"
            base.mkdir()
            (base / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
            rows = [_row(i) for i in range(4)]
            rows[0]["plan"] = ""
            _write_jsonl(root / "data.jsonl", rows)
            config = root / "trial.json"
            config.write_text(json.dumps({"role": "planner", "model_dir": "base",
                                          "dataset": "data.jsonl", "microsteps": 1}))
            with self.assertRaisesRegex(ValueError, "nonempty plan"):
                train_role(config, root / "output", budget=Budget(Limits()), emit=lambda event: None)

    def test_directory_sync_fault_does_not_publish_partial_artifact(self):
        from unittest.mock import patch

        from recursive_mlx.results import StorageUncertain
        from recursive_mlx.training import artifacts

        with tempfile.TemporaryDirectory() as root:
            stage, output = Path(root) / "staged", Path(root) / "adapter"
            stage.mkdir()
            (stage / "payload").write_bytes(b"complete")
            with patch.object(artifacts, "sync_directory", side_effect=OSError("staged sync failed")):
                with self.assertRaisesRegex(OSError, "staged sync failed"):
                    artifacts.publish_directory(stage, output)
            self.assertFalse(output.exists())
            with patch.object(artifacts, "sync_directory", side_effect=[None, OSError("parent sync failed")]):
                with self.assertRaisesRegex(StorageUncertain, "visible"):
                    artifacts.publish_directory(stage, output)
            self.assertEqual((output / "payload").read_bytes(), b"complete")


def _tiny_base(directory):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen2 import Model, ModelArgs

    directory.mkdir()
    config = dict(
        model_type="qwen2", hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, vocab_size=320, rms_norm_eps=1e-6,
        max_position_embeddings=512, rope_theta=10000.0, tie_word_embeddings=True,
        quantization={"bits": 4, "group_size": 64, "mode": "affine"},
    )
    mx.random.seed(4)
    model = Model(ModelArgs.from_dict(config))
    nn.quantize(model, **config["quantization"])
    mx.save_safetensors(str(directory / "model.safetensors"), dict(tree_flatten(model.parameters())))
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    _chat_tokenizer().save_pretrained(str(directory))


class RoleAccumulationTests(unittest.TestCase):
    def test_unequal_microbatches_weight_every_supervised_token_equally(self):
        """Oracle: the closed-form mean squared error over all four tokens and its gradient
        2/N * sum((w.x - y) x); a mean of the two microbatch means would weight the lone token 3x."""
        import mlx.core as mx
        import mlx.nn as nn
        import numpy as np

        from recursive_mlx.training.role import accumulate_microbatches

        model = nn.Linear(2, 1, bias=False)
        model.weight = mx.array([[0.5, -1.0]])

        def token_loss(model, x, y):
            errors = (model(x)[:, 0] - y) ** 2
            return errors.mean(), mx.array(x.shape[0])

        xs = [[[1.0, 2.0]], [[0.0, 1.0], [3.0, -1.0], [2.0, 2.0]]]
        ys = [[4.0], [1.0, 0.0, -2.0]]
        grads, loss, tokens = accumulate_microbatches(
            nn.value_and_grad(model, token_loss), model,
            ((mx.array(x), mx.array(y)) for x, y in zip(xs, ys)))
        x, y = np.array(xs[0] + xs[1]), np.array(ys[0] + ys[1])
        residual = x @ np.array([0.5, -1.0]) - y
        self.assertEqual(tokens, 4)
        self.assertAlmostEqual(loss, float(np.mean(residual ** 2)), places=5)
        np.testing.assert_allclose(np.array(grads["weight"]), [2 / 4 * residual @ x], rtol=1e-6)
        self.assertNotAlmostEqual(loss, float(np.mean([residual[0] ** 2, np.mean(residual[1:] ** 2)])), places=3)

    def test_empty_or_nonfinite_microbatch_is_refused(self):
        import mlx.core as mx
        import mlx.nn as nn

        from recursive_mlx.training.role import accumulate_microbatches

        model = nn.Linear(1, 1, bias=False)
        for loss, count in ((1.0, 0), (float("nan"), 1)):
            with self.subTest(loss=loss, count=count):
                def fixed(model, x):
                    return (model(x) * 0).sum() + loss, mx.array(count)

                with self.assertRaisesRegex(ValueError, "empty or nonfinite"):
                    accumulate_microbatches(nn.value_and_grad(model, fixed), model, [(mx.ones((1, 1)),)])


class RoleTrainingTests(unittest.TestCase):
    def test_actual_quantized_training_reload_and_exact_continuation(self):
        from recursive_mlx import resources
        from recursive_mlx.admission import CapacityError, accelerator_lease

        with ExitStack() as cleanup:
            try:
                cleanup.enter_context(accelerator_lease())
                resources.admit(256 * 1024**2, 4 * 1024**3)
            except CapacityError as exc:
                self.skipTest(str(exc))
            self._train_and_resume()

    def _train_and_resume(self):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from mlx_lm.utils import load_model

        from recursive_mlx.training.artifacts import attach_adapter, base_identity, verify_adapter
        from recursive_mlx.training.role import train_role

        prior = mx.default_device()
        self.addCleanup(mx.set_default_device, prior)
        mx.set_default_device(mx.cpu)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base"
            _tiny_base(base)
            _write_jsonl(root / "source.jsonl", [
                {**_row(i), "plan": "Count then combine" if i % 2 else "Count"} for i in range(8)
            ])
            cfg = {
                "role": "planner", "model_dir": "base", "dataset": "source.jsonl", "microsteps": 4,
                "accumulation_steps": 2, "checkpoint_every": 2, "eval_every": 2, "max_length": 384, "batch_size": 2,
                "rank": 2, "num_layers": 1, "dropout": 0.125, "learning_rate": 0.01, "schedule": "cosine",
            }
            config_path = root / "training.json"
            config_path.write_text(json.dumps(cfg))
            uninterrupted = root / "uninterrupted"
            events = []
            def budget():
                return Budget(Limits(max_context=512, timeout_s=20))
            full = train_role(config_path, uninterrupted, budget=budget(), emit=events.append)
            updates = [e for e in events if e["type"] == "optimizer_update"]
            self.assertEqual([e["update"] for e in updates], [1, 2])
            # Cosine decay over 2 updates, 0.01 * (1 + cos(pi * k / 2)) / 2 for update k + 1.
            for event, k in zip(updates, (0, 1)):
                self.assertAlmostEqual(event["learning_rate"], 0.01 * (1 + math.cos(math.pi * k / 2)) / 2, places=7)
            self.assertEqual(full["final_eval"]["update"], 2)
            self.assertTrue(math.isfinite(full["final_eval"]["loss"]))
            held_out = [json.loads(line) for line in (uninterrupted / "splits" / "test.jsonl").read_text().splitlines()]
            self.assertEqual(full["final_eval"]["supervised_tokens"],
                             sum(len(row["tokens"]) - row["completion_offset"] for row in held_out))
            self.assertFalse((uninterrupted / "adapter" / "test.jsonl").exists())

            interrupted = root / "interrupted"
            stop = False

            def stop_after_checkpoint(event):
                nonlocal stop
                if event["type"] == "training_checkpoint":
                    stop = True

            with self.assertRaises(Cancelled):
                train_role(config_path, interrupted,
                           budget=Budget(Limits(max_context=512, timeout_s=20), cancelled=lambda: stop),
                           emit=stop_after_checkpoint)
            self.assertFalse((interrupted / "adapter").exists())
            resumed = root / "resumed"
            config_path.write_text(json.dumps({**cfg, "resume": "interrupted/checkpoint-1"}))
            stale = interrupted / "checkpoint-2"
            stale.mkdir(mode=0o700)
            refused = []
            with self.assertRaisesRegex(FileExistsError, "checkpoint-2"):
                train_role(config_path, interrupted, budget=budget(), emit=refused.append)
            self.assertNotIn("training_started", [e["type"] for e in refused])
            self.assertEqual(list(stale.iterdir()), [])
            stale.rmdir()
            continuation = train_role(config_path, resumed, budget=budget(), emit=lambda event: None)
            self.assertEqual(continuation["start"], "exact_resume")
            self.assertEqual(continuation["final_eval"], full["final_eval"])
            expected = mx.load(str(uninterrupted / "adapter" / "adapters.safetensors"))
            actual = mx.load(str(resumed / "adapter" / "adapters.safetensors"))
            self.assertEqual(actual.keys(), expected.keys())
            self.assertEqual(set(actual), {f"model.layers.1.self_attn.{p}_proj.lora_{leaf}" for p in "qv" for leaf in "ab"})
            self.assertTrue(all(mx.array_equal(actual[key], expected[key]).item() for key in expected))
            self.assertTrue(all(mx.any(value != 0).item() for key, value in actual.items() if key.endswith(".lora_b")))
            baseline_state = mx.load(str(uninterrupted / "checkpoint-2" / "tensors.safetensors"))
            resumed_state = mx.load(str(resumed / "checkpoint-2" / "tensors.safetensors"))
            self.assertTrue(all(mx.array_equal(tensor, resumed_state[key]).item()
                                for key, tensor in baseline_state.items()))

            artifact = resumed / "adapter"
            base_sha256 = base_identity(base).model_sha256
            manifest = verify_adapter(artifact, base_sha256=base_sha256, role="planner")
            with self.assertRaisesRegex(ValueError, "base"):
                verify_adapter(artifact, base_sha256="0" * 64, role="planner")
            model, _ = load_model(base)
            frozen = dict(tree_flatten(model.parameters()))
            incompatible = {**manifest, "tensors": dict(manifest["tensors"])}
            name = next(iter(incompatible["tensors"]))
            incompatible["tensors"][name] = {"dtype": "F16", "shape": [1, 2]}
            with self.assertRaisesRegex(ValueError, "shapes or dtypes"):
                attach_adapter(model, artifact, incompatible)
            self.assertIsInstance(model.layers[-1].self_attn.q_proj, nn.QuantizedLinear)
            attach_adapter(model, artifact, manifest)
            self.assertIsInstance(model.layers[-1].self_attn.q_proj.linear, nn.QuantizedLinear)
            reloaded = dict(tree_flatten(model.parameters()))
            for key, value in frozen.items():
                wrapped = key
                for projection in ("q_proj", "v_proj"):
                    prefix = f"model.layers.1.self_attn.{projection}."
                    if key.startswith(prefix):
                        wrapped = key.replace(prefix, prefix + "linear.")
                self.assertIs(reloaded[wrapped], value, key)
            self.assertTrue(all(mx.array_equal(reloaded[key], expected[key]).item() for key in expected))
            logits = model(mx.array([[2, 3, 4]], dtype=mx.int32))
            self.assertTrue(mx.isfinite(logits[:, -1]).all().item())

            config_path.write_text(json.dumps({**cfg, "warm_start": "resumed/adapter"}))
            warm = train_role(config_path, root / "warm", budget=budget(), emit=lambda event: None)
            self.assertEqual(warm["start"], "warm_start")
            self.assertEqual(warm["updates"], 2)
            self.assertEqual(warm["warm_start_adapter_sha256"], manifest["adapter_sha256"])
            config_path.write_text(json.dumps({**cfg, "resume": "warm/checkpoint-2"}))
            warm_resumed = train_role(config_path, root / "warm-resumed", budget=budget(), emit=lambda event: None)
            self.assertEqual(warm_resumed["start"], "exact_resume")
            self.assertEqual(warm_resumed["warm_start_adapter_sha256"], manifest["adapter_sha256"])
            config_path.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(FileExistsError, "adapter"):
                train_role(config_path, resumed, budget=budget(), emit=lambda event: None)

            manifest_file = artifact / "adapter_manifest.json"
            forged_base = "0" * 64
            manifest_file.write_text(json.dumps({**manifest, "base_sha256": forged_base}))
            with self.assertRaisesRegex(ValueError, "header binding"):
                verify_adapter(artifact, base_sha256=forged_base, role="planner")
            manifest_file.write_text(json.dumps(manifest))
            weights = artifact / "adapters.safetensors"
            with weights.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "hash"):
                verify_adapter(artifact, base_sha256=base_sha256, role="planner")
