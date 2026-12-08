"""Native pipeline integration with local, randomly initialized synthetic models."""

import importlib.util
import json
import math
import random
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path

from recursive_mas.contracts import Budget, Cancelled, Limits


def _json(path, record):
    path.write_text(json.dumps(record), encoding="utf-8")


def _rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _budget(cancelled=lambda: False):
    result = Budget(Limits(max_context=256, timeout_s=30), cancelled=cancelled)
    result.memory_budget_bytes = 256 * 1024**2
    return result


class LinkDataTests(unittest.TestCase):
    def test_inner_mask_prefers_latent_to_loss_and_rejects_padding(self):
        from recursive_mlx.training.link_data import prepare_inner

        data = {"input_ids": [1, 2, 3, 4], "loss_mask": [0, 1, 1, 1], "latent_mask": [1, 0, 1, 0]}
        kwargs = {"role": "planner", "tokenizer": None, "vocab_size": 8, "max_length": 3}
        picked = prepare_inner(data, **kwargs)
        self.assertEqual(picked.input_ids, (1, 2, 3))
        self.assertEqual(picked.supervised_tokens, 1)
        self.assertEqual(prepare_inner({k: v for k, v in data.items() if k != "latent_mask"},
                                       **kwargs).supervised_tokens, 2)
        with self.assertRaisesRegex(ValueError, "unpadded"):
            prepare_inner({**data, "attention_mask": [1, 1, 1, 0]}, **kwargs)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            prepare_inner({**data, "input_ids": [1, 2, 3, -100]}, **kwargs)

    def test_template_boundary_is_gold_even_if_generation_adds_extra_scaffold(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import PreTrainedTokenizerFast
        from recursive_mlx.training.link_data import prepare_outer

        vocab = {word: i for i, word in enumerate(("[UNK]", "solver-target", "eos", "scaffold", "critic-target"))}
        raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        raw.pre_tokenizer = WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]")
        tokenizer.chat_template = (
            "{% for m in messages %}{{ m.role }} {{ m.content }} "
            "{% if m.role == 'assistant' %}eos {% endif %}{% endfor %}"
            "{% if add_generation_prompt %}assistant scaffold scaffold scaffold {% endif %}"
        )
        roles = {role: (tokenizer, len(vocab)) for role in ("planner", "critic", "solver")}
        gold = {"question": "What?", "plan": "Try", "refined_plan": "critic-target", "answer": "solver-target"}
        packed = prepare_outer(gold, roles=roles, max_length=256, rounds=2)
        for stage, content in ((packed.solver, 1), (packed.refiner, 4)):
            self.assertEqual(stage.input_ids[stage.assistant_start:], (content, 2))
            self.assertLess(stage.slot_index, stage.assistant_start)
        self.assertIsNotNone(packed.feedback_planner.slot_index)
        with self.assertRaisesRegex(ValueError, "reserved"):
            prepare_outer({**gold, "answer": "<<LATENT_REFINED_SLOT>>"}, roles=roles, max_length=256, rounds=1)
        with self.assertRaisesRegex(ValueError, "slot"):
            prepare_outer(gold, roles=roles, max_length=3, rounds=1)

    def test_system_rejecting_template_trains_on_the_reference_merged_user_turn(self):
        from jinja2 import TemplateError
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import PreTrainedTokenizerFast

        from recursive_mas import prompts
        from recursive_mlx.training.link_data import _assistant_turn, prepare_outer

        vocab = {word: i for i, word in enumerate(("[UNK]", "solver-target", "critic-target"))}
        body = "{% for m in messages %}<{{ m.role }}> {{ m.content }} </{{ m.role }}> {% endfor %}"

        def tokenizer(template):
            raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
            raw.pre_tokenizer = WhitespaceSplit()
            result = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]")
            result.chat_template = template
            return result

        rejecting = tokenizer("{% if messages[0].role == 'system' %}{{ raise_exception("
                              "'Conversation roles must alternate user/assistant/user/assistant/...') }}"
                              "{% endif %}" + body)
        accepting = tokenizer(body)
        # The prompt carries edge whitespace; reference training (train/data.py) merges the rejected
        # system turn as "system\n\nuser" and strips the merged text.
        prompt = prompts.build_deliberation_reflector_prompt("What?")
        self.assertNotEqual(prompt, prompt.strip())
        expected = accepting.apply_chat_template(
            [{"role": "user", "content": f"{prompts.SYSTEM_PROMPT}\n\n{prompt}".strip()},
             {"role": "assistant", "content": "solver-target"}], tokenize=False)
        self.assertEqual(_assistant_turn(rejecting, prompt, "solver-target", "26 Jul 2024"), expected)
        with self.assertRaisesRegex(TemplateError, "unsupported message layout"):
            _assistant_turn(tokenizer("{{ raise_exception('unsupported message layout') }}"),
                            prompt, "solver-target", "26 Jul 2024")
        roles = {role: (rejecting, len(vocab)) for role in ("planner", "critic", "solver")}
        gold = {"question": "What?", "plan": "Try", "refined_plan": "critic-target", "answer": "solver-target"}
        packed = prepare_outer(gold, roles=roles, max_length=512, rounds=2)
        for stage, content in ((packed.solver, 1), (packed.refiner, 2)):
            self.assertEqual(stage.input_ids[stage.assistant_start:stage.assistant_end], (content,))

    def test_pretokenized_outer_crops_only_before_live_slot(self):
        from recursive_mlx.training.link_data import prepare_outer

        slots = {"input_ids": [1, 2, 3, 4, 5], "assistant_start": 3, "slot_index": 3}
        row = {"stages": {"planner": {"input_ids": [0, 1], "assistant_start": 1},
                         "refiner": slots, "solver": slots}}
        roles = dict.fromkeys(("planner", "critic", "solver"), (None, 8))
        packed = prepare_outer(row, roles=roles, max_length=3, rounds=1)
        self.assertEqual(packed.solver.input_ids, (4, 5))
        self.assertEqual(packed.solver.slot_index, 0)
        self.assertEqual(packed.solver.assistant_start, 0)
        with self.assertRaisesRegex(ValueError, "slot"):
            prepare_outer(row, roles=roles, max_length=2, rounds=1)


_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("accelerate") is not None


def _reference_epoch(size, batch):
    """Batch sizes the reference DataLoader(shuffle=True, drop_last=True) yields in one epoch."""
    import torch

    loader = torch.utils.data.DataLoader(list(range(size)), batch_size=batch, shuffle=True, drop_last=True)
    return [len(rows) for rows in loader]


def _reference_windows(size, batch, accumulation, updates):
    """Microbatches per optimizer step in the reference train_inner loop under real Accelerate."""
    import torch
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState, GradientState

    accelerator = Accelerator(gradient_accumulation_steps=accumulation, cpu=True)
    try:
        model = accelerator.prepare(torch.nn.Linear(1, 1))
        loader = accelerator.prepare(torch.utils.data.DataLoader(
            list(range(size)), batch_size=batch, shuffle=True, drop_last=True))
        windows, count = [], 0
        while len(windows) < updates:
            for _ in loader:
                with accelerator.accumulate(model):
                    count += 1
                    if accelerator.sync_gradients:
                        windows.append(count)
                        count = 0
            # A full pass leaves no partial window: Accelerate syncs at the end of the loader.
        return windows[:updates]
    finally:
        AcceleratorState._reset_state(True)
        GradientState._reset_state()


class DropLastSamplerTests(unittest.TestCase):
    """Oracle: the real torch DataLoader(shuffle=True, drop_last=True) batch structure."""

    def sampler(self, size, batch, seed=3):
        import numpy as np

        from recursive_mlx.training.train_links import _Sampler

        return _Sampler(size, batch, np.random.default_rng(seed))

    @unittest.skipUnless(_TORCH, "reference loader oracle requires torch and accelerate")
    def test_each_epoch_yields_only_full_disjoint_batches(self):
        for size, batch in ((5, 2), (5, 4), (4, 2), (6, 3), (10, 2)):
            with self.subTest(size=size, batch=batch):
                expected = _reference_epoch(size, batch)
                sampler = self.sampler(size, batch)
                for epoch in range(3):
                    drawn = [sampler.take() for _ in expected]
                    self.assertEqual(sampler.epoch, epoch)
                    self.assertTrue(sampler.epoch_finished)
                    self.assertEqual([len(b) for b in drawn], expected)
                    flat = [i for b in drawn for i in b]
                    self.assertEqual(len(set(flat)), len(flat))
                    self.assertTrue(set(flat) <= set(range(size)))

    def test_dataset_smaller_than_one_batch_is_refused(self):
        if _TORCH:
            self.assertEqual(_reference_epoch(3, 4), [])  # the reference raises "Dataloader is empty"
        with self.assertRaisesRegex(ValueError, "smaller than one batch"):
            self.sampler(3, 4)

    @unittest.skipUnless(_TORCH, "Accelerate gradient oracle requires torch and accelerate")
    def test_inner_gradient_scale_matches_accelerate_backward(self):
        import torch
        from accelerate import Accelerator
        from accelerate.state import AcceleratorState, GradientState

        from recursive_mlx.training.optim import inner_gradient_scale

        for accumulation in (1, 2, 3):
            with self.subTest(accumulation=accumulation):
                accelerator = Accelerator(gradient_accumulation_steps=accumulation, cpu=True)
                try:
                    model = accelerator.prepare(torch.nn.Linear(2, 1, bias=False))
                    with torch.no_grad():
                        model.weight.copy_(torch.tensor([[0.5, -1.0]]))
                    with accelerator.accumulate(model):
                        loss = (model(torch.tensor([[3.0, 4.0]])) ** 2).sum()
                        # train_inner.py: accelerator.backward(outputs["loss"] / args.grad_accum_steps)
                        accelerator.backward(loss / accumulation)
                    raw = 2 * (0.5 * 3.0 - 1.0 * 4.0) * torch.tensor([[3.0, 4.0]])
                    torch.testing.assert_close(model.weight.grad, raw * inner_gradient_scale(accumulation))
                finally:
                    AcceleratorState._reset_state(True)
                    GradientState._reset_state()

    def test_restore_mid_epoch_and_at_epoch_end_continues_identically(self):
        from types import SimpleNamespace

        # N=9, batch 2 -> 4 batches/epoch; accumulation 2 -> windows of 2 batches, 2 updates/epoch.
        cfg = SimpleNamespace(batch_size=2, accumulation_steps=2)
        for update in (1, 2, 3):
            with self.subTest(update=update):
                original = self.sampler(9, 2)
                for _ in range(update * 2):
                    original.take()
                progress = SimpleNamespace(update=update, sampler_epoch=original.epoch,
                                           sampler_cursor=original.cursor,
                                           sampler_permutation=original.permutation)
                resumed = self.sampler(9, 2, seed=99)
                resumed.restore(progress, cfg)
                resumed.generator.bit_generator.state = original.generator.bit_generator.state
                self.assertEqual([resumed.take() for _ in range(6)], [original.take() for _ in range(6)])
        stale = self.sampler(5, 2)
        old_tail = SimpleNamespace(update=3, sampler_epoch=0, sampler_cursor=5,
                                   sampler_permutation=(0, 1, 2, 3, 4))
        with self.assertRaisesRegex(ValueError, "update boundary"):
            stale.restore(old_tail, SimpleNamespace(batch_size=2, accumulation_steps=1))


class LinkRecipeTests(unittest.TestCase):
    def test_reference_recipe_fields_are_required_before_any_model_load(self):
        from recursive_mlx.training.train_links import train_links

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = root / "config.json"
            _json(cfg, {"bundle": "bundle.json", "dataset": "train.jsonl", "updates": 1, "role": "planner"})
            with self.assertRaisesRegex(ValueError, "accumulation_steps, batch_size, max_length, schedule, warmup_steps"):
                train_links("inner_train", cfg, root / "inner", budget=_budget(), emit=lambda _: None)
            _json(cfg, {"bundle": "bundle.json", "dataset": "train.jsonl", "updates": 1, "schedule": "cosine",
                        "warmup_steps": 1, "batch_size": 2, "max_length": 64})
            with self.assertRaisesRegex(ValueError, "recipe fields: rounds"):
                train_links("outer_train", cfg, root / "outer", budget=_budget(), emit=lambda _: None)
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["config.json"])


class ReferenceScheduleTests(unittest.TestCase):
    """Real native link training against the reference loader/Accelerate update windows."""

    def run_training(self, body):
        import mlx.core as mx
        import numpy as np

        from recursive_mlx.admission import CapacityError, accelerator_lease
        from recursive_mlx.resources import admit
        from test_runner import make_bundle

        with ExitStack() as cleanup:
            try:
                cleanup.enter_context(accelerator_lease())
                admit(256 * 1024**2, 4 * 1024**3)
            except CapacityError as exc:
                self.skipTest(str(exc))
            root = Path(cleanup.enter_context(tempfile.TemporaryDirectory()))
            cleanup.callback(mx.set_default_device, mx.default_device())
            cleanup.callback(random.setstate, random.getstate())
            cleanup.callback(np.random.set_state, np.random.get_state())
            mx.set_default_device(mx.cpu)
            (root / "bundle").mkdir()
            make_bundle(root / "bundle")
            body(root)

    @unittest.skipUnless(_TORCH, "reference Accelerate oracle requires torch and accelerate")
    def test_inner_windows_and_mid_epoch_resume_follow_the_reference_loader(self):
        import mlx.core as mx

        from recursive_mlx.training.train_links import train_links

        def body(root):
            cfg_path = root / "config.json"
            recipe = {"bundle": "bundle/bundle.json", "dataset": "train.jsonl", "role": "planner",
                      "schedule": "cosine", "warmup_steps": 1, "max_length": 64, "learning_rate": 0.01}
            for size, batch, accumulation, updates in ((10, 2, 2, 4), (7, 2, 3, 2), (5, 4, 1, 2)):
                with self.subTest(size=size, batch=batch, accumulation=accumulation):
                    _rows(root / "train.jsonl", [{"input_ids": [4 + i % 20, 2, 3], "loss_mask": [0, 0, 1]}
                                                 for i in range(size)])
                    _json(cfg_path, {**recipe, "updates": updates, "batch_size": batch,
                                     "accumulation_steps": accumulation})
                    events = []
                    train_links("inner_train", cfg_path, root / f"w-{size}-{batch}", budget=_budget(), emit=events.append)
                    self.assertEqual([e["microbatches"] for e in events if e["type"] == "optimizer_update"],
                                     _reference_windows(size, batch, accumulation, updates))
            # N=10, batch 2, accumulation 2: checkpoint-1 sits mid-epoch at sampler position 4 of 10.
            _rows(root / "train.jsonl", [{"input_ids": [4 + i, 2, 3], "loss_mask": [0, 0, 1]} for i in range(10)])
            config = {**recipe, "updates": 4, "batch_size": 2, "accumulation_steps": 2, "checkpoint_every": 1}
            _json(cfg_path, config)
            train_links("inner_train", cfg_path, root / "whole", budget=_budget(), emit=lambda _: None)
            stopped = []
            with self.assertRaises(Cancelled):
                train_links("inner_train", cfg_path, root / "cut", budget=_budget(lambda: bool(stopped)),
                            emit=lambda e: stopped.append(e) if e["type"] == "training_checkpoint" else None)
            _json(cfg_path, {**config, "resume": "cut/checkpoint-1"})
            resumed = train_links("inner_train", cfg_path, root / "resumed", budget=_budget(), emit=lambda _: None)
            self.assertEqual((resumed["start"], resumed["resumed_update"]), ("exact_resume", 1))
            whole, again = (mx.load(str(root / run / "links" / "inner_planner.safetensors")) for run in ("whole", "resumed"))
            self.assertTrue(all(mx.array_equal(whole[k], again[k]).item() for k in whole))
            # Native training aborts on an invalid sample instead of the reference's skip-and-rescale.
            _rows(root / "train.jsonl", [{"input_ids": [4, 2, 3], "loss_mask": [0, 0, 1]},
                                         {"input_ids": [4, 2, -100], "loss_mask": [0, 0, 1]}])
            _json(cfg_path, {**recipe, "updates": 1, "warmup_steps": 0, "batch_size": 2, "accumulation_steps": 1})
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                train_links("inner_train", cfg_path, root / "invalid", budget=_budget(), emit=lambda _: None)
            self.assertFalse((root / "invalid" / "links").exists())

        self.run_training(body)

    def test_real_link_updates_leave_every_loaded_decoder_parameter_bit_identical(self):
        from unittest import mock

        import numpy as np
        from mlx.utils import tree_flatten

        from recursive_mlx import runner
        from recursive_mlx.training.train_links import train_links

        def snapshot(modules):
            return {name: {key: np.array(value) for key, value in tree_flatten(module.parameters())}
                    for name, module in modules.items()}

        def body(root):
            loaded = {}
            real = runner.load_roles

            def spy(*args, **kwargs):
                roles, inner, outer = real(*args, **kwargs)
                loaded.update(roles=roles, inner=inner, decoders=snapshot({r: b.model for r, b in roles.items()}),
                              links=snapshot(inner))
                return roles, inner, outer

            cfg_path = root / "config.json"
            _rows(root / "train.jsonl", [{"input_ids": [4 + i, 2, 3], "loss_mask": [0, 0, 1]} for i in range(4)])
            _json(cfg_path, {"bundle": "bundle/bundle.json", "dataset": "train.jsonl", "role": "planner",
                             "updates": 2, "schedule": "constant", "warmup_steps": 0, "batch_size": 2,
                             "accumulation_steps": 1, "max_length": 64, "learning_rate": 0.05})
            with mock.patch.object(runner, "load_roles", spy):
                train_links("inner_train", cfg_path, root / "trained", budget=_budget(), emit=lambda _: None)
            after = snapshot({r: b.model for r, b in loaded["roles"].items()})
            for role, params in loaded["decoders"].items():
                for key, value in params.items():
                    np.testing.assert_array_equal(after[role][key], value, err_msg=f"{role}.{key}")
            trained = snapshot(loaded["inner"])["planner"]
            self.assertTrue(any(not np.array_equal(trained[k], v) for k, v in loaded["links"]["planner"].items()))

        self.run_training(body)

    def test_outer_checkpoint_continuation_matches_uninterrupted_training(self):
        import mlx.core as mx

        from recursive_mlx.training.train_links import train_links

        def body(root):
            cfg_path = root / "config.json"
            _rows(root / "train.jsonl", [{"question": q, "plan": "hello {", "refined_plan": "hello {", "answer": "hello {"}
                                         for q in ("hello", "hello hello", "hello hello hello")])
            config = {"bundle": "bundle/bundle.json", "dataset": "train.jsonl", "updates": 3, "rounds": 2,
                      "max_latent_tokens": 2, "schedule": "constant", "warmup_steps": 0, "batch_size": 2,
                      "max_length": 192, "learning_rate": 0.01, "checkpoint_every": 1}
            _json(cfg_path, config)
            train_links("outer_train", cfg_path, root / "whole", budget=_budget(), emit=lambda _: None)
            stopped = []
            with self.assertRaises(Cancelled):
                train_links("outer_train", cfg_path, root / "cut", budget=_budget(lambda: bool(stopped)),
                            emit=lambda e: stopped.append(e) if e["type"] == "training_checkpoint" else None)
            _json(cfg_path, {**config, "resume": "cut/checkpoint-1"})
            resumed = train_links("outer_train", cfg_path, root / "resumed", budget=_budget(), emit=lambda _: None)
            self.assertEqual((resumed["start"], resumed["resumed_update"]), ("exact_resume", 1))
            for edge in ("outer_12", "outer_23", "outer_31"):
                whole, again = (mx.load(str(root / run / "links" / f"{edge}.safetensors")) for run in ("whole", "resumed"))
                self.assertTrue(all(mx.array_equal(whole[k], again[k]).item() for k in whole), edge)

        self.run_training(body)


class LinkLifecycleTests(unittest.TestCase):
    def test_inner_exact_resume_and_outer_directed_identity(self):
        from recursive_mlx.admission import CapacityError, accelerator_lease
        from recursive_mlx.resources import admit

        with ExitStack() as cleanup:
            try:
                cleanup.enter_context(accelerator_lease())
                admit(256 * 1024**2, 4 * 1024**3)
            except CapacityError as exc:
                self.skipTest(str(exc))
            self._run_lifecycle(cleanup)

    def _run_lifecycle(self, cleanup):
        import mlx.core as mx
        import numpy as np

        from recursive_mas.catalog import SEQUENTIAL_EDGES
        from recursive_mlx.bundle import sha256
        from recursive_mlx.links import load_link
        from recursive_mlx.training.train_links import train_links
        from test_runner import make_bundle

        cleanup.callback(mx.set_default_device, mx.default_device())
        cleanup.callback(random.setstate, random.getstate())
        cleanup.callback(np.random.set_state, np.random.get_state())
        key = mx.random.state[0].tolist()

        def restore_mlx():
            state = mx.random.state[0]
            state[:] = mx.array(key, dtype=mx.uint32)
            mx.eval(state)

        cleanup.callback(restore_mlx)
        mx.set_default_device(mx.cpu)
        mx.random.seed(4)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            bundle = root / "bundle"
            bundle.mkdir()
            manifest = json.loads(make_bundle(bundle).read_text())
            cfg_path = root / "config.json"
            base = {"bundle": "bundle/bundle.json", "dataset": "train.jsonl", "updates": 2,
                    "checkpoint_every": 1, "max_length": 192, "learning_rate": 0.01,
                    "schedule": "constant", "warmup_steps": 0}
            _rows(root / "train.jsonl", [{"input_ids": [i, 2, 3], "loss_mask": [0, 0, 1]} for i in (4, 5, 6)])
            inner = {**base, "role": "planner", "batch_size": 2, "accumulation_steps": 3}
            _json(cfg_path, inner)
            too_small = _budget()
            too_small.memory_budget_bytes = 1
            with self.assertRaisesRegex(MemoryError, "estimated link training"):
                train_links("inner_train", cfg_path, root / "unadmitted", budget=too_small, emit=lambda _: None)
            self.assertFalse((root / "unadmitted").exists())
            events = []
            full = train_links("inner_train", cfg_path, root / "full", budget=_budget(), emit=events.append)
            self.assertEqual(full["updates"], 2)
            # Reference DataLoader(drop_last=True): 3 rows at batch 2 give one batch per epoch,
            # and Accelerate steps on that short accumulation window at the epoch end.
            self.assertEqual(full["examples"], 4)
            self.assertEqual(full["supervised_tokens"], 4)
            self.assertTrue(math.isfinite(full["loss"]))
            self.assertEqual([r["microbatches"] for r in events if r["type"] == "optimizer_update"], [1, 1])

            def stop(event):
                if event["type"] == "training_checkpoint":
                    stopped.append(event)

            stopped = []
            with self.assertRaises(Cancelled):
                train_links("inner_train", cfg_path, root / "interrupted", budget=_budget(lambda: bool(stopped)), emit=stop)
            self.assertFalse((root / "interrupted" / "links").exists())
            _json(cfg_path, {**inner, "resume": "interrupted/checkpoint-1"})
            # A partial later checkpoint must refuse a same-directory resume before any update runs.
            stale = root / "interrupted" / "checkpoint-2"
            stale.mkdir(mode=0o700)
            refused = []
            with self.assertRaisesRegex(FileExistsError, "checkpoint-2"):
                train_links("inner_train", cfg_path, root / "interrupted", budget=_budget(), emit=refused.append)
            self.assertNotIn("optimizer_update", [e["type"] for e in refused])
            self.assertEqual(list(stale.iterdir()), [])
            stale.rmdir()
            same = train_links("inner_train", cfg_path, root / "interrupted", budget=_budget(), emit=lambda _: None)
            self.assertEqual(same["start"], "exact_resume")
            same_weights = mx.load(str(root / "interrupted" / "links" / "inner_planner.safetensors"))
            full_same = mx.load(str(root / "full" / "links" / "inner_planner.safetensors"))
            self.assertTrue(all(mx.array_equal(full_same[key], same_weights[key]).item() for key in full_same))
            continued = train_links("inner_train", cfg_path, root / "continued", budget=_budget(), emit=lambda _: None)
            self.assertEqual(continued["start"], "exact_resume")
            exported = root / "continued" / "links" / "inner_planner.safetensors"
            initial = mx.load(str(bundle / manifest["roles"]["planner"]["inner"]))
            full_weights = mx.load(str(root / "full" / "links" / exported.name))
            resumed = mx.load(str(exported))
            self.assertTrue(all(mx.array_equal(full_weights[key], resumed[key]).item() for key in initial))
            self.assertTrue(any(not mx.array_equal(resumed[key], initial[key]).item() for key in initial))
            load_link(exported, 8)
            metadata = json.loads((exported.parent / "link_manifest.json").read_text())
            lineage = metadata["links"]["inner_planner"]
            self.assertEqual(lineage["source"], manifest["roles"]["planner"]["effective_model"])
            self.assertEqual(lineage["source"], lineage["target"])
            self.assertEqual(lineage["sha256"], sha256(exported))
            with self.assertRaises(FileExistsError):
                train_links("inner_train", cfg_path, root / "continued", budget=_budget(), emit=lambda _: None)
            _rows(root / "train.jsonl", [{"input_ids": [2, 4, 1]}])
            with self.assertRaisesRegex(ValueError, "smaller than one batch"):
                train_links("inner_train", cfg_path, root / "too-small", budget=_budget(), emit=lambda _: None)
            _rows(root / "train.jsonl", [{"input_ids": [2, 4, 1]}, {"input_ids": [3, 4, 1]}])
            with self.assertRaisesRegex(ValueError, "checkpoint run identity"):
                train_links("inner_train", cfg_path, root / "mismatch", budget=_budget(), emit=lambda _: None)
            _rows(root / "train.jsonl", [{"question": "hello {", "plan": "hello {", "refined_plan": "hello {",
                                          "answer": "hello {"}])
            for rounds in (1, 2):
                _json(cfg_path, {**base, "updates": 1, "rounds": rounds, "max_latent_tokens": 2, "batch_size": 1,
                                 "supervise_final_only": False, "recompute": True})
                out = root / f"outer-{rounds}"
                report = train_links("outer_train", cfg_path, out, budget=_budget(), emit=lambda _: None)
                metadata = json.loads((out / "links" / "link_manifest.json").read_text())
                expected = set(SEQUENTIAL_EDGES) - ({"outer_31"} if rounds == 1 else set())
                self.assertEqual(set(metadata["links"]), expected)
                self.assertEqual(metadata["inputs"]["inner_links"],
                                 {f"inner_{role}": manifest["link_lineage"][f"inner_{role}"] for role in manifest["roles"]})
                self.assertEqual(len(report["round_losses"]), rounds)
                self.assertGreater(report["supervised_tokens"], 0)
                for edge in expected:
                    row = metadata["links"][edge]
                    src, dst = SEQUENTIAL_EDGES[edge]
                    path = out / "links" / f"{edge}.safetensors"
                    self.assertEqual((row["source"], row["target"], row["sha256"]),
                                     (manifest["roles"][src]["effective_model"], manifest["roles"][dst]["effective_model"], sha256(path)))
                    old, new = (mx.load(str(p)) for p in (bundle / manifest["outer"][edge], path))
                    self.assertTrue(any(not mx.array_equal(old[key], new[key]).item() for key in old), edge)
                    load_link(path, 8, 8)
