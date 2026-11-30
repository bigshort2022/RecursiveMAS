import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
from mlx.utils import tree_flatten


def make_bundle(root):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    from recursive_mlx.backend import tiny_backend
    from recursive_mlx.links import InnerLink, OuterLink
    from recursive_mlx.bundle import sha256

    roles = {}
    for role, family in (
        ("planner", "qwen3"),
        ("critic", "llama"),
        ("solver", "qwen2"),
    ):
        directory = root / role
        directory.mkdir()
        b = tiny_backend(family, 8)
        mx.save_safetensors(
            str(directory / "model.safetensors"),
            dict(tree_flatten(b.model.parameters())),
        )
        (directory / "config.json").write_text(
            json.dumps(dataclasses.asdict(b.model.args))
        )
        # transformers 5 reloads the qwen2 solver as byte-level BPE without merges, which
        # drops every character outside this vocab; "{" lets the answer-retry prompt
        # ending in "Final Answer: \boxed{" tokenize to something non-empty.
        t = Tokenizer(
            WordLevel({"[UNK]": 0, "[EOS]": 1, "hello": 2, "{": 3}, unk_token="[UNK]")
        )
        t.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=t, unk_token="[UNK]", eos_token="[EOS]"
        )
        tokenizer.chat_template = "{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\n' }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
        tokenizer.save_pretrained(directory)
        link = root / (role + ".safetensors")
        mx.save_safetensors(str(link), dict(tree_flatten(InnerLink(8).parameters())))
        roles[role] = {
            "model": role,
            "inner": link.name,
            "revision": "synthetic-fixture",
        }
    outer = {}
    for edge in ("outer_12", "outer_23", "outer_31"):
        p = root / (edge + ".safetensors")
        mx.save_safetensors(str(p), dict(tree_flatten(OuterLink(8, 8).parameters())))
        outer[edge] = p.name
    data = {
        "schema": 1,
        "style": "sequential_light",
        "roles": roles,
        "outer": outer,
        "estimated_peak_bytes": 1000000,
        "files": {
            p.relative_to(root).as_posix(): sha256(p)
            for p in root.rglob("*")
            if p.is_file()
        },
    }
    manifest = root / "bundle.json"
    manifest.write_text(json.dumps(data))
    return manifest


class RunnerTests(unittest.TestCase):
    def test_runtime_identity_covers_answer_grading_source(self):
        from unittest.mock import patch
        from recursive_mlx import runner

        key = "inference/inference_utils/answer_grading.py"
        before = runner.runtime_identity()
        self.assertIn(key, before["source"])
        real = runner.sha256

        def changed(path):
            return "changed" if Path(path).name == "answer_grading.py" else real(path)

        with patch.object(runner, "sha256", changed):
            after = runner.runtime_identity()
        self.assertEqual(after["source"][key], "changed")
        self.assertNotEqual(before, after)

    def test_loads_transformers_v5_rotary_settings_for_all_three_backbones(self):
        from recursive_mlx.backend import load_backend

        scaling = {
            "rope_type": "llama3", "factor": 32.0, "high_freq_factor": 4.0,
            "low_freq_factor": 1.0, "original_max_position_embeddings": 8192,
        }
        settings = {
            "planner": (1_000_000, None),
            "critic": (500_000.0, scaling),
            "solver": (10_000.0, None),
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_bundle(root)
            for role, (theta, legacy_scaling) in settings.items():
                with self.subTest(role=role):
                    directory = root / role
                    path = directory / "config.json"
                    config = json.loads(path.read_text())
                    config.pop("rope_theta")
                    config.pop("rope_scaling", None)
                    if legacy_scaling:
                        config["max_position_embeddings"] = 131072
                    config["rope_parameters"] = {
                        **(legacy_scaling or {"rope_type": "default"}), "rope_theta": theta,
                    }
                    serialized = json.dumps(config)
                    path.write_text(serialized)
                    loaded = load_backend(directory)
                    self.assertEqual(loaded.model.args.rope_theta, theta)
                    self.assertEqual(loaded.model.args.rope_scaling, legacy_scaling)
                    self.assertEqual(path.read_text(), serialized)

    def test_local_bundle_dry_run_run_and_resume(self):
        from recursive_mlx.runner import run
        from recursive_mlx.contracts import Limits

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bundle_dir = root / "bundle"
            bundle_dir.mkdir()
            manifest = make_bundle(bundle_dir)
            samples = root / "input.json"
            samples.write_text(json.dumps([{"id": "one", "question": "What is 1+1?"}]))
            args = SimpleNamespace(
                bundle=manifest,
                input=samples,
                output=root / "output",
                memory_budget_bytes=50000000,
                dry_run=True,
                allow_unqualified=True,
                chat_date=None,
            )
            limits = Limits(max_tokens=2, max_context=256, latent_steps=1)
            report = run(args, limits)
            self.assertEqual(report["status"], "planned")
            self.assertFalse(args.output.exists())
            args.dry_run = False
            report = run(args, limits)
            self.assertEqual(report["completed"], 1)
            self.assertEqual(report["resumed"], 0)
            receipt = json.loads(next(args.output.rglob("sample-*.json")).read_text())
            self.assertTrue(receipt["result"]["answer_retry"])
            self.assertIn("Final Answer: \\boxed{", receipt["result"]["text"])
            # Simulate death after the last receipt but before summary publication.
            (args.output / "summary.json").unlink()
            from unittest.mock import patch

            with patch(
                "recursive_mlx.backend.load_backend",
                side_effect=AssertionError("resume must not load models"),
            ):
                report = run(args, limits)
            self.assertEqual(
                json.loads((args.output / "summary.json").read_text()), report
            )
            self.assertEqual(report["resumed"], 1)
            self.assertEqual(report["model_quality"], "unqualified")
            with self.assertRaises(ValueError):
                run(args, Limits(max_tokens=3, max_context=256, latent_steps=1))

    def test_preflight_rejects_budget_and_duplicate_ids(self):
        from recursive_mlx.runner import run
        from recursive_mlx.contracts import Limits

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "bundle"
            directory.mkdir()
            manifest = make_bundle(directory)
            samples = root / "input.json"
            samples.write_text(
                '[{"id":"a","question":"hello"},{"id":"a","question":"hello"}]'
            )
            args = SimpleNamespace(
                bundle=manifest,
                input=samples,
                output=root / "out",
                memory_budget_bytes=100,
                dry_run=True,
                allow_unqualified=True,
                chat_date=None,
            )
            with self.assertRaises(ValueError):
                run(args, Limits(max_samples=2))
            args.memory_budget_bytes = 50000000
            with self.assertRaises(ValueError):
                run(args, Limits(max_samples=2))
            self.assertFalse(args.output.exists())

    def test_preflight_rejects_input_within_output_directory(self):
        from recursive_mlx.runner import run
        from recursive_mlx.contracts import Limits

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "bundle"
            directory.mkdir()
            manifest = make_bundle(directory)
            output = root / "output"
            output.mkdir()
            samples = output / "summary.json"
            original = '[{"id":"a","question":"hello"}]'
            samples.write_text(original)
            args = SimpleNamespace(
                bundle=manifest,
                input=samples,
                output=output,
                memory_budget_bytes=50000000,
                dry_run=True,
                allow_unqualified=True,
                chat_date=None,
            )
            with self.assertRaisesRegex(ValueError, "input.*outside"):
                run(args, Limits())
            self.assertEqual(samples.read_text(), original)
            self.assertEqual(list(output.iterdir()), [samples])

    def test_allocator_setup_failure_restores_process_state(self):
        import signal
        from unittest.mock import patch
        from recursive_mlx.runner import run
        from recursive_mlx.contracts import Limits

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "bundle"
            directory.mkdir()
            manifest = make_bundle(directory)
            samples = root / "input.json"
            samples.write_text('[{"id":"a","question":"hello"}]')
            args = SimpleNamespace(
                bundle=manifest,
                input=samples,
                output=root / "out",
                memory_budget_bytes=50000000,
                dry_run=False,
                allow_unqualified=True,
                chat_date=None,
            )
            handlers = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
            old_limit = mx.set_memory_limit(60000000)
            mx.set_memory_limit(old_limit)
            try:
                with patch(
                    "mlx.core.set_cache_limit",
                    side_effect=RuntimeError("injected allocator failure"),
                ):
                    with self.assertRaisesRegex(
                        RuntimeError, "injected allocator failure"
                    ):
                        run(args, Limits())
                observed_limit = mx.set_memory_limit(old_limit)
                self.assertEqual(observed_limit, old_limit)
                for sig, handler in handlers.items():
                    self.assertEqual(signal.getsignal(sig), handler)
            finally:
                mx.set_memory_limit(old_limit)
                for sig, handler in handlers.items():
                    signal.signal(sig, handler)

    def test_sigterm_cancels_worker_without_committing_sample(self):
        import select
        import signal
        import subprocess
        import sys
        from recursive_mlx.results import RunLock

        worker_code = """
import signal
import threading
from recursive_mlx import backend
from recursive_mlx.cli import main
load = backend.load_backend
def controlled_load(path):
    handler = signal.getsignal(signal.SIGTERM)
    received = threading.Event()
    def forward(*args):
        handler(*args)
        received.set()
    signal.signal(signal.SIGTERM, forward)
    try:
        print("ready", flush=True)
        if not received.wait(10):
            raise RuntimeError("test cancellation did not arrive")
    finally:
        signal.signal(signal.SIGTERM, handler)
    return load(path)
backend.load_backend = controlled_load
raise SystemExit(main())
"""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "bundle"
            directory.mkdir()
            manifest = make_bundle(directory)
            samples, output = root / "input.json", root / "out"
            samples.write_text('[{"id":"a","question":"hello"}]')
            worker = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    worker_code,
                    "run",
                    "--bundle",
                    str(manifest),
                    "--input",
                    str(samples),
                    "--output",
                    str(output),
                    "--memory-budget-bytes",
                    "50000000",
                    "--allow-unqualified",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                ready, _, _ = select.select([worker.stdout], [], [], 15)
                self.assertTrue(ready, "worker did not reach cancellation boundary")
                self.assertEqual(worker.stdout.readline().strip(), "ready")
                worker.send_signal(signal.SIGTERM)
                stdout, stderr = worker.communicate(timeout=15)
                self.assertEqual(worker.returncode, 1, stderr)
                self.assertEqual(json.loads(stdout)["error"]["code"], "Cancelled")
                self.assertTrue((output / "run.json").exists())
                self.assertEqual(list(output.glob("sample-*.json")), [])
                self.assertFalse((output / "summary.json").exists())
                with RunLock(output):
                    pass
            finally:
                if worker.poll() is None:
                    worker.kill()
                worker.communicate(timeout=10)

    def test_chat_date_reaches_every_prompt_and_the_run_identity(self):
        from unittest.mock import patch
        from recursive_mlx import engine
        from recursive_mlx.runner import run
        from recursive_mlx.contracts import Limits

        seen = []
        chat = engine._chat

        def recording(tokenizer, prompt, tokenize, chat_date=None):
            seen.append(chat_date)
            return chat(tokenizer, prompt, tokenize, chat_date)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "bundle").mkdir()
            samples = root / "input.json"
            samples.write_text(json.dumps([{"id": "one", "question": "What is 1+1?"}]))
            args = SimpleNamespace(
                bundle=make_bundle(root / "bundle"),
                input=samples,
                output=root / "output",
                memory_budget_bytes=50000000,
                dry_run=False,
                allow_unqualified=True,
                chat_date="26 Jul 2024",
            )
            limits = Limits(rounds=2, max_tokens=2, max_context=256, latent_steps=1)
            with patch.object(engine, "_chat", recording):
                run(args, limits)
            # planner, critic, solver_feedback, planner, critic, final solver.
            self.assertEqual(seen, ["26 Jul 2024"] * 6)
            record = json.loads((args.output / "run.json").read_text())
            self.assertEqual(record["identity"]["chat_date"], "26 Jul 2024")
            # Another date is another run: resuming it is refused.
            args.chat_date = "01 Jan 2025"
            with self.assertRaisesRegex(ValueError, "resume identity mismatch"):
                run(args, limits)
            args.chat_date = "2024-07-26"
            with self.assertRaisesRegex(ValueError, "chat date"):
                run(args, limits)

    def test_chat_date_is_date_string_for_templates_that_read_it(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast
        from recursive_mlx.engine import _chat

        def tokenizer(template):
            made = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
                unk_token="[UNK]",
            )
            made.chat_template = template
            return made

        # The Llama-3.x fallback logic, reduced: today's date unless date_string is given.
        llama = tokenizer(
            "{%- if not date_string is defined %}{%- set date_string = 'TODAY' %}{%- endif %}"
            "Today Date: {{ date_string }}\n"
            "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
        )
        self.assertIn("Today Date: TODAY", _chat(llama, "q", False))
        self.assertIn("Today Date: 26 Jul 2024", _chat(llama, "q", False, "26 Jul 2024"))
        # A Qwen-style template never reads date_string: identical either way.
        qwen = tokenizer(
            "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
            "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )
        self.assertEqual(_chat(qwen, "q", False), _chat(qwen, "q", False, "26 Jul 2024"))

    def test_cli_rejects_a_malformed_chat_date(self):
        import subprocess
        import sys

        p = subprocess.run(
            [sys.executable, "-m", "recursive_mlx", "run", "--bundle", "b", "--input", "i",
             "--output", "o", "--memory-budget-bytes", "1", "--chat-date", "2024-07-26"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertEqual(json.loads(p.stdout)["error"]["code"], "usage")

    def test_resume_lock_exclusion(self):
        from recursive_mlx.results import RunLock

        with tempfile.TemporaryDirectory() as d:
            with RunLock(d):
                with self.assertRaises(RuntimeError):
                    with RunLock(d):
                        pass


if __name__ == "__main__":
    unittest.main()
