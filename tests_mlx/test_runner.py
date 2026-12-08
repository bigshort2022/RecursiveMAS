import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
from mlx.utils import tree_flatten


def make_bundle(root, *, style="sequential_light", width=8, families=None, templates=None):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    from recursive_mlx.backend import tiny_backend
    from recursive_mlx.links import InnerLink, OuterLink
    from recursive_mlx.bundle import manifest_v2, sha256
    from recursive_mas.catalog import style_topology

    roles = {}
    role_names, edges = style_topology(style)
    if families is None:
        # The tiny WordLevel tokenizer cannot emulate Qwen2's byte-level
        # encoding for every released style prompt (Qwen2 remains the light solver).
        families = (("qwen3", "llama", "qwen2") if style == "sequential_light"
                    else ("qwen3", "llama", "qwen3", "llama")[:len(role_names)])
    for role, family in zip(role_names, families, strict=True):
        directory = root / role
        directory.mkdir()
        b = tiny_backend(family, width)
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
        tokenizer.chat_template = (templates or {}).get(role, "{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\n' }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}")
        tokenizer.save_pretrained(directory)
        link = root / (role + ".safetensors")
        mx.save_safetensors(str(link), dict(tree_flatten(InnerLink(width).parameters())))
        roles[role] = {
            "model": role,
            "inner": link.name,
            "revision": "synthetic-fixture",
        }
    outer = {}
    for edge in edges:
        p = root / (edge + ".safetensors")
        mx.save_safetensors(str(p), dict(tree_flatten(OuterLink(width, width).parameters())))
        outer[edge] = p.name
    data = {
        "schema": 2,
        "style": style,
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
    manifest.write_text(json.dumps(manifest_v2(data, root)))
    return manifest


class RunnerTests(unittest.TestCase):
    def test_sigterm_to_run_cli_cancels_without_a_partial_sample_and_keeps_committed_receipts(self):
        import os
        import queue
        import signal
        import subprocess
        import sys
        import threading
        import time

        from recursive_mlx.admission import accelerator_lease

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "bundle").mkdir()
            manifest = make_bundle(root / "bundle")
            total = 64
            samples, output = root / "input.json", root / "out"
            samples.write_text(json.dumps([{"id": f"s{i}", "question": "hello"} for i in range(total)]))
            command = [sys.executable, "-B", "-m", "recursive_mlx", "run", "--bundle", str(manifest),
                       "--input", str(samples), "--output", str(output), "--memory-budget-bytes", "50000000",
                       "--allow-unqualified", "--max-samples", str(total), "--timeout-s", "120"]
            cli = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            lines = queue.Queue()
            reader = threading.Thread(target=lambda: [lines.put(line) for line in cli.stderr] and None, daemon=True)
            reader.start()
            events = []

            def drain(timeout):
                line = lines.get(timeout=timeout)
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    return
                if isinstance(event, dict):
                    events.append(event)

            try:
                ready_by = time.monotonic() + 60
                # The committed-sample event is the observable boundary; signal only this test's CLI child.
                while not any(e.get("type") == "sample_committed" for e in events):
                    drain(max(0.0, ready_by - time.monotonic()))
                cli.send_signal(signal.SIGTERM)
                cli.wait(timeout=60)
                result = json.loads(cli.stdout.read())
            finally:
                if cli.poll() is None:
                    cli.kill()
                    cli.wait(timeout=60)
                cli.stdout.close()
            reader.join(60)
            while not lines.empty():
                drain(0)
            self.assertEqual(cli.returncode, 1, result)
            self.assertEqual(result["status"], "cancelled")
            self.assertIsNotNone(result["worker_exit"])
            committed = [e["sample_id"] for e in events if e.get("type") == "sample_committed"]
            self.assertTrue(1 <= len(committed) < total, committed)
            [worker] = [e["pid"] for e in events if e.get("type") == "worker_started"]
            with self.assertRaises(ProcessLookupError):
                os.kill(worker, 0)
            receipts = {json.loads(p.read_text())["sample_id"] for p in output.glob("sample-*.json")}
            self.assertEqual(receipts, set(committed))
            self.assertEqual({p.name for p in output.iterdir()} - {p.name for p in output.glob("sample-*.json")},
                             {"run.json", ".run.lock"})
            with accelerator_lease():
                pass
            resumed = subprocess.run(command, capture_output=True, text=True, timeout=120)
            self.assertEqual(resumed.returncode, 0, resumed.stdout)
            summary = json.loads(resumed.stdout)
            self.assertEqual((summary["resumed"], summary["completed"]), (len(committed), total))

    def test_runtime_identity_tracks_retry_extraction_not_scoring(self):
        from unittest.mock import patch
        from recursive_mlx import runner

        key = "recursive_mas/answers.py"
        before = runner.runtime_identity()
        self.assertIn(key, before["source"])
        self.assertNotIn("inference/inference_utils/answer_grading.py", before["source"])
        real = runner.sha256

        def changed(path):
            return "changed" if Path(path).name == "answers.py" else real(path)

        with patch.object(runner, "sha256", changed):
            after = runner.runtime_identity()
        self.assertEqual(after["source"][key], "changed")
        self.assertNotEqual(before, after)

    def test_runtime_identity_tracks_shared_kv_and_limit_contracts(self):
        from unittest.mock import patch
        from recursive_mas.contracts import identity
        from recursive_mlx import runner

        before = runner.runtime_identity()
        real = runner.sha256

        def changed(path):
            return "changed" if Path(path).name == "contracts.py" else real(path)

        with patch.object(runner, "sha256", changed):
            after = runner.runtime_identity()
        self.assertNotEqual(identity(before), identity(after))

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
        from recursive_mas.contracts import Limits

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
            with self.assertRaisesRegex(ValueError, "resume identity mismatch"):
                run(args, Limits(max_tokens=3, max_context=256, latent_steps=1))

    def test_preflight_rejects_budget_and_duplicate_ids(self):
        from recursive_mlx.runner import run
        from recursive_mas.contracts import Limits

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
        from recursive_mas.contracts import Limits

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
        from recursive_mas.contracts import Limits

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

    def test_chat_date_reaches_every_prompt_and_the_run_identity(self):
        from unittest.mock import patch
        from recursive_mas import prompts
        from recursive_mlx.runner import run
        from recursive_mas.contracts import Limits

        seen = []
        chat = prompts.render_native_chat

        def recording(tokenizer, prompt, *, tokenize, date=None):
            seen.append(date)
            return chat(tokenizer, prompt, tokenize=tokenize, date=date)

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
            with patch.object(prompts, "render_native_chat", recording):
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

    def test_omitted_chat_date_binds_the_run_only_when_a_template_prints_the_date(self):
        import datetime
        from types import SimpleNamespace as Clock
        from unittest.mock import patch
        from recursive_mas import prompts
        from recursive_mlx.runner import run
        from recursive_mas.contracts import Limits

        # The Llama-3.x fallback, reduced: date_string is printed, defaulting to a fixed day when absent.
        dated = ("{%- if not date_string is defined %}{%- set date_string = '26 Jul 2024' %}{%- endif %}"
                 "Today Date: {{ date_string }}\n{% for message in messages %}{{ message['role'] + ': ' + "
                 "message['content'] + '\n' }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}")
        seen = []
        chat = prompts.render_native_chat

        def recording(tokenizer, prompt, *, tokenize, date=None):
            seen.append(chat(tokenizer, prompt, tokenize=False, date=date))
            return chat(tokenizer, prompt, tokenize=tokenize, date=date)

        def on(day):
            return patch("recursive_mlx.runner.datetime", Clock(date=Clock(today=lambda: datetime.date(2026, 12, day))))

        no_model = patch("recursive_mlx.backend.load_backend", side_effect=AssertionError("resume must not load"))
        limits = Limits(rounds=1, max_tokens=2, max_context=256, latent_steps=1, max_samples=2)
        for templates, recorded in ((None, None), ({"critic": dated}, "06 Dec 2026")):
            with self.subTest(dated=templates is not None), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "bundle").mkdir()
                samples = root / "input.json"
                samples.write_text(json.dumps([{"id": "one", "question": "What is 1+1?"},
                                               {"id": "two", "question": "What is 2+2?"}]))
                args = SimpleNamespace(bundle=make_bundle(root / "bundle", templates=templates), input=samples,
                                       output=root / "output", memory_budget_bytes=50000000, dry_run=False,
                                       allow_unqualified=True, chat_date=None)
                seen.clear()
                with on(6), patch.object(prompts, "render_native_chat", recording):
                    first = run(args, limits)
                # planner, critic, solver for each sample, all rendered on the one resolved day.
                self.assertEqual(len(seen), 6)
                self.assertEqual(sum("Today Date: 06 Dec 2026" in text for text in seen), 0 if recorded is None else 2)
                self.assertFalse(any("26 Jul 2024" in text for text in seen))
                record = json.loads((args.output / "run.json").read_text())
                self.assertEqual(record["identity"]["chat_date"], recorded)
                if recorded is None:
                    # Prompts never contain the date, so the next day resumes the identical run.
                    with on(7), no_model:
                        report = run(args, limits)
                    self.assertEqual((report["resumed"], report["run_hash"]), (2, first["run_hash"]))
                else:
                    with on(7), self.assertRaisesRegex(ValueError, "resume identity mismatch"):
                        run(args, limits)
                    args.chat_date = "06 Dec 2026"
                    with on(7), no_model:
                        self.assertEqual(run(args, limits)["run_hash"], first["run_hash"])
                # An explicit date is recorded for both kinds of bundle and resumes on any day.
                args.chat_date, args.output = "26 Jul 2024", root / "explicit"
                with on(6):
                    explicit = run(args, limits)
                self.assertEqual(json.loads((args.output / "run.json").read_text())["identity"]["chat_date"],
                                 "26 Jul 2024")
                with on(7), no_model:
                    report = run(args, limits)
                self.assertEqual((report["resumed"], report["run_hash"]), (2, explicit["run_hash"]))

    def test_chat_date_is_date_string_for_templates_that_read_it(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast
        from recursive_mas.prompts import render_native_chat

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
        self.assertIn("Today Date: TODAY", render_native_chat(llama, "q", tokenize=False))
        self.assertIn("Today Date: 26 Jul 2024", render_native_chat(
            llama, "q", tokenize=False, date="26 Jul 2024"
        ))
        # A Qwen-style template never reads date_string: identical either way.
        qwen = tokenizer(
            "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
            "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )
        self.assertEqual(
            render_native_chat(qwen, "q", tokenize=False),
            render_native_chat(qwen, "q", tokenize=False, date="26 Jul 2024"),
        )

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
