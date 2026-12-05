"""CLI contract tests; fixture bytes are intentionally not model weights."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def manifest_with_config(root, **overrides):
    roles = {}
    for role, family in (("planner", "qwen3"), ("critic", "llama"), ("solver", "qwen2")):
        folder = root / role
        folder.mkdir()
        config = {"model_type": family, "hidden_size": 8}
        if role == "planner":
            config.update(overrides)
        (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (folder / "model.safetensors").touch()
        inner = f"{role}.safetensors"
        (root / inner).touch()
        roles[role] = {"model": role, "inner": inner, "revision": "local-fixture"}
    outer = {name: f"{name}.safetensors" for name in ("outer_12", "outer_23", "outer_31")}
    for path in outer.values():
        (root / path).touch()
    files = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }
    manifest = root / "bundle.json"
    manifest.write_text(
        json.dumps(
            dict(schema=1, style="sequential_light", estimated_peak_bytes=1,
                 roles=roles, outer=outer, files=files)
        ),
        encoding="utf-8",
    )
    return manifest


class ArtifactPolicyTests(unittest.TestCase):
    def test_inspect_rejects_hashed_executable_metadata(self):
        for metadata in (
            {"model_file": "local.py"},
            {"model_file": "../external.py"},
            {"model_file": "/external.py"},
            {"model_file": None},
            {"auto_map": {"AutoModel": "module.Model"}},
        ):
            with self.subTest(metadata=metadata), tempfile.TemporaryDirectory() as d:
                manifest = manifest_with_config(Path(d), **metadata)
                result = subprocess.run(
                    [sys.executable, "-m", "recursive_mlx", "inspect", str(manifest)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("built-in", json.loads(result.stdout)["error"]["message"])

    def test_malformed_trained_link_markers_fail_with_the_marker_validation_error(self):
        from recursive_mlx.bundle import _verify_trained_links

        lineage = {"inner_planner": {"sha256": "a" * 64, "source": "m", "target": "m"}}
        data = {"link_lineage": lineage, "training_provenance": {"inner_planner": "marker.json"},
                "files": {"marker.json": "b" * 64}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for marker in ({"schema_version": 1, "links": [], "inputs": {}},
                           {"schema_version": 1, "links": {"inner_planner": "oops"}, "inputs": {}},
                           {"schema_version": 1, "links": {}, "inputs": []}, ["not", "an", "object"],
                           {"schema_version": 2, "links": {}, "inputs": {}}):
                with self.subTest(marker=marker):
                    (root / "marker.json").write_text(json.dumps(marker))
                    with self.assertRaisesRegex(ValueError, "invalid trained link marker schema"):
                        _verify_trained_links(root, data, {"planner": "m"})
            (root / "marker.json").write_text(json.dumps(
                {"schema_version": 1, "links": {"inner_planner": {"sha256": "c" * 64}}, "inputs": {}}))
            with self.assertRaisesRegex(ValueError, "trained link lineage does not match"):
                _verify_trained_links(root, data, {"planner": "m"})

    def test_inspect_still_accepts_builtin_preview_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            manifest = manifest_with_config(Path(d))
            result = subprocess.run(
                [sys.executable, "-m", "recursive_mlx", "inspect", str(manifest)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertEqual(json.loads(result.stdout)["style"], "sequential_light")


class MigrationTests(unittest.TestCase):
    def test_explicit_copy_migration_seals_role_and_link_lineage(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "preview"
            source.mkdir()
            manifest = manifest_with_config(source)
            before = manifest.read_bytes()
            destination = root / "migrated"
            result = subprocess.run(
                [sys.executable, "-m", "recursive_mlx", "migrate-bundle",
                 str(manifest), str(destination)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertEqual(manifest.read_bytes(), before)
            target = destination / "bundle.json"
            data = json.loads(target.read_text())
            self.assertEqual(data["schema"], 2)
            self.assertEqual(data["roles"]["planner"]["hidden_size"], 8)
            self.assertEqual(data["link_lineage"]["outer_12"]["target"],
                             data["roles"]["critic"]["effective_model"])
            data["link_lineage"]["outer_12"]["target"] = data["roles"]["solver"]["effective_model"]
            target.write_text(json.dumps(data))
            result = subprocess.run(
                [sys.executable, "-m", "recursive_mlx", "inspect", str(target)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 1, result.stdout)
            self.assertIn("lineage", json.loads(result.stdout)["error"]["message"])


class PromptPolicyTests(unittest.TestCase):
    def test_template_owns_tokenization_and_preserves_latent_boundary(self):
        from recursive_mas.prompts import native_prompt

        class Tokenizer:
            def apply_chat_template(self, messages, **options):
                if options["tokenize"]:
                    if options["enable_thinking"] or not options["add_generation_prompt"]:
                        raise AssertionError("wrong generation mode")
                    return [7, 8]
                if options.get("date_string") != "26 Jul 2024":
                    raise AssertionError("missing fixed date")
                return "left" + messages[-1]["content"] + "right"

            def encode(self, text, *, add_special_tokens):
                if add_special_tokens:
                    raise AssertionError("segment must not inject BOS")
                return list(text.encode())

        tokenizer = Tokenizer()
        plain = native_prompt(tokenizer, "planner", "question", has_latent=False)
        self.assertEqual((plain.prefix, plain.suffix), ([7, 8], None))
        slotted = native_prompt(
            tokenizer, "critic", "question", has_latent=True, date="26 Jul 2024"
        )
        self.assertTrue(bytes(slotted.prefix).startswith(b"left"))
        self.assertTrue(bytes(slotted.suffix).endswith(b"right"))
        self.assertNotIn(b"<<LATENT_", bytes(slotted.prefix + slotted.suffix))

    def test_gpqa_choice_prompt_matches_the_reference_gpqa_solver_instruction(self):
        from recursive_mas.contracts import Limits, RunRequest
        from recursive_mas.prompts import CHOICE_PROMPT_MODES, native_prompt

        class Tokenizer:
            def apply_chat_template(self, messages, **options):
                return messages[-1]["content"]

            def encode(self, text, *, add_special_tokens):
                return list(text.encode())

        question = "Which?\nA. one\nB. two"
        rendered = {mode: native_prompt(Tokenizer(), "solver", question, has_latent=True, choice_prompt=mode)
                    for mode in ("standard", "gpqa")}
        # Reference text (inference_mas.build_math_solver_prompt, choice_old_prompt 0 vs 2).
        self.assertTrue(bytes(rendered["standard"].suffix).endswith(
            b"B. two\n\nSolve the question and put the final choice inside \\boxed{}, for example \\boxed{A}."))
        self.assertTrue(bytes(rendered["gpqa"].suffix).endswith(
            b"B. two\nFinal Choice: put only the option letter in \\boxed{}, e.g., \\boxed{A}."))
        # inference/run.py publishes GPQA_DEFAULT_CHOICE_OLD_PROMPT = 2 for the reference GPQA prompt.
        self.assertEqual(CHOICE_PROMPT_MODES["gpqa"], 2)
        with self.assertRaisesRegex(ValueError, "choice prompt"):
            native_prompt(Tokenizer(), "solver", question, has_latent=True, choice_prompt="mmlu")
        with self.assertRaisesRegex(ValueError, "choice-task inference"):
            RunRequest("infer", Limits(), bundle="b", input="i", output="o", choice_prompt="gpqa")
        RunRequest("infer", Limits(), bundle="b", input="i", output="o", task="choice", choice_prompt="gpqa")

    def test_template_rejects_erased_duplicated_and_injected_slots(self):
        from recursive_mas.prompts import PLANNER_SLOT, native_prompt

        class Tokenizer:
            def __init__(self, rendered):
                self.rendered = rendered

            def apply_chat_template(self, _messages, **_options):
                return self.rendered

        for text in ("no slot", PLANNER_SLOT * 2, [1]):
            with self.subTest(rendered=text), self.assertRaisesRegex(ValueError, "slot"):
                native_prompt(Tokenizer(text), "critic", "question", has_latent=True)
        with self.assertRaisesRegex(ValueError, "reserved"):
            native_prompt(Tokenizer([1]), "planner", PLANNER_SLOT, has_latent=False)
        with self.assertRaisesRegex(ValueError, "role"):
            native_prompt(Tokenizer([1]), "unregistered", "question", has_latent=True)
