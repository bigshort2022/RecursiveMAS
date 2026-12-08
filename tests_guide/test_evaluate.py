import contextlib
import hashlib
import io
import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from inference.inference_utils import answer_grading
from recursive_mas.contracts import identity
from recursive_mlx.results import Receipts, atomic_json

from mas_guide import cli, evaluate, hosts, steps, verify
from mas_guide import state as st
from mas_guide.devtools import parity
from mas_guide.errors import StateError
from mas_guide.state import settings_hash
from mas_guide.variants import sequential_light as sl

from tests_guide.test_steps import GPU, receipt

REPO = Path(__file__).resolve().parent.parent
PINNED = sl.EVAL_SETS  # the real pins; tests swap in pins for their fixture sets
MATH500 = PINNED["math500"]
# Five rows in the HuggingFaceH4/MATH-500 test.jsonl format, each with an MLX output text.
MATH500_ROWS = [
    ({"problem": "What is $4+5$?", "solution": "...", "answer": "9", "subject": "Algebra",
      "level": 1, "unique_id": "test/algebra/1.json"}, "So the sum is \\boxed{9}."),
    ({"problem": "Simplify $p - q$.", "solution": "...", "answer": "p - q",
      "subject": "Algebra", "level": 2, "unique_id": "test/algebra/2.json"}, "\\boxed{p-q}"),
    ({"problem": "Compute $14/3$ as a fraction.", "solution": "...", "answer": "\\frac{14}{3}",
      "subject": "Prealgebra", "level": 1, "unique_id": "test/prealgebra/3.json"},
     "Final Answer: \\boxed{\\frac{14}{3}}"),
    ({"problem": "What is $2 \\cdot 3$?", "solution": "...", "answer": "6",
      "subject": "Prealgebra", "level": 1, "unique_id": "test/prealgebra/4.json"},
     "\\boxed{7}"),
    ({"problem": "Who ran fastest?", "solution": "...", "answer": "\\text{Evelyn}",
      "subject": "Algebra", "level": 2, "unique_id": "test/algebra/5.json"}, "\\boxed{Bob}"),
]
ITO_N = 12  # more than the canary, so the canary and the full run differ
CANARY_ELAPSED = 40.0
PEAK = 12 * 1024**3
GRADER_SHA = hashlib.sha256(Path(answer_grading.__file__).read_bytes()).hexdigest()


def ito_text(index, answer):
    if index % 2 == 0:
        return f"The value is \\boxed{{{answer}}}."
    return "No box here." if index == 1 else "\\boxed{123456.5}"


def sha(data):
    return hashlib.sha256(data).hexdigest()


class FakeMLX:
    """Stands in for `python -m recursive_mlx run`: same receipts, identity and replies.

    `stdout` replaces the printed report (after doing the work unless `work` is False);
    `raises` is raised instead of running.
    """

    def __init__(self, texts, stop_after=None, stdout=None, work=True, raises=None,
                 grader=GRADER_SHA, schema=1):
        self.texts = texts  # sample id -> output text
        self.stop_after = stop_after  # samples computed before a simulated TimeoutError
        self.stdout, self.work, self.raises, self.grader = stdout, work, raises, grader
        self.schema = schema
        self.calls = []
        self.computed = []  # (output dir name, sample id)

    def __call__(self, argv, **kwargs):
        self.calls.append((argv, kwargs))
        if self.raises is not None:
            raise self.raises
        done = self.run(argv, kwargs) if self.work else None
        if self.stdout is not None:
            return subprocess.CompletedProcess([], 0, stdout=self.stdout, stderr=None)
        return done

    def run(self, argv, kwargs):
        assert argv[:4] == [sys.executable, "-m", "recursive_mlx", "run"], argv
        rest = argv[4:]
        assert rest[-1] == "--allow-unqualified", argv
        opts = dict(zip(rest[:-1:2], rest[1:-1:2]))
        samples = json.loads(Path(opts["--input"]).read_text())
        limits = {
            "rounds": int(opts["--rounds"]),
            "latent_steps": int(opts["--latent-steps"]),
            "max_tokens": int(opts["--max-tokens"]),
            "max_context": int(opts["--max-context"]),
            "max_samples": int(opts["--max-samples"]),
            "timeout_s": float(opts["--timeout-s"]),
        }
        if len(samples) > limits["max_samples"]:
            return self.reply(1, error="ValueError",
                              message="input sample count must be within explicit max_samples")
        run_id = {
            "bundle_id": identity(json.loads(Path(opts["--bundle"]).read_text())),
            "input_hash": identity(samples),
            "limits": limits,
            "runtime": {
                "port_version": "fake",
                "source": {"engine.py": "e" * 64, evaluate.GRADER_SOURCE: self.grader},
                "dependencies": {"mlx": "0.29.0", "mlx-lm": "0.28.0"},
                "mlx_enable_tf32": kwargs["env"].get("MLX_ENABLE_TF32", "default"),
            },
            "generation": "greedy",
            "eos": "tokenizer_eos_token_id",
            "answer_retry_max_new_tokens": 16,
            "enable_thinking": False,
            "chat_date": opts.get("--chat-date"),
        }
        if self.schema == 2:
            # Schema 2 runs bind no legacy grader file; they are scored by the current evaluator.
            run_id["schema"] = 2
            del run_id["runtime"]["source"][evaluate.GRADER_SOURCE]
        output = Path(opts["--output"])
        try:
            receipts = Receipts(output, run_id)
        except ValueError as exc:
            return self.reply(1, error="ValueError", message=str(exc))
        for row in samples:
            if receipts.get(row["id"]) is not None:
                continue
            if self.stop_after is not None and len(self.computed) >= self.stop_after:
                return self.reply(1, error="TimeoutError", message="run exceeded its timeout")
            receipts.put(row["id"], {
                "backend": "mlx", "rounds": limits["rounds"], "token_ids": [1, 2, 3],
                "text": self.texts[row["id"]], "answer_retry": False, "retry_token_ids": [],
                "stages": [], "elapsed_s": CANARY_ELAPSED, "model_quality": "unqualified",
            })
            self.computed.append((output.name, row["id"]))
        return self.reply(0, status="completed", completed=len(samples),
                          run_hash=receipts.run_hash)

    @staticmethod
    def reply(code, error=None, message=None, **fields):
        out = {"error": {"code": error, "message": message}} if error else fields
        return subprocess.CompletedProcess([], code, stdout=json.dumps(out) + "\n", stderr=None)


def put_hf_file(local_dir, name, data, revision):
    """A file and the metadata `hf download --local-dir` writes for an LFS file."""
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / name).write_bytes(data)
    meta = local_dir / ".cache" / "huggingface" / "download" / f"{name}.metadata"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(f"{revision}\n{sha(data)}\n1795987724.0\n")


def run_cli(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main(list(argv))
    return code, json.loads(out.getvalue())


class EvaluateTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()  # evaluate resolves paths (/var -> /private/var)
        self.root = self.tmp / "repo"
        ito = json.loads((REPO / PINNED["ito"]["path"]).read_text())
        ito["problems"] = ito["problems"][:ITO_N]
        self.ito = ito["problems"]
        self.ito_path = self.root / PINNED["ito"]["path"]
        self.write(self.ito_path, json.dumps(ito, indent=2))
        self.bundle = self.tmp / "bundle" / "bundle.json"
        self.write(self.bundle, json.dumps({
            "schema": 1, "style": "sequential_light", "estimated_peak_bytes": PEAK,
            "source": "reference",
            "roles": {role: {"model": role, "revision": "pinned",
                             "inner": f"{sl.BUNDLE_INNER_LINKS[role]}/{sl.LINK_WEIGHTS}"}
                      for role in sl.ROLES},
            "outer": {edge: f"{directory}/{sl.LINK_WEIGHTS}"
                      for edge, directory in sl.BUNDLE_OUTER_LINKS.items()},
            "files": {f"{role}/model.safetensors": sha(role.encode()) for role in sl.ROLES},
        }))
        self.set_parity(self.parity_evidence())
        self.math500 = self.tmp / "math500"
        self.math500_bytes = "".join(json.dumps(row) + "\n" for row, _ in MATH500_ROWS).encode()
        put_hf_file(self.math500, MATH500["file"], self.math500_bytes, MATH500["revision"])
        self.texts = {row["unique_id"]: text for row, text in MATH500_ROWS}
        self.texts.update({p["id"]: ito_text(i, p["answer"]) for i, p in enumerate(self.ito)})
        # Pin the fixture sets in place of the real files' hashes.
        self.pinned = {name: dict(spec) for name, spec in PINNED.items()}
        self.pinned["math500"]["sha256"] = sha(self.math500_bytes)
        self.pinned["ito"]["sha256"] = sha(self.ito_path.read_bytes())
        patcher = mock.patch.object(sl, "EVAL_SETS", self.pinned)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def write(path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def parity_evidence(self, bundle_id=None):
        return {
            "schema": 1, "gate": "mlx_parity", "variant": "sequential_light",
            "dataset": "math500", "dataset_revision": MATH500["revision"],
            "n": 20, "threshold": 18, "agree_count": 20, "pass": True,
            "created_at": "2026-11-29T10:00:00+00:00",
            "reference": {"env": {}, "inputs": parity._reference_inputs(),
                          "dates": ["2026-11-29"], "accuracy": 1.0},
            "mlx": {
                "env": {}, "dates": ["2026-11-29"], "accuracy": 1.0,
                "bundle_id": bundle_id or identity(json.loads(self.bundle.read_text())),
                "run_hash": "a" * 64,
            },
            "problems": [
                {"id": str(i), "gold": "1", "reference_answer": "1", "mlx_answer": "1",
                 "agree": True, "reference_correct": True, "mlx_correct": True}
                for i in range(20)
            ],
        }

    def set_parity(self, evidence):
        self.write(self.root / evaluate.PARITY_EVIDENCE, json.dumps(evidence))

    def evaluate(self, step="baseline", fake=None):
        fake = fake or FakeMLX(self.texts)
        out = evaluate.evaluate(step, self.bundle, self.math500, root=self.root, run=fake)
        return out, fake


    def trained_bundle(self):
        path = self.tmp / "trained" / "bundle.json"
        manifest = json.loads(self.bundle.read_text())
        manifest.update(source="trained", reference_bundle_id=identity(manifest), trained_links={})
        for _, name in sl.TRANSFER_FILES:
            self.write(self.root / sl.TRAINED_LINKS_DIR / name, name)
            manifest["trained_links"][name] = sha(name.encode())
        selected = {
            **{f"{sl.inner_save_dir(role)}/adapter.pt": manifest["roles"][role]["inner"]
               for role in sl.ROLES},
            **{f"{sl.OUTER_SAVE_DIR}/{edge}.pt": weights
               for edge, weights in manifest["outer"].items()},
        }
        for name, weights in selected.items():
            marker = (Path(weights).parent / "conversion.json").as_posix()
            digest = sha(weights.encode())
            atomic_json(path.parent / marker, {
                "schema": 1, "source_sha256": manifest["trained_links"][name], "sha256": digest,
            })
            manifest["files"][weights] = digest
            manifest["files"][marker] = sha((path.parent / marker).read_bytes())
        atomic_json(path, manifest)
        return path

    def assertError(self, code, fn, *args, **kwargs):
        with self.assertRaises(StateError) as ctx:
            fn(*args, **kwargs)
        self.assertEqual(ctx.exception.code, code, ctx.exception.message)
        return ctx.exception.message

    def run_dir(self, set_name, step="baseline"):
        return self.root / evaluate.run_dir(step, set_name)

    def score(self, set_name, step="baseline"):
        return json.loads((self.run_dir(set_name, step) / "score.json").read_text())

    def verify_error(self, code):
        return self.assertError(code, verify.verify, "baseline", self.root)


class SchemaTwoScoringTest(EvaluateTestCase):
    def test_grader_identity_is_the_documented_digest_of_digests(self):
        # Oracle computed outside Python with openssl: sha256 of the two fixture files' binary sha256
        # digests, answer grading first and answer extraction second.
        with tempfile.TemporaryDirectory() as tmp:
            grading, extraction = Path(tmp) / "grading.py", Path(tmp) / "answers.py"
            grading.write_bytes(b"answer grading fixture\n")
            extraction.write_bytes(b"answer extraction fixture\n")
            with mock.patch.object(evaluate.answer_grading, "__file__", str(grading)), \
                    mock.patch.object(evaluate.answers, "__file__", str(extraction)):
                self.assertEqual(evaluate.grader_sha256(),
                                 "509a264deb780cf3859ed4bd01aca312589b918ab8a269b2791acc80fd6fb798")

    def evaluator_digest(self):
        return evaluate.grader_sha256()

    def test_schema_two_runs_are_scored_by_the_current_independent_evaluator(self):
        self.evaluate(fake=FakeMLX(self.texts, schema=2))
        math = self.score("math500")
        # The fixture outputs answer 9, p-q and 14/3 correctly and 6 and Evelyn wrongly.
        self.assertEqual((math["correct"], math["accuracy"]), (3, "0.6000"))
        self.assertEqual(math["evaluator_sha256"], self.evaluator_digest())
        self.assertIn("evaluation_id", math)
        receipt = verify.verify("baseline", self.root)
        self.assertEqual(receipt["details"]["sets"]["math500"]["evaluator_sha256"], self.evaluator_digest())
        with mock.patch.object(evaluate, "legacy_grader_sha256", lambda: "0" * 64):
            verify.verify("baseline", self.root)

    def test_schema_two_score_is_refused_after_the_evaluator_changes(self):
        self.evaluate(fake=FakeMLX(self.texts, schema=2))
        with mock.patch.object(evaluate, "grader_sha256", lambda: "0" * 64):
            message = self.verify_error("score_mismatch")
        self.assertIn("evaluator_sha256", message)


class PinnedSetTest(unittest.TestCase):
    def test_pins_are_the_committed_and_hub_files(self):
        self.assertEqual(PINNED["ito"]["sha256"], sha((REPO / PINNED["ito"]["path"]).read_bytes()))
        # sha256 of test.jsonl at the pinned revision (read-only fetch, 500 rows).
        self.assertEqual(PINNED["math500"]["sha256"],
                         "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132")

    def test_settings_pin_the_chat_date(self):
        self.assertEqual(sl.EVAL.chat_date, "26 Jul 2024")


class EvaluateRunTest(EvaluateTestCase):
    def test_canary_then_full_run_per_set_then_scores(self):
        out, fake = self.evaluate()
        outputs = [Path(argv[argv.index("--output") + 1]) for argv, _ in fake.calls]
        self.assertEqual(outputs, [
            self.run_dir("math500") / "canary", self.run_dir("math500") / "full",
            self.run_dir("ito") / "canary", self.run_dir("ito") / "full",
        ])
        for argv, kwargs in fake.calls:
            opt = lambda flag: argv[argv.index(flag) + 1]  # noqa: E731
            self.assertEqual(opt("--memory-budget-bytes"), str(PEAK))
            self.assertEqual(opt("--rounds"), "3")
            self.assertEqual(opt("--latent-steps"), "32")
            self.assertEqual(opt("--max-tokens"), "1000")
            self.assertEqual(opt("--max-context"), "4096")
            self.assertEqual(opt("--chat-date"), "26 Jul 2024")
            self.assertEqual(opt("--bundle"), str(self.bundle.resolve()))
            self.assertEqual(kwargs["cwd"], self.root.resolve())
            self.assertEqual(kwargs["env"]["MLX_ENABLE_TF32"], "0")
            self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
            self.assertEqual(kwargs["stdout"], subprocess.PIPE)
            # MLX's per-stage progress on stderr reaches the user's terminal.
            self.assertNotIn("stderr", kwargs)
            self.assertNotIn("capture_output", kwargs)
        budgets = [(argv[argv.index("--max-samples") + 1], argv[argv.index("--timeout-s") + 1])
                   for argv, _ in fake.calls]
        # math500: n=5, so the canary is the whole set; 40 s × 5 × 2 = 400 s < the 600 s floor.
        # Itô: canary 10 of 12; 40 s × 12 × 2 = 960 s.
        self.assertEqual(budgets, [("5", "3600"), ("5", "600"), ("10", "3600"), ("12", "960")])
        self.assertEqual(
            [kwargs["timeout"] for _, kwargs in fake.calls],
            [t + evaluate.PROCESS_GRACE_S for t in (3600, 600, 3600, 960)],
        )
        canary_input = json.loads((self.run_dir("ito") / "canary-input.json").read_text())
        full_input = json.loads((self.run_dir("ito") / "input.json").read_text())
        self.assertEqual(canary_input, full_input[:10])
        self.assertEqual(full_input, [{"id": p["id"], "question": p["question"]} for p in self.ito])

        math = self.score("math500")
        bundle_id = identity(json.loads(self.bundle.read_text()))
        full_run = json.loads((self.run_dir("math500") / "full" / "run.json").read_text())
        self.assertEqual(math, {
            "schema": 1, "step": "baseline", "set": "math500",
            "set_hash": sha(self.math500_bytes),
            "n": 5, "correct": 3, "accuracy": "0.6000", "bundle_id": bundle_id,
            "settings_hash": settings_hash(), "mlx_run_identity": full_run["run_hash"],
            "mlx_runtime": full_run["identity"]["runtime"],
            "per_problem": [
                {"id": "test/algebra/1.json", "correct": True, "pred_extract": "9"},
                {"id": "test/algebra/2.json", "correct": True, "pred_extract": "p-q"},
                {"id": "test/prealgebra/3.json", "correct": True,
                 "pred_extract": "\\frac{14}{3}"},
                {"id": "test/prealgebra/4.json", "correct": False, "pred_extract": "7"},
                {"id": "test/algebra/5.json", "correct": False, "pred_extract": "Bob"},
            ],
        })
        self.assertEqual(math["mlx_runtime"]["source"][evaluate.GRADER_SOURCE], GRADER_SHA)
        self.assertEqual(math["mlx_runtime"]["dependencies"]["mlx"], "0.29.0")
        ito = self.score("ito")
        self.assertEqual((ito["n"], ito["correct"], ito["accuracy"]), (12, 6, "0.5000"))
        self.assertEqual(ito["set_hash"], sha(self.ito_path.read_bytes()))
        self.assertEqual(ito["per_problem"][0], {
            "id": self.ito[0]["id"], "correct": True, "pred_extract": self.ito[0]["answer"],
        })
        self.assertEqual(ito["per_problem"][1]["pred_extract"], None)
        self.assertEqual(out["sets"]["ito"]["full_timeout_s"], 960)
        self.assertEqual(out["sets"]["ito"]["full_timeout_from"], "canary")
        self.assertEqual(out["sets"]["ito"]["warnings"], [])
        self.assertEqual(out["sets"]["math500"]["score"], "guide_runs/baseline/math500/score.json")
        self.assertEqual(out["settings_hash"], settings_hash())
        # The scored math500 file and its metadata are kept for verify.
        source = self.run_dir("math500") / evaluate.SOURCE_DIR
        self.assertEqual((source / MATH500["file"]).read_bytes(), self.math500_bytes)
        self.assertTrue((source / ".cache/huggingface/download/test.jsonl.metadata").is_file())

    def test_rerun_resumes_an_interrupted_full_run(self):
        # math500 canary computes 5 samples, then the full run times out after 2 more.
        first = FakeMLX(self.texts, stop_after=7)
        message = self.assertError("run_failed", self.evaluate, fake=first)
        self.assertIn("resume", message)
        self.assertFalse((self.run_dir("math500") / "score.json").exists())
        _, second = self.evaluate()
        self.assertEqual([name for name, _ in second.computed].count("canary"), 10)  # Itô only
        full_math = [i for name, i in second.computed if name == "full"][:3]
        self.assertEqual(full_math, [row["unique_id"] for row, _ in MATH500_ROWS[2:]])
        self.assertEqual(self.score("math500")["correct"], 3)
        # Everything done: a third run computes nothing and rewrites identical scores.
        before = (self.run_dir("ito") / "score.json").read_bytes()
        _, third = self.evaluate()
        self.assertEqual(third.computed, [])
        self.assertEqual((self.run_dir("ito") / "score.json").read_bytes(), before)

    def test_resume_keeps_the_full_runs_recorded_timeout(self):
        # 5 + 5 math500 samples and the 10-sample Itô canary, then 2 of the Itô full run.
        self.assertError("run_failed", self.evaluate, fake=FakeMLX(self.texts, stop_after=22))
        # A recomputed timeout (40 s × 12 × 3 = 1440 s) would change the run's identity.
        with mock.patch.object(evaluate, "FULL_TIMEOUT_FACTOR", 3):
            out, fake = self.evaluate()
        timeouts = [argv[argv.index("--timeout-s") + 1] for argv, _ in fake.calls]
        self.assertEqual(timeouts, ["3600", "600", "3600", "960"])
        self.assertEqual(out["sets"]["ito"]["full_timeout_from"], "full/run.json")
        self.assertEqual(len([i for name, i in fake.computed if name == "full"]), 10)

    def test_a_run_dir_with_another_identity_is_refused(self):
        self.evaluate()
        data = json.loads(self.bundle.read_text())
        data["files"] = {"x": "0" * 64}
        self.bundle.write_text(json.dumps(data))
        self.set_parity(self.parity_evidence())
        message = self.assertError("resume_mismatch", self.evaluate)
        self.assertIn(str(self.run_dir("math500") / "canary"), message)

    def test_mlx_process_failures(self):
        def segfault(argv, **kwargs):
            return subprocess.CompletedProcess([], -11, stdout="", stderr=None)

        cases = {
            "timeout": FakeMLX(self.texts, raises=subprocess.TimeoutExpired(["python"], 1)),
            "cannot start": FakeMLX(self.texts, raises=FileNotFoundError("no python")),
            "nonzero exit without JSON": segfault,
        }
        for name, fake in cases.items():
            with self.subTest(name):
                message = self.assertError("run_failed", self.evaluate, fake=fake)
                self.assertIn("recursive_mlx run", message)

    def test_exit_0_without_report_is_checked_against_the_receipts(self):
        out, _ = self.evaluate(fake=FakeMLX(self.texts, stdout="not json\n"))
        self.assertEqual(out["sets"]["ito"]["accuracy"], "0.5000")
        self.assertEqual(len(out["sets"]["ito"]["warnings"]), 2)
        self.assertIn("exited 0 without its completed report", out["sets"]["ito"]["warnings"][0])
        # Nothing was run: the missing receipts are an error, not a score.
        shutil.rmtree(self.root / "guide_runs")
        message = self.assertError(
            "incomplete_run", self.evaluate, fake=FakeMLX(self.texts, stdout="", work=False)
        )
        self.assertIn("run.json is missing", message)

    def test_corrupt_full_run_record_is_a_structured_error(self):
        self.evaluate()
        run = self.run_dir("ito") / "full" / "run.json"
        for text in ("NaN", '{"identity": {"limits": {"timeout_s": NaN}}, "run_hash": "x"}',
                     "{not json"):
            with self.subTest(text=text):
                run.write_text(text)
                message = self.assertError("incomplete_run", self.evaluate)
                self.assertIn("run.json", message)
                code, out = run_cli("verify", "baseline", "--root", str(self.root))
                self.assertEqual((code, out["error"]["code"]), (1, "incomplete_run"), out)

    def test_run_with_another_grader_is_not_scored(self):
        message = self.assertError(
            "runtime_mismatch", self.evaluate, fake=FakeMLX(self.texts, grader="0" * 64)
        )
        self.assertIn(evaluate.GRADER_SOURCE, message)

    def test_parity_gate(self):
        fake = FakeMLX(self.texts)
        (self.root / evaluate.PARITY_EVIDENCE).unlink()
        for evidence in (None, {"schema": 1, "pass": False}, {"schema": 2, "pass": True},
                         {"schema": 1, "pass": "true"}):
            with self.subTest(evidence=evidence):
                if evidence is not None:
                    self.set_parity(evidence)
                message = self.assertError("parity_gate", self.evaluate, fake=fake)
                self.assertIn(evaluate.PARITY_EVIDENCE, message)
                self.assertIn("Task 4", message)
        self.assertEqual(fake.calls, [])

    def test_parity_evidence_for_another_bundle_cannot_unlock_baseline(self):
        self.set_parity(self.parity_evidence(bundle_id="b" * 64))
        fake = FakeMLX(self.texts)
        self.assertError("parity_gate", self.evaluate, fake=fake)
        self.assertEqual(fake.calls, [])

    def test_inconsistent_answers_cannot_unlock_baseline(self):
        evidence = self.parity_evidence()
        evidence["problems"][0]["mlx_answer"] = "2"
        self.set_parity(evidence)
        self.assertError("parity_gate", self.evaluate, fake=FakeMLX(self.texts))

    def test_overflowing_manifest_number_is_a_structured_error(self):
        self.bundle.write_text('{"estimated_peak_bytes": 1024, "other": 1e400}')
        self.assertError("invalid_bundle", self.evaluate)

    def test_math500_download_must_match_its_pinned_metadata(self):
        meta = self.math500 / ".cache/huggingface/download/test.jsonl.metadata"
        good = meta.read_text()
        cases = {
            "wrong revision": lambda: meta.write_text(good.replace(MATH500["revision"], "a" * 40)),
            "edited file": lambda: (self.math500 / "test.jsonl").write_bytes(
                self.math500_bytes + b"\n"),
            "no metadata": meta.unlink,
        }
        fake = FakeMLX(self.texts)
        for name, damage in cases.items():
            with self.subTest(name):
                put_hf_file(self.math500, MATH500["file"], self.math500_bytes,
                            MATH500["revision"])
                damage()
                message = self.assertError("set_mismatch", self.evaluate, fake=fake)
                self.assertIn("hf download HuggingFaceH4/MATH-500 --repo-type dataset", message)
        self.assertEqual(fake.calls, [])

    def test_sets_must_hash_to_their_pins(self):
        fake = FakeMLX(self.texts)
        # A consistently re-downloaded (metadata matches) but different math500 file.
        put_hf_file(self.math500, MATH500["file"], self.math500_bytes + b"\n",
                    MATH500["revision"])
        message = self.assertError("set_mismatch", self.evaluate, fake=fake)
        self.assertIn("not the pinned", message)
        put_hf_file(self.math500, MATH500["file"], self.math500_bytes, MATH500["revision"])
        # A locally edited Itô gold answer.
        data = json.loads(self.ito_path.read_text())
        data["problems"][0]["answer"] = "1.5"
        self.ito_path.write_text(json.dumps(data))
        self.assertError("set_mismatch", self.evaluate, fake=fake)
        self.assertEqual(fake.calls, [])

    def test_bad_bundle_or_set_fails_before_any_run(self):
        fake = FakeMLX(self.texts)
        self.bundle.write_text(json.dumps({"schema": 1}))
        self.assertError("invalid_bundle", self.evaluate, fake=fake)
        self.bundle.write_text("{")
        self.assertError("invalid_bundle", self.evaluate, fake=fake)
        self.bundle.write_text(json.dumps({"estimated_peak_bytes": PEAK}))
        self.set_parity(self.parity_evidence())
        self.ito_path.write_text(
            json.dumps({"problems": [{"id": "x", "question": "q", "answer": "abc"}]})
        )
        self.pinned["ito"]["sha256"] = sha(self.ito_path.read_bytes())
        message = self.assertError("set_mismatch", self.evaluate, fake=fake)
        self.assertIn("non-numeric", message)
        self.assertEqual(fake.calls, [])

    def test_evaluation_needs_a_baseline_with_the_same_settings(self):
        self.assertError("no_baseline", self.evaluate, step="evaluation")
        self.evaluate()
        path = self.run_dir("ito") / "score.json"
        good = path.read_text()
        path.write_text(good.replace(settings_hash(), "0" * 64))
        self.assertError("settings_mismatch", self.evaluate, step="evaluation")
        path.write_text(good)
        trained = self.trained_bundle()
        out = evaluate.evaluate("evaluation", trained, self.math500, self.root, FakeMLX(self.texts))
        self.assertEqual(out["sets"]["math500"]["score"],
                         "guide_runs/evaluation/math500/score.json")
        self.assertEqual(self.score("ito", step="evaluation")["step"], "evaluation")

    def test_evaluation_rejects_other_backbones_and_stale_transfers_before_mlx(self):
        self.evaluate()
        trained = self.trained_bundle()
        fake = FakeMLX(self.texts)
        manifest = json.loads(trained.read_text())
        atomic_json(trained, {**manifest, "reference_bundle_id": "0" * 64})
        self.assertError("bundle_mismatch", evaluate.evaluate, "evaluation", trained,
                         self.math500, self.root, fake)
        atomic_json(trained, manifest)
        self.assertError("bundle_mismatch", evaluate.evaluate, "evaluation", self.bundle,
                         self.math500, self.root, fake)
        name = next(iter(manifest["trained_links"]))
        self.write(self.root / sl.TRAINED_LINKS_DIR / name, "new transfer")
        self.assertError("bundle_mismatch", evaluate.evaluate, "evaluation", trained,
                         self.math500, self.root, fake)
        self.assertEqual(fake.calls, [])

    def test_evaluation_rejects_a_manifest_attesting_to_the_wrong_artifacts(self):
        self.evaluate()
        trained = self.trained_bundle()
        original = json.loads(trained.read_text())
        path = next(k for k in original["trained_links"] if k.endswith("/adapter.pt"))
        wrong_model = next(k for k in original["files"] if k.startswith("planner/"))
        atomic_json(trained, {**original, "files": {**original["files"], wrong_model: "0" * 64}})
        fake = FakeMLX(self.texts)
        self.assertError("bundle_mismatch", evaluate.evaluate, "evaluation", trained,
                         self.math500, self.root, fake)
        copied = "different trained weights"
        self.write(self.root / sl.TRAINED_LINKS_DIR / path, copied)
        atomic_json(trained, {
            **original, "trained_links": {**original["trained_links"], path: sha(copied.encode())},
        })
        self.assertError("bundle_mismatch", evaluate.evaluate, "evaluation", trained,
                         self.math500, self.root, fake)
        self.assertEqual(fake.calls, [])

    def test_evaluation_rejects_a_partial_baseline_score(self):
        self.evaluate()
        trained = self.trained_bundle()
        score = self.score("ito")
        atomic_json(self.run_dir("ito") / "score.json", {
            key: score[key] for key in ("bundle_id", "settings_hash", "set_hash", "n")
        })
        fake = FakeMLX(self.texts)
        self.assertError("score_mismatch", evaluate.evaluate, "evaluation", trained,
                         self.math500, self.root, fake)
        self.assertEqual(fake.calls, [])

    def test_cli(self):
        argv = ["evaluate", "baseline", "--bundle", str(self.bundle), "--math500",
                str(self.math500), "--root", str(self.root)]
        with mock.patch.object(evaluate.subprocess, "run", FakeMLX(self.texts)):
            code, out = run_cli(*argv)
        self.assertEqual(code, 0, out)
        self.assertEqual(out["sets"]["math500"]["accuracy"], "0.6000")
        code, out = run_cli("evaluate", "transfer", *argv[2:])
        self.assertEqual((code, out["error"]["code"]), (2, "usage"))


class VerifyBeforeEvaluateTest(EvaluateTestCase):
    def test_says_to_run_evaluate_first(self):
        message = self.verify_error("incomplete_run")
        self.assertIn("run `evaluate baseline` first", message)


class VerifyBaselineTest(EvaluateTestCase):
    def setUp(self):
        super().setUp()
        self.evaluate()

    def test_receipt_holds_the_rescored_sets(self):
        receipt = verify.verify("baseline", self.root)
        steps.validate_receipt(receipt, sl.STEPS["baseline"])
        self.assertEqual(list(receipt["outputs"]), [
            "guide_runs/baseline/math500/score.json", "guide_runs/baseline/ito/score.json",
        ])
        self.assertEqual(
            receipt["outputs"]["guide_runs/baseline/ito/score.json"],
            sha((self.run_dir("ito") / "score.json").read_bytes()),
        )
        self.assertEqual(receipt["inputs"], {})
        sets = receipt["details"]["sets"]
        self.assertEqual(list(sets), ["math500", "ito"])
        math = self.score("math500")
        self.assertEqual(sets["math500"], {
            key: math[key] for key in ("n", "correct", "accuracy", "set_hash", "bundle_id",
                                       "settings_hash", "mlx_run_identity", "mlx_runtime")
        })
        self.assertEqual(sets["ito"]["accuracy"], "0.5000")

    def test_cli_prints_the_receipt(self):
        code, out = run_cli("verify", "baseline", "--root", str(self.root))
        self.assertEqual(code, 0, out)
        steps.validate_receipt(out, sl.STEPS["baseline"])

    def rewrite(self, path, change):
        data = json.loads(path.read_text())
        change(data)
        atomic_json(path, data)

    def rewrite_score(self, set_name, change):
        self.rewrite(self.run_dir(set_name) / "score.json", change)

    def rewrite_identity(self, set_name, change):
        def apply(record):
            change(record["identity"])
            record["run_hash"] = identity(record["identity"])
        self.rewrite(self.run_dir(set_name) / "full" / "run.json", apply)

    def test_tampered_score_is_caught(self):
        def flip(data):
            data["per_problem"][3]["correct"] = True
            data["correct"] = 4
            data["accuracy"] = "0.8000"
        self.rewrite_score("math500", flip)
        message = self.verify_error("score_mismatch")
        self.assertIn("accuracy, correct, per_problem", message)

    def test_score_with_other_settings_or_set(self):
        self.rewrite_score("ito", lambda d: d.update(settings_hash="0" * 64))
        self.verify_error("settings_mismatch")
        self.evaluate()  # rewrites the scores
        self.rewrite_score("ito", lambda d: d.update(n=500))
        self.verify_error("set_mismatch")

    def test_missing_receipt_is_an_incomplete_run(self):
        sample = self.run_dir("ito") / "full" / f"sample-{identity(self.ito[5]['id'])}.json"
        sample.unlink()
        message = self.verify_error("incomplete_run")
        self.assertIn("1 of 12", message)
        (self.run_dir("math500") / "score.json").unlink()
        self.verify_error("incomplete_run")

    def test_tampered_sample_receipt(self):
        path = self.run_dir("ito") / "full" / f"sample-{identity(self.ito[1]['id'])}.json"
        good = path.read_text()
        boxed = f"\\boxed{{{self.ito[1]['answer']}}}"
        # The text changed but its result_hash did not: not a receipt of this run.
        self.rewrite(path, lambda d: d["result"].update(text=boxed))
        self.assertIn("is not a receipt of this run", self.verify_error("incomplete_run"))

        # Re-hashed consistently: the receipt reads, but the re-score differs from score.json.
        def rehash(data):
            data["result"]["text"] = boxed
            data["result_hash"] = identity(data["result"])
        path.write_text(good)
        self.rewrite(path, rehash)
        self.assertIn("correct", self.verify_error("score_mismatch"))

    def test_tampered_input_is_caught(self):
        self.rewrite(self.run_dir("ito") / "input.json", lambda d: d[0].update(question="2+2?"))
        self.verify_error("set_mismatch")

    def test_changed_sets_are_caught(self):
        data = json.loads(self.ito_path.read_text())
        data["problems"][0]["answer"] = "1.5"
        self.ito_path.write_text(json.dumps(data))
        self.assertIn("not the pinned", self.verify_error("set_mismatch"))

    def test_tampered_math500_copy_is_caught(self):
        source = self.run_dir("math500") / evaluate.SOURCE_DIR / MATH500["file"]
        source.write_bytes(source.read_bytes().replace(b'"answer": "6"', b'"answer": "7"'))
        self.verify_error("set_mismatch")

    def test_run_with_other_settings_is_caught(self):
        cases = {
            "latent_steps": lambda i: i["limits"].update(latent_steps=8),
            "generation": lambda i: i.update(generation="sampled"),
            "chat_date": lambda i: i.update(chat_date=None),
            "MLX_ENABLE_TF32": lambda i: i["runtime"].update(mlx_enable_tf32="default"),
        }
        for field, change in cases.items():
            with self.subTest(field):
                run = self.run_dir("ito") / "full" / "run.json"
                good = run.read_text()
                self.rewrite_identity("ito", change)
                self.assertIn(field, self.verify_error("settings_mismatch"))
                run.write_text(good)

    def test_runtime_without_grader_hash_is_caught(self):
        self.rewrite_identity("ito", lambda i: i["runtime"]["source"].clear())
        self.assertIn(evaluate.GRADER_SOURCE, self.verify_error("settings_mismatch"))

    def test_grader_changed_since_the_run(self):
        with mock.patch.object(evaluate, "legacy_grader_sha256", lambda: "0" * 64):
            self.verify_error("runtime_mismatch")

    def test_evaluator_hash_binds_shared_answer_extraction(self):
        from recursive_mas import answers

        before = evaluate.grader_sha256()
        edited = self.tmp / "answers.py"
        edited.write_bytes(Path(answers.__file__).read_bytes() + b"\n# changed extraction\n")
        with mock.patch.object(answers, "__file__", str(edited)):
            self.assertNotEqual(evaluate.grader_sha256(), before)
        self.assertEqual(evaluate.grader_sha256(), before)

    def test_sets_run_on_different_bundles(self):
        kept = self.tmp / "ito-run"
        shutil.copytree(self.run_dir("ito"), kept)
        shutil.rmtree(self.root / "guide_runs")
        data = json.loads(self.bundle.read_text())
        data["files"] = {"x": "0" * 64}
        self.bundle.write_text(json.dumps(data))
        self.set_parity(self.parity_evidence())
        self.evaluate()
        shutil.rmtree(self.run_dir("ito"))
        shutil.copytree(kept, self.run_dir("ito"))  # consistent, but from the first Bundle
        self.verify_error("bundle_mismatch")

    def test_parity_gate_is_a_refusal_not_a_failure(self):
        self.set_parity({"schema": 1, "pass": False})
        self.verify_error("parity_gate")
        self.assertNotIn("parity_gate", verify.FAILURE_CODES)
        for code in ("incomplete_run", "score_mismatch", "set_mismatch", "settings_mismatch",
                     "bundle_mismatch", "runtime_mismatch"):
            self.assertIn(code, verify.FAILURE_CODES)


class CheckBaselineEndToEndTest(EvaluateTestCase):
    """`check baseline` on the Workstation; the fake ssh runs the host's `verify` in-process."""

    def setUp(self):
        super().setUp()
        self.path = self.tmp / "guide" / "state.json"
        state = st.new_state("sequential_light", {
            "inference": {"ssh": "mini", "repo": str(self.root), "python": "/venv/bin/python",
                          "conversion_python": "/venv/bin/python"},
            "gpu": dict(GPU), "mac_only": False,
        })
        steps.refresh(state)
        for step_id in ("preflight", "smoke"):
            steps.record_receipt(state, step_id, receipt(state, step_id))
        st.save_state(self.path, state)
        self.remote = []

    def ssh(self, argv, timeout):
        self.assertEqual(timeout, hosts.SSH_TIMEOUT)  # baseline is an mlx Step
        self.assertEqual(argv[:4], ["ssh", "-o", "BatchMode=yes", "mini"])
        cd, repo, conj, python, *rest = shlex.split(argv[4])
        self.assertEqual((cd, repo, conj, python), ("cd", str(self.root), "&&", "/venv/bin/python"))
        self.remote.append(rest)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(rest[2:])
        return code, out.getvalue(), ""

    def check(self, step="baseline"):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(hosts, "run_ssh", self.ssh):
            code = cli.main(["check", step, "--state", str(self.path)])
        return code, json.loads(out.getvalue())

    def test_check_records_the_baseline_then_a_tampered_score_fails_it(self):
        self.evaluate()
        code, out = self.check()
        self.assertEqual((code, out["status"]), (0, "done"), out)
        self.assertEqual(self.remote[0][:5], ["-m", "mas_guide", "verify", "baseline", "--root"])
        saved = st.load_state(self.path)["steps"]["baseline"]
        self.assertEqual(saved["receipt"]["details"]["sets"]["ito"]["accuracy"], "0.5000")
        self.assertEqual(set(saved["receipt"]["outputs"]),
                         set(sl.STEPS["baseline"].expected_artifacts))

        path = self.run_dir("math500") / "score.json"
        data = json.loads(path.read_text())
        data["accuracy"] = "0.9000"
        atomic_json(path, data)
        code, out = self.check()
        self.assertEqual((code, out["error"]["code"]), (1, "score_mismatch"), out)
        self.assertEqual(st.load_state(self.path)["steps"]["baseline"]["status"], "failed")

    def test_check_before_evaluate_is_an_incomplete_run(self):
        code, out = self.check()
        self.assertEqual((code, out["error"]["code"]), (1, "incomplete_run"), out)
        self.assertIn("run `evaluate baseline` first", out["error"]["message"])

    def test_checked_evaluation_reports_both_runs_and_is_bound_to_transfer(self):
        self.evaluate()
        baseline_code, baseline = self.check()
        self.assertEqual(baseline_code, 0, baseline)
        trained = self.trained_bundle()
        state = st.load_state(self.path)
        for step in ("inner_planner", "inner_critic", "inner_solver", "outer"):
            steps.record_receipt(state, step, receipt(state, step))
        host_transfer = verify.verify("transfer", self.root)
        steps.record_receipt(state, "transfer", receipt(state, "transfer",
                                                       outputs=host_transfer["outputs"]))
        st.save_state(self.path, state)
        trained_text = {**self.texts, self.ito[1]["id"]: f'\\boxed{{{self.ito[1]["answer"]}}}'}
        evaluate.evaluate("evaluation", trained, self.math500, self.root, FakeMLX(trained_text))
        code, out = self.check("evaluation")
        self.assertEqual((code, out.get("status")), (0, "done"), out)
        code, out = run_cli("report", "--state", str(self.path))
        self.assertEqual(code, 0, out)
        self.assertEqual(out["sets"]["ito"]["baseline"]["correct"], 6)
        self.assertEqual(out["sets"]["ito"]["evaluation"]["correct"], 7)

        # A semantically identical re-published score has a different Receipt hash.
        baseline_path = self.run_dir("math500") / "score.json"
        baseline_path.write_text(baseline_path.read_text() + "\n")
        code, out = self.check()
        self.assertEqual((code, out.get("stale")), (0, ["evaluation"]), out)
        report_code, out = run_cli("report", "--state", str(self.path))
        self.assertEqual(report_code, 0, out)
        self.assertEqual(out["sets"]["ito"]["evaluation"]["status"], "stale")
        self.assertIsNone(out["sets"]["ito"]["difference"])
        code, out = self.check("evaluation")
        self.assertEqual((code, out["error"]["code"]), (1, "inputs_mismatch"), out)
        self.assertError("resume_mismatch", evaluate.evaluate, "evaluation", trained,
                         self.math500, self.root, FakeMLX(trained_text))
        shutil.rmtree(self.root / "guide_runs" / "evaluation")
        evaluate.evaluate("evaluation", trained, self.math500, self.root, FakeMLX(trained_text))
        code, out = self.check("evaluation")
        self.assertEqual((code, out.get("status")), (0, "done"), out)

        name = next(iter(host_transfer["outputs"]))
        self.write(self.root / name, "another link")
        code, out = self.check("evaluation")
        self.assertEqual((code, out["error"]["code"]), (1, "bundle_mismatch"), out)


class BaselineCommandTest(unittest.TestCase):
    def test_renders_evaluate_on_the_inference_host(self):
        from tests_guide.test_steps import fresh

        state = fresh()
        rendered = sl.STEPS["baseline"].render_command(state)
        inference = state["hosts"]["inference"]
        self.assertEqual(rendered["host"], "inference")
        self.assertEqual(rendered["cwd"], inference["repo"])
        self.assertEqual(rendered["argv"], [
            inference["python"], "-m", "mas_guide", "evaluate", "baseline",
            "--bundle", "BUNDLE.json", "--math500", "MATH500_DIR",
        ])
        self.assertIn("MATH500_DIR", rendered["display"])
        self.assertIn(f"--revision {MATH500['revision']}", rendered["note"])
        self.assertEqual(sl.STEPS["baseline"].expected_artifacts, (
            "guide_runs/baseline/math500/score.json", "guide_runs/baseline/ito/score.json",
        ))


if __name__ == "__main__":
    unittest.main()
