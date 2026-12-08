import argparse
import contextlib
import copy
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from datetime import date, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from inference import run
from inference.inference_utils.inference_mas_results import reference_result
from mas_guide.devtools import parity
from mas_guide.errors import StateError
from recursive_mas.contracts import identity
from tests_guide.test_bundles import make_sources

N = parity.N
ROOT = Path(__file__).resolve().parent.parent
TODAY = datetime.now().astimezone().isoformat(timespec="seconds")


def write_math500(directory, rows=22, revision=parity.MATH500["revision"]):
    """A fake pinned test.jsonl plus the metadata `hf download --local-dir` leaves."""
    path = directory / "test.jsonl"
    lines = [
        json.dumps({"problem": f"What is {i} + 0?", "solution": "...", "answer": str(i),
                    "subject": "Algebra", "level": 1, "unique_id": f"test/algebra/{i}.json"})
        for i in range(rows)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    meta = directory / ".cache" / "huggingface" / "download" / "test.jsonl.metadata"
    meta.parent.mkdir(parents=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    meta.write_text(f"{revision}\n{digest}\n1764000000.0\n", encoding="utf-8")
    return path


def rows_of(path):
    return [json.loads(line) for line in path.read_text().splitlines()][:N]


def write_reference(path, rows, outputs, started_at=TODAY, ended_at=TODAY, **changes):
    samples = [
        {"sample_idx": i, "question": row["problem"], "gold_answer_raw": row["answer"],
         "raw_output": out, "pred_answer_parsed": "unused", "correct": False}
        for i, (row, out) in enumerate(zip(rows, outputs))
    ]
    doc = {"schema": 1, "kind": parity.REFERENCE_KIND,
           "argv": ["inference/run.py", *parity.REFERENCE_ARGS],
           "started_at": started_at, "ended_at": ended_at,
           "env": {"torch": "2.6.0", "cuda": "12.4"},
           "inputs": parity._reference_inputs(), "samples": samples}
    doc.update(changes)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return doc


def write_mlx(directory, rows, texts, limits=None, input_rows=None, elapsed_s=1.0):
    """Receipts in the layout recursive_mlx.results.Receipts writes."""
    directory.mkdir()
    ident = {
        "bundle_id": "b" * 64,
        "input_hash": identity([{"id": r["unique_id"], "question": r["problem"]}
                                for r in (input_rows or rows)]),
        "limits": limits or {**parity.MLX_LIMITS, "timeout_s": 72000.0},
        "runtime": {"port_version": "0.1", "dependencies": {"mlx": "0.29"}},
        "generation": "greedy",
    }
    run_hash = identity(ident)
    (directory / "run.json").write_text(
        json.dumps({"schema": 1, "identity": ident, "run_hash": run_hash}))
    for row, text in zip(rows, texts):
        result = {"backend": "mlx", "text": text, "token_ids": [1], "answer_retry": False,
                  "elapsed_s": elapsed_s}
        record = {"run_hash": run_hash, "sample_id": row["unique_id"], "result": result,
                  "result_hash": identity(result)}
        (directory / ("sample-" + identity(row["unique_id"]) + ".json")).write_text(
            json.dumps(record))
    return run_hash


class ParityCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.math500 = write_math500(self.root)
        pinned = {**parity.MATH500, "sha256": hashlib.sha256(self.math500.read_bytes()).hexdigest()}
        patcher = mock.patch.object(parity, "MATH500", pinned)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.rows = rows_of(self.math500)
        self.ref = self.root / "reference.json"
        self.mlx = self.root / "mlx"
        self.out = self.root / "evidence.json"

    def tearDown(self):
        self.tmp.cleanup()

    def fixture(self, disagree=2):
        """Reference answers every problem correctly; MLX differs on the last `disagree`."""
        ref_out = [f"Steps...\nThe answer is $\\boxed{{{r['answer']}}}$." for r in self.rows]
        mlx_out = [f"Final Answer: ${r['answer']}$" for r in self.rows]
        for i in range(N - disagree, N):
            mlx_out[i] = "Final Answer: \\boxed{999}"
        write_reference(self.ref, self.rows, ref_out)
        write_mlx(self.mlx, self.rows, mlx_out)

    def compare(self, **kw):
        return parity.compare(self.ref, self.mlx, self.math500, self.out, **kw)


class CompareTest(ParityCase):
    def test_eighteen_of_twenty_pass(self):
        self.fixture(disagree=2)
        evidence = self.compare(reference_env={"driver": "550.54"})
        self.assertEqual(evidence["agree_count"], 18)
        self.assertTrue(evidence["pass"])
        self.assertEqual(evidence["reference"]["accuracy"], 1.0)
        self.assertEqual(evidence["mlx"]["accuracy"], 0.9)
        self.assertEqual(evidence["mlx"]["bundle_id"], "b" * 64)
        self.assertEqual(evidence["reference"]["env"],
                         {"torch": "2.6.0", "cuda": "12.4", "driver": "550.54"})
        self.assertEqual(evidence["reference"]["inputs"], parity._reference_inputs())
        self.assertEqual(evidence["mlx"]["env"]["dependencies"], {"mlx": "0.29"})
        first = evidence["problems"][0]
        self.assertEqual(first, {
            "id": "test/algebra/0.json", "gold": "0", "reference_answer": "0",
            "mlx_answer": "$0$", "agree": True, "reference_correct": True,
            "mlx_correct": True,
        })
        self.assertFalse(evidence["problems"][-1]["agree"])
        self.assertEqual(evidence["problems"][-1]["mlx_answer"], "999")
        self.assertEqual(parity.load_parity_evidence(self.out), evidence)

    def test_seventeen_of_twenty_fail(self):
        self.fixture(disagree=3)
        evidence = self.compare()
        self.assertEqual(evidence["agree_count"], 17)
        self.assertFalse(evidence["pass"])
        self.assertFalse(parity.load_parity_evidence(self.out)["pass"])

    def test_fixed_chat_date_run_cannot_satisfy_same_day_parity(self):
        self.fixture()
        path = self.mlx / "run.json"
        run = json.loads(path.read_text())
        run["identity"]["chat_date"] = "26 Jul 2024"
        run["run_hash"] = identity(run["identity"])
        path.write_text(json.dumps(run))
        for sample_path in self.mlx.glob("sample-*.json"):
            sample = json.loads(sample_path.read_text())
            sample["run_hash"] = run["run_hash"]
            sample_path.write_text(json.dumps(sample))
        with self.assertRaises(StateError) as ctx:
            self.compare()
        self.assertEqual(ctx.exception.code, "settings_mismatch")

    def test_missing_answers_never_agree(self):
        self.fixture(disagree=0)
        doc = json.loads(self.ref.read_text())
        doc["samples"][0]["raw_output"] = ""
        self.ref.write_text(json.dumps(doc))
        evidence = self.compare()
        self.assertIsNone(evidence["problems"][0]["reference_answer"])
        self.assertFalse(evidence["problems"][0]["agree"])
        self.assertEqual(evidence["agree_count"], 19)

    def test_never_overwrites_evidence(self):
        self.fixture()
        self.out.write_text("{}")
        with self.assertRaises(StateError) as ctx:
            self.compare()
        self.assertEqual(ctx.exception.code, "output_exists")
        self.assertEqual(self.out.read_text(), "{}")

    def test_reference_with_different_checkpoint_revision_is_refused(self):
        self.fixture()
        doc = json.loads(self.ref.read_text())
        doc["inputs"]["checkpoints"]["solver"]["revision"] = "0" * 40
        self.ref.write_text(json.dumps(doc))
        self.assert_refused("invalid_reference")

    def test_reference_question_misaligned_refused(self):
        self.fixture()
        doc = json.loads(self.ref.read_text())
        doc["samples"][3]["question"] = "What is 4 + 0?"
        self.ref.write_text(json.dumps(doc))
        self.assert_refused("misaligned")

    def test_reference_gold_misaligned_refused(self):
        self.fixture()
        doc = json.loads(self.ref.read_text())
        doc["samples"][3]["gold_answer_raw"] = "42"
        self.ref.write_text(json.dumps(doc))
        self.assert_refused("misaligned")

    def test_mlx_other_input_refused(self):
        ref_out = [f"\\boxed{{{r['answer']}}}" for r in self.rows]
        write_reference(self.ref, self.rows, ref_out)
        shuffled = list(reversed(self.rows))
        write_mlx(self.mlx, self.rows, ref_out, input_rows=shuffled)
        self.assert_refused("misaligned")

    def test_mlx_other_settings_refused(self):
        ref_out = [f"\\boxed{{{r['answer']}}}" for r in self.rows]
        write_reference(self.ref, self.rows, ref_out)
        write_mlx(self.mlx, self.rows, ref_out,
                  limits={**parity.MLX_LIMITS, "rounds": 2, "timeout_s": 1.0})
        self.assert_refused("settings_mismatch")

    def test_missing_mlx_receipt_refused(self):
        self.fixture()
        next(self.mlx.glob("sample-*.json")).unlink()
        self.assert_refused("mlx_incomplete")

    def test_tampered_mlx_receipt_refused(self):
        self.fixture()
        path = next(self.mlx.glob("sample-*.json"))
        record = json.loads(path.read_text())
        record["result"]["text"] = "\\boxed{1}"
        path.write_text(json.dumps(record))
        self.assert_refused("invalid_mlx_receipts")

    def test_other_reference_arguments_refused(self):
        ref_out = [f"\\boxed{{{r['answer']}}}" for r in self.rows]
        write_reference(self.ref, self.rows, ref_out, argv=["inference/run.py", "--style", "x"])
        write_mlx(self.mlx, self.rows, ref_out)
        self.assert_refused("invalid_reference")

    def test_different_days_refused(self):
        self.fixture()
        yesterday = time.time() - 86400
        path = next(self.mlx.glob("sample-*.json"))
        os.utime(path, (yesterday, yesterday))
        self.assert_refused("different_days")

    def test_reference_on_another_day_refused(self):
        ref_out = [f"\\boxed{{{r['answer']}}}" for r in self.rows]
        yesterday = (datetime.now().astimezone() - timedelta(days=1)).isoformat(timespec="seconds")
        write_reference(self.ref, self.rows, ref_out, started_at=yesterday, ended_at=yesterday)
        write_mlx(self.mlx, self.rows, ref_out)
        self.assert_refused("different_days")

    def test_mlx_sample_spanning_midnight_refused(self):
        """Finished today, 30 s after midnight, but started 2 minutes earlier: yesterday."""
        ref_out = [f"\\boxed{{{r['answer']}}}" for r in self.rows]
        write_reference(self.ref, self.rows, ref_out)
        write_mlx(self.mlx, self.rows, ref_out, elapsed_s=120.0)
        just_after_midnight = datetime.combine(date.today(), dt_time.min).timestamp() + 30
        for path in self.mlx.glob("sample-*.json"):
            os.utime(path, (just_after_midnight, just_after_midnight))
        self.assert_refused("different_days")

    def test_dates_include_mlx_sample_starts(self):
        self.fixture()
        evidence = self.compare()
        today = date.today().isoformat()
        self.assertEqual((evidence["reference"]["dates"], evidence["mlx"]["dates"]),
                         ([today], [today]))

    def test_unpinned_dataset_refused(self):
        other = self.root / "other"
        other.mkdir()
        math500 = write_math500(other, revision="0" * 40)
        with self.assertRaises(StateError) as ctx:
            parity.compare(self.ref, self.mlx, math500, self.out)
        self.assertEqual(ctx.exception.code, "dataset_mismatch")

    def assert_refused(self, code):
        with self.assertRaises(StateError) as ctx:
            self.compare()
        self.assertEqual(ctx.exception.code, code, ctx.exception.message)
        self.assertFalse(self.out.exists())


class EvidenceValidatorTest(ParityCase):
    def setUp(self):
        super().setUp()
        self.fixture(disagree=2)
        self.good = self.compare()
        self.path = self.root / "check.json"

    def assert_invalid(self, mutate):
        data = copy.deepcopy(self.good)
        mutate(data)
        self.path.write_text(json.dumps(data))
        with self.assertRaises(StateError) as ctx:
            parity.load_parity_evidence(self.path)
        self.assertEqual(ctx.exception.code, "invalid_parity_evidence")

    def test_rejects_malformed(self):
        cases = {
            "missing key": lambda d: d.pop("pass"),
            "extra key": lambda d: d.update(extra=1),
            "wrong gate": lambda d: d.update(gate="other"),
            "wrong threshold": lambda d: d.update(threshold=17),
            "bool n": lambda d: d.update(n=True),
            "agree_count off": lambda d: d.update(agree_count=19),
            "pass inconsistent": lambda d: d.update(**{"pass": False}),
            "accuracy off": lambda d: d["mlx"].update(accuracy=1.0),
            "accuracy string": lambda d: d["reference"].update(accuracy="1.0"),
            "short problems": lambda d: d["problems"].pop(),
            "duplicate id": lambda d: d["problems"][1].update(id=d["problems"][0]["id"]),
            "agree not bool": lambda d: d["problems"][0].update(agree=1),
            "missing answer agrees": lambda d: d["problems"][0].update(mlx_answer=None),
            "bad bundle id": lambda d: d["mlx"].update(bundle_id="xyz"),
            "bad dates": lambda d: d["mlx"].update(dates=[]),
            "naive created_at": lambda d: d.update(created_at="2026-11-29T10:00:00"),
            "not an object": lambda d: d.clear(),
        }
        for name, mutate in cases.items():
            with self.subTest(name):
                self.assert_invalid(mutate)

    def test_missing_file(self):
        with self.assertRaises(StateError) as ctx:
            parity.load_parity_evidence(self.root / "absent.json")
        self.assertEqual(ctx.exception.code, "parity_evidence_missing")

    def test_default_path(self):
        self.assertEqual(
            parity.PARITY_EVIDENCE.relative_to(parity.WORKSTATION_REPO).as_posix(),
            "docs/evidence/mlx-parity-sequential-light-math500.json",
        )


class CommandsTest(ParityCase):
    def setUp(self):
        super().setUp()
        self.bundle = self.root / "bundle" / "bundle.json"
        self.bundle.parent.mkdir()
        self.bundle.write_text(json.dumps({"schema": 1, "estimated_peak_bytes": 12345}))

    def test_writes_first_twenty_rows_and_renders(self):
        out = parity.commands(self.math500, self.bundle, self.root / "run",
                              gpu_python="/opt/py", mlx_python="/mlx/py")
        written = json.loads((self.root / "run" / "parity_input.json").read_text())
        self.assertEqual(written, [{"id": r["unique_id"], "question": r["problem"]}
                                   for r in self.rows])
        self.assertEqual(len(written), N)
        self.assertEqual(out["dataset"]["revision"], parity.MATH500["revision"])
        mlx = out["mlx"]["argv"]
        self.assertEqual(mlx[:4], ["/mlx/py", "-m", "recursive_mlx", "run"])
        flags = dict(zip(mlx[4::2], mlx[5::2]))
        self.assertEqual(flags["--memory-budget-bytes"], "12345")
        self.assertEqual(flags["--rounds"], "3")
        self.assertEqual(flags["--latent-steps"], "32")
        self.assertEqual(flags["--max-tokens"], "1000")
        self.assertEqual(flags["--max-context"], "4096")
        self.assertEqual(flags["--max-samples"], "20")
        self.assertEqual(flags["--timeout-s"], str(N * parity.PER_SAMPLE_TIMEOUT_S))
        self.assertEqual(mlx[-1], "--allow-unqualified")
        self.assertEqual(out["reference"]["argv"], [
            "/opt/py", "-m", "mas_guide.devtools.parity", "reference",
            "--sources", parity.REFERENCE_SOURCES_DIR,
            "--math500", parity.REFERENCE_MATH500, "--out", parity.REFERENCE_OUT,
        ])
        self.assertEqual(out["reference"]["host"], "gpu")
        self.assertIn("compare", out["next"]["argv"])
        # The same rows again are fine; different rows in the same place are refused.
        parity.commands(self.math500, self.bundle, self.root / "run")
        (self.root / "run" / "parity_input.json").write_text("[]")
        with self.assertRaises(StateError) as ctx:
            parity.commands(self.math500, self.bundle, self.root / "run")
        self.assertEqual(ctx.exception.code, "output_exists")

    def test_input_hash_matches_what_compare_expects(self):
        parity.commands(self.math500, self.bundle, self.root / "run")
        written = json.loads((self.root / "run" / "parity_input.json").read_text())
        self.assertEqual(identity(written),
                         identity(parity.parity_input(parity.load_math500(self.math500))))

    def test_bundle_without_peak_refused(self):
        self.bundle.write_text(json.dumps({"schema": 1}))
        with self.assertRaises(StateError) as ctx:
            parity.commands(self.math500, self.bundle, self.root / "run")
        self.assertEqual(ctx.exception.code, "invalid_bundle")

    def test_tampered_dataset_refused(self):
        with self.math500.open("a") as f:
            f.write("{}\n")
        with self.assertRaises(StateError) as ctx:
            parity.commands(self.math500, self.bundle, self.root / "run")
        self.assertEqual(ctx.exception.code, "dataset_mismatch")

    def test_rewritten_dataset_and_metadata_cannot_override_pinned_hash(self):
        with self.math500.open("a") as f:
            f.write("{}\n")
        meta = self.root / ".cache/huggingface/download/test.jsonl.metadata"
        revision, _, timestamp = meta.read_text().splitlines()
        digest = hashlib.sha256(self.math500.read_bytes()).hexdigest()
        meta.write_text(f"{revision}\n{digest}\n{timestamp}\n")
        with self.assertRaises(StateError) as ctx:
            parity.commands(self.math500, self.bundle, self.root / "run")
        self.assertEqual(ctx.exception.code, "dataset_mismatch")
        self.assertIn("sha256", ctx.exception.message)


class AgreementTest(unittest.TestCase):
    PAIRS = [("\\frac{1}{2}", "\\frac{1}{2}"), ("\\text{east}", "\\text{east}"),
             ("3.5", "3.9"), ("\\text{east}", "east"), ("x + 1", "x+1"), ("0", "0.0"),
             ("12", "12.5"), ("\\left(1, 2\\right)", "(1,2)"), ("", "")]

    def test_self_agreement_for_nested_braces(self):
        for answer in ("\\frac{1}{2}", "\\text{east}", "\\sqrt{\\frac{3}{4}}", "(1, 2)"):
            with self.subTest(answer=answer):
                self.assertTrue(parity.answers_agree(answer, answer))

    def test_strict_not_lossy(self):
        self.assertFalse(parity.answers_agree("3.5", "3.9"))
        self.assertFalse(parity.answers_agree("12", "12.5"))
        self.assertFalse(parity.answers_agree("0", "0.0"))
        self.assertTrue(parity.answers_agree("\\text{east}", "east"))
        self.assertTrue(parity.answers_agree("x + 1", "x+1"))
        self.assertTrue(parity.answers_agree("\\left(1, 2\\right)", "(1,2)"))
        self.assertFalse(parity.answers_agree(None, None))
        self.assertFalse(parity.answers_agree("1", None))

    def test_symmetric(self):
        for a, b in self.PAIRS:
            with self.subTest(a=a, b=b):
                self.assertEqual(parity.answers_agree(a, b), parity.answers_agree(b, a))


def tiny_reference(config, paths, *, dataset_loader, report):
    # The numerical boundary consumes the actual release config and the caller's pinned rows.
    name, questions, golds, metadata = dataset_loader(
        dataset=config.dataset, dataset_split=config.dataset_split,
        num_samples=config.num_samples, shuffle=False, return_metadata=True,
    )
    outputs = [f"work \\boxed{{{i if i != 3 else 99}}}" for i in range(len(questions))]
    grades = [parity.answer_grading.compare_answers(gold, text, name)
              for gold, text in zip(golds, outputs, strict=True)]
    correct = sum(grade[2] for grade in grades)
    report("Sample logs")
    return reference_result(
        name, questions, golds, [outputs], [config.seed], [correct], correct,
        math_grades=[grades], sample_metadata=metadata,
    )


class ReferenceRunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.out = self.root / "guide_runs" / "parity" / "reference.json"
        self.sources = self.root / "sources"
        make_sources(self.sources)
        data_dir = self.root / "math500"
        data_dir.mkdir()
        self.math500 = write_math500(data_dir)
        patcher = mock.patch.object(parity, "MATH500", {
            **parity.MATH500, "sha256": hashlib.sha256(self.math500.read_bytes()).hexdigest(),
        })
        patcher.start()
        self.addCleanup(patcher.stop)
        self.boundary = mock.Mock(side_effect=tiny_reference)
        module = SimpleNamespace(build_parser=lambda **_: argparse.ArgumentParser(),
                                 execute=self.boundary)
        patcher = mock.patch.object(run, "_family_module", return_value=module)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def reference(self, *, dry_run=False):
        with contextlib.redirect_stderr(io.StringIO()):
            return parity.reference(self.out, ROOT, sources=self.sources,
                                    math500=self.math500, dry_run=dry_run)

    def test_records_raw_outputs_and_restores_process_state(self):
        argv, path = list(sys.argv), list(sys.path)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            summary = self.reference()
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual((sys.argv, sys.path), (argv, path))
        self.assertEqual(summary["n"], N)
        config, paths = self.boundary.call_args.args
        self.assertFalse(config.do_sample)
        self.assertTrue(config.ans)
        self.assertEqual(config.ans_max_new_tokens, 16)
        self.assertEqual(paths.repo_paths["solver"], (self.sources / "solver").resolve())
        self.assertEqual(summary["reference_accuracy"], 0.95)
        doc = json.loads(self.out.read_text())
        self.assertEqual(doc["argv"], ["inference/run.py", *parity.REFERENCE_ARGS])
        self.assertEqual(doc["samples"][3], {
            "sample_idx": 3, "question": "What is 3 + 0?", "gold_answer_raw": "3",
            "raw_output": "work \\boxed{99}", "pred_answer_parsed": "99", "correct": False,
        })
        self.assertIn("python", doc["env"])
        self.assertIn("Sample logs", (self.out.with_suffix(".log")).read_text())
        self.assertEqual(sorted(p.name for p in self.out.parent.iterdir()),
                         ["reference.json", "reference.log"])
        with self.assertRaises(StateError) as ctx:
            self.reference()
        self.assertEqual(ctx.exception.code, "output_exists")

    def test_dependency_stdout_noise_cannot_corrupt_the_single_json_stdout(self):
        def noisy(config, paths, **kwargs):
            print("library banner on stdout")
            return tiny_reference(config, paths, **kwargs)

        self.boundary.side_effect = noisy
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            summary = parity.reference(self.out, ROOT, sources=self.sources, math500=self.math500)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("library banner on stdout", stderr.getvalue())
        self.assertEqual(summary["n"], N)

    def test_alternate_root_with_shared_contracts_runs_its_own_reference_runner(self):
        import shutil

        other = self.root / "checkout"
        ignore = shutil.ignore_patterns("__pycache__")
        for package in ("inference", "recursive_mas"):
            shutil.copytree(ROOT / package, other / package, ignore=ignore)
        (other / "inference" / "inference_utils" / "inference_mas.py").write_text(
            "import argparse\n"
            "from tests_guide.test_parity import tiny_reference\n\n\n"
            "def build_parser(**_):\n"
            "    return argparse.ArgumentParser()\n\n\n"
            "def execute(config, paths, *, dataset_loader, report):\n"
            "    report('alternate checkout runner')\n"
            "    return tiny_reference(config, paths, dataset_loader=dataset_loader, report=report)\n"
        )
        argv, path = list(sys.argv), list(sys.path)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            summary = parity.reference(self.out, other, sources=self.sources, math500=self.math500)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual((summary["n"], summary["reference_accuracy"]), (N, 0.95))
        self.assertIn("alternate checkout runner", self.out.with_suffix(".log").read_text())
        self.boundary.assert_not_called()
        self.assertEqual((sys.argv, sys.path), (argv, path))
        self.assertEqual([name for name in sys.modules if name.startswith("_parity_reference_")], [])
        self.assertEqual(json.loads(self.out.read_text())["samples"][3]["raw_output"], "work \\boxed{99}")

    def test_other_root_must_share_the_imported_recursive_mas_contracts(self):
        import shutil

        other = self.root / "checkout"
        ignore = shutil.ignore_patterns("__pycache__")
        for package in ("inference", "recursive_mas"):
            shutil.copytree(ROOT / package, other / package, ignore=ignore)
        planned = parity.reference(self.out, other, sources=self.sources, math500=self.math500, dry_run=True)
        self.assertEqual(planned["status"], "planned")
        prompts = other / "recursive_mas" / "prompts.py"
        prompts.write_text(prompts.read_text() + "\nEDITED = True\n")
        with self.assertRaises(StateError) as ctx:
            parity.reference(self.out, other, sources=self.sources, math500=self.math500)
        self.assertEqual(ctx.exception.code, "reference_mismatch")
        self.boundary.assert_not_called()
        self.assertFalse(self.out.parent.exists())

    def test_dry_run_validates_inputs_without_invoking_runner(self):
        with mock.patch.object(parity, "_reference_runner", side_effect=AssertionError("must not invoke")):
            report = self.reference(dry_run=True)
        self.assertEqual(report["status"], "planned")
        self.assertEqual(report["inputs"]["math500"]["sha256"],
                         hashlib.sha256(self.math500.read_bytes()).hexdigest())
        self.assertFalse(self.out.parent.exists())

    def test_tampered_snapshot_refused_before_import(self):
        (self.sources / "critic" / "model.safetensors").write_text("tampered")
        with self.assertRaises(StateError) as ctx:
            self.reference()
        self.assertEqual(ctx.exception.code, "source_mismatch")
        self.assertIn("critic/model.safetensors", ctx.exception.message)
        self.boundary.assert_not_called()

    def test_unpinned_dataset_refused_before_import(self):
        self.math500.write_bytes(self.math500.read_bytes() + b"\n")
        with self.assertRaises(StateError) as ctx:
            self.reference()
        self.assertEqual(ctx.exception.code, "dataset_mismatch")
        self.boundary.assert_not_called()

    def test_failed_run_leaves_nothing_and_can_be_retried(self):
        self.boundary.side_effect = RuntimeError("CUDA out of memory")
        with self.assertRaises(StateError) as ctx:
            self.reference()
        self.assertEqual(ctx.exception.code, "reference_failed")
        self.assertIn("CUDA out of memory", ctx.exception.message)
        self.assertEqual(list(self.out.parent.iterdir()), [])
        self.boundary.side_effect = tiny_reference
        self.assertEqual(self.reference()["n"], N)

    def test_reference_refuses_sample_id_mismatch_even_if_question_and_gold_match(self):
        def bad_ids(config, paths, *, dataset_loader, report):
            from dataclasses import replace
            result = tiny_reference(config, paths, dataset_loader=dataset_loader, report=report)
            return replace(result, samples=(replace(result.samples[0], sample_id="other-id"),
                                            *result.samples[1:]))

        self.boundary.side_effect = bad_ids
        with self.assertRaises(StateError) as ctx:
            self.reference()
        self.assertEqual(ctx.exception.code, "reference_mismatch")
        self.assertFalse(self.out.exists())


class CliTest(unittest.TestCase):
    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = parity.main(list(argv))
        return code, json.loads(out.getvalue())

    def test_overview_usage_and_error(self):
        code, out = self.run_main()
        self.assertEqual((code, out["tool"]), (0, "mlx_parity"))
        code, out = self.run_main("compare")
        self.assertEqual((code, out["error"]["code"]), (2, "usage"))
        code, out = self.run_main("compare", "--reference", "r", "--mlx", "m", "--math500",
                                  "/nonexistent/test.jsonl", "--out", "/nonexistent/e.json",
                                  "--reference-env", "[]")
        self.assertEqual((code, out["error"]["code"]), (2, "usage"))
        code, out = self.run_main("compare", "--reference", "r", "--mlx", "m", "--math500",
                                  "/nonexistent/test.jsonl", "--out", "/nonexistent/e.json")
        self.assertEqual((code, out["error"]["code"]), (1, "dataset_mismatch"))


if __name__ == "__main__":
    unittest.main()
