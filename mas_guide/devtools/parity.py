"""MLX parity gate (plan Task 4): does the MLX port answer like the reference runner?

Pre-registered rule: on the first N=20 math500 problems, with greedy decoding and the
Evaluation settings, at least THRESHOLD=18 of the 20 extracted answers agree.

Subcommands (`python -m mas_guide.devtools.parity <cmd>`; one JSON object on stdout,
`{"error": {"code", "message"}}` and exit 1 on failure, exit 2 on usage errors):

- `commands --math500 <test.jsonl> --bundle <bundle.json> --out <dir>` (Inference Host):
  checks the pinned MATH-500 file, writes `<dir>/parity_input.json` (the first 20 rows
  in file order as `{id: unique_id, question: problem}`), and prints the CUDA reference,
  MLX and compare commands.
- `reference --sources <dir> --math500 <test.jsonl> --out <reference.json> [--root <repo>]
  [--dry-run]` (GPU Host, PyTorch Python): validates the four pinned local snapshots
  and the same dataset file before importing the runner. Dry run exits after verification
  without loading a model or writing artifacts. Otherwise it executes `inference/run.py`
  with local checkpoint overrides and records
  the solver's raw final output per problem. Needed because `run.py` forwards
  `--result_jsonl` only for the deliberation family (sequential runs write nothing), and
  the `result_jsonl` record has only the runner's own extracted answer, not the raw text.
  The tool appends `--result_jsonl` to the sequential CLI and wraps the runner's
  `compare_answers`, which `inference_mas.main` calls once per problem, in order, with
  (gold, raw solver output); each recorded call is checked against the matching
  `result_jsonl` record before anything is written.
- `compare --reference <reference.json> --mlx <receipts dir> --math500 <test.jsonl>
  --out <evidence.json> [--reference-env JSON]` (Inference Host): extracts both backends'
  answers with the same extractor (`answer_grading.extract_pred_answer`, as the math500
  branch of `compare_answers` does), compares the two extracted answers strictly (see
  `answers_agree`), grades both against gold with `compare_answers`, and writes the
  evidence file (never overwritten). Refuses when ids, questions or gold answers do not
  line up, when the MLX run used other inputs or settings, or when the two runs did not
  happen on one local calendar day (the Llama-3.2 chat template inserts today's date).

Evidence schema (PARITY_EVIDENCE; `load_parity_evidence` validates it exactly):
    {"schema": 1, "gate": "mlx_parity", "variant": "sequential_light", "dataset": "math500",
     "dataset_revision": MATH500_REVISION, "n": 20, "threshold": 18,
     "agree_count": int, "pass": agree_count >= threshold,
     "reference": {"accuracy": float in [0, 1], "env": {...}, "inputs": {...},
                   "dates": ["YYYY-MM-DD", ...]},
     "mlx": {"accuracy": float in [0, 1], "env": {...}, "bundle_id": sha256 hex,
             "run_hash": sha256 hex, "dates": ["YYYY-MM-DD", ...]},
     "problems": [{"id": unique_id, "gold": str, "reference_answer": str | null,
                   "mlx_answer": str | null, "agree": bool,
                   "reference_correct": bool, "mlx_correct": bool}, ...],  # n entries
     "created_at": ISO-8601 with UTC offset}
`agree` is strict: the two extracted answers are equal as strings, or after
`normalize_latex_text_string`, or after `normalize_raw_no_space`; a missing answer never
agrees. `accuracy` is separate: it uses the math500 `compare_answers` grade against gold.
`dates` are the local calendar dates the runs covered: the reference's start and end;
for MLX each sample's start
(receipt mtime − elapsed_s) and finish (receipt mtime).
"""

import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from inference.inference_utils import answer_grading
from recursive_mlx.results import identity

from .. import hfmeta
from ..errors import StateError
from ..steps import WORKSTATION_REPO, command
from ..variants import sequential_light as sl
from . import Parser, cli_main, read_json, refuse_existing, stderr_stdout, write_new_json

PARITY_EVIDENCE_RELATIVE = "docs/evidence/mlx-parity-sequential-light-math500.json"
PARITY_EVIDENCE = WORKSTATION_REPO / PARITY_EVIDENCE_RELATIVE
SCHEMA = 1
GATE = "mlx_parity"
VARIANT = "sequential_light"
DATASET = "math500"
MATH500 = sl.EVAL_SETS[DATASET]
N = 20
THRESHOLD = 18
# Default MLX --timeout-s: the timeout bounds the whole run, and uncached greedy decoding of
# up to 1000 tokens on three Backbones can take many minutes per problem.
PER_SAMPLE_TIMEOUT_S = 3600
INPUT_FILE = "parity_input.json"
REFERENCE_FILE = "reference.json"
MLX_DIR = "mlx"
# Repo-relative output of `reference` on the GPU Host.
REFERENCE_OUT = f"guide_runs/parity/{REFERENCE_FILE}"
REFERENCE_SOURCES_DIR = "guide_runs/parity/reference-sources"
REFERENCE_MATH500 = "guide_runs/parity/math500/test.jsonl"
# inference/run.py arguments; run.py applies the release settings for the rest (3 rounds,
# latent length 32, seed 42, 1000 new tokens, --ans answer retry). Batch size 1 matches MLX.
REFERENCE_ARGS = (
    "--style", VARIANT, "--dataset", DATASET, "--do_sample", "0",
    "--num_samples", str(N), "--batch_size", "1",
    "--device", "cuda", "--trust_remote_code", "0",
)
REFERENCE_KIND = "mlx_parity_reference"
MLX_LIMITS = {
    "rounds": sl.EVAL.rounds,
    "latent_steps": sl.EVAL.latent_steps,
    "max_tokens": sl.EVAL.max_new_tokens,
    "max_context": sl.EVAL_MAX_CONTEXT,
    "max_samples": N,
}

_EVIDENCE_KEYS = {
    "schema", "gate", "variant", "dataset", "dataset_revision", "n", "threshold",
    "agree_count", "pass", "reference", "mlx", "problems", "created_at",
}
_REFERENCE_KEYS = {"accuracy", "env", "inputs", "dates"}
_MLX_KEYS = {"accuracy", "env", "bundle_id", "run_hash", "dates"}
_PROBLEM_KEYS = {
    "id", "gold", "reference_answer", "mlx_answer", "agree", "reference_correct",
    "mlx_correct",
}
_REFERENCE_FILE_KEYS = {"schema", "kind", "argv", "started_at", "ended_at", "env", "inputs",
                        "samples"}
_SAMPLE_KEYS = {
    "sample_idx", "question", "gold_answer_raw", "raw_output", "pred_answer_parsed", "correct",
}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_ENV_PACKAGES = ("torch", "transformers", "tokenizers", "accelerate", "datasets", "safetensors")


# ---- math500 rows -------------------------------------------------------------------------


def load_math500(path):
    """The first N rows of the pinned math500 `test.jsonl`: [{id, question, answer}]."""
    path = Path(path)
    _check_revision(path)
    rows, ids = [], set()
    try:
        with path.open(encoding="utf-8") as stream:
            for lineno, line in enumerate(stream, start=1):
                if len(rows) == N:
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise StateError("invalid_math500", f"{path}:{lineno}: {exc}") from None
                fields = [row.get(k) if isinstance(row, dict) else None
                          for k in ("unique_id", "problem", "answer")]
                if not all(isinstance(v, str) and v for v in fields):
                    raise StateError(
                        "invalid_math500",
                        f"{path}:{lineno}: needs non-empty string unique_id, problem and answer",
                    )
                if fields[0] in ids:
                    raise StateError("invalid_math500", f"{path}:{lineno}: duplicate unique_id")
                ids.add(fields[0])
                rows.append({"id": fields[0], "question": fields[1], "answer": fields[2]})
    except (OSError, UnicodeDecodeError) as exc:
        raise StateError("invalid_math500", f"{path} is not readable: {exc}") from None
    if len(rows) < N:
        raise StateError("invalid_math500", f"{path} has {len(rows)} rows, need {N}")
    return rows


def parity_input(rows):
    """The `recursive_mlx run` input for `rows`, in order."""
    return [{"id": row["id"], "question": row["question"]} for row in rows]


def _check_revision(path):
    download = sl.math500_download(str(path.parent))
    if path.name != MATH500["file"]:
        raise StateError("dataset_mismatch", f"expected {MATH500['file']}; download with `{download}`")
    etag, problem = hfmeta.check_file(
        path.parent, path.name, sl.PinnedRepo(MATH500["repo"], MATH500["revision"]), str(path)
    )
    if problem:
        raise StateError("dataset_mismatch", f"{problem}; download it with `{download}`")
    digest = etag if len(etag) == 64 else hfmeta.digest(path, hashlib.sha256())
    if digest != MATH500["sha256"]:
        raise StateError("dataset_mismatch", (
            f"{path} sha256 {digest} does not match the pin {MATH500['sha256']}; "
            f"download it with `{download}`"
        ))


# ---- commands -----------------------------------------------------------------------------


def commands(math500, bundle, out, gpu_python="python", mlx_python=None, timeout_s=None):
    """Write the parity input and render the reference, MLX and compare commands."""
    math500 = Path(math500).resolve()
    rows = load_math500(math500)
    bundle = Path(bundle).resolve()
    data = read_json(bundle, "invalid_bundle")
    peak = data.get("estimated_peak_bytes") if isinstance(data, dict) else None
    if type(peak) is not int or peak <= 0:
        raise StateError("invalid_bundle", f"{bundle} has no positive estimated_peak_bytes")
    if timeout_s is None:
        timeout_s = N * PER_SAMPLE_TIMEOUT_S
    out = Path(out).resolve()
    input_path, mlx_dir, reference_copy = out / INPUT_FILE, out / MLX_DIR, out / REFERENCE_FILE
    samples = parity_input(rows)
    if input_path.exists():
        if read_json(input_path, "invalid_parity_input") != samples:
            raise StateError(
                "output_exists", f"{input_path} exists with different rows; remove it or pick another --out"
            )
    else:
        write_new_json(input_path, samples)
    python = mlx_python or sys.executable
    repo = str(WORKSTATION_REPO)
    limits = []
    for flag, key in (("--rounds", "rounds"), ("--latent-steps", "latent_steps"),
                      ("--max-tokens", "max_tokens"), ("--max-context", "max_context"),
                      ("--max-samples", "max_samples")):
        limits += [flag, str(MLX_LIMITS[key])]
    mlx = command("inference", repo, [
        python, "-m", "recursive_mlx", "run", "--bundle", str(bundle),
        "--input", str(input_path), "--output", str(mlx_dir),
        "--memory-budget-bytes", str(peak), *limits, "--timeout-s", str(timeout_s),
        "--allow-unqualified",
    ])
    reference_cmd = command(
        "gpu", None,
        [gpu_python, "-m", "mas_guide.devtools.parity", "reference",
         "--sources", REFERENCE_SOURCES_DIR, "--math500", REFERENCE_MATH500,
         "--out", REFERENCE_OUT],
    )
    compare_cmd = command("inference", repo, [
        python, "-m", "mas_guide.devtools.parity", "compare",
        "--reference", str(reference_copy), "--mlx", str(mlx_dir),
        "--math500", str(math500), "--out", str(PARITY_EVIDENCE),
    ])
    return {
        "dataset": {"repo": MATH500["repo"], "revision": MATH500["revision"], "file": str(math500),
                    "rows": N},
        "input": str(input_path),
        "bundle_id": identity(data),
        "reference": reference_cmd,
        "mlx": mlx,
        "copy": f"copy the GPU Host's <repo>/{REFERENCE_OUT} to {reference_copy}",
        "next": compare_cmd,
        "notes": [
            "run the reference from the GPU Host's repo root under its torch Python",
            "run both backends on the same local calendar day (the Llama-3.2 chat template "
            "inserts today's date); start the MLX run early enough to finish before midnight",
            "run compare on the Inference Host: it dates the MLX receipts by their local mtime",
        ],
    }


# ---- reference (GPU Host) -----------------------------------------------------------------


def _reference_inputs():
    return {
        "math500": {key: MATH500[key] for key in ("repo", "revision", "sha256")},
        "checkpoints": {
            label: {"repo": pinned.repo, "revision": pinned.revision}
            for label, pinned in sl.REFERENCE_REPOS.items()
        },
    }


def _checkpoint_overrides(sources):
    sources = Path(sources).resolve()
    overrides = []
    for label, pinned in sl.REFERENCE_REPOS.items():
        subdir, required = sl.REFERENCE_SOURCES[label]
        path = sources / subdir
        problems, verified = hfmeta.check_snapshot(path, required, pinned, subdir)
        extras = set(verified) - set(required)
        if extras:
            problems.append(f"{subdir}: unexpected files: {', '.join(sorted(extras))}")
        if problems:
            raise StateError("source_mismatch", "; ".join(problems) + (
                "; use a clean directory and the pinned `bundle reference-downloads` commands"
            ))
        overrides.extend(("--ckpt_override", f"{subdir}={path}"))
    return overrides


def reference(out, root, *, sources, math500, dry_run=False):
    """Run the reference using local, verified checkpoint and evaluation inputs."""
    out = Path(out)
    refuse_existing(out)
    root = Path(root).resolve()
    run_py = root / "inference" / "run.py"
    if not run_py.is_file():
        raise StateError("not_a_repo", f"{run_py} does not exist; pass --root <repo>")
    log_path = out.with_suffix(".log")
    refuse_existing(log_path)
    rows = load_math500(math500)
    actual_argv = ["inference/run.py", *REFERENCE_ARGS, *_checkpoint_overrides(sources)]
    inputs = _reference_inputs()
    if dry_run:
        return {"status": "planned", "argv": actual_argv, "inputs": inputs,
                "input_id": identity(parity_input(rows)), "n": len(rows)}
    out.parent.mkdir(parents=True, exist_ok=True)
    inference_dir = str(root / "inference")
    calls = []
    old_argv, old_path = sys.argv, list(sys.path)
    transcripts, restore = [], []
    with tempfile.TemporaryDirectory(prefix="parity-reference-") as tmp, stderr_stdout():
        result_jsonl = Path(tmp) / "result.jsonl"
        try:
            sys.path.insert(0, inference_dir)
            sys.argv = actual_argv.copy()
            spec = importlib.util.spec_from_file_location("_parity_reference_run", run_py)
            runner = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runner)
            inference_mas = runner.inference_mas
            original_compare = inference_mas.compare_answers
            original_run_module = runner.run_module
            original_load = inference_mas.load_eval_questions_and_answers

            def load_pinned_questions(*, dataset, dataset_split, num_samples, shuffle,
                                      return_metadata, **_):
                if (dataset, dataset_split, num_samples, shuffle, return_metadata) != (
                    DATASET, "test", N, False, True
                ):
                    raise StateError("reference_mismatch", "unexpected reference dataset settings")
                return (MATH500["repo"], [row["question"] for row in rows],
                        [row["answer"] for row in rows], None)

            def recording_compare(gold_text, pred_text, *args, **kwargs):
                result = original_compare(gold_text, pred_text, *args, **kwargs)
                calls.append((gold_text, pred_text, result))
                return result

            def run_module_with_results(module, cli):
                result = original_run_module(module, [*cli, "--result_jsonl", str(result_jsonl)])
                transcripts.append(result[2])
                return result

            restore += [(inference_mas, "compare_answers", original_compare),
                        (inference_mas, "load_eval_questions_and_answers", original_load),
                        (runner, "run_module", original_run_module)]
            inference_mas.compare_answers = recording_compare
            inference_mas.load_eval_questions_and_answers = load_pinned_questions
            runner.run_module = run_module_with_results
            started_at = _local_now()
            code = runner.main()
            ended_at = _local_now()
            if code not in (0, None):
                raise StateError("reference_failed", f"inference/run.py exited with {code}")
            records = _result_records(result_jsonl)
        except StateError:
            raise
        except (Exception, SystemExit) as exc:
            raise StateError("reference_failed", f"{type(exc).__name__}: {exc}") from None
        finally:
            for owner, name, original in reversed(restore):
                setattr(owner, name, original)
            sys.argv = old_argv
            sys.path[:] = old_path
    samples = _join_calls(records, calls)
    _check_reference_rows(samples, rows)
    doc = {
        "schema": SCHEMA,
        "kind": REFERENCE_KIND,
        "argv": ["inference/run.py", *REFERENCE_ARGS],
        "started_at": started_at,
        "ended_at": ended_at,
        "env": _reference_env(),
        "inputs": inputs,
        "samples": samples,
    }
    # The transcript gets its final name only together with the output, so a failed run
    # leaves nothing that blocks its retry.
    fd, pending_log = tempfile.mkstemp(prefix=".pending-", suffix=".log", dir=out.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write("".join(transcripts))
        write_new_json(out, doc)
        os.replace(pending_log, log_path)
    finally:
        if os.path.exists(pending_log):
            os.unlink(pending_log)
    correct = sum(s["correct"] for s in samples)
    return {"out": str(out), "log": str(log_path), "n": len(samples),
            "reference_accuracy": correct / len(samples)}


def _result_records(path):
    if not path.is_file():
        raise StateError("reference_failed", "the reference runner wrote no result_jsonl")
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("type") != "summary":
                records.append(record)
    return records


def _join_calls(records, calls):
    """Pair each result_jsonl record with the compare_answers call that produced it."""
    if len(records) != N or len(calls) != N:
        raise StateError(
            "reference_mismatch",
            f"expected {N} problems; result_jsonl has {len(records)}, compare_answers ran "
            f"{len(calls)} times",
        )
    samples = []
    for i, (record, (gold, raw, result)) in enumerate(zip(records, calls)):
        if (
            record.get("sample_idx") != i
            or record.get("gold_answer_raw") != gold
            or record.get("pred_answer_parsed") != result[1]
            or record.get("correct") != bool(result[2])
            or not isinstance(raw, str)
            or not isinstance(record.get("question"), str)
        ):
            raise StateError(
                "reference_mismatch",
                f"result_jsonl record {i} does not match the recorded compare_answers call",
            )
        samples.append({
            "sample_idx": i,
            "question": record["question"],
            "gold_answer_raw": gold,
            "raw_output": raw,
            "pred_answer_parsed": result[1],
            "correct": bool(result[2]),
        })
    return samples


def _reference_env():
    env = {"python": sys.version.split()[0]}
    for name in _ENV_PACKAGES:
        try:
            env[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            env[name] = None
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            env["cuda"] = torch.version.cuda
            env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        except Exception as exc:  # environment record only; never fail the run for it
            env["gpu_error"] = f"{type(exc).__name__}: {exc}"
    return env


def _local_now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ---- compare ------------------------------------------------------------------------------


def answers_agree(a, b):
    """Strict, symmetric agreement of two already-extracted answers: equal as strings, or
    after `normalize_latex_text_string`, or after `normalize_raw_no_space`. A missing
    answer never agrees."""
    if a is None or b is None:
        return False
    if a == b:
        return True
    for normalize in (answer_grading.normalize_latex_text_string,
                      answer_grading.normalize_raw_no_space):
        left = normalize(a)
        if left and left == normalize(b):
            return True
    return False


def is_correct(gold, text):
    return answer_grading.compare_answers(gold, text, MATH500["repo"])[2]


def compare(reference_path, mlx_dir, math500, out, reference_env=None, now=None):
    """Build, validate and write the parity evidence; returns it."""
    out = Path(out)
    refuse_existing(out)
    rows = load_math500(math500)
    ref = _load_reference(reference_path, rows)
    mlx = _load_mlx(mlx_dir, rows)
    ref_dates = sorted({ref["started_at"][:10], ref["ended_at"][:10]})
    if len(set(ref_dates) | set(mlx["dates"])) != 1:
        raise StateError(
            "different_days",
            f"the reference ran on {', '.join(ref_dates)} and the MLX samples finished on "
            f"{', '.join(mlx['dates'])}; both must run on one local calendar day",
        )
    problems = []
    for row, sample, text in zip(rows, ref["samples"], mlx["texts"]):
        ref_answer = answer_grading.extract_pred_answer(sample["raw_output"])
        mlx_answer = answer_grading.extract_pred_answer(text)
        problems.append({
            "id": row["id"],
            "gold": row["answer"],
            "reference_answer": ref_answer,
            "mlx_answer": mlx_answer,
            "agree": answers_agree(ref_answer, mlx_answer),
            "reference_correct": is_correct(row["answer"], sample["raw_output"]),
            "mlx_correct": is_correct(row["answer"], text),
        })
    agree_count = sum(p["agree"] for p in problems)
    evidence = {
        "schema": SCHEMA,
        "gate": GATE,
        "variant": VARIANT,
        "dataset": DATASET,
        "dataset_revision": MATH500["revision"],
        "n": N,
        "threshold": THRESHOLD,
        "agree_count": agree_count,
        "pass": agree_count >= THRESHOLD,
        "reference": {
            "accuracy": sum(p["reference_correct"] for p in problems) / N,
            "env": {**ref["env"], **(reference_env or {})},
            "inputs": ref["inputs"],
            "dates": ref_dates,
        },
        "mlx": {
            "accuracy": sum(p["mlx_correct"] for p in problems) / N,
            "env": mlx["env"],
            "bundle_id": mlx["bundle_id"],
            "run_hash": mlx["run_hash"],
            "dates": mlx["dates"],
        },
        "problems": problems,
        "created_at": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
    }
    validate_parity_evidence(evidence, out)
    write_new_json(out, evidence)
    return evidence


def _load_reference(path, rows):
    def bad(message):
        raise StateError("invalid_reference", f"{path}: {message}")

    doc = read_json(path, "invalid_reference")
    if not isinstance(doc, dict) or set(doc) != _REFERENCE_FILE_KEYS:
        bad(f"must be an object with exactly {', '.join(sorted(_REFERENCE_FILE_KEYS))}")
    if doc["schema"] != SCHEMA or doc["kind"] != REFERENCE_KIND:
        bad(f"is not a schema {SCHEMA} {REFERENCE_KIND} file")
    if doc["argv"] != ["inference/run.py", *REFERENCE_ARGS]:
        bad(f"ran {doc['argv']!r}, not the pre-registered reference arguments")
    if doc["inputs"] != _reference_inputs():
        bad("checkpoint or MATH-500 input provenance differs from the registered pins")
    for key in ("started_at", "ended_at"):
        if _aware(doc[key]) is None:
            bad(f"{key} must be an ISO-8601 time with a UTC offset")
    if not isinstance(doc["env"], dict):
        bad("env must be an object")
    _check_reference_rows(doc["samples"], rows, path)
    return doc


def _check_reference_rows(samples, rows, path="reference"):
    def bad(message):
        raise StateError("invalid_reference", f"{path}: {message}")

    if not isinstance(samples, list) or len(samples) != N:
        bad(f"samples must hold {N} problems")
    for i, (sample, row) in enumerate(zip(samples, rows)):
        if not isinstance(sample, dict) or set(sample) != _SAMPLE_KEYS:
            bad(f"samples[{i}] must have exactly {', '.join(sorted(_SAMPLE_KEYS))}")
        if not isinstance(sample["raw_output"], str):
            bad(f"samples[{i}].raw_output must be a string")
        if sample["sample_idx"] != i or sample["question"] != row["question"]:
            raise StateError(
                "misaligned",
                f"reference problem {i} is not math500 row {i} ({row['id']}): the questions "
                "differ from the pinned input",
            )
        if sample["gold_answer_raw"] != row["answer"]:
            raise StateError(
                "misaligned", f"reference problem {i} ({row['id']}) has another gold answer"
            )


def _load_mlx(directory, rows):
    directory = Path(directory)

    def bad(message):
        raise StateError("invalid_mlx_receipts", f"{directory}: {message}")

    run = read_json(directory / "run.json", "invalid_mlx_receipts")
    if not isinstance(run, dict) or set(run) != {"schema", "identity", "run_hash"}:
        bad("run.json must have exactly schema, identity and run_hash")
    ident = run["identity"]
    if run["schema"] != 1 or not isinstance(ident, dict) or run["run_hash"] != identity(ident):
        bad("run.json is not a consistent schema 1 run identity")
    if ident.get("input_hash") != identity(parity_input(rows)):
        raise StateError(
            "misaligned",
            f"the MLX run in {directory} used another input than the first {N} math500 rows "
            f"(run `commands` and use its {INPUT_FILE})",
        )
    limits = ident.get("limits")
    if not isinstance(limits, dict) or any(limits.get(k) != v for k, v in MLX_LIMITS.items()):
        raise StateError(
            "settings_mismatch", f"the MLX run used limits {limits!r}, expected {MLX_LIMITS!r}"
        )
    if ident.get("generation") != "greedy":
        raise StateError("settings_mismatch", "the MLX run did not decode greedily")
    if ident.get("chat_date") is not None:
        raise StateError("settings_mismatch", "the MLX parity run must not override the chat date")
    bundle_id = ident.get("bundle_id")
    if not isinstance(bundle_id, str) or not _SHA256.fullmatch(bundle_id):
        bad("run.json identity has no bundle_id")
    texts, dates, missing = [], set(), []
    for row in rows:
        path = directory / ("sample-" + identity(row["id"]) + ".json")
        if not path.is_file():
            missing.append(row["id"])
            continue
        receipt = read_json(path, "invalid_mlx_receipts")
        result = receipt.get("result") if isinstance(receipt, dict) else None
        if (
            not isinstance(result, dict)
            or receipt.get("run_hash") != run["run_hash"]
            or receipt.get("sample_id") != row["id"]
            or receipt.get("result_hash") != identity(result)
            or not isinstance(result.get("text"), str)
        ):
            bad(f"{path.name} is not a consistent receipt of this run for {row['id']}")
        elapsed = result.get("elapsed_s")
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            bad(f"{path.name} has no valid elapsed_s")
        texts.append(result["text"])
        # The prompt is rendered when the sample starts; the receipt is written when it ends.
        finished = path.stat().st_mtime
        for moment in (finished - elapsed, finished):
            dates.add(datetime.fromtimestamp(moment).date().isoformat())
    if missing:
        raise StateError(
            "mlx_incomplete",
            f"{len(missing)} of {N} MLX samples have no receipt (first: {missing[0]}); re-run "
            "the MLX command, which resumes completed samples",
        )
    return {"texts": texts, "dates": sorted(dates), "bundle_id": bundle_id,
            "run_hash": run["run_hash"], "env": ident.get("runtime")}


# ---- evidence validation ------------------------------------------------------------------


def load_parity_evidence(path=PARITY_EVIDENCE):
    """The validated parity evidence at `path`.

    StateError `parity_evidence_missing` when the file does not exist,
    `invalid_parity_evidence` when it does not match the schema exactly.
    """
    path = Path(path)
    if not path.exists():
        raise StateError(
            "parity_evidence_missing",
            f"{path} does not exist: the MLX parity gate (plan Task 4) has not been recorded",
        )
    data = read_json(path, "invalid_parity_evidence")
    validate_parity_evidence(data, path)
    return data


def validate_parity_evidence(data, where):
    def bad(message):
        raise StateError("invalid_parity_evidence", f"{where}: {message}")

    if not isinstance(data, dict) or set(data) != _EVIDENCE_KEYS:
        bad(f"must be an object with exactly {', '.join(sorted(_EVIDENCE_KEYS))}")
    expected = {
        "schema": SCHEMA, "gate": GATE, "variant": VARIANT, "dataset": DATASET,
        "dataset_revision": MATH500["revision"], "n": N, "threshold": THRESHOLD,
    }
    for key, value in expected.items():
        if type(data[key]) is not type(value) or data[key] != value:
            bad(f"{key} must be {value!r}, got {data[key]!r}")
    problems = data["problems"]
    if not isinstance(problems, list) or len(problems) != N:
        bad(f"problems must be a list of {N} entries")
    ids = set()
    for i, p in enumerate(problems):
        at = f"problems[{i}]"
        if not isinstance(p, dict) or set(p) != _PROBLEM_KEYS:
            bad(f"{at} must have exactly {', '.join(sorted(_PROBLEM_KEYS))}")
        if not isinstance(p["id"], str) or not p["id"] or p["id"] in ids:
            bad(f"{at}.id must be a unique non-empty string")
        ids.add(p["id"])
        if not isinstance(p["gold"], str):
            bad(f"{at}.gold must be a string")
        for key in ("reference_answer", "mlx_answer"):
            if p[key] is not None and not isinstance(p[key], str):
                bad(f"{at}.{key} must be a string or null")
        for key in ("agree", "reference_correct", "mlx_correct"):
            if type(p[key]) is not bool:
                bad(f"{at}.{key} must be a boolean")
        if p["agree"] != answers_agree(p["reference_answer"], p["mlx_answer"]):
            bad(f"{at}: agree does not match the extracted answers")
    agree_count = sum(p["agree"] for p in problems)
    if type(data["agree_count"]) is not int or data["agree_count"] != agree_count:
        bad(f"agree_count must be {agree_count}, the number of agreeing problems")
    if type(data["pass"]) is not bool or data["pass"] != (agree_count >= THRESHOLD):
        bad(f"pass must be agree_count >= {THRESHOLD}")
    for side, keys, correct_key in (("reference", _REFERENCE_KEYS, "reference_correct"),
                                    ("mlx", _MLX_KEYS, "mlx_correct")):
        block = data[side]
        if not isinstance(block, dict) or set(block) != keys:
            bad(f"{side} must have exactly {', '.join(sorted(keys))}")
        accuracy = sum(p[correct_key] for p in problems) / N
        if type(block["accuracy"]) not in (int, float) or block["accuracy"] != accuracy:
            bad(f"{side}.accuracy must be {accuracy}, the share of {correct_key} problems")
        if not isinstance(block["env"], dict):
            bad(f"{side}.env must be an object")
        if side == "reference" and block["inputs"] != _reference_inputs():
            bad("reference.inputs must match the pinned checkpoints and MATH-500 file")
        dates = block["dates"]
        if not (isinstance(dates, list) and dates
                and all(isinstance(d, str) and _DATE.fullmatch(d) for d in dates)):
            bad(f"{side}.dates must be a non-empty list of YYYY-MM-DD dates")
    for key in ("bundle_id", "run_hash"):
        if not isinstance(data["mlx"][key], str) or not _SHA256.fullmatch(data["mlx"][key]):
            bad(f"mlx.{key} must be a sha256 hex digest")
    if _aware(data["created_at"]) is None:
        bad("created_at must be an ISO-8601 time with a UTC offset")


def _aware(value):
    try:
        moment = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return moment if moment.tzinfo is not None else None


# ---- CLI ----------------------------------------------------------------------------------


def _env_json(text):
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"not JSON: {exc}") from None
    if not isinstance(value, dict):
        raise ValueError("must be a JSON object")
    return value


def parser():
    p = Parser(prog="python -m mas_guide.devtools.parity",
               description="MLX parity gate tooling (plan Task 4).")
    p.set_defaults(command=None)
    sub = p.add_subparsers(dest="command")
    c = sub.add_parser("commands", help="write the parity input and render both runs")
    c.add_argument("--math500", type=Path, required=True)
    c.add_argument("--bundle", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--gpu-python", default="python")
    c.add_argument("--mlx-python")
    c.add_argument("--timeout-s", type=int)
    c.set_defaults(handler=lambda a: commands(
        a.math500, a.bundle, a.out, a.gpu_python, a.mlx_python, a.timeout_s))
    r = sub.add_parser("reference", help="verify local inputs and run the reference (GPU Host)")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--root", type=Path, default=Path.cwd())
    r.add_argument("--sources", required=True, type=Path)
    r.add_argument("--math500", required=True, type=Path)
    r.add_argument("--dry-run", action="store_true", help="Verify inputs without running PyTorch.")
    r.set_defaults(handler=lambda a: reference(
        a.out, a.root, sources=a.sources, math500=a.math500, dry_run=a.dry_run))
    m = sub.add_parser("compare", help="compare both runs and write the evidence")
    m.add_argument("--reference", type=Path, required=True)
    m.add_argument("--mlx", type=Path, required=True)
    m.add_argument("--math500", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--reference-env", type=_env_json)
    m.set_defaults(handler=lambda a: compare(
        a.reference, a.mlx, a.math500, a.out, a.reference_env))
    return p


OVERVIEW = {
    "tool": "mlx_parity",
    "rule": f"at least {THRESHOLD} of {N} extracted math500 answers agree",
    "evidence": str(PARITY_EVIDENCE),
    "next": [
        "python -m mas_guide.devtools.parity commands --math500 <test.jsonl> "
        "--bundle <bundle.json> --out <dir>",
    ],
}


def main(argv=None):
    return cli_main(parser(), OVERVIEW, argv)


if __name__ == "__main__":
    sys.exit(main())
