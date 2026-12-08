"""Baseline and Evaluation runner, run on the Inference Host under its MLX Python.

`evaluate(step, bundle, math500_dir)` scores one Bundle on every Evaluation Set. Per set,
under the repo's guide_runs/<step>/<set>/, it writes the MLX input (input.json), runs a
canary of the first CANARY_SAMPLES problems (canary-input.json -> canary/), then the full
set (full/) with a timeout from the canary's mean per-sample time, and grades the full
run's receipts into score.json. The canary and the full run need separate receipt
directories: `recursive_mlx run` keys a directory to its input and limits (including
--max-samples and --timeout-s), so the canary's samples are computed twice. Re-running
resumes both runs' completed samples (the full run keeps its recorded timeout); a
directory holding a different run is refused.

`verify_scores(step, root)` re-derives every score from the receipts for `verify`.
Each Evaluation Set's source file must hash to its pinned sha256. math500 is also verified
against its `hf download` metadata and copied into guide_runs/<step>/math500/source/ so
`verify` can re-check the exact file scored. Failures raise StateError.
"""

import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from inference.inference_utils import answer_grading
from recursive_mas import answers
from recursive_mas.contracts import EvaluationReference, identity
from recursive_mlx.results import atomic_json

from . import hfmeta
from .devtools import parity
from .errors import StateError
from .state import settings_hash
from .steps import WORKSTATION_REPO
from .variants import sequential_light as sl

STEPS = ("baseline", "evaluation")
PARITY_EVIDENCE = parity.PARITY_EVIDENCE_RELATIVE
CANARY_SAMPLES = 10
CANARY_TIMEOUT_S = 3600  # seconds for the whole canary run, model loading included
FULL_TIMEOUT_FACTOR = 2  # full --timeout-s = canary mean per-sample seconds × n × this
FULL_TIMEOUT_FLOOR_S = 600
# Beyond --timeout-s (which MLX enforces from model loading on): startup, imports and the
# bundle hash check that precede it. Only a hung process ever reaches this.
PROCESS_GRACE_S = 1800
MLX_ENV = {"MLX_ENABLE_TF32": "0"}
SOURCE_DIR = "source"  # the scored math500 file and its hf metadata, inside the set's run dir
SCORE_SCHEMA = 1
BASELINE_MANIFEST = f"{sl.EVAL_RUNS_DIR}/baseline/{sl.BUNDLE_MANIFEST}"
# The grader's entry in the MLX runtime identity (it decides the answer-retry stage there).
GRADER_SOURCE = "inference/inference_utils/answer_grading.py"
_TAIL = 2000  # characters of MLX output quoted in run_failed messages


def run_dir(step_id, set_name):
    """Repo-relative directory of one Evaluation Set's run."""
    return f"{sl.EVAL_RUNS_DIR}/{step_id}/{set_name}"


def evaluate(step_id, bundle, math500_dir, root=WORKSTATION_REPO, run=None):
    """Run, resume and score `bundle` on every Evaluation Set; `run` replaces subprocess.run."""
    if step_id not in STEPS:
        raise StateError("unknown_step", f"evaluate runs {' or '.join(STEPS)}, not {step_id!r}")
    run = run or subprocess.run
    root = Path(root).resolve()
    if not root.is_dir():
        raise StateError("invalid_root", f"--root {root} is not a directory")
    baseline = _require_baseline(root) if step_id == "evaluation" else None
    bundle = Path(bundle).resolve()
    manifest = _read_json(bundle, "invalid_bundle")
    peak = _bundle_peak(bundle, manifest)
    bundle_id = identity(manifest)
    if step_id == "baseline":
        _check_parity_bundle(bundle_id, check_parity(root))
    else:
        reference, baseline_id, baseline_inputs = baseline
        links = _check_trained_bundle(root, manifest, baseline_id)
        selected = _selected_links(manifest, reference)
        conversions = {
            marker: _read_bytes(bundle.parent / marker, "bundle_mismatch").decode(
                "utf-8", errors="replace"
            )
            for marker in map(_marker, selected.values())
        }
        _check_conversions(manifest, links, selected, conversions)
        path = root / sl.EVALUATION_PROVENANCE
        provenance = {"bundle": manifest, "baseline_inputs": baseline_inputs,
                      "conversions": conversions}
        if path.exists():
            if _read_json(path, "incomplete_run") != provenance:
                raise StateError(
                    "resume_mismatch", "Evaluation inputs changed; archive guide_runs/evaluation "
                    "and start a fresh Evaluation"
                )
        else:
            atomic_json(path, provenance)
    _stage_math500(Path(math500_dir).resolve(), root, step_id)
    # Every set is loaded before any run, so a bad set fails in seconds, not hours.
    sets = {name: load_set(name, root, step_id) for name in sl.EVAL_SETS}
    results = {
        name: _run_set(run, root, step_id, name, rows, set_hash, bundle, peak, bundle_id)
        for name, (rows, set_hash) in sets.items()
    }
    if step_id == "baseline":
        atomic_json(root / BASELINE_MANIFEST, manifest)
    return {
        "step": step_id,
        "root": str(root),
        "settings_hash": settings_hash(),
        "sets": results,
        # Run on the Workstation: it verifies these scores here over SSH and records them.
        "next": [f"python -m mas_guide check {step_id}"],
    }


def verify_scores(step_id, root):
    """The re-verified score details and exact output/input hashes for the host Receipt."""
    root = Path(root).resolve()
    parity_id = check_parity(root) if step_id == "baseline" else None
    baseline = _require_baseline(root) if step_id == "evaluation" else None
    sets, bundle_id, outputs = _verified_scores(step_id, root)
    inputs = {}
    if step_id == "baseline":
        _check_parity_bundle(bundle_id, parity_id)
    else:
        path = root / sl.EVALUATION_PROVENANCE
        data = _read_bytes(path, "incomplete_run", "run `evaluate evaluation` first")
        provenance = _parse_json(data, path, "incomplete_run")
        manifest = provenance.get("bundle") if isinstance(provenance, dict) else None
        if identity(manifest) != bundle_id:
            raise StateError("bundle_mismatch", f"{path} does not match the Evaluation run's Bundle")
        reference, baseline_id, baseline_inputs = baseline
        if provenance.get("baseline_inputs") != baseline_inputs:
            raise StateError("inputs_mismatch", "the Baseline changed; archive guide_runs/evaluation "
                             "and run Evaluation again against the current Baseline")
        links = _check_trained_bundle(root, manifest, baseline_id)
        _check_conversions(manifest, links, _selected_links(manifest, reference),
                           provenance.get("conversions"))
        inputs = {**baseline_inputs,
                  **{f"transfer:{sl.TRAINED_LINKS_DIR}/{name}": digest
                     for name, digest in links.items()}}
        outputs[sl.EVALUATION_PROVENANCE] = hashlib.sha256(data).hexdigest()
    return {"sets": sets}, outputs, inputs


def _verified_scores(step_id, root):
    first = f"run `evaluate {step_id}` first"
    sets, bundles, outputs = {}, {}, {}
    for name in sl.EVAL_SETS:
        base = root / run_dir(step_id, name)
        if not base.is_dir():
            raise StateError("incomplete_run", (
                f"there is no {step_id} run of the {name} Evaluation Set ({base}); {first}"
            ))
        rows, set_hash = load_set(name, root, step_id)
        samples = mlx_input(rows)
        if _read_json(base / "input.json", "incomplete_run", first) != samples:
            raise StateError("set_mismatch", (
                f"{base / 'input.json'} is not the MLX input of the {name} Evaluation Set "
                f"(set_hash {set_hash}); re-run `evaluate {step_id}`"
            ))
        run_hash, run_id, results = read_run(base / "full", rows, step_id)
        relpath = sl.eval_score_path(step_id, name)
        path = root / relpath
        data = _read_bytes(path, "incomplete_run", first)
        stored = _parse_json(data, path, "incomplete_run")
        expected = score(step_id, name, rows, set_hash, run_hash, run_id, results)
        _check_score(path, stored, expected)
        outputs[relpath] = hashlib.sha256(data).hexdigest()
        bundles[name] = expected["bundle_id"]
        sets[name] = {
            key: expected[key]
            for key in ("n", "correct", "accuracy", "set_hash", "bundle_id", "settings_hash",
                        "mlx_run_identity", "mlx_runtime")
        }
        if "evaluator_sha256" in expected:
            sets[name]["evaluator_sha256"] = expected["evaluator_sha256"]
    if len(set(bundles.values())) > 1:
        shown = ", ".join(f"{name} {bundle_id}" for name, bundle_id in bundles.items())
        raise StateError("bundle_mismatch", (
            f"the Evaluation Sets of {step_id} were run on different Bundles ({shown}); "
            f"remove {sl.EVAL_RUNS_DIR}/{step_id} and re-run `evaluate {step_id}` with one Bundle"
        ))
    return sets, next(iter(bundles.values())), outputs


def check_parity(root):
    """Return the Bundle ID from passing parity evidence or refuse the Baseline."""
    path = Path(root) / PARITY_EVIDENCE
    try:
        evidence = parity.load_parity_evidence(path)
        if evidence["pass"]:
            return evidence["mlx"]["bundle_id"]
        why = f"only {evidence['agree_count']} of {parity.N} answers agreed"
    except StateError as exc:
        why = exc.message
    raise StateError(
        "parity_gate", f"Baseline needs passing MLX parity evidence in {path} (plan Task 4): {why}"
    )


def _check_parity_bundle(bundle_id, parity_id):
    if bundle_id != parity_id:
        raise StateError(
            "parity_gate", f"Baseline Bundle {bundle_id} is not the Bundle {parity_id} in "
            f"{PARITY_EVIDENCE}; use the same Reference Bundle as plan Task 4"
        )


def load_set(set_name, root, step_id):
    """(rows [{id, question, answer}], set_hash) of an Evaluation Set as scored by step_id.

    set_hash is the sha256 of the source file and must equal the set's pinned sha256.
    math500 is read from the copy that `evaluate` verified and placed in the set's run
    directory; the Itô Set from the repo.
    """
    spec = sl.EVAL_SETS[set_name]
    if set_name == "math500":
        local = Path(root) / run_dir(step_id, set_name) / SOURCE_DIR
        _check_math500(local, f"{local}/{spec['file']}")
        path = local / spec["file"]
    else:
        path = Path(root) / spec["path"]
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise StateError(
            "set_mismatch", f"cannot read the {set_name} Evaluation Set: {exc}"
        ) from None
    set_hash = hashlib.sha256(data).hexdigest()
    if set_hash != spec["sha256"]:
        raise StateError("set_mismatch", (
            f"{path} has sha256 {set_hash}, not the pinned {spec['sha256']} of the {set_name} "
            "Evaluation Set; restore the pinned file"
        ))
    try:
        text = data.decode("utf-8")
        if set_name == "math500":
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
            fields = (spec["id"], spec["question"], spec["answer"])
        else:
            records = json.loads(text)["problems"]
            fields = ("id", "question", "answer")
    except (ValueError, KeyError, TypeError) as exc:
        raise StateError(
            "set_mismatch", f"{path} is not a {set_name} Evaluation Set: {exc}"
        ) from None
    return _rows(records, fields, path, spec["grader"]), set_hash


def mlx_input(rows):
    """The `recursive_mlx run --input` array for the rows."""
    return [{"id": row["id"], "question": row["question"]} for row in rows]


def read_run(output, rows, step_id):
    """(run hash, run identity, {id: result}) of an MLX receipt directory holding every row,
    run on exactly these rows with the Evaluation settings."""
    rerun = f"re-run `evaluate {step_id}` to complete it"
    run_id, run_hash = _run_record(output, step_id)
    _check_run_identity(run_id, mlx_input(rows), output)
    results, missing = {}, []
    for row in rows:
        path = output / f"sample-{identity(row['id'])}.json"
        if not path.is_file():
            missing.append(row["id"])
            continue
        sample = _read_json(path, "incomplete_run")
        if (
            not isinstance(sample, dict)
            or sample.get("run_hash") != run_hash
            or sample.get("sample_id") != row["id"]
            or not isinstance(sample.get("result"), dict)
            or sample.get("result_hash") != identity(sample["result"])
        ):
            raise StateError("incomplete_run", f"{path} is not a receipt of this run")
        results[row["id"]] = sample["result"]
    if missing:
        raise StateError("incomplete_run", (
            f"{output} has no receipt for {len(missing)} of {len(rows)} problems (first "
            f"{missing[0]!r}); {rerun}"
        ))
    return run_hash, run_id, results


def legacy_grader_sha256():
    """sha256 of answer_grading.py, the only grader file historical runs recorded."""
    return hashlib.sha256(Path(answer_grading.__file__).read_bytes()).hexdigest()


def grader_sha256():
    """sha256 over answer_grading.py and the shared answer extraction it imports."""
    digest = hashlib.sha256()
    for module in (answer_grading, answers):
        digest.update(hashlib.sha256(Path(module.__file__).read_bytes()).digest())
    return digest.hexdigest()


def grade(grader, answer, text):
    """(correct, extracted prediction) for one problem's output text."""
    text = text if isinstance(text, str) else ""
    if grader == "math500":
        _, pred, correct, _, _ = answer_grading.compare_answers(answer, text, "math500")
        return bool(correct), pred
    # grade_numeric grades the last brace-matched \boxed{...}; report that same content.
    return (
        answer_grading.grade_numeric(text, float(answer)),
        answer_grading._last_boxed_content(text),
    )


def score(step_id, set_name, rows, set_hash, run_hash, run_id, results):
    """Score immutable generation results; old receipts retain historical checks."""
    runtime = run_id["runtime"]
    independent = run_id.get("schema") == 2
    current = grader_sha256() if independent else legacy_grader_sha256()
    if not independent and runtime["source"][GRADER_SOURCE] != current:
        raise StateError("runtime_mismatch", (
            f"historical {set_name} run's {GRADER_SOURCE} differs from this checkout's "
            f"{current}; use the original scorer or regenerate explicitly"
        ))
    grader = sl.EVAL_SETS[set_name]["grader"]
    per_problem = []
    for row in rows:
        correct, pred = grade(grader, row["answer"], results[row["id"]].get("text"))
        per_problem.append({"id": row["id"], "correct": correct, "pred_extract": pred})
    correct = sum(p["correct"] for p in per_problem)
    return {
        "schema": SCORE_SCHEMA,
        "step": step_id,
        "set": set_name,
        "set_hash": set_hash,
        "n": len(rows),
        "correct": correct,
        "accuracy": f"{correct / len(rows):.4f}",
        "bundle_id": run_id["bundle_id"],
        "settings_hash": settings_hash(),
        "mlx_run_identity": run_hash,
        # MLX and mlx-lm versions, source hashes (incl. the grader), TF32 setting.
        "mlx_runtime": runtime,
        **({
            "evaluator_sha256": current,
            "evaluation_id": EvaluationReference(identity(results), set_hash, current).id,
        } if independent else {}),
        "per_problem": per_problem,
    }


def _run_set(run, root, step_id, set_name, rows, set_hash, bundle, peak, bundle_id):
    base = root / run_dir(step_id, set_name)
    samples = mlx_input(rows)
    canary = samples[:CANARY_SAMPLES]
    atomic_json(base / "input.json", samples)
    atomic_json(base / "canary-input.json", canary)
    warnings = []
    warnings += _mlx_run(run, root, bundle, peak, base / "canary-input.json", base / "canary",
                         len(canary), CANARY_TIMEOUT_S)
    _, canary_id, canary_results = read_run(base / "canary", canary, step_id)
    _check_run_bundle(canary_id, bundle_id, base / "canary")
    per_sample = _mean_elapsed(canary_results, base / "canary")
    recorded = _recorded_timeout(base / "full", step_id)
    timeout = recorded or max(
        FULL_TIMEOUT_FLOOR_S, math.ceil(per_sample * len(rows) * FULL_TIMEOUT_FACTOR)
    )
    warnings += _mlx_run(run, root, bundle, peak, base / "input.json", base / "full",
                         len(rows), timeout)
    run_hash, run_id, results = read_run(base / "full", rows, step_id)
    _check_run_bundle(run_id, bundle_id, base / "full")
    scored = score(step_id, set_name, rows, set_hash, run_hash, run_id, results)
    atomic_json(base / "score.json", scored)
    return {
        "n": scored["n"],
        "correct": scored["correct"],
        "accuracy": scored["accuracy"],
        "set_hash": set_hash,
        "bundle_id": scored["bundle_id"],
        "score": sl.eval_score_path(step_id, set_name),
        "canary_mean_elapsed_s": per_sample,
        "full_timeout_s": timeout,
        "full_timeout_from": "full/run.json" if recorded else "canary",
        "warnings": warnings,
    }


def _check_run_bundle(run_id, bundle_id, output):
    if run_id["bundle_id"] != bundle_id:
        raise StateError("bundle_mismatch", f"{output} did not run the requested Bundle {bundle_id}")


def _mlx_run(run, root, bundle, peak, input_path, output, samples, timeout_s):
    """Run (or resume) `recursive_mlx run`; its progress goes to stderr, its JSON is checked.

    Returns warnings: an exit 0 without the completed report is left to the receipt check.
    """
    argv = [
        sys.executable, "-m", "recursive_mlx", "run",
        "--bundle", str(bundle),
        "--input", str(input_path),
        "--output", str(output),
        "--memory-budget-bytes", str(peak),
        "--rounds", str(sl.EVAL.rounds),
        "--latent-steps", str(sl.EVAL.latent_steps),
        "--max-tokens", str(sl.EVAL.max_new_tokens),
        "--max-context", str(sl.EVAL_MAX_CONTEXT),
        "--max-samples", str(samples),
        "--timeout-s", str(timeout_s),
        "--chat-date", sl.EVAL.chat_date,
        "--allow-unqualified",
    ]
    shown = shlex.join(argv)
    resume = "re-run the same evaluate command to resume; completed samples are kept"
    try:
        done = run(
            argv, cwd=root, env={**os.environ, **MLX_ENV}, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, encoding="utf-8", errors="replace",
            timeout=timeout_s + PROCESS_GRACE_S,
        )
    except subprocess.TimeoutExpired:
        raise StateError("run_failed", (
            f"{shown} did not exit within {timeout_s + PROCESS_GRACE_S} s; {resume}"
        )) from None
    except OSError as exc:
        raise StateError("run_failed", f"could not run {shown}: {exc}") from None
    try:
        reply = json.loads(done.stdout)
    except (TypeError, ValueError):
        reply = None
    tail = (done.stdout or "").strip()[-_TAIL:]
    if done.returncode == 0:
        if isinstance(reply, dict) and reply.get("status") == "completed":
            return []
        return [f"{shown} exited 0 without its completed report ({tail!r}); its receipts "
                "were checked instead"]
    error = reply.get("error") if isinstance(reply, dict) else None
    if isinstance(error, dict) and error.get("message") == "resume identity mismatch":
        raise StateError("resume_mismatch", (
            f"{output} holds an earlier run with a different Bundle, input, settings, timeout "
            f"or MLX runtime, so it cannot be resumed; re-run with the original Bundle and "
            f"code, or remove {output} to start that run over"
        ))
    raise StateError("run_failed", f"{shown} exited {done.returncode}: {tail}; {resume}")


def _run_record(output, step_id):
    """(identity, run hash) from an MLX receipt directory's run.json."""
    path = output / "run.json"
    record = _read_json(path, "incomplete_run", f"run `evaluate {step_id}` first")
    run_id = record.get("identity") if isinstance(record, dict) else None
    run_hash = record.get("run_hash") if isinstance(record, dict) else None
    if not isinstance(run_id, dict) or run_hash != identity(run_id):
        raise StateError("incomplete_run", (
            f"{path} is corrupt; remove {output} and re-run `evaluate {step_id}`"
        ))
    if not isinstance(run_id.get("bundle_id"), str):
        raise StateError("incomplete_run", f"{path} names no bundle_id")
    return run_id, run_hash


def _recorded_timeout(output, step_id):
    """A started full run's --timeout-s from its run.json (resume needs the same), or None."""
    if not (output / "run.json").exists():
        return None
    run_id, _ = _run_record(output, step_id)
    limits = run_id.get("limits")
    timeout = limits.get("timeout_s") if isinstance(limits, dict) else None
    if type(timeout) not in (int, float) or not 0 < timeout < float("inf"):
        raise StateError("incomplete_run", (
            f"{output / 'run.json'} records no valid timeout_s; remove {output} and re-run "
            f"`evaluate {step_id}`"
        ))
    return int(timeout) if float(timeout).is_integer() else timeout


def _mean_elapsed(results, output):
    times = [result.get("elapsed_s") for result in results.values()]
    if not all(type(t) in (int, float) and 0 <= t < float("inf") for t in times):
        raise StateError("incomplete_run", f"{output} has a receipt without a valid elapsed_s")
    return sum(times) / len(times)


def _stage_math500(local_dir, root, step_id):
    """Verify the user's math500 download and copy it, with its metadata, into the run dir."""
    spec = sl.EVAL_SETS["math500"]
    _check_math500(local_dir, f"{local_dir}/{spec['file']}")
    dest = root / run_dir(step_id, "math500") / SOURCE_DIR
    meta = hfmeta.METADATA_DIR / f"{spec['file']}.metadata"
    for rel in (Path(spec["file"]), meta):
        target = dest / rel
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        pending = target.with_name(".pending-" + target.name)
        shutil.copyfile(local_dir / rel, pending)
        os.replace(pending, target)


def _check_math500(local_dir, shown):
    spec = sl.EVAL_SETS["math500"]
    _, problem = hfmeta.check_file(
        local_dir, spec["file"], sl.PinnedRepo(spec["repo"], spec["revision"]), shown
    )
    if problem:
        raise StateError("set_mismatch", (
            f"{problem}. Download the pinned file with `{sl.math500_download(str(local_dir))}`"
        ))


def _rows(records, fields, path, grader):
    id_field, question_field, answer_field = fields
    if not isinstance(records, list) or not records:
        raise StateError("set_mismatch", f"{path} holds no problems")
    rows, seen = [], set()
    for index, record in enumerate(records):
        values = [record.get(f) if isinstance(record, dict) else None for f in fields]
        if not all(isinstance(v, str) and v for v in values) or values[0] in seen:
            raise StateError("set_mismatch", (
                f"{path} problem {index} needs a unique {id_field} and non-empty "
                f"{question_field} and {answer_field} strings"
            ))
        if grader == "numeric" and not _is_finite_number(values[2]):
            raise StateError("set_mismatch", f"{path} problem {values[0]} has a non-numeric answer")
        seen.add(values[0])
        rows.append({"id": values[0], "question": values[1], "answer": values[2]})
    return rows


def _is_finite_number(text):
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


def _check_run_identity(run_id, samples, output):
    if run_id.get("input_hash") != identity(samples):
        raise StateError("set_mismatch", f"{output} was run on a different input")
    expected = {
        "rounds": sl.EVAL.rounds,
        "latent_steps": sl.EVAL.latent_steps,
        "max_tokens": sl.EVAL.max_new_tokens,
        "max_context": sl.EVAL_MAX_CONTEXT,
        "max_samples": len(samples),
    }
    limits = run_id.get("limits")
    limits = limits if isinstance(limits, dict) else {}
    runtime = run_id.get("runtime")
    runtime = runtime if isinstance(runtime, dict) else {}
    actual = {key: limits.get(key) for key in expected}
    others = {
        "generation": (run_id.get("generation"), "greedy"),
        "chat_date": (run_id.get("chat_date"), sl.EVAL.chat_date),
        "MLX_ENABLE_TF32": (runtime.get("mlx_enable_tf32"), "0"),
    }
    wrong = [
        f"{name} {json.dumps(got)} (expected {json.dumps(want)})"
        for name, (got, want) in others.items() if got != want
    ]
    if actual != expected:
        wrong.insert(0, f"limits {json.dumps(actual)} (expected {json.dumps(expected)})")
    if wrong:
        raise StateError("settings_mismatch", (
            f"{output} was not run with the Evaluation settings: {'; '.join(wrong)}"
        ))
    source = runtime.get("source")
    if (
        not isinstance(source, dict)
        or (run_id.get("schema") != 2 and not isinstance(source.get(GRADER_SOURCE), str))
        or not isinstance(runtime.get("dependencies"), dict)
    ):
        raise StateError("settings_mismatch", (
            f"{output} records no MLX runtime with dependency versions and the "
            f"{GRADER_SOURCE} hash"
        ))


def _check_score(path, stored, expected):
    if not isinstance(stored, dict):
        raise StateError("score_mismatch", f"{path} is not a JSON object")
    if stored.get("settings_hash") != expected["settings_hash"]:
        raise StateError("settings_mismatch", (
            f"{path} was scored under settings_hash {json.dumps(stored.get('settings_hash'))}, "
            f"not the current {expected['settings_hash']}; re-run evaluate"
        ))
    if stored.get("set_hash") != expected["set_hash"] or stored.get("n") != expected["n"]:
        raise StateError("set_mismatch", (
            f"{path} scored set_hash {json.dumps(stored.get('set_hash'))} with n "
            f"{json.dumps(stored.get('n'))}, but the {expected['set']} Evaluation Set is "
            f"{expected['set_hash']} with n {expected['n']}"
        ))
    if stored != expected:
        keys = sorted(k for k in set(stored) | set(expected) if stored.get(k) != expected.get(k))
        raise StateError("score_mismatch", (
            f"{path} differs from the re-score of its MLX receipts in {', '.join(keys)}"
        ))


def _require_baseline(root):
    """Re-score both Baseline sets and return the bound Reference Bundle and file hashes."""
    for path in sl.STEPS["baseline"].expected_artifacts:
        if not (root / path).is_file():
            raise StateError("no_baseline", f"{root / path} is missing; run `evaluate baseline` first")
    _, bundle_id, outputs = _verified_scores("baseline", root)
    path = root / BASELINE_MANIFEST
    reference = _read_json(path, "no_baseline", "run `evaluate baseline` first")
    if not isinstance(reference, dict) or identity(reference) != bundle_id:
        raise StateError("bundle_mismatch", f"{path} does not match the Baseline run's Bundle")
    return reference, bundle_id, {f"baseline:{path}": digest for path, digest in outputs.items()}


def _check_trained_bundle(root, manifest, baseline_id):
    if not isinstance(manifest, dict) or manifest.get("source") != "trained":
        raise StateError("bundle_mismatch", "Evaluation needs a Bundle from `bundle trained`")
    if manifest.get("reference_bundle_id") != baseline_id:
        raise StateError("bundle_mismatch", (
            f"the trained Bundle does not reuse the Baseline's Reference Bundle {baseline_id}"
        ))
    recorded = manifest.get("trained_links")
    if not isinstance(recorded, dict) or set(recorded) != {name for _, name in sl.TRANSFER_FILES}:
        raise StateError("bundle_mismatch", "the trained Bundle does not identify all transferred links")
    for name, expected in recorded.items():
        path = root / sl.TRAINED_LINKS_DIR / name
        if not path.is_file():
            raise StateError("missing_artifact", f"{path} is missing; run `transfer` first")
        if hfmeta.digest(path, hashlib.sha256()) != expected:
            raise StateError("bundle_mismatch", (
                f"{path} differs from the file used to build the trained Bundle; re-run `bundle trained`"
            ))
    return recorded


def _selected_links(trained, reference):
    """Transfer source path -> selected Bundle weight path; require unchanged Backbones."""
    expected_inner = {role: f"{path}/{sl.LINK_WEIGHTS}"
                      for role, path in sl.BUNDLE_INNER_LINKS.items()}
    expected_outer = {edge: f"{path}/{sl.LINK_WEIGHTS}"
                      for edge, path in sl.BUNDLE_OUTER_LINKS.items()}
    roles = trained.get("roles")
    files, original = trained.get("files"), reference.get("files")
    if (not isinstance(roles, dict) or set(roles) != set(sl.ROLES)
            or roles != reference.get("roles") or not isinstance(files, dict)
            or not isinstance(original, dict) or trained.get("outer") != expected_outer):
        raise StateError("bundle_mismatch", "trained Bundle has a different Backbone or link layout")
    for role, data in roles.items():
        if (not isinstance(data, dict) or data.get("model") != role
                or data.get("inner") != expected_inner[role]):
            raise StateError("bundle_mismatch", f"unexpected trained Bundle layout for {role}")
        prefix = f"{role}/"
        if ({k: v for k, v in files.items() if k.startswith(prefix)}
                != {k: v for k, v in original.items() if k.startswith(prefix)}):
            raise StateError("bundle_mismatch", f"trained Bundle changes {role}'s Backbone files")
    return {
        **{f"{sl.inner_save_dir(role)}/adapter.pt": weights
           for role, weights in expected_inner.items()},
        **{f"{sl.OUTER_SAVE_DIR}/{edge}.pt": weights for edge, weights in expected_outer.items()},
    }


def _marker(weights):
    return (Path(weights).parent / "conversion.json").as_posix()


def _check_conversions(manifest, links, selected, records):
    if not isinstance(records, dict) or set(records) != {_marker(p) for p in selected.values()}:
        raise StateError("bundle_mismatch", "missing or unexpected trained link conversion records")
    files = manifest["files"]
    for source, weights in selected.items():
        marker = _marker(weights)
        raw = records[marker]
        if (not isinstance(raw, str) or weights not in files
                or hashlib.sha256(raw.encode()).hexdigest() != files.get(marker)):
            raise StateError("bundle_mismatch", f"{marker} does not match the trained Bundle")
        row = _parse_json(raw, marker, "bundle_mismatch")
        if (not isinstance(row, dict) or row.get("source_sha256") != links[source]
                or row.get("sha256") != files[weights]):
            raise StateError("bundle_mismatch", f"{marker} does not link {weights} to {source}")


def _bundle_peak(bundle, data):
    peak = data.get("estimated_peak_bytes") if isinstance(data, dict) else None
    if type(peak) is not int or peak <= 0:
        raise StateError("invalid_bundle", (
            f"{bundle} has no positive integer estimated_peak_bytes; pass a bundle.json "
            "built by `python -m mas_guide bundle reference` or `bundle trained`"
        ))
    return peak


def _no_constant(name):
    raise ValueError(f"non-finite number {name}")

def _finite_float(text):
    value = float(text)
    return value if math.isfinite(value) else _no_constant(text)


def _parse_json(data, path, code, hint=None):
    try:
        return json.loads(data, parse_constant=_no_constant, parse_float=_finite_float)
    except ValueError as exc:
        suffix = f"; {hint}" if hint else ""
        raise StateError(code, f"{path} is not valid JSON: {exc}{suffix}") from None


def _read_bytes(path, code, hint=None):
    hint = f"; {hint}" if hint else ""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        raise StateError(code, f"{path} is missing{hint}") from None
    except OSError as exc:
        raise StateError(code, f"cannot read {path}: {exc}{hint}") from None


def _read_json(path, code, hint=None):
    return _parse_json(_read_bytes(path, code, hint), path, code, hint)
