"""Workstation report: Baseline and Evaluation accuracy per Evaluation Set.

Reads only the stored Receipts (their `details.sets`, written by `verify`). Gives each
side's accuracy with a Wilson 95% score interval and the difference; it gives no pass/fail
verdict. Works with only the Baseline recorded. The two sides are compared only when they
share the settings, the Evaluation Set and the grader; other runtime drift is listed as warnings.
"""

import math

from .errors import StateError
from .evaluate import GRADER_SOURCE
from .steps import expected_inputs
from .variants import sequential_light as sl

Z95 = 1.959963984540054  # standard normal 97.5th percentile
STEPS = ("baseline", "evaluation")
NOTE = (
    "information only: per-set accuracy with Wilson 95% intervals; the guide gives no "
    "pass/fail verdict"
)


def wilson(correct, n, z=Z95):
    """Wilson score interval (low, high) for `correct` successes out of `n`."""
    p = correct / n
    z2 = z * z
    denominator = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denominator
    half = z / denominator * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


def report(state):
    recorded = {}
    for step_id in STEPS:
        record = state["steps"][step_id]
        if record["receipt"] is not None:
            recorded[step_id] = (record["status"], _sets(record["receipt"], step_id))
    if "baseline" not in recorded:
        raise StateError("no_baseline", (
            "no Baseline Receipt is recorded yet; run the baseline command from "
            "`python -m mas_guide next`, then `python -m mas_guide check baseline`"
        ))
    base_status, base_sets = recorded["baseline"]
    trained = recorded.get("evaluation")
    warnings = []
    paired = trained is not None
    if paired:
        paired = state["steps"]["evaluation"]["receipt"]["inputs"] == expected_inputs(
            state, "evaluation"
        )
        if paired:
            warnings = _comparable(base_sets, trained[1])
        else:
            warnings.append("Evaluation inputs changed; historical scores shown without a difference")
    sets = {}
    for name, base in base_sets.items():
        entry = {"baseline": _side(base, base_status), "evaluation": None, "difference": None}
        if trained is not None:
            other = trained[1][name]
            entry["evaluation"] = _side(other, trained[0])
            if paired:
                delta = other["correct"] / other["n"] - base["correct"] / base["n"]
                entry["difference"] = f"{delta:+.4f}"
        sets[name] = entry
    return {"note": NOTE, "sets": sets, "warnings": warnings}


def _comparable(base_sets, trained_sets):
    """Refuse incomparable sides; report other differences in the recorded MLX runtimes."""
    warnings = {}
    for name, base in base_sets.items():
        other = trained_sets[name]
        pairs = (
            ("settings_hash", "settings_mismatch", base["settings_hash"], other["settings_hash"]),
            ("set_hash", "set_mismatch", base["set_hash"], other["set_hash"]),
            (f"{GRADER_SOURCE} hash", "runtime_mismatch", _grader(base), _grader(other)),
        )
        for field, code, mine, theirs in pairs:
            if mine != theirs:
                raise StateError(code, (
                    f"{name}: the Baseline has {field} {mine} but the Evaluation has "
                    f"{theirs}; the two are not comparable"
                ))
        left, right = base["mlx_runtime"], other["mlx_runtime"]
        if left.get("port_version") != right.get("port_version"):
            warnings[f"MLX port version differs: Baseline {left.get('port_version')}, "
                     f"Evaluation {right.get('port_version')}"] = None
        for field, label in (("dependencies", "dependency"), ("source", "source")):
            mine, theirs = left[field], right[field]
            for key in sorted(mine.keys() | theirs.keys()):
                if mine.get(key) != theirs.get(key):
                    warnings[f"MLX {label} {key} differs: Baseline {mine.get(key)}, "
                             f"Evaluation {theirs.get(key)}"] = None
    return list(warnings)


def _grader(row):
    if "evaluator_sha256" in row:
        return row["evaluator_sha256"]
    return row["mlx_runtime"]["source"][GRADER_SOURCE]


def _side(row, status):
    low, high = wilson(row["correct"], row["n"])
    return {
        "status": status,
        "n": row["n"],
        "correct": row["correct"],
        "accuracy": row["accuracy"],
        "wilson95": [f"{low:.4f}", f"{high:.4f}"],
        "bundle_id": row["bundle_id"],
        "settings_hash": row["settings_hash"],
        "set_hash": row["set_hash"],
        "mlx_dependencies": row["mlx_runtime"]["dependencies"],
    }


def _sets(receipt, step_id):
    """The Receipt's per-set results, checked to hold what the report reads."""
    sets = receipt["details"].get("sets")
    if not isinstance(sets, dict) or set(sets) != set(sl.EVAL_SETS):
        raise StateError("invalid_receipt", (
            f"the {step_id} Receipt has no results for exactly the Evaluation Sets "
            f"{', '.join(sl.EVAL_SETS)}; check {step_id} again"
        ))
    for name, row in sets.items():
        if not _valid_row(row):
            raise StateError("invalid_receipt", (
                f"the {step_id} Receipt's {name} result lacks n, correct, accuracy, "
                "bundle_id, settings_hash, set_hash or mlx_runtime (dependencies and grader "
                f"hash); check {step_id} again"
            ))
    return {name: sets[name] for name in sl.EVAL_SETS}


def _valid_row(row):
    if not isinstance(row, dict):
        return False
    n, correct, runtime = row.get("n"), row.get("correct"), row.get("mlx_runtime")
    source = runtime.get("source") if isinstance(runtime, dict) else None
    return (
        type(n) is int and n > 0 and type(correct) is int and 0 <= correct <= n
        and all(isinstance(row.get(k), str)
                for k in ("accuracy", "bundle_id", "settings_hash", "set_hash"))
        and isinstance(source, dict) and isinstance(
            row.get("evaluator_sha256", source.get(GRADER_SOURCE)), str)
        and isinstance(runtime.get("dependencies"), dict)
    )
