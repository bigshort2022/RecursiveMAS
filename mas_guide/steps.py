"""Step engine: Step definitions, Receipt validation, readiness and staleness.

The engine functions mutate the state dict in place and never touch disk; callers save.
A variant module (``mas_guide.variants.<state["variant"]>``) supplies ``STEPS`` (id ->
Step, in DAG order), ``STEP_IDS`` and ``MAC_ONLY_STEPS``. It is looked up by name because
variant modules import ``Step`` from here.

A failed verification sets the Step ``failed`` and keeps its previous Receipt (if any)
unchanged: the next successful Receipt is compared against the last good outputs, and the
error itself is reported by the caller rather than stored in the state.
"""

import copy
import importlib
import re
import shlex
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Callable, Optional

from .errors import StateError

# The guide's own checkout on the Workstation; Workstation commands run from here.
WORKSTATION_REPO = Path(__file__).resolve().parent.parent
BACKENDS = ("none", "mlx", "cuda")
HOST_ROLES = ("workstation", "inference", "gpu")
RECEIPT_SCHEMA = 1
_RECEIPT_KEYS = {"schema", "step", "host", "created_at", "inputs", "outputs", "details"}
_SHA256 = re.compile(r"[0-9a-f]{64}")
# Statuses from which a Step may be (re-)verified, provided its dependencies are done.
_VERIFIABLE = ("ready", "stale", "done", "failed")


@dataclass(frozen=True)
class Step:
    id: str
    backend: str
    host_role: str
    depends: tuple
    # state -> {"host", "cwd", "argv", "display"} plus, optionally, "setup": commands of the
    # same shape to run first (e.g. a Backbone download); None while no plan task has
    # implemented the Step's command yet (planned_task names the one that will).
    render_command: Optional[Callable[[dict], dict]]
    # Repo-relative paths a successful run must produce; a Receipt's outputs are exactly these.
    expected_artifacts: tuple = ()
    planned_task: Optional[int] = None

    def __post_init__(self):
        if self.backend not in BACKENDS:
            raise ValueError(f"{self.id}: unknown backend {self.backend!r}")
        if self.host_role not in HOST_ROLES:
            raise ValueError(f"{self.id}: unknown host_role {self.host_role!r}")
        if not isinstance(self.depends, tuple) or not isinstance(self.expected_artifacts, tuple):
            raise ValueError(f"{self.id}: depends and expected_artifacts must be tuples")
        if (self.render_command is None) != (self.planned_task is not None):
            raise ValueError(
                f"{self.id}: planned_task is required exactly when render_command is None"
            )
        for path in self.expected_artifacts:
            problem = _path_problem(path)
            if problem:
                raise ValueError(f"{self.id}: expected artifact {problem}")


def command(host, cwd, argv, setup=None):
    """A rendered command: run `argv` on the `host` role's machine, from `cwd` if given,
    after the `setup` commands (rendered commands themselves) when there are any."""
    display = shlex.join(argv)
    if cwd is not None:
        display = f"cd {shlex.quote(cwd)} && {display}"
    rendered = {"host": host, "cwd": cwd, "argv": list(argv), "display": display}
    if setup:
        rendered["setup"] = list(setup)
    return rendered


def variant(state):
    return importlib.import_module(f"{__package__}.variants.{state['variant']}")


def get_step(state, step_id):
    steps = variant(state).STEPS
    if step_id not in steps:
        raise StateError("unknown_step", f"unknown Step {step_id!r}; known: {', '.join(steps)}")
    return steps[step_id]


def refresh(state):
    """pending -> ready when every dependency is done; ready -> pending when one no longer is."""
    v = variant(state)
    records = state["steps"]
    for step_id in v.STEP_IDS:
        record = records[step_id]
        deps_done = all(records[dep]["status"] == "done" for dep in v.STEPS[step_id].depends)
        if record["status"] == "pending" and deps_done:
            record["status"] = "ready"
        elif record["status"] == "ready" and not deps_done:
            record["status"] = "pending"


def expected_inputs(state, step_id):
    """{"<dep_id>:<path>": sha256} from the dependencies' current Receipts' outputs."""
    inputs = {}
    for dep in get_step(state, step_id).depends:
        receipt = state["steps"][dep]["receipt"]
        if receipt is not None:
            for path, digest in receipt["outputs"].items():
                inputs[f"{dep}:{path}"] = digest
    return dict(sorted(inputs.items()))


def dependents(state, step_id):
    """Transitive dependents of a Step, in STEP_IDS order."""
    v = variant(state)
    affected = {get_step(state, step_id).id}
    found = []
    for other in v.STEP_IDS:
        if affected.intersection(v.STEPS[other].depends):
            affected.add(other)
            found.append(other)
    return found


def validate_receipt(receipt, step):
    if not isinstance(receipt, dict):
        _bad_receipt("a Receipt must be an object")
    unknown = sorted(set(receipt) - _RECEIPT_KEYS)
    missing = sorted(_RECEIPT_KEYS - set(receipt))
    if unknown:
        _bad_receipt(f"unknown keys: {', '.join(unknown)}")
    if missing:
        _bad_receipt(f"missing keys: {', '.join(missing)}")
    if type(receipt["schema"]) is not int or receipt["schema"] != RECEIPT_SCHEMA:
        _bad_receipt(f"schema must be {RECEIPT_SCHEMA}, got {receipt['schema']!r}")
    if receipt["step"] != step.id:
        _bad_receipt(f"Receipt is for Step {receipt['step']!r}, not {step.id!r}")
    if receipt["host"] != step.host_role:
        _bad_receipt(f"host must be {step.host_role!r} for {step.id}, got {receipt['host']!r}")
    _validate_created_at(receipt["created_at"])
    inputs = _hash_map(receipt["inputs"], "inputs")
    for name in inputs:
        if not name:
            _bad_receipt("input names must be non-empty")
    outputs = _hash_map(receipt["outputs"], "outputs")
    for path in outputs:
        problem = _path_problem(path)
        if problem:
            _bad_receipt(f"output {problem}")
    if set(outputs) != set(step.expected_artifacts):
        expected = ", ".join(step.expected_artifacts) or "none"
        got = ", ".join(sorted(outputs)) or "none"
        _bad_receipt(
            f"outputs must be exactly {step.id}'s expected artifacts ({expected}), got {got}"
        )
    if not isinstance(receipt["details"], dict):
        _bad_receipt("details must be an object")


def record_receipt(state, step_id, receipt):
    """Mark the Step done with this Receipt; changed outputs make done dependents stale."""
    step = get_step(state, step_id)
    _require_verifiable(state, step)
    validate_receipt(receipt, step)
    expected = expected_inputs(state, step_id)
    if receipt["inputs"] != expected:
        raise StateError("inputs_mismatch", _inputs_diff(step_id, expected, receipt["inputs"]))
    records = state["steps"]
    previous = records[step_id]["receipt"]
    records[step_id]["status"] = "done"
    records[step_id]["receipt"] = copy.deepcopy(receipt)
    if previous is not None and previous["outputs"] != receipt["outputs"]:
        # Only done dependents hold Receipts verified against the old outputs; pending and
        # ready ones have none, and failed or stale ones must be redone anyway.
        for dependent in dependents(state, step_id):
            if records[dependent]["status"] == "done":
                records[dependent]["status"] = "stale"
    refresh(state)


def record_failure(state, step_id):
    """Mark the Step failed, keeping its previous Receipt (if any) for the next comparison."""
    step = get_step(state, step_id)
    _require_verifiable(state, step)
    state["steps"][step_id]["status"] = "failed"
    refresh(state)


def next_actions(state):
    """Every stale or failed Step, then every ready Step, except those downstream of one.

    A Step that is a transitive dependent of a stale or failed Step is left out: it would
    consume outputs that are about to change. Each action carries its rendered command. Steps
    that would be offered but cannot run (no command yet, or rendering raised, e.g.
    role_blocked) are listed under "blocked" instead; in Mac-only mode that is every Step
    outside MAC_ONLY_STEPS that is not done, each carrying the init command that adds a GPU
    Host.
    """
    v = variant(state)
    statuses = {step_id: state["steps"][step_id]["status"] for step_id in v.STEP_IDS}
    redo = [s for s in v.STEP_IDS if statuses[s] in ("stale", "failed")]
    downstream = {d for s in redo for d in dependents(state, s)}
    candidates = [s for s in redo if s not in downstream] + [
        s for s in v.STEP_IDS if statuses[s] == "ready" and s not in downstream
    ]
    mac_only = state["hosts"]["mac_only"]
    actions, blocked = [], []
    for step_id in candidates:
        step = v.STEPS[step_id]
        if mac_only and step_id not in v.MAC_ONLY_STEPS:
            continue  # listed with every other Mac-only block below
        if step.render_command is None:
            blocked.append({
                "step": step_id,
                "reason": "not_implemented",
                "task": step.planned_task,
                "message": f"{step_id}'s command is implemented by plan task {step.planned_task}",
            })
            continue
        try:
            rendered = step.render_command(state)
        except StateError as exc:  # e.g. role_blocked: the Step cannot run yet
            blocked.append({"step": step_id, "reason": exc.code, "message": exc.message})
        else:
            actions.append({"step": step_id, "reason": statuses[step_id], "command": rendered})
    if mac_only:
        setup = _gpu_setup_command(state)
        blocked.extend(
            {
                "step": step_id,
                "reason": "blocked_mac_only",
                "message": (
                    f"Mac-only mode allows only {', '.join(v.MAC_ONLY_STEPS)}; configure a GPU "
                    "Host by running the command shown, with HOST, /ABS/REPO and PYTHON "
                    "replaced by its SSH host, repo checkout and training Python (this starts "
                    "a new state)"
                ),
                "command": setup,
            }
            for step_id in v.STEP_IDS
            if step_id not in v.MAC_ONLY_STEPS and statuses[step_id] != "done"
        )
    return {
        "done": sum(status == "done" for status in statuses.values()),
        "total": len(v.STEP_IDS),
        "actions": actions,
        "blocked": blocked,
    }


def _gpu_setup_command(state):
    """`init --force` with this state's Inference Host and placeholders for the GPU Host."""
    inference = state["hosts"]["inference"]
    argv = [
        sys.executable, "-m", "mas_guide", "init", "--force",
        "--inference-ssh", inference["ssh"],
        "--inference-repo", inference["repo"],
        "--inference-python", inference["python"],
        "--conversion-python", inference["conversion_python"],
        "--gpu-ssh", "HOST", "--gpu-repo", "/ABS/REPO", "--gpu-python", "PYTHON",
    ]
    return command("workstation", str(WORKSTATION_REPO), argv)


def _require_verifiable(state, step):
    records = state["steps"]
    status = records[step.id]["status"]
    if status not in _VERIFIABLE:
        raise StateError("step_not_ready", f"{step.id} is {status}; its dependencies are not done")
    waiting = [dep for dep in step.depends if records[dep]["status"] != "done"]
    if waiting:
        raise StateError(
            "step_not_ready", f"{step.id} depends on {', '.join(waiting)}, which must be done first"
        )


def _inputs_diff(step_id, expected, got):
    parts = []
    missing = sorted(set(expected) - set(got))
    unexpected = sorted(set(got) - set(expected))
    changed = sorted(k for k in set(expected) & set(got) if expected[k] != got[k])
    if missing:
        parts.append(f"missing {', '.join(missing)}")
    if unexpected:
        parts.append(f"unexpected {', '.join(unexpected)}")
    if changed:
        parts.append(f"different hashes for {', '.join(changed)}")
    return (
        f"{step_id} was verified against inputs that do not match its dependencies' current "
        f"Receipts ({'; '.join(parts)}); re-run it against the current upstream outputs"
    )


def _validate_created_at(value):
    if not isinstance(value, str):
        _bad_receipt("created_at must be an ISO-8601 UTC string")
    try:
        # Python < 3.11 fromisoformat does not accept a trailing Z.
        moment = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError:
        _bad_receipt(f"created_at {value!r} is not ISO-8601")
    if moment.utcoffset() != timedelta(0):
        _bad_receipt(f"created_at {value!r} must be in UTC")


def _hash_map(value, where):
    if not isinstance(value, dict):
        _bad_receipt(f"{where} must be an object")
    for name, digest in value.items():
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            _bad_receipt(f"{where}[{name!r}] must be a lowercase 64-hex sha256, got {digest!r}")
    return value


def _path_problem(path):
    """Why `path` is not a normalised repo-relative POSIX path, or None."""
    if not isinstance(path, str) or not path:
        return f"path {path!r} must be a non-empty string"
    pure = PurePosixPath(path)
    if "\\" in path or pure.is_absolute() or str(pure) != path or {".", ".."} & set(pure.parts):
        return f"path {path!r} must be a normalised repo-relative POSIX path"
    return None


def _bad_receipt(message):
    raise StateError("invalid_receipt", message)
