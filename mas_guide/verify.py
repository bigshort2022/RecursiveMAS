"""Host-side verification: `verify <step> --root <repo>` on the host where the Step ran.

Stateless: it never reads `.guide/`. It checks the Step's expected artifacts under the
repo root, hashes them and the dependency Steps' artifacts it consumed, validates the
training configs and the pinned Backbone snapshots training read (`train/backbones/<role>`),
and returns one Receipt. Smoke has no artifacts: it is re-run here, under this Python with
TF32 disabled, and its JSON output checked. `transfer` is verified on the Inference Host,
where it hashes the transferred trained links only. Failures raise StateError.
"""

import hashlib
import json
import os
import platform
import shlex
import socket
import subprocess
import sys
from datetime import datetime, timezone
from functools import partial
from importlib import metadata
from pathlib import Path

from recursive_mas.contracts import identity

from . import evaluate, hfmeta
from .errors import StateError
from .steps import RECEIPT_SCHEMA
from .variants import sequential_light as sl

GUIDE_DIR = Path(__file__).resolve().parent
# Remote errors that mean the Step's run did not produce what it should (the Step failed),
# as opposed to refusals such as role_blocked or not_implemented.
FAILURE_CODES = (
    "missing_artifact", "config_mismatch", "invalid_config", "smoke_failed", "backbone_mismatch",
    # Baseline/Evaluation runs (evaluate.verify_scores); parity_gate is a refusal.
    "incomplete_run", "score_mismatch", "set_mismatch", "settings_mismatch", "bundle_mismatch",
    "runtime_mismatch", "no_baseline",
)
# Steps without a host verifier yet: Step id -> why.
_NOT_HERE = {
    "preflight": "preflight runs on the Workstation, which records it (plan task 9); "
    "it is not verified on a host",
}
_CHUNK = 1 << 20
_MISSING = object()  # a config field that is absent
SMOKE_TIMEOUT = 120  # seconds; smoke takes a few seconds and downloads nothing
# Set explicitly for the re-run, overriding the host's environment; recorded in the Receipt.
SMOKE_ENV = {"MLX_ENABLE_TF32": "0", "USE_TORCH": "0"}
SMOKE_ROUNDS = 2  # recursive_mlx.engine.smoke runs two Recursion Rounds
_SMOKE_PACKAGES = (("mlx_version", "mlx"), ("mlx_lm_version", "mlx-lm"))
_TAIL = 2000  # characters of smoke output quoted in smoke_failed messages


def guide_source_sha(guide_dir=GUIDE_DIR):
    """Identity of the guide code: its .py files' package-relative paths and contents."""
    guide_dir = Path(guide_dir)
    names = sorted(
        path.relative_to(guide_dir.parent).as_posix() for path in guide_dir.rglob("*.py")
    )
    return identity([[name, _sha256(guide_dir.parent / name)] for name in names])


def verifier(step_id, run=None):
    """The Step's host-side check: root -> the Receipt's Step-specific details.

    Raises unknown_step or not_implemented. `run` replaces subprocess.run for smoke's re-run.
    """
    if step_id not in sl.STEPS:
        raise StateError(
            "unknown_step", f"unknown Step {step_id!r}; known: {', '.join(sl.STEP_IDS)}"
        )
    if step_id in _NOT_HERE:
        raise StateError("not_implemented", _NOT_HERE[step_id])
    if step_id == "smoke":
        return partial(_check_smoke, run=run or subprocess.run)
    if step_id in evaluate.STEPS:
        return partial(evaluate.verify_scores, step_id)
    if step_id == "outer":
        return lambda root: {"checked": _check_outer(root)}
    if step_id == "transfer":
        return _check_transfer
    role = step_id.removeprefix("inner_")
    return lambda root: {"checked": _check_inner(role, root)}


def verify(step_id, root, run=None):
    check = verifier(step_id, run)
    root = Path(root)
    if not root.is_dir():
        raise StateError("invalid_root", f"--root {root} is not a directory")
    step = sl.STEPS[step_id]
    if step_id in evaluate.STEPS:
        details, outputs, inputs = check(root)
    else:
        details = check(root)
        outputs = {path: _sha256(root / path) for path in step.expected_artifacts}
        inputs = {}
        # Transfer runs on the Inference Host and lacks its inputs (GPU Host artifacts).
        for dep in () if step_id == "transfer" else step.depends:
            artifacts = sl.STEPS[dep].expected_artifacts
            _require_files(root, artifacts, f"{step_id}'s input {dep}")
            for path in artifacts:
                inputs[f"{dep}:{path}"] = _sha256(root / path)
    return {
        "schema": RECEIPT_SCHEMA,
        "step": step_id,
        "host": step.host_role,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": dict(sorted(inputs.items())),
        "outputs": outputs,
        "details": {
            "guide_source_sha": guide_source_sha(),
            "hostname": socket.gethostname(),
            **details,
        },
    }


def _check_smoke(root, run):
    """Re-run `python -m recursive_mlx smoke` in `root` under this Python; check its JSON."""
    versions = {}
    for key, package in _SMOKE_PACKAGES:
        try:
            versions[key] = metadata.version(package)
        except metadata.PackageNotFoundError:
            raise StateError(
                "smoke_failed", f"{package} is not installed in {sys.executable}; smoke "
                "needs the Inference Host's MLX Python"
            ) from None
    argv = [sys.executable, "-m", "recursive_mlx", "smoke"]
    shown = f"{shlex.join(argv)} in {root}"
    try:
        done = run(
            argv, cwd=root, env={**os.environ, **SMOKE_ENV}, stdin=subprocess.DEVNULL,
            capture_output=True, encoding="utf-8", errors="replace", timeout=SMOKE_TIMEOUT,
        )
    except subprocess.TimeoutExpired as exc:
        raise StateError(
            "smoke_failed",
            f"{shown} timed out after {SMOKE_TIMEOUT} s; stderr: {_tail(exc.stderr)!r}",
        ) from None
    except OSError as exc:
        raise StateError("smoke_failed", f"could not run {shown}: {exc}") from None
    if done.returncode != 0:
        problem = f"exited {done.returncode}; stdout: {_tail(done.stdout)!r}"
    else:
        try:
            result = json.loads(done.stdout)
        except json.JSONDecodeError:
            result = None
        problem = _smoke_problem(result)
    if problem:
        raise StateError("smoke_failed", f"{shown} {problem}; stderr: {_tail(done.stderr)!r}")
    return {
        **versions,
        "mlx_enable_tf32": SMOKE_ENV["MLX_ENABLE_TF32"],
        "python": platform.python_version(),
        "platform": {"machine": platform.machine(), "mac_ver": platform.mac_ver()[0]},
        "peak_mlx_bytes": result["peak_mlx_bytes"],
        "elapsed_s": result["elapsed_s"],
    }


def _smoke_problem(result):
    """Why smoke's parsed stdout is not a successful synthetic run, or None."""
    if not isinstance(result, dict):
        return "did not print exactly one JSON object"
    for field, expected in (
        ("backend", "mlx"), ("qualification", "synthetic_only"), ("rounds", SMOKE_ROUNDS),
    ):
        actual = result.get(field)
        if type(actual) is not type(expected) or actual != expected:
            return f"printed {field} {json.dumps(actual)}, expected {json.dumps(expected)}"
    stages = result.get("stages")
    if not isinstance(stages, list) or not all(isinstance(s, dict) for s in stages):
        return "printed no list of stages"
    missing = [r for r in sl.ROLES if r not in {s.get("role") for s in stages}]
    if missing:
        return f"printed no stage for role {', '.join(missing)}"
    tokens = result.get("token_ids")
    if not isinstance(tokens, list) or not tokens or not all(type(t) is int for t in tokens):
        return f"printed token_ids {json.dumps(tokens)}, expected a non-empty list of ints"
    peak = result.get("peak_mlx_bytes")
    if type(peak) is not int or peak <= 0:
        return f"printed peak_mlx_bytes {json.dumps(peak)}, expected a positive int"
    elapsed = result.get("elapsed_s")
    if type(elapsed) not in (int, float) or not 0 <= elapsed < float("inf"):
        return f"printed elapsed_s {json.dumps(elapsed)}, expected a finite non-negative number"
    return None


def _tail(text):
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    text = (text or "").strip()
    return text if len(text) <= _TAIL else "…" + text[-_TAIL:]


def _check_inner(role, root):
    """{config path or Backbone dir: {field: checked value}} for an Inner Loop save dir."""
    _backbone(role)
    _require_files(root, sl.STEPS[f"inner_{role}"].expected_artifacts, f"inner_{role}")
    save_dir = sl.inner_save_dir(role)
    adapter_path = f"{save_dir}/adapter_config.json"
    adapter = _json_object(root, adapter_path)
    adapter_type = adapter.get("adapter_type")
    if not isinstance(adapter_type, str) or not adapter_type:
        raise StateError(
            "invalid_config", f"{adapter_path} has no adapter_type string, got {adapter_type!r}"
        )
    _expect(adapter_path, adapter, {"adapter_type": sl.INNER_ADAPTER_TYPE})
    args_path = f"{save_dir}/train_args.json"
    train_args = _json_object(root, args_path)
    args = _expect(args_path, train_args, {
        "mas_role": sl.SCRIPT_ROLE[role],
        "mas_task": sl.TRAIN_TASK,
        "mas_design": "sequential",
        "max_steps": sl.TRAIN_MAX_STEPS,
        "batch_size": sl.TRAIN_BATCH_SIZE,
        "grad_accum_steps": sl.INNER_GRAD_ACCUM_STEPS,
        "dataset_name": sl.TRAIN_DATASET,
        "adapter_type": sl.INNER_ADAPTER_TYPE,
    })
    args["model_name_or_path"] = _expect_path(
        root, args_path, train_args, "model_name_or_path", sl.backbone_dir(role)
    )
    return {
        adapter_path: {"adapter_type": adapter_type},
        args_path: args,
        **_check_backbones(root, (role,)),
    }


def _check_outer(root):
    """{config path or Backbone dir: {field: checked value}} for the Outer Loop save dir."""
    for role in sl.ROLES:
        _backbone(role)
    _require_files(root, sl.STEPS["outer"].expected_artifacts, "outer")
    config_path = f"{sl.OUTER_SAVE_DIR}/outer_adapter_config.json"
    config = _json_object(root, config_path)
    checked = _expect(config_path, config, {
        "mas_task": sl.TRAIN_TASK,
        **{f"{edge}_type": sl.OUTER_ADAPTER_TYPE for _, edge in sl.OUTER_LINKS.files},
    })
    for agent, role in enumerate(sl.ROLES, start=1):
        field = f"agent{agent}_model_name_or_path"
        checked[field] = _expect_path(root, config_path, config, field, sl.backbone_dir(role))
    for agent, role in enumerate(sl.ROLES, start=1):
        field = f"agent{agent}_inner_aligner_path"
        checked[field] = _expect_path(root, config_path, config, field, sl.inner_save_dir(role))
    args_path = f"{sl.OUTER_SAVE_DIR}/train_args.json"
    args = _expect(args_path, _json_object(root, args_path), {
        "max_steps": sl.TRAIN_MAX_STEPS,
        "batch_size": sl.TRAIN_BATCH_SIZE,
        "dataset_name": sl.TRAIN_DATASET,
        "outer_adapter_type": sl.OUTER_ADAPTER_TYPE,
    })
    return {config_path: checked, args_path: args, **_check_backbones(root, sl.ROLES)}


def _check_transfer(root):
    """The transferred trained links are all present (hashed into the Receipt's outputs)."""
    _require_files(root, sl.STEPS["transfer"].expected_artifacts, "transfer")
    return {"files": len(sl.STEPS["transfer"].expected_artifacts)}


def _check_backbones(root, roles):
    """{backbone dir: {repo, revision, files: {name: etag}}}: each role's local snapshot holds
    its pinned training Backbone files, every file present at the pinned revision."""
    checked = {}
    for role in roles:
        pinned = _backbone(role)
        path = sl.backbone_dir(role)
        problems, files = hfmeta.check_snapshot(
            root / path, sl.TRAINING_BACKBONE_FILES[pinned.repo], pinned, path
        )
        if problems:
            raise StateError(
                "backbone_mismatch",
                "; ".join(problems) + ". Re-run the download shown before the training command: "
                + shlex.join(sl.backbone_download(role)),
            )
        checked[path] = {"repo": pinned.repo, "revision": pinned.revision, "files": files}
    return checked


def _backbone(role):
    spec = sl.ROLE_SPECS[role]
    if spec.training_backbone is None:
        raise StateError("role_blocked", f"{role}: {spec.training_backbone_reason}")
    return spec.training_backbone


def _expect_path(root, path, obj, field, expected):
    """obj[field], a path naming `expected` relative to `root` (or its absolute equivalent);
    else config_mismatch."""
    actual = obj.get(field, _MISSING)
    if not isinstance(actual, str) or _resolve(root, actual) != _resolve(root, expected):
        _mismatch(path, field, expected, actual, note=f" (relative to {root})")
    return actual


def _require_files(root, paths, owner):
    missing = [path for path in paths if not (root / path).is_file()]
    if missing:
        raise StateError(
            "missing_artifact", f"{owner} is missing {', '.join(missing)} under {root}"
        )


def _json_object(root, path):
    try:
        value = json.loads((root / path).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StateError("invalid_config", f"{path} is not valid JSON: {exc}") from None
    if not isinstance(value, dict):
        raise StateError("invalid_config", f"{path} must be a JSON object")
    return value


def _expect(path, obj, expected):
    """The expected fields, each equal in type and value to obj's; else config_mismatch."""
    for field, want in expected.items():
        got = obj.get(field, _MISSING)
        if type(got) is not type(want) or got != want:
            _mismatch(path, field, want, got)
    return dict(expected)


def _mismatch(path, field, expected, actual, note=""):
    shown = "nothing (field missing)" if actual is _MISSING else json.dumps(actual)
    raise StateError(
        "config_mismatch",
        f"{path}: {field} expected {json.dumps(expected)}{note}, got {shown}",
    )


def _resolve(root, path):
    return os.path.realpath(os.path.join(root, path))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()
