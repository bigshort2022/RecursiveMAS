"""Guide state (`.guide/state.json`): schema, strict validation, locking and atomic persistence."""

import contextlib
import copy
import dataclasses
import fcntl
import json
from pathlib import Path, PurePosixPath

from recursive_mas.contracts import identity
from recursive_mlx.results import atomic_json

from .errors import StateError
from .steps import WORKSTATION_REPO, validate_receipt
from .variants import sequential_light

SCHEMA = 1
VARIANT = "sequential_light"
VARIANTS = (VARIANT,)
STATUSES = ("pending", "ready", "done", "stale", "failed")
DEFAULT_STATE_PATH = WORKSTATION_REPO / ".guide" / "state.json"
LOCK_NAME = ".state.lock"

_STATE_KEYS = {"schema", "variant", "hosts", "steps", "settings_hash"}
_HOSTS_KEYS = {"inference", "gpu", "mac_only"}
_HOST_KEYS = {"ssh", "repo", "python"}
_INFERENCE_KEYS = _HOST_KEYS | {"conversion_python"}
_STEP_KEYS = {"status", "receipt", "quote"}


def settings_hash():
    """Identity of the Evaluation settings; Baseline and Evaluation must share it."""
    return identity(dataclasses.asdict(sequential_light.EVAL))


def new_state(variant, hosts):
    state = {
        "schema": SCHEMA,
        "variant": variant,
        "hosts": copy.deepcopy(hosts),
        "steps": {
            step: {"status": "pending", "receipt": None, "quote": None}
            for step in sequential_light.STEP_IDS
        },
        "settings_hash": settings_hash(),
    }
    validate_state(state)
    return state


def load_state(path):
    """Load and validate; `steps` comes back key-sorted, so iterate STEP_IDS for order."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise StateError("state_missing", f"no guide state at {path}") from None
    except UnicodeDecodeError as exc:
        raise StateError("state_corrupt", f"{path} is not valid UTF-8: {exc}") from None
    try:
        state = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StateError("state_corrupt", f"{path} is not valid JSON: {exc}") from None
    validate_state(state)
    return state


def save_state(path, state):
    validate_state(state)
    atomic_json(path, state)


@contextlib.contextmanager
def state_lock(path):
    """Hold an exclusive lock on `<state dir>/.state.lock`; state_locked if another holds it.

    Commands that load, change and save the state run under it so they cannot interleave.
    """
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(path.parent / LOCK_NAME, "a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StateError(
                "state_locked",
                f"another guide command is changing {path}; wait for it to finish and retry",
            ) from None
        yield


def validate_state(state):
    if not isinstance(state, dict):
        _invalid("state must be a JSON object")
    schema = state.get("schema")
    if type(schema) is not int or schema != SCHEMA:
        raise StateError(
            "unsupported_schema", f"state schema {schema!r} is not supported (expected {SCHEMA})"
        )
    _exact_keys(state, _STATE_KEYS, "state")
    if state["variant"] not in VARIANTS:
        _invalid(f"unknown variant {state['variant']!r}; known: {', '.join(VARIANTS)}")
    _validate_hosts(state["hosts"])
    _validate_steps(state["steps"])
    if not isinstance(state["settings_hash"], str):
        _invalid("settings_hash must be a string")
    if state["settings_hash"] != settings_hash():
        raise StateError(
            "settings_changed",
            "the Evaluation settings changed since this state was created; Baseline and "
            "Evaluation must use identical settings, so start a new state with init --force",
        )


def _validate_hosts(hosts):
    if not isinstance(hosts, dict):
        _invalid("hosts must be an object")
    _exact_keys(hosts, _HOSTS_KEYS, "hosts")
    _validate_host(hosts["inference"], _INFERENCE_KEYS, "hosts.inference")
    if hosts["gpu"] is not None:
        _validate_host(hosts["gpu"], _HOST_KEYS, "hosts.gpu")
    mac_only = hosts["mac_only"]
    if not isinstance(mac_only, bool):
        _invalid("hosts.mac_only must be a boolean")
    if mac_only != (hosts["gpu"] is None):
        _invalid("hosts.mac_only must be true exactly when hosts.gpu is null")


def _validate_host(record, keys, where):
    if not isinstance(record, dict):
        _invalid(f"{where} must be an object")
    _exact_keys(record, keys, where)
    for key in sorted(keys):
        if not isinstance(record[key], str) or not record[key]:
            _invalid(f"{where}.{key} must be a non-empty string")
    if not PurePosixPath(record["repo"]).is_absolute():
        _invalid(f"{where}.repo must be an absolute path, got {record['repo']!r}")


def _validate_steps(steps):
    if not isinstance(steps, dict):
        _invalid("steps must be an object")
    _exact_keys(steps, set(sequential_light.STEP_IDS), "steps")
    for step, record in steps.items():
        where = f"steps.{step}"
        if not isinstance(record, dict):
            _invalid(f"{where} must be an object")
        _exact_keys(record, _STEP_KEYS, where)
        if record["status"] not in STATUSES:
            _invalid(f"{where}.status {record['status']!r} is not one of {', '.join(STATUSES)}")
        for key in ("receipt", "quote"):
            if record[key] is not None and not isinstance(record[key], dict):
                _invalid(f"{where}.{key} must be an object or null")
        # stale and failed Steps keep their last good Receipt; done ones must have one.
        if record["status"] == "done" and record["receipt"] is None:
            _invalid(f"{where} is done but has no receipt")
        if record["receipt"] is not None:
            try:
                validate_receipt(record["receipt"], sequential_light.STEPS[step])
            except StateError as exc:
                _invalid(f"{where}.receipt: {exc.message}")


def _exact_keys(obj, expected, where):
    unknown = sorted(set(obj) - expected)
    missing = sorted(expected - set(obj))
    if unknown:
        _invalid(f"{where} has unknown keys: {', '.join(unknown)}")
    if missing:
        _invalid(f"{where} is missing keys: {', '.join(missing)}")


def _invalid(message):
    raise StateError("invalid_state", message)
