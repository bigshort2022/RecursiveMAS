"""Workstation side of verification: run `verify` on the Step's host over SSH, record the result.

The remote-command helpers (`guide_command`, `ssh_argv`, `run_ssh`, `remote_reply`) are
shared with preflight's `probe`. The SSH runner is injectable: a callable taking argv and
returning (returncode, stdout, stderr). Tests pass fakes; nothing here touches real SSH by
default except `run_ssh`.
"""

import copy
import json
import shlex
import subprocess

from . import verify
from .errors import StateError
from .state import save_state
from .steps import get_step, record_failure, record_receipt, variant

SSH_TIMEOUT = 300  # seconds; verify of other Steps hashes only small artifacts
# seconds; verify of a training (cuda) Step also hashes its pinned Backbone snapshots
# (≈ 4 GB per role, ≈ 10 GB for outer), never the save_pretrained Backbone copies
TRAINING_SSH_TIMEOUT = 1800
_TAIL = 2000  # characters of remote output quoted in ssh_failed messages


def guide_command(repo, python, args):
    """The shell command that runs `python -m mas_guide <args> --root <repo>` in `repo`."""
    quoted = shlex.quote(repo)
    return f"cd {quoted} && {shlex.quote(python)} -m mas_guide {shlex.join(args)} --root {quoted}"


def verify_command(host, step_id):
    """The shell command that runs the host-side `verify` for the Step in the host's repo."""
    return guide_command(host["repo"], host["python"], ["verify", step_id])


def ssh_argv(ssh, remote):
    return ["ssh", "-o", "BatchMode=yes", ssh, remote]


def run_ssh(argv, timeout=SSH_TIMEOUT):
    try:
        done = subprocess.run(
            argv, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
            errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise StateError(
            "ssh_failed", f"{shlex.join(argv[:4])} timed out after {timeout} s"
        ) from None
    except OSError as exc:
        raise StateError("ssh_failed", f"could not run ssh: {exc}") from None
    return done.returncode, done.stdout, done.stderr


def check(state, path, step_id, runner=None):
    """Verify the Step on its host and record the outcome in `state`, saving it to `path`.

    Returns the Step's new status, a Receipt summary and the Steps that became stale.
    A host-side verification failure records the Step failed, saves, then raises the
    remote error. Every other error leaves the state unchanged.
    """
    step = get_step(state, step_id)
    if step.host_role == "workstation":
        raise StateError(
            "not_remote", f"{step_id} runs on the Workstation; it is not checked over SSH"
        )
    allowed = variant(state).MAC_ONLY_STEPS
    if state["hosts"]["mac_only"] and step_id not in allowed:
        raise StateError(
            "blocked_mac_only",
            f"Mac-only mode allows only {', '.join(allowed)}; {step_id} needs a GPU Host",
        )
    verify.verifier(step_id)  # not_implemented: no point contacting the host
    host = state["hosts"][step.host_role]
    if host is None:
        raise StateError("no_gpu_host", f"{step_id} runs on the GPU Host, but none is configured")
    record_failure(copy.deepcopy(state), step_id)  # step_not_ready, before contacting the host
    timeout = TRAINING_SSH_TIMEOUT if step.backend == "cuda" else SSH_TIMEOUT
    returncode, stdout, stderr = (runner or (lambda argv: run_ssh(argv, timeout=timeout)))(
        ssh_argv(host["ssh"], verify_command(host, step_id))
    )
    reply = remote_reply(host, "verify", returncode, stdout, stderr)
    if "error" in reply:
        error = reply["error"]
        if error["code"] in verify.FAILURE_CODES:
            record_failure(state, step_id)
            save_state(path, state)
            raise StateError(
                error["code"], f"{step_id} failed verification on {host['ssh']}: {error['message']}"
            )
        if error["code"] == "usage":
            raise StateError(
                "version_skew",
                f"the guide at {host['ssh']}:{host['repo']} is older or different and does "
                f"not understand this verify command ({error['message']}); check out the "
                "same commit on both and re-run check",
            )
        raise StateError(error["code"], f"{host['ssh']} refused to verify {step_id}: "
                         f"{error['message']}")
    details = reply.get("details")
    remote_sha = details.get("guide_source_sha") if isinstance(details, dict) else None
    local_sha = verify.guide_source_sha()
    if remote_sha != local_sha:
        raise StateError(
            "version_skew",
            f"the checkout at {host['ssh']}:{host['repo']} runs different guide code "
            f"(guide_source_sha {remote_sha}) than this Workstation ({local_sha}); "
            "check out the same commit on both and re-run check",
        )
    # New inputs with the previous run's exact outputs mean the Step was not re-run against
    # them, whatever its status (stale, or failed and therefore never marked stale).
    previous = state["steps"][step_id]["receipt"]
    if (
        previous is not None
        and previous["outputs"]
        and previous["outputs"] == reply.get("outputs")
        and previous["inputs"] != reply.get("inputs")
    ):
        raise StateError(
            "not_rerun",
            f"{step_id}: upstream Steps changed since its last Receipt, but its outputs are "
            "byte-identical to that run; re-run the command shown by `next`, then check again",
        )
    before = {s: r["status"] for s, r in state["steps"].items()}
    record_receipt(state, step_id, reply)
    save_state(path, state)
    return {
        "step": step_id,
        "status": state["steps"][step_id]["status"],
        "host": step.host_role,
        "ssh": host["ssh"],
        "receipt": {
            "created_at": reply["created_at"],
            "hostname": details.get("hostname"),
            "inputs": len(reply["inputs"]),
            "outputs": reply["outputs"],
        },
        "stale": [
            s for s in variant(state).STEP_IDS
            if state["steps"][s]["status"] == "stale" and before[s] != "stale"
        ],
    }


def remote_reply(host, program, returncode, stdout, stderr, failed=lambda value: False):
    """The one JSON object the host-side `program` printed.

    An error object comes with a nonzero exit; any other object exits nonzero exactly when
    `failed(object)` (a Receipt never does; a probe does when it is not ok).
    """
    try:
        value = json.loads(stdout)
    except json.JSONDecodeError:
        value = None
    if isinstance(value, dict):
        nonzero = (set(value) == {"error"} and _is_error(value["error"])) or failed(value)
        if nonzero == (returncode != 0):
            return value
    raise StateError(
        "ssh_failed",
        f"ssh {host['ssh']} exited {returncode} without the JSON object {program} prints; "
        f"stdout: {_tail(stdout)!r}; stderr: {_tail(stderr)!r}",
    )


def _is_error(error):
    return (
        isinstance(error, dict)
        and isinstance(error.get("code"), str)
        and isinstance(error.get("message"), str)
    )


def _tail(text):
    text = text.strip()
    return text if len(text) <= _TAIL else "…" + text[-_TAIL:]
