"""Workstation side of preflight: probe every host over SSH and record the preflight Receipt.

Runs `probe --env mlx` and `probe --env conversion` on the Inference Host and, unless in
Mac-only mode, `probe --env cuda` on the GPU Host. A host that cannot be reached or does
not answer with a probe counts as a failed check for that host. The SSH runner is
injectable (see hosts.py); nothing here touches real SSH unless the default is used.

It also shows the whole-run Quote (information only). The caller computes it with
`whole_run_quote` before taking the state lock, since it may download the catalog. A Quote
that cannot be made (no network, no Compute Profiles, unreadable data) is reported inside
`quote` and never fails preflight.
"""

import shutil
from datetime import datetime, timezone

from . import hosts, probe
from .errors import StateError
from .quotes import quote as quotes
from .state import save_state
from .steps import RECEIPT_SCHEMA, record_failure, record_receipt

STEP = "preflight"


def run(state, path, quote, runner=None):
    """Probe every host, record the preflight outcome in `state` and save it to `path`.

    `quote` is the whole-run Quote from `whole_run_quote`, shown and kept in the Receipt.
    Returns {ok, hosts, failed, blocked, quote}; `failed` lists every failed check with its
    host.
    """
    run_ssh = runner or hosts.run_ssh
    inference = state["hosts"]["inference"]
    gpu = state["hosts"]["gpu"]
    results = {
        "inference": {
            "mlx": _remote(run_ssh, inference, inference["python"], "mlx"),
            "conversion": _remote(
                run_ssh, inference, inference["conversion_python"], "conversion"
            ),
        },
        "gpu": None if gpu is None else _remote(run_ssh, gpu, gpu["python"], "cuda"),
        "workstation": _workstation(),
    }
    probes = [
        ("workstation", None, None, results["workstation"]),
        ("inference", inference["ssh"], "mlx", results["inference"]["mlx"]),
        ("inference", inference["ssh"], "conversion", results["inference"]["conversion"]),
    ]
    if gpu is not None:
        probes.append(("gpu", gpu["ssh"], "cuda", results["gpu"]))
    failed, blocked = [], []
    for role, ssh, env, result in probes:
        where = {"host": role, "ssh": ssh, "env": env}
        if result["python_ok"] is False:
            failed.append({**where, "check": "python", "detail": (
                f"Python {result['python']} is older than "
                f"{'.'.join(map(str, probe.MIN_PYTHON))}; use a newer interpreter"
            )})
        failed += [
            {**where, "check": check["name"], "detail": check["detail"]}
            for check in result["checks"] if not check["ok"]
        ]
        blocked += [{"host": role, "ssh": ssh, **item} for item in result.get("blocked", ())]
    if failed:
        record_failure(state, STEP)
    else:
        record_receipt(state, STEP, {
            "schema": RECEIPT_SCHEMA,
            "step": STEP,
            "host": "workstation",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "inputs": {},
            "outputs": {},
            "details": {"probes": results, "quote": quote},
        })
    save_state(path, state)
    return {
        "ok": not failed, "hosts": results, "failed": failed, "blocked": blocked, "quote": quote,
    }


def whole_run_quote(path):
    """The whole-run Quote for the state at `path`; failures become a `status: error` Quote."""
    try:
        return quotes.compute(path)
    except (StateError, OSError, ValueError) as exc:
        code = exc.code if isinstance(exc, StateError) else type(exc).__name__
        message = exc.message if isinstance(exc, StateError) else str(exc)
        return {
            "status": "error",
            "error": {"code": code, "message": message},
            "disclaimer": quotes.DISCLAIMER,
        }


def _workstation():
    version = probe.python_version()
    python_ok = version >= probe.MIN_PYTHON
    ssh = shutil.which("ssh")
    checks = [
        {"name": "ssh", "ok": True, "detail": ssh}
        if ssh is not None
        else {"name": "ssh", "ok": False, "detail": "ssh is not on PATH; install OpenSSH"}
    ]
    return {
        "python": ".".join(map(str, version)),
        "python_ok": python_ok,
        "checks": checks,
        "ok": python_ok and all(check["ok"] for check in checks),
    }


def _remote(run_ssh, host, python, env):
    """The host's probe object, or a stand-in holding one failed check saying why not."""
    remote = hosts.guide_command(host["repo"], python, ["probe", "--env", env])
    try:
        returncode, stdout, stderr = run_ssh(hosts.ssh_argv(host["ssh"], remote))
        reply = hosts.remote_reply(
            host, f"probe --env {env}", returncode, stdout, stderr,
            failed=lambda value: value.get("ok") is False,
        )
    except StateError as exc:
        return _unanswered(env, "ssh", exc.message)
    if "error" in reply:
        error = reply["error"]
        if error["code"] == "usage":
            return _unanswered(env, "version_skew", (
                f"the guide at {host['ssh']}:{host['repo']} does not understand "
                f"`probe --env {env}` ({error['message']}); check out the same commit on "
                "both and re-run preflight"
            ))
        return _unanswered(
            env, error["code"], f"{host['ssh']} refused to probe {env}: {error['message']}"
        )
    if not _is_probe(reply, env):
        return _unanswered(env, "ssh", (
            f"ssh {host['ssh']} answered `probe --env {env}` with an object that is not a "
            f"consistent {env} probe; check out the same commit on both and re-run preflight"
        ))
    return reply


def _unanswered(env, check, detail):
    return {
        "env": env,
        "python": None,
        "python_ok": None,
        "checks": [{"name": check, "ok": False, "detail": detail}],
        "blocked": [],
        "ok": False,
    }


def _is_probe(value, env):
    checks = value.get("checks")
    return (
        value.get("env") == env
        and isinstance(value.get("python"), str)
        and isinstance(value.get("python_ok"), bool)
        and isinstance(value.get("ok"), bool)
        and isinstance(value.get("blocked"), list)
        and isinstance(checks, list)
        and all(
            isinstance(check, dict)
            and isinstance(check.get("name"), str)
            and isinstance(check.get("ok"), bool)
            and isinstance(check.get("detail"), str)
            for check in checks
        )
        and all(isinstance(item, dict) for item in value["blocked"])
        and value["ok"] == (value["python_ok"] and all(check["ok"] for check in checks))
    )
