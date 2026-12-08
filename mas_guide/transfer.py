"""The transfer Step, run on the Workstation: GPU Host -> Workstation -> Inference Host.

Copies exactly the trained link files (`TRANSFER_FILES`) from the GPU Host into a
Workstation temp dir with scp and checks each against the sha256 the GPU Host's Receipts
recorded for it. It then uploads them to a staging dir next to `TRAINED_LINKS_DIR` in the
Inference Host's repo, swaps that into place with one remote command, re-hashes the files
there with `verify transfer`, and only then records the transfer Receipt.

A failure before the swap removes the staging dir and leaves the state unchanged, so a
previous transfer's links stay whole. A failure from the swap on (including a remote hash
mismatch) records transfer as failed, because the links in place are no longer the ones its
last Receipt describes. Both raise transfer_failed.

The runner is injectable: a callable taking an argv (run without a shell) and returning
(returncode, stdout, stderr). Tests pass fakes.
"""

import copy
import hashlib
import shlex
import socket
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from . import hfmeta, hosts, verify
from .errors import StateError
from .state import save_state
from .steps import RECEIPT_SCHEMA, expected_inputs, get_step, record_failure, record_receipt
from .steps import variant

STEP_ID = "transfer"
TIMEOUT = 1800  # seconds per scp or ssh call; the largest link file is tens of MB


def run_command(argv):
    return hosts.run_ssh(argv, timeout=TIMEOUT)


def scp_argv(source, dest):
    # -s: the SFTP protocol, so a remote path (which may hold spaces) is taken literally
    # instead of being re-parsed by the remote shell as the legacy scp protocol does.
    return ["scp", "-s", "-o", "BatchMode=yes", source, dest]


def transfer(state, path, runner=None, workdir=None):
    """Run the transfer and record its Receipt in `state`, saving it to `path`.

    `workdir` is where the Workstation temp dir is made (default: the system temp dir).
    State is unchanged before replacement; a failed replacement or remote verification
    marks the Step failed.
    """
    runner = runner or run_command
    v = variant(state)
    step = get_step(state, STEP_ID)
    if state["hosts"]["mac_only"]:
        raise StateError(
            "blocked_mac_only",
            f"Mac-only mode allows only {', '.join(v.MAC_ONLY_STEPS)}; {STEP_ID} needs a "
            "GPU Host",
        )
    record_failure(copy.deepcopy(state), STEP_ID)  # step_not_ready unless outer is done
    gpu, inference = state["hosts"]["gpu"], state["hosts"]["inference"]
    expected = {}  # path on the GPU Host -> sha256 its GPU Step's Receipt recorded
    for owner, rel in v.TRANSFER_FILES:
        receipt = state["steps"][owner]["receipt"]
        digest = receipt["outputs"].get(rel) if receipt is not None else None
        if digest is None:
            raise StateError(
                "transfer_failed", f"{owner}'s Receipt records no sha256 for {rel}"
            )
        expected[rel] = digest
    outputs = {f"{v.TRAINED_LINKS_DIR}/{rel}": digest for rel, digest in expected.items()}

    with tempfile.TemporaryDirectory(prefix="mas-guide-transfer-", dir=workdir) as tmp:
        local = Path(tmp)
        for rel, digest in expected.items():
            dest = local / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            _call(runner, scp_argv(f"{gpu['ssh']}:{_remote(gpu['repo'], rel)}", str(dest)),
                  f"copying {rel} from {gpu['ssh']}")
            got = hfmeta.digest(dest, hashlib.sha256())
            if got != digest:
                raise StateError(
                    "transfer_failed",
                    f"{gpu['ssh']}:{rel} has sha256 {got}, not the {digest} its GPU Host "
                    "Receipt recorded; re-run check for that Step, then transfer again",
                )
        staged = _staging_dir(v.TRAINED_LINKS_DIR)
        staging = _remote(inference["repo"], staged)
        dirs = sorted({str(PurePosixPath(staging, rel).parent) for rel in expected})
        try:
            _call(runner, hosts.ssh_argv(inference["ssh"], (
                f"rm -rf -- {shlex.quote(staging)} && mkdir -p -- "
                + " ".join(shlex.quote(d) for d in dirs)
            )), f"preparing {staged} on {inference['ssh']}")
            for rel in expected:
                _call(runner,
                      scp_argv(str(local / rel), f"{inference['ssh']}:{staging}/{rel}"),
                      f"copying {rel} to {inference['ssh']}")
        except StateError:
            _remove(runner, inference, staging)
            raise

    final = _remote(inference["repo"], v.TRAINED_LINKS_DIR)
    try:
        _call(runner, hosts.ssh_argv(inference["ssh"], (
            f"rm -rf -- {shlex.quote(final)} && mv -- {shlex.quote(staging)} "
            f"{shlex.quote(final)}"
        )), f"moving {staged} to {v.TRAINED_LINKS_DIR} on {inference['ssh']}")
        reply = _verify_on_inference(runner, inference)
        got = reply.get("outputs")
        if got != outputs:
            got = got if isinstance(got, dict) else {}
            differing = sorted(
                p for p in set(outputs) | set(got) if outputs.get(p) != got.get(p)
            )
            raise StateError(
                "transfer_failed",
                f"{inference['ssh']} hashed different files after the copy: "
                f"{', '.join(differing)}",
            )
    except StateError as exc:
        _remove(runner, inference, staging)  # left behind only when the mv itself failed
        record_failure(state, STEP_ID)
        save_state(path, state)
        why = exc.message if exc.code == "transfer_failed" else f"{exc.code}: {exc.message}"
        raise StateError(
            "transfer_failed",
            f"{why}. {v.TRAINED_LINKS_DIR} on {inference['ssh']} may not hold the checked "
            "files, so transfer is marked failed; run it again",
        ) from None
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "step": STEP_ID,
        "host": step.host_role,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": expected_inputs(state, STEP_ID),
        "outputs": outputs,
        "details": {
            "guide_source_sha": verify.guide_source_sha(),
            "hostname": socket.gethostname(),
            "gpu_ssh": gpu["ssh"],
            "inference_ssh": inference["ssh"],
            "inference_hostname": reply["details"].get("hostname"),
        },
    }
    before = {s: r["status"] for s, r in state["steps"].items()}
    record_receipt(state, STEP_ID, receipt)
    save_state(path, state)
    return {
        "step": STEP_ID,
        "status": state["steps"][STEP_ID]["status"],
        "host": step.host_role,
        "from": gpu["ssh"],
        "to": inference["ssh"],
        "receipt": {
            "created_at": receipt["created_at"],
            "inputs": len(receipt["inputs"]),
            "outputs": outputs,
        },
        "stale": [
            s for s in v.STEP_IDS
            if state["steps"][s]["status"] == "stale" and before[s] != "stale"
        ],
    }


def _verify_on_inference(runner, inference):
    """The Receipt `verify transfer` prints on the Inference Host, from this guide's code."""
    returncode, stdout, stderr = runner(
        hosts.ssh_argv(inference["ssh"], hosts.verify_command(inference, STEP_ID))
    )
    reply = hosts.remote_reply(inference, "verify", returncode, stdout, stderr)
    if "error" in reply:
        error = reply["error"]
        if error["code"] == "usage":
            raise StateError(
                "version_skew",
                f"the guide at {inference['ssh']}:{inference['repo']} does not understand "
                f"verify {STEP_ID} ({error['message']}); check out the same commit on both "
                "and re-run transfer",
            )
        raise StateError(
            "transfer_failed",
            f"verify {STEP_ID} on {inference['ssh']} failed: {error['code']}: {error['message']}",
        )
    details = reply.get("details")
    remote_sha = details.get("guide_source_sha") if isinstance(details, dict) else None
    local_sha = verify.guide_source_sha()
    if remote_sha != local_sha:
        raise StateError(
            "version_skew",
            f"the checkout at {inference['ssh']}:{inference['repo']} runs different guide "
            f"code (guide_source_sha {remote_sha}) than this Workstation ({local_sha}); "
            "check out the same commit on both and re-run transfer",
        )
    return reply


def _call(runner, argv, doing):
    returncode, _, stderr = runner(argv)
    if returncode != 0:
        raise StateError(
            "transfer_failed",
            f"{doing} failed: {shlex.join(argv)} exited {returncode}; "
            f"stderr: {stderr.strip()[-2000:]!r}",
        )


def _remote(repo, rel):
    return str(PurePosixPath(repo) / rel)


def _staging_dir(final):
    """The upload dir next to `final` (guide_runs/trained_links -> guide_runs/.trained_links
    .staging), on the same filesystem so the swap is a rename."""
    final = PurePosixPath(final)
    return str(final.parent / f".{final.name}.staging")


def _remove(runner, host, directory):
    """Best-effort removal of a staging dir after a failed upload; the failure that led
    here is what gets reported."""
    try:
        runner(hosts.ssh_argv(host["ssh"], f"rm -rf -- {shlex.quote(directory)}"))
    except StateError:
        pass
