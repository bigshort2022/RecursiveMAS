"""Guided Sequential-Light RecursiveMAS workflow. Stdout is always exactly one JSON object."""

import argparse
import json
import shlex
import sys
from pathlib import Path

from . import bundles, evaluate, hosts, preflight, probe, report, transfer
from .errors import StateError
from .quotes import quote as quotes
from .state import DEFAULT_STATE_PATH, VARIANT, load_state, new_state, save_state, state_lock
from .steps import WORKSTATION_REPO
from .steps import command as step_command
from .steps import get_step, next_actions, refresh
from .variants.sequential_light import STEP_IDS
from .verify import verify

GPU_FLAGS = ("gpu_ssh", "gpu_repo", "gpu_python")
DESCRIPTION = (
    "Guides the Sequential-Light RecursiveMAS pipeline: renders each Step's command for "
    "you to run on the Inference Host or GPU Host, verifies the result, records a Receipt "
    "and unlocks the next Step. Without a GPU Host only preflight and smoke are allowed."
)


class UsageError(ValueError):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise UsageError(message)


def parser():
    p = Parser(prog="python -m mas_guide", description=DESCRIPTION)
    p.add_argument("--state", type=Path, help=f"State file (default {DEFAULT_STATE_PATH}).")
    sub = p.add_subparsers(dest="command", parser_class=Parser)

    def command(name, help):
        c = sub.add_parser(name, help=help)
        c.add_argument("--state", type=Path, default=argparse.SUPPRESS, help="State file.")
        return c

    init = command("init", "Create the guide state; GPU flags all or none (none = Mac-only).")
    init.add_argument("--inference-ssh", required=True, help="SSH host of the Inference Host.")
    init.add_argument("--inference-repo", required=True, help="Absolute repo path there.")
    init.add_argument("--inference-python", required=True, help="Python with mlx there.")
    init.add_argument(
        "--conversion-python", required=True, help="Python with torch+mlx for link conversion."
    )
    init.add_argument("--gpu-ssh", help="SSH host of the GPU Host.")
    init.add_argument("--gpu-repo", help="Absolute repo path on the GPU Host.")
    init.add_argument("--gpu-python", help="Python with the training deps on the GPU Host.")
    init.add_argument("--force", action="store_true", help="Overwrite an existing state.")
    command("status", "Show variant, hosts, per-Step status and settings hash.")
    command("next", "Show the Steps to do next with their rendered commands, or why not.")
    command(
        "preflight",
        "Probe the Workstation, Inference Host and GPU Host over SSH; record preflight.",
    )
    check = command("check", "Verify a Step on its host over SSH and record its Receipt.")
    check.add_argument("step", help="Step id, e.g. inner_planner.")
    command(
        "transfer",
        "Copy the trained links GPU Host -> here -> Inference Host, check every sha256 "
        "against the GPU Receipts and record transfer.",
    )
    priced = command(
        "quote",
        "Information only: estimate GPU rental cost from the SkyPilot catalog for the whole "
        "run, or for one GPU Step (saved for next). Nothing is rented.",
    )
    priced.add_argument("step", nargs="?", help="GPU Step id, e.g. inner_planner (default: all).")
    host_side = sub.add_parser(
        "verify",
        help="(Run on the Step's host) check its artifacts and print a Receipt; reads no state.",
    )
    host_side.add_argument("step", help="Step id, e.g. inner_planner.")
    host_side.add_argument("--root", required=True, type=Path, help="This host's repo checkout.")
    probe_side = sub.add_parser(
        "probe",
        help="(Run on a host) check Python, packages, disk and Hugging Face access for one "
        "environment; reads no state.",
    )
    probe_side.add_argument("--env", required=True, choices=probe.ENVS, help="Environment.")
    probe_side.add_argument("--root", required=True, type=Path, help="This host's repo checkout.")
    bundle = sub.add_parser(
        "bundle", help="(Run on the Inference Host) build a Bundle; reads no state."
    )
    bundle_sub = bundle.add_subparsers(dest="bundle_command", required=True, parser_class=Parser)
    downloads = bundle_sub.add_parser(
        "reference-downloads",
        help="Print the pinned `hf download` commands that fetch the Reference Bundle sources; "
        "you run them, the guide never downloads.",
    )
    downloads.add_argument(
        "--sources", required=True, type=Path, help="Directory to download into."
    )
    ref = bundle_sub.add_parser(
        "reference",
        help="Check the downloaded sources, convert the (math) links and publish a verified "
        "Reference Bundle; run it with the MLX Python.",
    )
    ref.add_argument("--sources", required=True, type=Path, help="The downloads directory.")
    ref.add_argument("--out", required=True, type=Path, help="New bundle directory.")
    ref.add_argument(
        "--conversion-python", required=True, help="Python with torch+mlx for convert-link."
    )
    ref.add_argument(
        "--repo", type=Path, default=WORKSTATION_REPO,
        help="Repo checkout to run recursive_mlx from (default: this guide's checkout).",
    )
    built = bundle_sub.add_parser(
        "trained",
        help="Convert the transferred trained links and publish a verified trained Bundle "
        "that reuses the Reference Bundle's Backbones; run it with the MLX Python.",
    )
    built.add_argument(
        "--reference", required=True, type=Path, help="The Reference Bundle's bundle.json."
    )
    built.add_argument(
        "--links", required=True, type=Path,
        help="The transferred links: <this repo>/guide_runs/trained_links.",
    )
    built.add_argument("--out", required=True, type=Path, help="New bundle directory.")
    built.add_argument(
        "--conversion-python", required=True, help="Python with torch+mlx for convert-link."
    )
    built.add_argument(
        "--repo", type=Path, default=WORKSTATION_REPO,
        help="Repo checkout to run recursive_mlx from (default: this guide's checkout).",
    )
    scored = sub.add_parser(
        "evaluate",
        help="(Run on the Inference Host with the MLX Python) run and score a Bundle on every "
        "Evaluation Set under guide_runs/<step>/; re-running resumes; reads no state.",
    )
    scored.add_argument("step", choices=evaluate.STEPS, help="baseline or evaluation.")
    scored.add_argument("--bundle", required=True, type=Path, help="The Bundle's bundle.json.")
    scored.add_argument(
        "--math500", required=True, type=Path,
        help="Directory of the pinned `hf download` of math500's test.jsonl.",
    )
    scored.add_argument(
        "--root", type=Path, default=WORKSTATION_REPO,
        help="This host's repo checkout (default: this guide's checkout).",
    )
    command(
        "report",
        "Baseline and Evaluation accuracy per Evaluation Set with Wilson 95%% intervals, "
        "from the recorded Receipts; no verdict.",
    )
    return p


def suggestion(command, path):
    if path != DEFAULT_STATE_PATH:
        command += " --state " + shlex.quote(str(path))
    return command


def load(path):
    """Load the state with derived readiness applied (not saved)."""
    state = load_state(path)
    refresh(state)
    return state


def followups(state, path):
    plan = next_actions(state)
    if plan["done"] == plan["total"]:
        return []
    return [suggestion("python -m mas_guide next", path)]


def status(state, path):
    return {
        "state": str(path),
        "variant": state["variant"],
        "hosts": state["hosts"],
        "steps": {step: state["steps"][step]["status"] for step in STEP_IDS},
        "settings_hash": state["settings_hash"],
    }


def init(args, path):
    given = [name for name in GPU_FLAGS if getattr(args, name) is not None]
    if given and len(given) != len(GPU_FLAGS):
        missing = ", ".join("--" + n.replace("_", "-") for n in GPU_FLAGS if n not in given)
        raise UsageError(f"GPU Host flags are all-or-none; missing {missing}")
    gpu = (
        {"ssh": args.gpu_ssh, "repo": args.gpu_repo, "python": args.gpu_python}
        if given
        else None
    )
    hosts = {
        "inference": {
            "ssh": args.inference_ssh,
            "repo": args.inference_repo,
            "python": args.inference_python,
            "conversion_python": args.conversion_python,
        },
        "gpu": gpu,
        "mac_only": gpu is None,
    }
    state = new_state(VARIANT, hosts)
    refresh(state)
    if path.exists() and not args.force:
        raise StateError("state_exists", f"{path} already exists; pass --force to replace it")
    save_state(path, state)
    return {**status(state, path), "next": followups(state, path)}


def next_steps(state, path):
    plan = next_actions(state)
    actions = [
        {
            **action,
            "command": targeting(action["command"], path),
            **quote_note(state, action, path),
            **check_note(action, path),
        }
        for action in plan["actions"]
    ]
    blocked = [
        {**entry, "command": targeting(entry["command"], path)} if "command" in entry else entry
        for entry in plan["blocked"]
    ]
    return {"state": str(path), **plan, "actions": actions, "blocked": blocked}


def check_note(action, path):
    """For a Step run on a host: the `check` that verifies it there and records it after the
    command (Workstation Steps record themselves)."""
    if action["command"]["host"] == "workstation":
        return {}
    return {"check": suggestion(f"python -m mas_guide check {action['step']}", path)}


def targeting(rendered, path):
    """Workstation commands are guide commands: point them at this state file.

    The path is resolved because the command runs from the guide's repo, not from here.
    """
    if rendered["host"] != "workstation" or path == DEFAULT_STATE_PATH:
        return rendered
    argv = [*rendered["argv"], "--state", str(path.resolve())]
    return step_command(rendered["host"], rendered["cwd"], argv, setup=rendered.get("setup"))


def quote_note(state, action, path):
    """For a GPU Step: its saved Quote's summary and, unless that priced an Offer, how to
    quote it (again). Never touches the network."""
    step_id = action["step"]
    if step_id not in quotes.GPU_STEPS:
        return {}
    stored = state["steps"][step_id]["quote"]
    note = {} if stored is None else {"quote": quotes.summary(stored)}
    if stored is not None and stored.get("status") == "ok":
        return note
    why = (
        f"to see what {step_id} would cost on rented GPUs"
        if stored is None
        else f"the saved Quote for {step_id} is {stored.get('status')}; to quote it again"
    )
    return {**note, "quote_hint": {
        "message": f"{why}, run the command shown ({quotes.DISCLAIMER})",
        "command": suggestion(f"python -m mas_guide quote {step_id}", path),
    }}


def quote(step_id, path):
    """Whole-run Quote, or one GPU Step's Quote saved into steps[step].quote."""
    state = load(path)
    if step_id is None:
        return {"state": str(path), "quote": quotes.compute(path), "next": followups(state, path)}
    step = get_step(state, step_id)
    if step_id not in quotes.GPU_STEPS:
        raise StateError("not_a_gpu_step", (
            f"{step_id} runs on the {step.host_role}, not on a GPU Host; quotes cover the GPU "
            f"Steps {', '.join(quotes.GPU_STEPS)}"
        ))
    # Priced outside the lock: a catalog download must not hold up other guide commands.
    result = quotes.compute(path, step_id)
    with state_lock(path):
        state = load_state(path)
        state["steps"][step_id]["quote"] = result
        save_state(path, state)
    refresh(state)
    return {"state": str(path), "quote": result, "next": followups(state, path)}


def overview(path):
    if path.exists():
        state = load(path)
        return {**status(state, path), "next": followups(state, path)}
    return {
        "schema": 1,
        "description": DESCRIPTION,
        "variant": VARIANT,
        "state": str(path),
        "state_exists": False,
        "next": [
            suggestion(
                "python -m mas_guide init --inference-ssh HOST --inference-repo /ABS/REPO "
                "--inference-python PYTHON --conversion-python PYTHON "
                "[--gpu-ssh HOST --gpu-repo /ABS/REPO --gpu-python PYTHON]",
                path,
            ),
            "python -m mas_guide --help",
        ],
    }


def main(argv=None):
    try:
        args = parser().parse_args(argv)
        path = args.state if args.state is not None else DEFAULT_STATE_PATH
        code = 0
        if args.command is None:
            out = overview(path)
        elif args.command == "init":
            with state_lock(path):
                out = init(args, path)
        elif args.command == "next":
            out = next_steps(load(path), path)
        elif args.command == "check":
            with state_lock(path):
                state = load(path)
                out = {"state": str(path), **hosts.check(state, path, args.step)}
            out["next"] = followups(state, path)
        elif args.command == "transfer":
            with state_lock(path):
                state = load(path)
                out = {"state": str(path), **transfer.transfer(state, path)}
            out["next"] = followups(state, path)
        elif args.command == "verify":
            out = verify(args.step, args.root)
        elif args.command == "preflight":
            load(path)  # a missing or invalid state fails before any catalog download
            # Priced before the lock, as in `quote`: a download must not hold up other commands.
            whole_run = preflight.whole_run_quote(path)
            with state_lock(path):
                state = load(path)
                out = {"state": str(path), **preflight.run(state, path, whole_run)}
            rerun = suggestion("python -m mas_guide preflight", path)
            out["next"] = followups(state, path) if out["ok"] else [rerun]
            code = 0 if out["ok"] else 1
        elif args.command == "quote":
            out = quote(args.step, path)
        elif args.command == "probe":
            out = probe.probe(args.env, args.root)
            code = 0 if out["ok"] else 1
        elif args.command == "bundle":
            if args.bundle_command == "reference-downloads":
                out = bundles.reference_downloads(args.sources)
            elif args.bundle_command == "trained":
                out = bundles.trained(
                    args.reference, args.links, args.out, args.conversion_python, repo=args.repo
                )
            else:
                out = bundles.reference(
                    args.sources, args.out, args.conversion_python, repo=args.repo
                )
        elif args.command == "evaluate":
            out = evaluate.evaluate(args.step, args.bundle, args.math500, args.root)
        elif args.command == "report":
            state = load(path)
            out = {"state": str(path), **report.report(state), "next": followups(state, path)}
        else:
            out = status(load(path), path)
        print(json.dumps(out, allow_nan=False))
        return code
    except UsageError as exc:
        print(json.dumps({"error": {"code": "usage", "message": str(exc)}}))
        return 2
    except StateError as exc:
        print(json.dumps({"error": {"code": exc.code, "message": exc.message}}))
        return 1
    except OSError as exc:
        print(json.dumps({"error": {"code": type(exc).__name__, "message": str(exc)}}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
