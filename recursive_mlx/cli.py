"""No heavy imports until an explicit numerical command is selected."""

import argparse
import json
import signal
import sys
from contextlib import ExitStack
from pathlib import Path
from threading import Event, current_thread, main_thread

from recursive_mas.contracts import CACHE_POLICIES, Limits, RunRequest, chat_date
from recursive_mlx.benchmark.report import REAL_SOAK_SECONDS


class UsageError(ValueError):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise UsageError(message)


def parser():
    p = Parser(
        description="Experimental RecursiveMAS MLX inference; local artifacts only."
    )
    sub = p.add_subparsers(dest="command")
    smoke = sub.add_parser("smoke", help="Run tiny random native MLX models, no downloads.")
    smoke.add_argument("--cache", choices=CACHE_POLICIES, default="uncached")
    smoke.add_argument("--compile-selection", action="store_true")
    smoke.add_argument("--prefill-chunk-size", type=int)
    smoke.add_argument("--stream-tokens", action="store_true")
    smoke.add_argument("--rounds", type=int, default=2)
    smoke.add_argument("--timeout-s", type=float, default=30)
    smoke.add_argument("--host-reserve-bytes", type=int, default=4 * 1024**3)
    inspect = sub.add_parser(
        "inspect", help="Verify a local bundle; does not load models."
    )
    inspect.add_argument("bundle", type=Path)
    migration = sub.add_parser("migrate-bundle", help="Verify and copy schema 1 into a new schema 2 bundle.")
    migration.add_argument("source", type=Path)
    migration.add_argument("destination", type=Path)
    migration.add_argument("--timeout-s", type=float, default=120)
    seal = sub.add_parser("seal-bundle", help="Seal a privately prepared schema 2 asset tree.")
    seal.add_argument("--layout", type=Path, required=True)
    seal.add_argument("--output", type=Path, required=True)
    seal.add_argument("--timeout-s", type=float, default=120)
    benchmark = sub.add_parser("benchmark", help="Measure a frozen, bounded local cache comparison.")
    benchmark.add_argument("--protocol", type=Path, required=True)
    benchmark.add_argument("--cold-trial", help="Run one fresh-process trial as index:arm.")
    benchmark.add_argument("--evaluation-plan", type=Path,
                           help="Bind a previously frozen evaluation plan into these receipts before inference.")
    qualify = sub.add_parser("qualify", help="Score existing benchmark receipts without model execution.")
    qualify.add_argument("--protocol", type=Path, required=True)
    qualify.add_argument("--reports", type=Path, required=True)
    qualify.add_argument("--gold", type=Path, required=True)
    qualify.add_argument("--output", type=Path, required=True)
    qualify.add_argument("--evaluation-plan", type=Path, help="Use a previously frozen evaluator and gold binding.")
    freeze = sub.add_parser("freeze-evaluation", help="Bind a scorer and gold to a protocol without loading models.")
    freeze.add_argument("--protocol", type=Path, required=True)
    freeze.add_argument("--gold", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--policy", required=True, choices=("strict-exact-v1", "strict-math-v2"))
    for command in ("train-role", "train-inner", "train-outer"):
        trainer = sub.add_parser(command, help="Train under the owned local worker.")
        trainer.add_argument("--config", type=Path, required=True)
        _work_limits(trainer, seconds=300)
    soak = sub.add_parser("soak", help="Run one bounded resident profile with fresh trial caches.")
    soak.add_argument("--protocol", type=Path, required=True)
    soak.add_argument("--arm", choices=("baseline", "candidate"), default="candidate")
    soak.add_argument("--duration-s", type=float, default=REAL_SOAK_SECONDS)
    soak.add_argument("--trial-limit", type=int, default=10000)
    for campaign, seconds in ((benchmark, 120), (soak, 2700)):
        _work_limits(campaign, seconds=seconds)
        campaign.add_argument("--rounds", type=int, default=1)
        campaign.add_argument("--latent-steps", type=int, default=4)
        campaign.add_argument("--max-tokens", type=int, default=32)
        campaign.add_argument("--max-context", type=int, default=2048)
        campaign.add_argument("--max-samples", type=int, default=1000)
        campaign.add_argument("--allow-unqualified", action="store_true")
    quantize = sub.add_parser("quantize-base", help="Create a local affine4/8 group64 model artifact.")
    quantize.add_argument("--source", type=Path, required=True)
    quantize.add_argument("--bits", type=int, choices=(4, 8), required=True)
    quantize.add_argument("--keep-float", action="append", default=[], metavar="MODULE")
    _work_limits(quantize, seconds=300)
    fuse = sub.add_parser("fuse-role", help="Fuse a verified local role LoRA into a new float or affine artifact.")
    fuse.add_argument("--base", type=Path, required=True)
    fuse.add_argument("--adapter", type=Path, required=True)
    fuse.add_argument("--bits", type=int, choices=(4, 8), help="Requantize explicitly; default preserves float.")
    _work_limits(fuse, seconds=300)
    sub.add_parser("doctor", help="Inspect local admission sensors without loading MLX.")
    sub.add_parser("capabilities", help="List experimental and unavailable capabilities.")
    sub.add_parser("status", help="Inspect the cooperative accelerator lease.")
    convert = sub.add_parser(
        "convert-link", help="Convert a local tensor-only .pt adapter."
    )
    convert.add_argument("source", type=Path)
    convert.add_argument("destination", type=Path)
    convert.add_argument("--kind", choices=["inner", "outer"], required=True)
    convert.add_argument("--in-dim", type=int, required=True)
    convert.add_argument("--out-dim", type=int, required=True)
    convert.add_argument("--memory-budget-bytes", type=int, default=1024**3)
    convert.add_argument("--host-reserve-bytes", type=int, default=4 * 1024**3)
    convert.add_argument("--timeout-s", type=float, default=120)
    run = sub.add_parser(
        "run", help="Bounded greedy math/choice inference for the bundle's collaboration style."
    )
    run.add_argument("--bundle", type=Path, required=True)
    run.add_argument(
        "--input", type=Path, required=True, help="JSON array of id/question objects."
    )
    run.add_argument(
        "--output", type=Path, required=True, help="Private receipt directory."
    )
    run.add_argument("--memory-budget-bytes", type=int, required=True)
    run.add_argument("--cache", choices=CACHE_POLICIES, default="uncached")
    run.add_argument("--compile-selection", action="store_true")
    run.add_argument("--prefill-chunk-size", type=int)
    run.add_argument("--stream-tokens", action="store_true")
    run.add_argument("--batch-size", type=int, default=1)
    run.add_argument("--prefix-bytes", type=int, default=0)
    run.add_argument("--host-reserve-bytes", type=int, default=4 * 1024**3)
    run.add_argument("--cancel-grace-s", type=float, default=5)
    run.add_argument("--rounds", type=int, default=1)
    run.add_argument("--task", choices=("math", "choice"), default="math")
    run.add_argument("--choice-prompt", choices=("standard", "gpqa"), default="standard",
                     help="Sequential choice solver instruction; gpqa matches the reference GPQA prompt.")
    run.add_argument("--latent-steps", type=int, default=4)
    run.add_argument("--max-tokens", type=int, default=32)
    run.add_argument("--max-context", type=int, default=2048)
    run.add_argument("--max-samples", type=int, default=1)
    run.add_argument("--timeout-s", type=float, default=120)
    run.add_argument(
        "--chat-date",
        type=chat_date,
        help='date_string for every chat template, e.g. "26 Jul 2024"; without it today\'s date is '
        "resolved once at run start and recorded in the run identity when a role's template prints it.",
    )
    run.add_argument("--dry-run", action="store_true")
    run.add_argument(
        "--allow-unqualified",
        action="store_true",
        help="Acknowledge real-model quality/peak memory are not yet qualified.",
    )
    return p


def _work_limits(command, *, seconds):
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--memory-budget-bytes", type=int, required=True)
    command.add_argument("--host-reserve-bytes", type=int, default=4 * 1024**3)
    command.add_argument("--timeout-s", type=float, default=seconds)


def main(argv=None):
    try:
        args = parser().parse_args(argv)
        if args.command is None:
            out = {
                "schema": 1,
                "qualification": "experimental",
                "backend": "mlx",
                "styles": ["sequential_light", "sequential_scaled", "mixture", "distillation", "deliberation"],
                "sampling": "greedy",
                "model_quality": "unqualified",
                "training": "experimental",
                "next": [
                    "python -m recursive_mlx --help",
                    "python -m recursive_mlx smoke",
                ],
            }
        elif args.command == "inspect":
            from .bundle import validate_bundle

            data, _, bundle_id = validate_bundle(args.bundle)
            out = {
                "bundle_id": bundle_id,
                "style": data["style"],
                "integrity": "verified",
                "estimated_peak_bytes": data["estimated_peak_bytes"],
                "qualification": "unqualified",
            }
        elif args.command == "doctor":
            from .admission import CapacityError
            from .resources import host_memory

            try:
                out = {"host": host_memory(), "memory_enforcement": "cooperative_not_os_isolation"}
            except CapacityError as exc:
                out = {"host": "unavailable", "reason": str(exc)}
        elif args.command == "capabilities":
            out = {
                "qualified": [],
                "experimental": ["sequential_light", "sequential_scaled", "mixture", "distillation",
                                 "deliberation_fixture_replay", "ordinary_kv", "kv4", "kv8", "batch_inference",
                                 "bounded_text_prefix", "affine4", "affine8", "role_qlora", "role_fusion",
                                 "inner_link_training", "outer_link_training"],
                "unsupported": ["live_tools", "hybrid_batching", "hybrid_quantized_kv"],
                "cpp": "not_compared_no_residual_dispatch_evidence",
            }
        elif args.command == "status":
            from .admission import CapacityError, accelerator_lease

            try:
                with accelerator_lease():
                    out = {"lease": "available"}
            except CapacityError as exc:
                out = {"lease": "unavailable", "reason": str(exc)}
        elif args.command == "qualify":
            from .benchmark.evaluate import evaluate

            out = evaluate(args.protocol, args.reports, args.gold, args.output, evaluation_plan=args.evaluation_plan)
        elif args.command == "freeze-evaluation":
            from .benchmark.evaluate import freeze_evaluation

            out = freeze_evaluation(args.protocol, args.gold, args.output, policy=args.policy)
        else:
            from .controller import run

            if args.command == "smoke":
                request = RunRequest(
                    "smoke", Limits(rounds=args.rounds, latent_steps=2, max_tokens=3,
                                    max_context=64, timeout_s=args.timeout_s),
                    memory_budget_bytes=256 * 1024**2, reserve_bytes=args.host_reserve_bytes,
                    cache=args.cache,
                    compile_selection=args.compile_selection,
                    prefill_chunk_size=args.prefill_chunk_size, stream_tokens=args.stream_tokens,
                )
            elif args.command == "seal-bundle":
                request = RunRequest("seal", Limits(timeout_s=args.timeout_s),
                                     config=str(args.layout), output=str(args.output))
            elif args.command == "migrate-bundle":
                request = RunRequest("migrate", Limits(timeout_s=args.timeout_s),
                                     bundle=str(args.source), output=str(args.destination))
            elif args.command in ("benchmark", "soak"):
                request = RunRequest(
                    args.command, Limits(rounds=args.rounds, latent_steps=args.latent_steps,
                                        max_tokens=args.max_tokens, max_context=args.max_context,
                                        max_samples=args.max_samples, timeout_s=args.timeout_s),
                    config=str(args.protocol), output=str(args.output), benchmark_trial=getattr(args, "cold_trial", None),
                    evaluation_plan=str(args.evaluation_plan) if getattr(args, "evaluation_plan", None) else None,
                    soak_arm=getattr(args, "arm", "candidate"), soak_duration_s=getattr(args, "duration_s", REAL_SOAK_SECONDS),
                    soak_trial_limit=getattr(args, "trial_limit", 10000),
                    memory_budget_bytes=args.memory_budget_bytes, reserve_bytes=args.host_reserve_bytes,
                    allow_unqualified=args.allow_unqualified,
                )
            elif args.command in ("train-role", "train-inner", "train-outer"):
                operation = {"train-role": "role_train", "train-inner": "inner_train",
                             "train-outer": "outer_train"}[args.command]
                request = RunRequest(
                    operation, Limits(max_context=32768, timeout_s=args.timeout_s),
                    config=str(args.config), output=str(args.output),
                    memory_budget_bytes=args.memory_budget_bytes, reserve_bytes=args.host_reserve_bytes,
                )
            elif args.command == "quantize-base":
                request = RunRequest(
                    "quantize", Limits(timeout_s=args.timeout_s), input=str(args.source),
                    output=str(args.output), bits=args.bits,
                    keep_float=args.keep_float,
                    memory_budget_bytes=args.memory_budget_bytes, reserve_bytes=args.host_reserve_bytes,
                )
            elif args.command == "fuse-role":
                request = RunRequest(
                    "fuse", Limits(timeout_s=args.timeout_s), input=str(args.base), adapter=str(args.adapter),
                    output=str(args.output), bits=args.bits, memory_budget_bytes=args.memory_budget_bytes,
                    reserve_bytes=args.host_reserve_bytes,
                )
            elif args.command == "convert-link":
                request = RunRequest(
                    "convert", Limits(timeout_s=args.timeout_s),
                    input=str(args.source), output=str(args.destination), link_kind=args.kind,
                    in_dim=args.in_dim, out_dim=args.out_dim, reserve_bytes=args.host_reserve_bytes,
                    memory_budget_bytes=args.memory_budget_bytes,
                )
            else:
                request = RunRequest(
                    "infer", Limits(rounds=args.rounds, latent_steps=args.latent_steps,
                                    max_tokens=args.max_tokens, max_context=args.max_context,
                                    max_samples=args.max_samples, timeout_s=args.timeout_s),
                    bundle=str(args.bundle), input=str(args.input), output=str(args.output),
                    memory_budget_bytes=args.memory_budget_bytes, reserve_bytes=args.host_reserve_bytes,
                    cancel_grace_s=args.cancel_grace_s, dry_run=args.dry_run,
                    allow_unqualified=args.allow_unqualified, chat_date=args.chat_date,
                    task=args.task, choice_prompt=args.choice_prompt,
                    cache=args.cache,
                    compile_selection=args.compile_selection,
                    prefill_chunk_size=args.prefill_chunk_size, stream_tokens=args.stream_tokens,
                    batch_size=args.batch_size, prefix_bytes=args.prefix_bytes,
                )
            stop = Event()
            with ExitStack() as handlers:
                if current_thread() is main_thread():
                    for signo in (signal.SIGINT, signal.SIGTERM):
                        previous = signal.signal(signo, lambda *_: stop.set())
                        handlers.callback(signal.signal, signo, previous)
                result = run(request, cancellation=stop, on_event=_emit_cli_event)
            operation = {"worker_exit": result.worker_exit, "operation_elapsed_s": result.elapsed_s}
            if result.status != "ok":
                print(json.dumps({"status": result.status, "error": result.error, **operation}))
                return 1
            out = {**result.result, **operation}
            if request.operation in ("benchmark", "soak"):
                from .results import atomic_json

                # The resident worker cannot measure its own exit and reaping.
                # Publish the parent observation separately from the trial/data receipts.
                atomic_json(Path(result.result["output"]) / "operation.json", out)
        print(json.dumps(out, allow_nan=False))
        return 0
    except UsageError as exc:
        print(json.dumps({"error": {"code": "usage", "message": str(exc)}}))
        return 2
    except (
        ValueError,
        OSError,
        RuntimeError,
        ImportError,
        TimeoutError,
        MemoryError,
    ) as exc:
        print(json.dumps({"error": {"code": type(exc).__name__, "message": str(exc)}}))
        return 1


def _emit_cli_event(event):
    print(json.dumps(event), file=sys.stderr, flush=True)


if __name__ == "__main__":
    sys.exit(main())
