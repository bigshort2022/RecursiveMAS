"""Local-manifest execution; no implicit network or model acquisition."""

import importlib.metadata
import json
import os
import signal
import sys
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
from pathlib import Path
from .bundle import sha256, validate_bundle
from recursive_mas.answers import ANSWER_RETRY_MAX_NEW_TOKENS
from recursive_mas.catalog import SEQUENTIAL_EDGES as EDGES, SEQUENTIAL_ROLES as ROLES
from recursive_mas.contracts import Budget, GenerationRun, ResolvedProfile, chat_date, identity
from .results import Receipts, RunLock, atomic_json


def runtime_identity():
    from . import __version__

    local = Path(__file__).parent
    core = local.parent / "recursive_mas"
    source = {
        path.name: sha256(path)
        for path in (local / name for name in ("backend.py", "bundle.py", "engine.py", "links.py", "runner.py"))
    }
    source.update({
        f"recursive_mas/{name}": sha256(core / name)
        for name in ("answers.py", "artifacts.py", "catalog.py", "prompts.py")
    })
    for name in ("artifacts.py", "config.py"):
        source[f"training/{name}"] = sha256(local / "training" / name)
    versions = {}
    for name in ("mlx", "mlx-lm", "transformers", "tokenizers", "safetensors"):
        versions[name] = importlib.metadata.version(name)
    return {
        "port_version": __version__,
        "source": source,
        "dependencies": versions,
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "default"),
    }


def run(args, limits, *, budget=None, on_event=None):
    preflight_budget = budget or Budget(limits)
    preflight_budget.check()
    if args.chat_date is not None:
        chat_date(args.chat_date)
    data, root, bundle_id = validate_bundle(args.bundle, schema=2)
    if data["link_origin"] == "training_seed":
        raise ValueError("training-seed bundles cannot generate until trained links are assembled")
    preflight_budget.check()
    if (
        type(args.memory_budget_bytes) is not int
        or args.memory_budget_bytes < data["estimated_peak_bytes"]
    ):
        raise ValueError("declared bundle peak exceeds supplied memory budget")
    input_path = Path(args.input)
    samples = read_samples(input_path, preflight_budget)
    # Never put output inside verified model artifacts or overwrite the input/bundle.
    output_path = Path(args.output)
    if output_path.is_symlink():
        raise ValueError("result directory cannot be a symlink")
    output = output_path.resolve()
    if output == root or output.is_relative_to(root):
        raise ValueError("results must be outside the immutable bundle")
    if input_path.resolve().is_relative_to(output):
        raise ValueError("input must be outside the result directory")
    planned = {
        "status": "planned",
        "bundle_id": bundle_id,
        "samples": len(samples),
        "limits": asdict(limits),
        "estimated_peak_bytes": data["estimated_peak_bytes"],
        "memory_budget_bytes": args.memory_budget_bytes,
        "memory_enforcement": "cooperative_not_os_isolation",
        "model_quality": "unqualified",
        "chat_date": args.chat_date,
    }
    if args.dry_run:
        return planned
    if not args.allow_unqualified:
        raise ValueError(
            "real-model backend is experimental; use --allow-unqualified after review"
        )
    if os.environ.get("MLX_ENABLE_TF32") != "0":
        raise ValueError(
            "set MLX_ENABLE_TF32=0 before starting Python for the reference profile"
        )
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    runtime = runtime_identity()
    cache = getattr(args, "cache", "uncached")
    from .resources import inference_floor

    from .admission import CapacityError

    if inference_floor(root, data, limits, cache) > args.memory_budget_bytes:
        raise CapacityError("weights, workspace and allocated KV exceed the inference budget")
    profile = ResolvedProfile(
        bundle_id, identity(runtime), identity({"template": "native-v1", "date": args.chat_date}),
        cache=cache,
        prefill_chunk_size=getattr(args, "prefill_chunk_size", None),
        decoder_policy=("greedy-eos-answer-retry-v1-compiled-selection"
                        if getattr(args, "compile_selection", False) else "greedy-eos-answer-retry-v1"),
    )
    resolved = GenerationRun(
        profile, identity(samples), limits, replicate=getattr(args, "replicate", "default"),
        memory_budget_bytes=args.memory_budget_bytes, reserve_bytes=getattr(args, "reserve_bytes", 0),
    )
    run_id = {
        "schema": 2,
        "generation_profile_id": profile.id,
        "generation_run_id": resolved.id,
        "cache_policy": cache,
        "bundle_id": bundle_id,
        "input_hash": resolved.input_hash,
        "limits": asdict(limits),
        "runtime": runtime,
        "generation": "greedy",
        # Engine mirrors the reference: stop on tokenizer.eos_token_id only, --ans retry.
        "eos": "tokenizer_eos_token_id",
        "answer_retry_max_new_tokens": ANSWER_RETRY_MAX_NEW_TOKENS,
        "enable_thinking": False,
        # None: templates that read date_string (Llama-3.x) print today's date.
        "chat_date": args.chat_date,
    }
    with RunLock(output):
        receipts = Receipts(output, run_id)
        pending = [row for row in samples if receipts.get(row["id"]) is None]
        resumed = len(samples) - len(pending)
        if not pending:
            report = {
                "status": "completed",
                "completed": len(samples),
                "resumed": resumed,
                "run_hash": receipts.run_hash,
                "model_quality": "unqualified",
                "memory_enforcement": "cooperative_not_os_isolation",
            }
            # Receipts are authoritative even if the prior process died before its summary.
            atomic_json(output / "summary.json", report)
            return report
        import mlx.core as mx
        from .engine import prompt_embeds, run_sequential

        cancelled = [False]
        # Register restoration immediately after each successful state change, including setup.
        with ExitStack() as cleanup:
            if budget is None:
                for s in (signal.SIGINT, signal.SIGTERM):
                    handler = signal.signal(s, lambda *_: cancelled.__setitem__(0, True))
                    cleanup.callback(signal.signal, s, handler)
                budget = Budget(limits, cancelled=lambda: cancelled[0], deadline=preflight_budget.deadline)
            # Allocator limits are cooperative, not hard OS memory isolation.
            old_limit = mx.set_memory_limit(args.memory_budget_bytes)
            cleanup.callback(mx.set_memory_limit, old_limit)
            old_cache = mx.set_cache_limit(0)
            cleanup.callback(mx.set_cache_limit, old_cache)
            cleanup.callback(mx.clear_cache)

            def check_memory():
                budget.check()
                if mx.get_active_memory() > args.memory_budget_bytes:
                    raise MemoryError("observed MLX active bytes exceed budget")

            roles, inner, outer = load_roles(root, data, budget, args.memory_budget_bytes)
            for owned in (roles, inner, outer):
                cleanup.callback(owned.clear)
            check_memory()
            for row in pending:

                def emit(event):
                    check_memory()
                    event = {"schema": 1, "sample_id": row["id"], **event}
                    if on_event is not None:
                        on_event(event)
                    else:
                        print(json.dumps(event), file=sys.stderr)

                result = run_sequential(
                    roles, inner, outer, row["question"], budget, emit=emit,
                    build_prompt=partial(prompt_embeds, chat_date=args.chat_date),
                    cache=getattr(args, "cache", "uncached"),
                    compile_selection=getattr(args, "compile_selection", False),
                    chunk_size=getattr(args, "prefill_chunk_size", None),
                    stream_tokens=getattr(args, "stream_tokens", False),
                )
                result["model_quality"] = "unqualified"
                budget.check()
                receipts.put(row["id"], result)
                if on_event is not None:
                    on_event({"type": "sample_committed", "sample_id": row["id"]})
            budget.check()
            report = {
                "status": "completed",
                "completed": len(samples),
                "resumed": resumed,
                "run_hash": receipts.run_hash,
                "model_quality": "unqualified",
                "peak_mlx_bytes": mx.get_peak_memory(),
                "memory_enforcement": "cooperative_not_os_isolation",
            }
            atomic_json(output / "summary.json", report)
            return report


def load_roles(root, data, budget, memory_budget_bytes):
    import mlx.core as mx
    from .backend import load_backend
    from .links import load_link

    roles, inner, outer = {}, {}, {}

    def check():
        budget.check()
        if mx.get_peak_memory() > memory_budget_bytes:
            raise MemoryError("bundle loading exceeds memory budget")

    for role in ROLES:
        check()
        row = data["roles"][role]
        roles[role] = load_backend(
            root / row["model"], adapter_path=root / row["adapter"] if "adapter" in row else None,
            adapter_base_sha256=row.get("adapter_base_sha256"), role=role, budget=budget,
        )
        inner[role] = load_link(root / row["inner"], roles[role].width)
        mx.eval(inner[role].parameters())
    for edge, (src, dst) in EDGES.items():
        check()
        outer[edge] = load_link(root / data["outer"][edge], roles[src].width, roles[dst].width)
        mx.eval(outer[edge].parameters())
    check()
    return roles, inner, outer


def read_samples(source, budget):
    path = Path(source)
    if not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("input manifest must be a regular file within the 8 MiB limit")
    samples = json.loads(path.read_text(encoding="utf-8"))
    budget.check()
    if not isinstance(samples, list) or not 1 <= len(samples) <= budget.limits.max_samples:
        raise ValueError("input sample count must be within explicit max_samples")
    ids = set()
    for row in samples:
        if (
            not isinstance(row, dict) or set(row) != {"id", "question"}
            or not isinstance(row["id"], str) or not 1 <= len(row["id"]) <= 256
            or not isinstance(row["question"], str) or not 1 <= len(row["question"]) <= 100000
            or row["id"] in ids
        ):
            raise ValueError("input requires unique string id and bounded nonempty question")
        ids.add(row["id"])
    return samples
