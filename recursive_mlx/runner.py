"""Local-manifest execution; no implicit network or model acquisition."""

import datetime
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
from recursive_mas.answers import ANSWER_RETRY_MAX_NEW_TOKENS, needs_answer_retry
from recursive_mas.catalog import FINAL_ROLE, style_topology
from recursive_mas.contracts import AFFINE_KV, Budget, GenerationRun, ResolvedProfile, chat_date, identity
from .results import Receipts, RunLock, atomic_json


def runtime_identity():
    from . import __version__

    local = Path(__file__).parent
    core = local.parent / "recursive_mas"
    source = {
        path.name: sha256(path)
        for path in (local / name for name in ("backend.py", "bundle.py", "engine.py", "links.py", "runner.py",
                                               "resources.py", "prefix_cache.py", "batching.py", "batch_runtime.py",
                                               "mistral.py", "telemetry.py"))
    }
    source.update({
        f"recursive_mas/{name}": sha256(core / name)
        for name in ("answers.py", "artifacts.py", "catalog.py", "contracts.py", "prompts.py")
    })
    source.update({f"styles/{path.name}": sha256(path) for path in sorted((local / "styles").glob("*.py"))})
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


def execute_sample(roles, inner, outer, question, budget, *, style="sequential_light", cache="uncached",
                   chat_date=None, compile_selection=False, chunk_size=None, solver_only=False,
                   emit=lambda _: None, prefix_pool=None, model_ids=None, stream_tokens=False,
                   task="math", frozen_results=None, choice_prompt="standard"):
    from .engine import prompt_embeds, prompt_prefill, run_sequential

    if style in ("sequential_light", "sequential_scaled"):
        if prefix_pool is None:
            build = partial(prompt_embeds, chat_date=chat_date, choice_prompt=choice_prompt)
        else:
            prompt_id = identity({"prompt": "native-v1", "date": chat_date, "choice_prompt": choice_prompt})

            def build(backend, role, text, incoming):
                return prompt_prefill(backend, role, text, incoming, date=chat_date, pool=prefix_pool,
                                      model_identity=model_ids[role], prompt_identity=prompt_id,
                                      choice_prompt=choice_prompt)

        return run_sequential(roles, inner, outer, question, budget, emit=emit, build_prompt=build,
                              cache=cache, compile_selection=compile_selection, chunk_size=chunk_size,
                              solver_only=solver_only, stream_tokens=stream_tokens, chat_date=chat_date,
                              task=task)
    if prefix_pool is not None or solver_only or stream_tokens or choice_prompt != "standard":
        raise ValueError("prefix reuse, solver-only control, token streaming and the GPQA choice prompt "
                         "require sequential inference")
    import time

    from .styles import native_numerics
    from .styles.deliberation import FrozenToolResult, run_deliberation
    from .styles.distillation import run_distillation
    from .styles.mixture import run_mixture

    started = time.monotonic()
    stages = []

    def observe(stage, counts):
        event = {"type": "stage_completed", "role": stage.role, "round": stage.round,
                 "phase": stage.phase, **counts}
        stages.append(event)
        emit(event)

    numerical = native_numerics(roles, inner, outer, cache=cache, chunk_size=chunk_size,
                                chat_date=chat_date, observe=observe, compile_selection=compile_selection)
    if style == "deliberation":
        fixtures = None if frozen_results is None else tuple(FrozenToolResult(**row) for row in frozen_results)
        decoded = run_deliberation(question, budget, numerics=numerical, mas_task=task, frozen_results=fixtures)
    else:
        executor = {"mixture": run_mixture, "distillation": run_distillation}[style]
        decoded = executor(question, budget, numerics=numerical, mas_task=task)
    text, retry_tokens = decoded.text, []
    retry = needs_answer_retry(text, task)
    if retry:
        from .engine import _answer_retry, _compiled_select_token, _eos_token_id, _select_token

        final = FINAL_ROLE[style]
        backend = roles[final]
        kv_bits = AFFINE_KV.get(cache)
        t, consumption = time.monotonic(), {}
        text, retry_tokens = _answer_retry(
            backend, text, _eos_token_id(backend.tokenizer), budget, task=task,
            cached=kv_bits is not None or cache in ("decode", "ordinary"), chunk_size=chunk_size,
            observe=consumption.update, select_token=_compiled_select_token if compile_selection else _select_token,
            kv_bits=kv_bits,
        )
        budget.check()
        event = {"type": "stage_completed", "role": f"{final}_answer_retry", "round": budget.limits.rounds,
                 "phase": "decode", "output_tokens": len(retry_tokens),
                 "elapsed_s": time.monotonic() - t, **consumption}
        stages.append(event)
        emit(event)
    return {"backend": "mlx", "style": style, "cache_policy": cache, "prefill_chunk_size": chunk_size,
            "compiled_selection": compile_selection, "solver_only": False, "rounds": budget.limits.rounds,
            "token_ids": list(decoded.token_ids), "text": text, "answer_retry": retry,
            "retry_token_ids": retry_tokens, "stages": stages, "elapsed_s": time.monotonic() - started}


_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _today():
    """Today's date in the Llama-3.x date_string form, resolved once so every prompt in a run agrees."""
    today = datetime.date.today()
    return f"{today.day:02d} {_MONTHS[today.month - 1]} {today.year}"


def run(args, limits, *, budget=None, on_event=None):
    preflight_budget = budget or Budget(limits)
    preflight_budget.check()
    date = chat_date(args.chat_date) if args.chat_date is not None else _today()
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
    style = data["style"]
    batch_size = getattr(args, "batch_size", 1)
    prefix_bytes = getattr(args, "prefix_bytes", 0)
    task = getattr(args, "task", "math")
    choice_prompt = getattr(args, "choice_prompt", "standard")
    if choice_prompt != "standard" and (task != "choice" or style not in ("sequential_light", "sequential_scaled")):
        raise ValueError("the GPQA choice prompt applies only to the sequential choice task")
    chunk_size = getattr(args, "prefill_chunk_size", None)
    if style not in ("sequential_light", "sequential_scaled") and (
        batch_size != 1 or prefix_bytes or getattr(args, "stream_tokens", False)
    ):
        raise ValueError("requested advanced profile is only available for sequential styles")
    samples = read_samples(input_path, preflight_budget)
    if any(("frozen_tools" in row) != (style == "deliberation") for row in samples):
        raise ValueError("deliberation requires explicit frozen tool results; other styles do not accept them")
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
        "style": style,
        "task": task,
        "choice_prompt": choice_prompt,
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
    from .backend import renders_chat_date

    recorded_date = date if args.chat_date is not None or any(
        renders_chat_date(root / row["model"]) for row in data["roles"].values()) else None
    cache = getattr(args, "cache", "uncached")
    from .resources import inference_floor

    from .admission import CapacityError

    if inference_floor(root, data, limits, cache, chunk_size=chunk_size,
                       batch_size=batch_size, prefix_bytes=prefix_bytes) > args.memory_budget_bytes:
        raise CapacityError("weights, workspace and allocated KV exceed the inference budget")
    profile = ResolvedProfile(
        bundle_id, identity(runtime), identity({"template": "native-v1", "date": recorded_date, "choice_prompt": choice_prompt}),
        style=style, task=task, cache=cache, prefill_chunk_size=chunk_size,
        batch_size=batch_size, prefix_bytes=prefix_bytes,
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
        "chat_date": recorded_date,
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
        from .prefix_cache import PrefixSnapshotPool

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
            pool = PrefixSnapshotPool(prefix_bytes) if prefix_bytes else None
            model_ids = {role: model["effective_model"] for role, model in data["roles"].items()} if pool else None
            def emit_sample(row, event):
                check_memory()
                event = {"schema": 1, "sample_id": row["id"], **event}
                if on_event is not None:
                    on_event(event)
                else:
                    print(json.dumps(event), file=sys.stderr)

            def commit_sample(row, result):
                result["model_quality"] = "unqualified"
                budget.check()
                receipts.put(row["id"], result)
                if on_event is not None:
                    on_event({"type": "sample_committed", "sample_id": row["id"]})

            if batch_size > 1:
                from .batch_runtime import run_batch

                waiting = {row["id"] for row in pending}
                for start in range(0, len(samples), batch_size):
                    batch = samples[start:start + batch_size]
                    if waiting.isdisjoint(row["id"] for row in batch):
                        continue
                    results = run_batch(
                        roles, inner, outer, [row["question"] for row in batch], budget,
                        chat_date=date, chunk_size=chunk_size, task=task, choice_prompt=choice_prompt,
                        emit=lambda lane, event: (emit_sample(batch[lane], event) if batch[lane]["id"] in waiting
                                                  else check_memory()),
                    )
                    for row, result in zip(batch, results, strict=True):
                        if row["id"] in waiting:
                            commit_sample(row, result)
            else:
                for row in pending:
                    result = execute_sample(
                        roles, inner, outer, row["question"], budget, emit=partial(emit_sample, row),
                        style=style, chat_date=date, cache=cache,
                        compile_selection=getattr(args, "compile_selection", False), chunk_size=chunk_size,
                        stream_tokens=getattr(args, "stream_tokens", False),
                        task=task, choice_prompt=choice_prompt,
                        prefix_pool=pool, model_ids=model_ids, frozen_results=row.get("frozen_tools"),
                    )
                    commit_sample(row, result)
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
    role_names, edges = style_topology(data["style"])

    def check():
        budget.check()
        if mx.get_peak_memory() > memory_budget_bytes:
            raise MemoryError("bundle loading exceeds memory budget")

    for role in role_names:
        check()
        row = data["roles"][role]
        roles[role] = load_backend(
            root / row["model"], adapter_path=root / row["adapter"] if "adapter" in row else None,
            adapter_base_sha256=row.get("adapter_base_sha256"), role=role, budget=budget,
        )
        inner[role] = load_link(root / row["inner"], roles[role].width)
        mx.eval(inner[role].parameters())
    for edge, (src, dst) in edges.items():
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
            not isinstance(row, dict) or not {"id", "question"} <= set(row) <= {"id", "question", "frozen_tools"}
            or not isinstance(row["id"], str) or not 1 <= len(row["id"]) <= 256
            or not isinstance(row["question"], str) or not 1 <= len(row["question"]) <= 100000
            or row["id"] in ids
        ):
            raise ValueError("input requires unique string id and bounded nonempty question")
        ids.add(row["id"])
        if "frozen_tools" in row:
            tools = row["frozen_tools"]
            if not isinstance(tools, list) or len(tools) > 5 or any(
                not isinstance(x, dict) or set(x) != {"name", "request", "result"}
                or x["name"] not in ("search", "python")
                or any(type(x[key]) is not str or not 1 <= len(x[key]) <= 8192 for key in ("request", "result"))
                for x in tools
            ):
                raise ValueError("frozen_tools requires at most five bounded inert fixture records")
    return samples
