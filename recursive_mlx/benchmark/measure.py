"""Measure finite resident trials and separately reaped cold arm operations."""

import json
import platform
import resource
import time
from dataclasses import asdict
from pathlib import Path

from recursive_mas.answers import ANSWER_RETRY_MAX_NEW_TOKENS
from recursive_mas.contracts import AFFINE_KV, GenerationRun, ResolvedProfile, identity
from recursive_mas.catalog import FINAL_ROLE, style_topology
from recursive_mlx import resources
from recursive_mlx.admission import CapacityError
from recursive_mlx.bundle import sha256
from recursive_mlx.results import Receipts, RunLock, atomic_json
from recursive_mlx.runner import execute_sample, load_roles, read_samples, runtime_identity
from recursive_mlx.telemetry import Trace

from . import protocol as protocol_module
from .protocol import describe_comparison, load_bundles, load_protocol, planned_ids


def _residency(protocol, bundles, names):
    floors = {}
    for name in names:
        arm = protocol.arms[name]
        data, root = bundles[arm.bundle_id]
        if data["estimated_peak_bytes"] > protocol.memory_budget_bytes:
            raise ValueError("benchmark exceeds the declared model budget")
        floor = resources.inference_floor(root, data, protocol.limits, arm.cache, chunk_size=arm.chunk_size)
        key = arm.bundle_id if arm.backend == "mlx" else f"{arm.bundle_id}:{arm.backend}"
        floors[key] = max(floors.get(key, 0), floor)
    total = sum(floors.values())
    if total > protocol.memory_budget_bytes:
        raise CapacityError("resident bundles, workspace and allocated KV exceed the benchmark budget")
    return {"resident_bundle_count": len(floors), "bundle_floors_bytes": floors,
            "admitted_floor_bytes": total, "allocator_cache_limit_bytes": 0}


def _run_identity(protocol, phase, names, runtime, host=None, evaluation_plan_id=None):
    result = {
        "schema": 2 if protocol.schema == 1 else 3,
        "protocol_id": protocol.id, "phase": phase, "limits": asdict(protocol.limits),
        "memory_budget_bytes": protocol.memory_budget_bytes, "reserve_bytes": protocol.reserve_bytes,
        "runtime": runtime,
    }
    if protocol.schema == 1:
        result["bundle_id"] = protocol.bundle_id
    else:
        result.update(arms={name: protocol.arms[name].id for name in names}, host=host)
    if evaluation_plan_id is not None:
        result["evaluation_plan_id"] = evaluation_plan_id
    return result


def _generation_id(protocol, trial, sample, runtime_hash, *, limits=None):
    arm = protocol.arms[trial.arm]
    semantics = {}
    if protocol.schema == 2:
        mode = "single-solver" if arm.solver_only else "recursive"
        selection = "compiled" if arm.compile_selection else "eager"
        semantics = {"decoder_policy": f"greedy-eos-answer-retry-v1:{mode}:{selection}:{arm.backend}",
                     "prefill_chunk_size": arm.chunk_size}
    profile = ResolvedProfile(
        arm.bundle_id, runtime_hash, identity({"template": "native-v1", "date": protocol.date, "choice_prompt": protocol.choice_prompt}),
        task=protocol.task, cache=trial.cache, style=protocol.style, **semantics,
    )
    return GenerationRun(profile, identity([sample]), limits or protocol.limits, replicate=trial.id,
                         memory_budget_bytes=protocol.memory_budget_bytes, reserve_bytes=protocol.reserve_bytes).id


def _arm_result(protocol, trial, result):
    arm = protocol.arms[trial.arm]
    limits = protocol.limits
    stages = result.get("stages")
    if type(stages) is not list or not all(isinstance(s, dict) for s in stages):
        raise ValueError("benchmark requires structured stage results")
    retry_role = f"{FINAL_ROLE[protocol.style]}_answer_retry"
    rounds = 0 if arm.solver_only else limits.rounds
    if protocol.style in ("sequential_light", "sequential_scaled"):
        expected_stages = []
        if not arm.solver_only:
            for index in range(1, limits.rounds + 1):
                expected_stages.extend((("planner", index), ("critic", index)))
                if index < limits.rounds:
                    expected_stages.append(("solver_feedback", index))
        expected_stages.append(("solver", rounds))
    else:
        roles, _ = style_topology(protocol.style)
        final = FINAL_ROLE[protocol.style]
        expected_stages = []
        for index in range(1, limits.rounds + 1):
            expected_stages.extend((role, index) for role in roles[:-1])
            if protocol.style == "mixture":
                expected_stages.append((final, index))
            if index < limits.rounds:
                expected_stages.append((final, index))
        if protocol.style != "mixture":
            # Replay starts a fresh decode chunk after a frozen result or an open tool tag; each consumes a token.
            decode_chunks = sum(s.get("phase") == "decode" and s.get("role") != retry_role
                                for s in result.get("stages", ()))
            if not 1 <= decode_chunks <= (limits.max_tokens if protocol.style == "deliberation" else 1):
                raise ValueError("benchmark has an invalid number of style decode stages")
            expected_stages.extend([(final, limits.rounds)] * decode_chunks)
        if result.get("style") != protocol.style:
            raise ValueError("benchmark did not execute the frozen collaboration style")
    if result.get("answer_retry") is True:
        expected_stages.append((retry_role, rounds))
    tokens, retry_tokens = result.get("token_ids"), result.get("retry_token_ids")
    backend = "mlx" if arm.backend == "mlx" else "torch"
    if (result.get("backend") != backend or result.get("cache_policy") != arm.cache
            or result.get("compiled_selection") is not arm.compile_selection
            or "prefill_chunk_size" not in result or result["prefill_chunk_size"] != arm.chunk_size
            or result.get("solver_only") is not arm.solver_only or result.get("rounds") != rounds
            or type(result.get("answer_retry")) is not bool
            or (backend == "torch" and result.get("device") != arm.backend.removeprefix("torch-"))
            or [(s.get("role"), s.get("round")) for s in stages] != expected_stages
            or type(tokens) is not list or not 1 <= len(tokens) <= limits.max_tokens
            or type(retry_tokens) is not list or len(retry_tokens) > ANSWER_RETRY_MAX_NEW_TOKENS
            or bool(retry_tokens) != result["answer_retry"]
            or any(type(t) is not int or t < 0 for group in (tokens, retry_tokens) for t in group)
            or not isinstance(result.get("text"), str)):
        raise ValueError("benchmark result does not match its executed arm")
    kv_bits = AFFINE_KV.get(arm.cache)
    for stage in stages:
        latent = stage.get("phase") != "decode" if "phase" in stage else stage["role"] not in ("solver", retry_role)
        cached = kv_bits is not None or arm.cache in ("ordinary", "latent" if latent else "decode")
        consumed, positions, allocated, chunks = (stage.get(k) for k in (
            "consumed_positions", "decoder_positions", "cache_bytes", "prefill_chunks",
        ))
        count = stage.get("output_tokens", 0)
        if not latent and (not 1 <= count <= (ANSWER_RETRY_MAX_NEW_TOKENS if stage["role"] == retry_role
                                              else limits.max_tokens)):
            raise ValueError("benchmark decode stage did not record bounded output tokens")
        effective_chunk = arm.chunk_size or (128 if kv_bits is not None else limits.max_context)
        if (any(type(n) is not int for n in (consumed, positions, allocated, chunks))
                or not 0 < consumed <= limits.max_context or stage.get("prefix_hit") is not False
                or (cached and (allocated <= 0 or positions != consumed or not 1 <= chunks <= consumed))
                or (not cached and (allocated != 0 or positions < consumed or chunks != 0))
                or (latent and stage.get("latent_steps") != limits.latent_steps)):
            raise ValueError("benchmark stage work does not match its executed arm")
        if "kv_bits" not in stage or stage["kv_bits"] != kv_bits:
            raise ValueError("benchmark stage KV precision differs from its executed arm")
        # No append after the final latent/token. Uncached stages evaluate every growing prefix.
        iterations = limits.latent_steps if latent else count
        prefill = consumed - (iterations - 1)
        if (prefill <= 0 or (cached and chunks != (prefill + effective_chunk - 1) // effective_chunk)
                or (not cached and positions != iterations * prefill + iterations * (iterations - 1) // 2)):
            raise ValueError("benchmark prefill work differs from its executed arm")
    final_stage = FINAL_ROLE[protocol.style]
    final_tokens = sum(s.get("output_tokens", 0) for s in stages
                       if s["role"] == final_stage and s["round"] == rounds)
    if final_tokens != len(tokens) or sum(s.get("output_tokens", 0) for s in stages
                                         if s["role"] == retry_role) != len(retry_tokens):
        raise ValueError("benchmark emitted tokens differ from stage accounting")


def _work(result, *, legacy=False):
    stages = result["stages"]
    final_tokens = len(result["token_ids"]) + len(result["retry_token_ids"])
    work = {
        "decoder_positions": sum(s["decoder_positions"] for s in stages),
        "peak_stage_cache_bytes": max(s["cache_bytes"] for s in stages),
    }
    if legacy:
        work["output_tokens"] = final_tokens
    else:
        # The reported answer need not include earlier decoded chunks or rounds.
        work.update(final_output_tokens=final_tokens,
                    completed_output_tokens=sum(s.get("output_tokens", 0) for s in stages))
    return work


def measure(request, budget, emit):
    started = time.monotonic()
    protocol = load_protocol(request.config)
    if (protocol.limits, protocol.memory_budget_bytes, protocol.reserve_bytes) != (
        request.limits, request.memory_budget_bytes, request.reserve_bytes,
    ):
        raise ValueError("execution limits must match the frozen protocol")
    phase = request.benchmark_trial or "warm"
    schedule = protocol.schedule(request.benchmark_trial)
    if not request.allow_unqualified:
        raise ValueError("benchmark candidate execution requires --allow-unqualified")
    samples = {row["id"]: row for row in read_samples(protocol.input, budget)}
    if any(("frozen_tools" in row) != (protocol.style == "deliberation") for row in samples.values()):
        raise ValueError("deliberation benchmark requires explicit frozen tool results")
    required = planned_ids(protocol) if protocol.schema == 2 else {t.sample_id for t in schedule}
    if not required <= samples.keys():
        raise ValueError("a planned benchmark ID is absent from the frozen input")
    plan_id = None
    if request.evaluation_plan is not None:
        if protocol.schema != 2:
            raise ValueError("a prospective evaluation plan requires a schema 2 benchmark")
        from .evaluate import frozen_plan

        plan_id = identity(frozen_plan(protocol, request.evaluation_plan))
    names = tuple(protocol.arms) if phase == "warm" or protocol.schema == 1 else (schedule[0].arm,)
    bundles = load_bundles(protocol, names, check=budget.check)
    residency = _residency(protocol, bundles, names)
    comparison = describe_comparison(protocol, bundles) if protocol.schema == 2 and phase == "warm" else None
    output_path = Path(request.output)
    output = output_path.resolve()
    if (output_path.is_symlink()
            or any(output.is_relative_to(arm.bundle.parent) for arm in protocol.arms.values())
            or protocol.input.is_relative_to(output) or Path(request.config).resolve().is_relative_to(output)):
        raise ValueError("benchmark results must be separate from immutable inputs")
    host = None
    if protocol.schema == 2:
        host = {"machine": platform.machine(), "os": platform.platform(),
                "local_host_sha256": identity(platform.node())}
    runtime = runtime_identity()
    if protocol.schema == 2:
        runtime["benchmark"] = {Path(path).name: sha256(path) for path in (
            __file__, protocol_module.__file__, resources.__file__,
        )}
        if protocol.comparison == "pytorch":
            from .reference import reference_runtime

            runtime["pytorch_reference"] = reference_runtime(device=protocol.arms["baseline"].backend.removeprefix("torch-"))
    identity_row = _run_identity(protocol, phase, names, runtime, host, plan_id)
    if protocol.schema == 1:
        identity_row["limits"] = asdict(budget.limits)
    lock = RunLock(output)
    # Never accept an existing benchmark output root. Replays always need new trial storage.
    output.mkdir(mode=0o700)
    with lock:
        receipts = Receipts(output, identity_row)
        before_load = time.monotonic()
        import mlx.core as mx

        mx.set_memory_limit(request.memory_budget_bytes)
        mx.set_cache_limit(0)
        resident = {}
        for name in names:
            arm = protocol.arms[name]
            key = (arm.bundle_id, arm.backend)
            if key in resident:
                continue
            data, root = bundles[arm.bundle_id]
            if arm.backend == "mlx":
                resident[key] = load_roles(root, data, budget, request.memory_budget_bytes)
            else:
                from .reference import load_reference

                resident[key] = load_reference(root, data, budget, device=arm.backend.removeprefix("torch-"),
                                               memory_budget_bytes=request.memory_budget_bytes)
        if protocol.schema == 2:
            mx.synchronize()
        loaded = time.monotonic()
        runtime_hash = identity(identity_row["runtime"])
        observations = []
        torch_mps = None
        mps_allocated = mps_reserved = 0
        if any(protocol.arms[name].backend == "torch-mps" for name in names):
            import torch as torch_mps

            from .reference import mps_memory
        for trial in schedule:
            begin = time.monotonic()
            budget.check()
            sample = samples[trial.sample_id]
            arm = protocol.arms[trial.arm]
            generation_id = _generation_id(
                protocol, trial, sample, runtime_hash, limits=budget.limits if protocol.schema == 1 else None,
            )
            loaded_arm = resident[arm.bundle_id, arm.backend]
            if arm.backend == "mlx":
                if protocol.schema == 2:
                    budget.trace = Trace()
                result = execute_sample(
                    *loaded_arm, sample["question"], budget, style=protocol.style,
                    chat_date=protocol.date, cache=arm.cache, compile_selection=arm.compile_selection,
                    chunk_size=arm.chunk_size, solver_only=arm.solver_only, task=protocol.task,
                    choice_prompt=protocol.choice_prompt, frozen_results=sample.get("frozen_tools"),
                )
                if protocol.schema == 2:
                    result["dispatch"] = budget.trace.report()
                    del budget.trace
            else:
                result = loaded_arm(sample["question"], budget, chat_date=protocol.date, task=protocol.task,
                                    choice_prompt=protocol.choice_prompt)
            if protocol.schema == 2:
                mx.synchronize()
                _arm_result(protocol, trial, result)
                result.update(arm_id=arm.id, bundle_id=arm.bundle_id)
            else:
                # Preserve the v1 result contract even as the worker gains v2 modes.
                for key in ("prefill_chunk_size", "solver_only"):
                    result.pop(key, None)
                for stage in result["stages"]:
                    for key in ("prefix_hit", "kv_bits", "prefill_chunks"):
                        stage.pop(key, None)
            end_compute = time.monotonic()
            budget.check()
            if torch_mps is not None:
                allocated, reserved = mps_memory(torch_mps, mx)
                mps_allocated, mps_reserved = max(mps_allocated, allocated), max(mps_reserved, reserved)
            if mx.get_peak_memory() + mps_reserved > request.memory_budget_bytes:
                raise MemoryError("benchmark peak exceeds the declared budget")
            receipts.put(trial.id, {**result, "generation_run_id": generation_id})
            durable = time.monotonic()
            observation = {
                **asdict(trial), "generation_run_id": generation_id,
                "resident_seconds": durable - begin, "compute_seconds": end_compute - begin,
                "commit_seconds": durable - end_compute, **_work(result, legacy=protocol.schema == 1),
            }
            if protocol.schema == 2:
                observation.update(arm_id=arm.id, bundle_id=arm.bundle_id)
            observations.append(observation)
            emit({"type": "sample_committed", "trial_id": trial.id, "sample_id": trial.sample_id})
        report = {
            "schema": protocol.schema, "protocol_id": protocol.id, "synthetic": protocol.synthetic,
            "phase": phase, "run_hash": receipts.run_hash, "trials": observations,
            "verify_seconds": before_load - started, "load_seconds": loaded - before_load,
            "peak_mlx_bytes": mx.get_peak_memory(),
            "active_mlx_bytes": mx.get_active_memory(), "allocator_cache_bytes": mx.get_cache_memory(),
            "timing_boundary": "synchronized_wall_not_gpu_only",
            "energy": "unavailable", "filesystem_cache_state": "uncontrolled",
        }
        if protocol.schema == 2:
            report.update(comparison=comparison, residency=residency)
            if torch_mps is not None:
                report["torch_mps_memory"] = {
                    "allocator_limit_bytes": request.memory_budget_bytes,
                    "torch_allocated_bytes_sampled_max": mps_allocated,
                    "torch_reserved_bytes_sampled_max": mps_reserved, "scope": "sampled_after_each_trial_not_peak",
                }
            report["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
                1 if platform.system() == "Darwin" else 1024
            )
            report["host_memory_end"] = resources.host_memory()
        budget.check()
        atomic_json(output / "trials.json", report)
    return {"trial_count": len(schedule), "output": str(output), "run_hash": receipts.run_hash,
            "protocol_id": protocol.id, "phase": phase}


def _read_json(path):
    if not path.is_file() or path.stat().st_size > 8 * 1024**2:
        raise ValueError("missing or oversized benchmark receipt")
    return json.loads(path.read_text(encoding="utf-8"))


def recorded_result(root, run_hash, trial_id, generation_id):
    data = _read_json(root / f"sample-{identity(trial_id)}.json")
    if not isinstance(data, dict) or not isinstance(generation_id, str):
        raise ValueError("invalid benchmark sample receipt")
    result = data.get("result")
    if (data.get("run_hash") != run_hash or data.get("sample_id") != trial_id
            or not isinstance(result, dict) or data.get("result_hash") != identity(result)
            or result.get("generation_run_id") != generation_id):
        raise ValueError("benchmark sample receipt failed integrity validation")
    return result
