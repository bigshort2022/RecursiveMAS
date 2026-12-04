"""Load once per owned operation; each scheduled trial owns fresh stage caches."""

import json
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

from recursive_mas.contracts import GenerationRun, ResolvedProfile, identity
from recursive_mlx.bundle import validate_bundle
from recursive_mlx.results import Receipts, RunLock, atomic_json
from recursive_mlx.resources import inference_floor
from recursive_mlx.admission import CapacityError
from recursive_mlx.runner import load_roles, read_samples, runtime_identity

from .protocol import load_protocol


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
    if any(trial.sample_id not in samples for trial in schedule):
        raise ValueError("a planned benchmark ID is absent from the frozen input")
    data, root, bundle_id = validate_bundle(protocol.bundle, schema=2)
    budget.check()
    if bundle_id != protocol.bundle_id:
        raise ValueError("benchmark bundle differs from the frozen protocol")
    if data["link_origin"] == "training_seed":
        raise ValueError("training-seed bundles are not inference candidates")
    if data["estimated_peak_bytes"] > request.memory_budget_bytes:
        raise ValueError("benchmark exceeds the declared model budget")
    if any(
        inference_floor(root, data, budget.limits, policy) > request.memory_budget_bytes
        for policy in protocol.policies.values()
    ):
        raise CapacityError("weights, workspace and allocated KV exceed the benchmark budget")
    output_path = Path(request.output)
    output = output_path.resolve()
    if (output_path.is_symlink() or output.is_relative_to(root)
            or protocol.input.is_relative_to(output) or Path(request.config).is_relative_to(output)):
        raise ValueError("benchmark results must be separate from immutable inputs")
    identity_row = {
        "schema": 2, "protocol_id": protocol.id, "phase": phase, "bundle_id": bundle_id,
        "limits": asdict(budget.limits), "memory_budget_bytes": request.memory_budget_bytes,
        "reserve_bytes": request.reserve_bytes, "runtime": runtime_identity(),
    }
    lock = RunLock(output)
    # Never accept an existing benchmark output root. Replays always need new trial storage.
    output.mkdir(mode=0o700)
    with lock:
        receipts = Receipts(output, identity_row)
        before_load = time.monotonic()
        import mlx.core as mx
        from recursive_mlx.engine import prompt_embeds, run_sequential

        mx.set_memory_limit(request.memory_budget_bytes)
        mx.set_cache_limit(0)
        roles, inner, outer = load_roles(root, data, budget, request.memory_budget_bytes)
        loaded = time.monotonic()
        runtime_hash = identity(identity_row["runtime"])
        policy_hash = identity({"template": "native-v1", "date": protocol.date})
        observations = []
        for trial in schedule:
            begin = time.monotonic()
            budget.check()
            sample = samples[trial.sample_id]
            generation = GenerationRun(
                ResolvedProfile(bundle_id, runtime_hash, policy_hash, task=protocol.task, cache=trial.cache),
                identity([sample]), budget.limits, replicate=trial.id,
                memory_budget_bytes=request.memory_budget_bytes, reserve_bytes=request.reserve_bytes,
            )
            result = run_sequential(
                roles, inner, outer, sample["question"], budget,
                build_prompt=partial(prompt_embeds, chat_date=protocol.date), cache=trial.cache,
            )
            end_compute = time.monotonic()
            budget.check()
            if mx.get_peak_memory() > request.memory_budget_bytes:
                raise MemoryError("benchmark peak exceeds the declared budget")
            receipts.put(trial.id, {**result, "generation_run_id": generation.id})
            durable = time.monotonic()
            observations.append({
                **asdict(trial), "generation_run_id": generation.id,
                "resident_seconds": durable - begin, "compute_seconds": end_compute - begin,
                "commit_seconds": durable - end_compute,
                "decoder_positions": sum(s["decoder_positions"] for s in result["stages"]),
                "output_tokens": len(result["token_ids"]) + len(result["retry_token_ids"]),
                "peak_stage_cache_bytes": max(s["cache_bytes"] for s in result["stages"]),
            })
            emit({"type": "sample_committed", "trial_id": trial.id, "sample_id": trial.sample_id})
        report = {
            "schema": 1, "protocol_id": protocol.id, "synthetic": protocol.synthetic,
            "phase": phase, "run_hash": receipts.run_hash, "trials": observations,
            "verify_seconds": before_load - started, "load_seconds": loaded - before_load,
            "peak_mlx_bytes": mx.get_peak_memory(),
            "active_mlx_bytes": mx.get_active_memory(), "allocator_cache_bytes": mx.get_cache_memory(),
            "timing_boundary": "synchronized_wall_not_gpu_only",
            "energy": "unavailable", "filesystem_cache_state": "uncontrolled",
        }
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
    result = data.get("result")
    if (data.get("run_hash") != run_hash or data.get("sample_id") != trial_id
            or not isinstance(result, dict) or data.get("result_hash") != identity(result)
            or result.get("generation_run_id") != generation_id):
        raise ValueError("benchmark sample receipt failed integrity validation")
    return result
