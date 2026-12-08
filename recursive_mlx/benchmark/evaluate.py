"""Rescore durable generation receipts without running a model."""

import math
from dataclasses import asdict
from pathlib import Path
from sys import float_info

from recursive_mas import metrics
from recursive_mas.contracts import Budget, EvaluationReference, identity
from recursive_mlx.bundle import sha256
from recursive_mlx.results import atomic_json, private_directory
from recursive_mlx.runner import read_samples

from .measure import _arm_result, _generation_id, _read_json, _residency, _run_identity, _work, recorded_result
from .protocol import _json, _unique, describe_comparison, load_bundles, load_protocol, planned_ids
from .report import TimingPair, paired_quality, paired_timing


def _duration(value):
    return type(value) in (int, float) and 0 <= value <= float_info.max


def _completed_operation(root, protocol, phase, run_hash, trial_count, wall_floor):
    path = root / "operation.json"
    if not path.is_file():
        return None
    evidence = _read_json(path)
    if not isinstance(evidence, dict):
        raise ValueError("invalid completed benchmark operation receipt")
    wall = evidence.get("operation_elapsed_s")
    if (evidence.get("protocol_id") != protocol.id or evidence.get("phase") != phase
            or type(evidence.get("worker_exit")) is not int or evidence["worker_exit"] != 0
            or type(evidence.get("trial_count")) is not int or evidence["trial_count"] != trial_count
            or evidence.get("run_hash") != run_hash or not _duration(wall) or wall < wall_floor):
        raise ValueError(f"{phase} observation lacks matching completed operation evidence")
    return evidence


def _read_arm(root, protocol, phase, *, samples, bundles, comparison, plan_id):
    report_path = root / "trials.json"
    if not report_path.is_file():
        return {}, None
    data, run = _read_json(report_path), _read_json(root / "run.json")
    if not isinstance(data, dict) or not isinstance(run, dict):
        raise ValueError("invalid benchmark phase receipt")
    rows = data.get("trials")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("invalid benchmark trial receipts")
    run_id, run_hash = run.get("identity"), run.get("run_hash")
    if (not isinstance(run_id, dict) or identity(run_id) != run_hash or data.get("run_hash") != run_hash
            or data.get("protocol_id") != protocol.id or run_id.get("protocol_id") != protocol.id
            or data.get("phase") != phase or run_id.get("phase") != phase
            or data.get("synthetic") is not protocol.synthetic):
        raise ValueError("benchmark identity mismatch")
    if run_id.get("evaluation_plan_id") != plan_id:
        raise ValueError("benchmark receipts were not bound to this evaluation plan before inference")
    expected = {t.id: t for t in protocol.schedule(None if phase == "warm" else phase)}
    observed, summary = {}, None
    if protocol.schema == 2:
        names = tuple(protocol.arms) if phase == "warm" else (next(iter(expected.values())).arm,)
        runtime, host = run_id.get("runtime"), run_id.get("host")
        if (not isinstance(runtime, dict) or not isinstance(host, dict)
                or run_id != _run_identity(protocol, phase, names, runtime, host, plan_id)
                or type(data.get("schema")) is not int or data["schema"] != 2):
            raise ValueError("benchmark v2 execution identity mismatch")
        if data.get("comparison") != (comparison if phase == "warm" else None):
            raise ValueError("benchmark comparison attribution does not match the frozen bundles")
        if data.get("residency") != _residency(protocol, bundles, names):
            raise ValueError("benchmark residency differs from admission for its executed arms")
        if not all(_duration(data.get(k)) for k in ("verify_seconds", "load_seconds")):
            raise ValueError("invalid benchmark operation phases")
        if ([r.get("id") for r in rows] != list(expected)
                or data.get("timing_boundary") != "synchronized_wall_not_gpu_only"
                or data.get("filesystem_cache_state") != "uncontrolled"
                or data.get("energy") != "unavailable"
                or any(type(data.get(k)) is not int or not 0 <= data[k] <= protocol.memory_budget_bytes
                       for k in ("peak_mlx_bytes", "active_mlx_bytes", "allocator_cache_bytes"))
                or data["active_mlx_bytes"] > data["peak_mlx_bytes"]):
            raise ValueError("invalid benchmark v2 schedule, timing boundary, or memory observation")
        runtime_hash = identity(runtime)
    elif run_id.get("bundle_id") != protocol.bundle_id:
        raise ValueError("benchmark bundle identity mismatch")

    for row in rows:
        name = row.get("id")
        if (not isinstance(name, str) or name in observed or name not in expected
                or any(row.get(k) != v for k, v in asdict(expected[name]).items())):
            raise ValueError("unexpected or duplicate trial receipt")
        result = recorded_result(root, run_hash, name, row.get("generation_run_id"))
        if protocol.schema == 2:
            trial = expected[name]
            arm = protocol.arms[trial.arm]
            if (any(r.get("arm_id") != arm.id or r.get("bundle_id") != arm.bundle_id for r in (row, result))
                    or trial.sample_id not in samples
                    or row["generation_run_id"] != _generation_id(protocol, trial, samples[trial.sample_id],
                                                                  runtime_hash)):
                raise ValueError("benchmark receipt does not bind its frozen executed arm and input")
            _arm_result(protocol, trial, result)
        else:
            stages = result.get("stages")
            if (type(stages) is not list or not stages
                    or any(not isinstance(s, dict) or type(s.get("decoder_positions")) is not int
                           or type(s.get("cache_bytes")) is not int for s in stages)
                    or any(type(result.get(k)) is not list for k in ("token_ids", "retry_token_ids"))
                    or type(result.get("answer_retry")) is not bool
                    or not isinstance(result.get("text"), (str, type(None)))):
                raise ValueError("invalid benchmark trial receipts")
        resident, compute, commit = (row.get(k) for k in ("resident_seconds", "compute_seconds", "commit_seconds"))
        if (not all(_duration(x) for x in (resident, compute, commit)) or resident <= 0
                or not math.isclose(resident, compute + commit, rel_tol=1e-6, abs_tol=1e-8)):
            raise ValueError("invalid benchmark timing decomposition")
        work = _work(result, legacy=protocol.schema == 1)
        if any(row.get(k) != v for k, v in work.items() if protocol.schema == 2 or k != "peak_stage_cache_bytes"):
            raise ValueError("benchmark work accounting differs from its receipt")
        observed[name] = (row, result)
    if protocol.schema == 2:
        floor = data["verify_seconds"] + data["load_seconds"] + sum(
            row["resident_seconds"] for row, _ in observed.values()
        )
        operation = _completed_operation(root, protocol, phase, run_hash, len(observed), floor)
        summary = {key: data[key] for key in (
            "verify_seconds", "load_seconds", "timing_boundary", "run_hash", "residency",
            "process_peak_rss_bytes", "host_memory_end",
            "peak_mlx_bytes", "active_mlx_bytes", "allocator_cache_bytes", "filesystem_cache_state", "energy",
        )}
        summary.update(operation=operation, runtime=runtime, host=host)
        if "torch_mps_memory" in data:
            summary["torch_mps_memory"] = data["torch_mps_memory"]
    return observed, summary


def _token_match(a, b):
    return all(a[k] == b[k] for k in ("token_ids", "retry_token_ids", "answer_retry"))


def _exact_match(a, b):
    return (_token_match(a, b) and a["text"] == b["text"]
            and [s["consumed_positions"] for s in a["stages"]]
            == [s["consumed_positions"] for s in b["stages"]]
            and (a["cache_policy"] != b["cache_policy"]
                 or [s["decoder_positions"] for s in a["stages"]]
                 == [s["decoder_positions"] for s in b["stages"]]))


def _role_work(result):
    roles = {}
    counts = ("decoder_positions", "consumed_positions", "latent_steps", "output_tokens", "prefill_chunks")
    for stage in result["stages"]:
        row = roles.setdefault(stage["role"], dict.fromkeys((*counts, "peak_stage_cache_bytes"), 0))
        for key in counts:
            row[key] += stage.get(key, 0)
        row["peak_stage_cache_bytes"] = max(row["peak_stage_cache_bytes"], stage["cache_bytes"])
    return roles


def _scorer(task, policy=metrics.STRICT_POLICY):
    if policy == metrics.STRICT_POLICY:
        return metrics.score_math if task == "math" else metrics.score_choice
    from recursive_mas import metrics_v2

    if task != "math" or policy != metrics_v2.POLICY:
        raise ValueError("unknown evaluator policy or policy incompatible with task")
    return metrics_v2.score_math


def _quality_prompts(protocol):
    return dict.fromkeys(x for block in protocol.warm_blocks for x in block)


def _grader(task, policy, kinds):
    scorer = _scorer(task, policy)
    if kinds is None:
        return lambda sample, prediction, gold: scorer(prediction, gold)
    return lambda sample, prediction, gold: scorer(prediction, gold, answer_kind=kinds.get(sample))


def load_gold(gold_path, protocol, *, policy=metrics.STRICT_POLICY, kinds=None):
    """Read gold for every quality prompt; refuse answers the exact scoring grammar cannot parse."""
    path = Path(gold_path)
    gold = _read_json(path) if policy == metrics.STRICT_POLICY else _json(path, object_pairs_hook=_unique)
    if not isinstance(gold, dict) or any(not isinstance(v, str) for v in gold.values()):
        raise ValueError("gold must be an independent JSON sample-ID to answer mapping")
    grade = _grader(protocol.task, policy, kinds)
    invalid = {}
    for sample in _quality_prompts(protocol):
        status = grade(sample, None, gold[sample]).gold_status if sample in gold else "missing"
        if status != "ok":
            invalid[sample] = status
    if invalid:
        shown = ", ".join(f"{sample!r}: {status}" for sample, status in list(invalid.items())[:10])
        raise ValueError(f"gold is not scoreable by the strict {protocol.task} scorer for {len(invalid)} "
                         f"quality prompt(s) ({shown}); correct the frozen gold before running or scoring")
    return gold


def _answer_kinds(protocol, policy):
    """Expected-answer kinds declared by the frozen questions, derived before any gold is read."""
    _scorer(protocol.task, policy)
    if policy == metrics.STRICT_POLICY:
        return None
    if protocol.schema != 2:
        raise ValueError("extended math scoring requires a schema 2 benchmark")
    from recursive_mas import metrics_v2

    questions = {row["id"]: row["question"] for row in read_samples(protocol.input, Budget(protocol.limits))}
    if not _quality_prompts(protocol).keys() <= questions.keys():
        raise ValueError("a planned benchmark ID is absent from the frozen input")
    return {sample: kind for sample in _quality_prompts(protocol)
            if (kind := metrics_v2.answer_kind(questions[sample]))}


def _evaluation_binding(protocol, gold_hash, policy, kinds):
    evaluator_hash = sha256(metrics.__file__)
    binding = {"schema": 1, "protocol_id": protocol.id, "task": protocol.task,
               "gold_hash": gold_hash, "evaluator_policy": policy}
    if kinds is not None:
        from recursive_mas import math_symbols, metrics_v2

        evaluator_hash = identity({
            "policy": policy,
            "extractor": evaluator_hash,
            "domains": sha256(metrics_v2.__file__),
            "arithmetic": sha256(math_symbols.__file__),
        })
        binding["answer_kinds"] = kinds
    return binding | {"evaluator_hash": evaluator_hash}


def freeze_evaluation(protocol_path, gold_path, output, *, policy):
    """Freeze an independently versioned evaluator and gold before model execution."""
    protocol = load_protocol(protocol_path)
    output = Path(output)
    destination = output.resolve()
    if (destination in (Path(protocol_path).resolve(), Path(gold_path).resolve(), protocol.input)
            or any(destination.is_relative_to(a.bundle.parent) for a in protocol.arms.values())):
        raise ValueError("evaluation plan must be separate from frozen inputs")
    kinds = _answer_kinds(protocol, policy)
    gold = load_gold(gold_path, protocol, policy=policy, kinds=kinds)
    binding = _evaluation_binding(protocol, identity(gold), policy, kinds)
    if output.exists() or output.is_symlink():
        raise ValueError("evaluation plan output must be new")
    private_directory(output.parent)
    atomic_json(output, binding, replace=False)
    return binding


def frozen_plan(protocol, plan_path):
    """Check a predeclared plan against the protocol, frozen questions and scorer code; gold is checked on use."""
    plan = _json(Path(plan_path), 1024**2, object_pairs_hook=_unique)
    if (type(plan) is not dict or type(plan.get("schema")) is not int
            or not isinstance(plan.get("evaluator_policy"), str) or not isinstance(plan.get("gold_hash"), str)):
        raise ValueError("invalid frozen evaluation plan")
    policy = plan["evaluator_policy"]
    if plan != _evaluation_binding(protocol, plan["gold_hash"], policy, _answer_kinds(protocol, policy)):
        raise ValueError("evaluation plan does not match protocol, gold or evaluator")
    return plan


def evaluation_inputs(protocol, gold_path, plan_path=None):
    plan = frozen_plan(protocol, plan_path) if plan_path is not None else None
    policy = metrics.STRICT_POLICY if plan is None else plan["evaluator_policy"]
    kinds = None if plan is None else plan.get("answer_kinds")
    gold = load_gold(gold_path, protocol, policy=policy, kinds=kinds)
    if plan is not None and plan["gold_hash"] != identity(gold):
        raise ValueError("evaluation plan does not match protocol, gold or evaluator")
    binding = plan if plan is not None else _evaluation_binding(protocol, identity(gold), policy, kinds)
    grade = _grader(protocol.task, policy, kinds)
    return gold, lambda sample, text: grade(sample, text, gold[sample]), binding


def evaluate(protocol_path, reports, gold_path, output, *, evaluation_plan=None):
    protocol = load_protocol(protocol_path)
    reports, gold_path, output = Path(reports).resolve(), Path(gold_path).resolve(), Path(output)
    destination = output.resolve()
    if (destination.is_relative_to(reports)
            or destination in (gold_path, protocol.input, Path(protocol_path).resolve())
            or (evaluation_plan is not None and destination == Path(evaluation_plan).resolve())
            or (protocol.schema == 2 and any(
                destination.is_relative_to(a.bundle.parent) for a in protocol.arms.values()
            ))):
        raise ValueError("evaluation destination must be separate from inputs")
    gold, evaluator, evaluator_binding = evaluation_inputs(protocol, gold_path, evaluation_plan)
    plan_id = identity(evaluator_binding) if evaluation_plan is not None else None
    samples, bundles, comparison = None, None, None
    if protocol.schema == 2:
        samples = {row["id"]: row for row in read_samples(protocol.input, Budget(protocol.limits))}
        if not planned_ids(protocol) <= samples.keys():
            raise ValueError("a planned benchmark ID is absent from the frozen input")
        bundles = load_bundles(protocol, protocol.arms)
        comparison = describe_comparison(protocol, bundles)
    validation = {"samples": samples, "bundles": bundles, "comparison": comparison, "plan_id": plan_id}
    observed, warm_summary = _read_arm(reports / "warm", protocol, "warm", **validation)
    runtime_anchor = warm_summary
    has_warm_timing = protocol.schema == 1 or (warm_summary is not None and warm_summary["operation"] is not None)
    observations, baseline, candidate, blocks, parity_failures = [], {}, {}, [], []
    token_differences, cold_parity_failures = [], []
    split_trials = 0
    for block, prompts in enumerate(protocol.warm_blocks):
        times = []
        for pos, sample in enumerate(prompts):
            pair, answers = [], []
            for arm, decisions in (("baseline", baseline), ("candidate", candidate)):
                match = observed.get(f"warm:{block}:{pos}:{arm}")
                result = match[1] if match else None
                parsed = evaluator(sample, result.get("text") or "") if result else None
                verdict = parsed.correct if parsed else None
                decisions[sample] = verdict
                pair.append(match[0]["resident_seconds"] if match and has_warm_timing else None)
                answers.append(result)
                row = {"sample_id": sample, "arm": arm, "correct": verdict,
                       "prediction_status": parsed.prediction_status if parsed else "missing",
                       "gold_status": parsed.gold_status if parsed else "ok"}
                if protocol.schema == 2 and result:
                    row.update(arm_id=result["arm_id"], bundle_id=result["bundle_id"], work=_role_work(result),
                               final_output_tokens=match[0]["final_output_tokens"],
                               completed_output_tokens=match[0]["completed_output_tokens"])
                    if "dispatch" in result:
                        row["dispatch"] = result["dispatch"]
                    if arm == "candidate" and any(s["prefill_chunks"] > 1 for s in result["stages"]):
                        split_trials += 1
                observations.append(row)
            if all(answers):
                token_parity = _token_match(*answers)
                if not token_parity:
                    token_differences.append(sample)
                if protocol.exact and not (token_parity if protocol.schema == 1 else _exact_match(*answers)):
                    parity_failures.append(sample)
            times.append(TimingPair(sample, *pair))
        blocks.append(times)
    cold, cold_evidence = [], []
    for index, sample in enumerate(protocol.cold_prompts):
        times, results = [], []
        for arm in protocol.arms:
            label = f"{index}:{arm}"
            folder = reports / f"cold-{index}-{arm}"
            rows, summary = _read_arm(folder, protocol, label, **validation)
            if not rows:
                times.append(None)
                continue
            row, result = rows[f"cold:{label}"]
            if summary is None:
                operation = _completed_operation(folder, protocol, label, _read_json(folder / "run.json")["run_hash"],
                                                 1, row["resident_seconds"])
                if operation:
                    cold_evidence.append(operation)
            else:
                if runtime_anchor is None:
                    runtime_anchor = summary
                elif any(runtime_anchor[k] != summary[k] for k in ("runtime", "host")):
                    raise ValueError("benchmark phases require a matching host and runtime")
                operation = summary["operation"]
                if operation:
                    results.append(result)
                    cold_evidence.append({
                        "arm": arm, "sample_id": sample, "result_hash": identity(result),
                        "resident_seconds": row["resident_seconds"], **summary,
                    })
            times.append(operation["operation_elapsed_s"] if operation else None)
        if len(results) == 2 and protocol.exact and not _exact_match(*results):
            cold_parity_failures.append(sample)
        cold.append(TimingPair(sample, *times))
    warmups = sum(all(f"warm:-1:{i}:{arm}" in observed for arm in protocol.arms)
                  for i in range(len(protocol.warmups))) if has_warm_timing else 0
    evaluator_hash = evaluator_binding["evaluator_hash"]
    result = {
        "schema": protocol.schema,
        "evaluation_id": EvaluationReference(
            identity({name: r["generation_run_id"] if protocol.schema == 1 else identity(r)
                      for name, (_, r) in observed.items()}), identity(gold), evaluator_hash,
        ).id,
        "observation_id": identity({"warm": observed, "cold": cold_evidence, **(
            {"warm_operation": warm_summary} if protocol.schema == 2 else {}
        )}),
        "protocol_id": protocol.id, "evaluator_hash": evaluator_hash,
        "quality": asdict(paired_quality([x for b in protocol.warm_blocks for x in b], baseline, candidate,
                                        synthetic=protocol.synthetic)),
        "timing": asdict(paired_timing(blocks, cold, warmups=warmups, seed=protocol.seed,
                                      synthetic=protocol.synthetic)),
        "parity_failures": parity_failures, "samples": observations,
        "qualification": "synthetic_only" if protocol.synthetic else "inconclusive",
        "release_evidence": {"resource_soak": "not_established", "training": "not_established"},
        "cpp": "not_compared_no_residual_dispatch_evidence",
    }
    if plan_id is not None:
        result["evaluation_plan_id"] = plan_id
        result["evaluator_policy"] = evaluator_binding["evaluator_policy"]
    if protocol.schema == 2:
        if result["timing"]["status"] in ("pass", "fail") and (
            not protocol.exact or parity_failures or cold_parity_failures
            or result["quality"]["status"] != "pass"
            or (protocol.comparison == "chunk" and not split_trials)
        ):
            result["timing"]["status"] = "inconclusive"
        result.update(
            comparison=comparison,
            timing_scope="same_logical_work_required" if protocol.exact else "changed_work_descriptive_only",
            observations={
                "warm_operation": warm_summary, "cold_operations": cold_evidence,
                "token_differences": token_differences, "cold_parity_failures": cold_parity_failures,
                "candidate_warm_prompts_with_split_prefill": split_trials,
            },
            independent_gates={
                "held_out_and_downstream_links": "not_established",
                "fused_requantized": "candidate_only" if protocol.comparison == "fused" else "not_measured",
                "matched_pytorch": "comparison_only" if protocol.comparison == "pytorch" else "not_measured",
                "speed_claim": "not_established" if protocol.claim == "speed" else "not_claimed",
            },
            claim=protocol.claim,
        )
        if protocol.comparison == "pytorch":
            torch = runtime_anchor["runtime"]["pytorch_reference"] if runtime_anchor else None
            result["pytorch_baseline"] = None if torch is None else {
                key: torch[key] for key in ("device", "num_threads", "num_interop_threads", "attention", "cache_policy")
            } | {"label": (
                f"torch-{torch['device']} reference with intra-op threads={torch['num_threads']} and inter-op "
                f"threads={torch['num_interop_threads']}, eager and uncached, versus Metal MLX: a constrained "
                "diagnostic/reference configuration, not tuned PyTorch performance. Timing ratios describe only "
                "these recorded configurations, not a general PyTorch, C++ or language speedup."
            )}
    if output.exists() or output.is_symlink():
        raise ValueError("evaluation output must be new")
    private_directory(output.parent)
    atomic_json(output, result)
    return {"evaluation_id": result["evaluation_id"], "qualification": result["qualification"],
            "output": str(output)}
