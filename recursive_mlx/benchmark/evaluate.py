"""Rescore durable generation receipts without running a model."""

import math
from dataclasses import asdict
from pathlib import Path

from recursive_mas import metrics
from recursive_mas.contracts import EvaluationReference, identity
from recursive_mlx.bundle import sha256
from recursive_mlx.results import atomic_json, private_directory

from .measure import _read_json, recorded_result
from .protocol import load_protocol
from .report import TimingPair, paired_quality, paired_timing


def _read_arm(root, protocol, phase):
    report_path = root / "trials.json"
    if not report_path.is_file():
        return {}
    data = _read_json(report_path)
    run = _read_json(root / "run.json")
    run_id, run_hash = run["identity"], run["run_hash"]
    if (identity(run_id) != run_hash or data["run_hash"] != run_hash
            or data["protocol_id"] != protocol.id or run_id["protocol_id"] != protocol.id
            or data["phase"] != phase or run_id["phase"] != phase
            or data["synthetic"] is not protocol.synthetic):
        raise ValueError("benchmark identity mismatch")
    expected = {t.id: t for t in protocol.schedule(None if phase == "warm" else phase)}
    observed = {}
    for row in data["trials"]:
        name = row["id"]
        if name in observed or name not in expected or any(row[key] != value for key, value in asdict(expected[name]).items()):
            raise ValueError("unexpected or duplicate trial receipt")
        result = recorded_result(root, run_hash, name, row["generation_run_id"])
        resident, compute, commit = (row[key] for key in
                                     ("resident_seconds", "compute_seconds", "commit_seconds"))
        if (any(type(x) not in (float, int) or not math.isfinite(x) or x < 0
                for x in (resident, compute, commit)) or resident <= 0
                or not math.isclose(resident, compute + commit, rel_tol=1e-6, abs_tol=1e-8)):
            raise ValueError("invalid benchmark timing decomposition")
        if (row["output_tokens"] != len(result["token_ids"]) + len(result["retry_token_ids"])
                or row["decoder_positions"] != sum(s["decoder_positions"] for s in result["stages"])):
            raise ValueError("benchmark work accounting differs from its receipt")
        observed[name] = (row, result)
    return observed


def evaluate(protocol_path, reports, gold_path, output):
    protocol = load_protocol(protocol_path)
    reports, gold_path, output = Path(reports).resolve(), Path(gold_path).resolve(), Path(output)
    if output.resolve().is_relative_to(reports) or output.resolve() in (gold_path, protocol.input):
        raise ValueError("evaluation destination must be separate from inputs")
    gold = _read_json(gold_path)
    if not isinstance(gold, dict) or any(not isinstance(v, str) for v in gold.values()):
        raise ValueError("gold must be an independent JSON sample-ID to answer mapping")
    observed = _read_arm(reports / "warm", protocol, "warm")
    evaluator = metrics.score_math if protocol.task == "math" else metrics.score_choice
    observations, baseline, candidate, blocks, parity_failures = [], {}, {}, [], []
    for block, prompts in enumerate(protocol.warm_blocks):
        times = []
        for pos, sample in enumerate(prompts):
            pair = []
            answers = []
            for arm, decisions in (("baseline", baseline), ("candidate", candidate)):
                match = observed.get(f"warm:{block}:{pos}:{arm}")
                result = match[1] if match else None
                parsed = evaluator(result.get("text") or "", gold[sample]) if result and sample in gold else None
                verdict = parsed.correct if parsed and parsed.gold_status == "ok" else None
                decisions[sample] = verdict
                pair.append(match[0]["resident_seconds"] if match else None)
                answers.append(result)
                observations.append({"sample_id": sample, "arm": arm, "correct": verdict,
                                     "prediction_status": parsed.prediction_status if parsed else "missing",
                                     "gold_status": parsed.gold_status if parsed else "missing"})
            if all(answers) and any(answers[0][k] != answers[1][k] for k in
                                   ("token_ids", "retry_token_ids", "answer_retry")):
                parity_failures.append(sample)
            times.append(TimingPair(sample, *pair))
        blocks.append(times)
    cold = []
    cold_evidence = []
    for index, sample in enumerate(protocol.cold_prompts):
        times = []
        for arm in ("baseline", "candidate"):
            label = f"{index}:{arm}"
            folder = reports / f"cold-{index}-{arm}"
            rows = _read_arm(folder, protocol, label)
            operation = folder / "operation.json"
            if rows and operation.is_file():
                evidence = _read_json(operation)
                row = rows[f"cold:{label}"][0]
                wall = evidence.get("operation_elapsed_s")
                if (evidence.get("protocol_id") != protocol.id or evidence.get("phase") != label
                        or evidence.get("worker_exit") != 0 or evidence.get("trial_count") != 1
                        or evidence.get("run_hash") != _read_json(folder / "run.json")["run_hash"]
                        or type(wall) not in (float, int) or not math.isfinite(wall)
                        or wall < row["resident_seconds"]):
                    raise ValueError("cold observation lacks matching completed operation evidence")
                times.append(wall)
                cold_evidence.append(evidence)
            else:
                times.append(None)
        cold.append(TimingPair(sample, *times))
    warmups = sum(all(f"warm:-1:{i}:{arm}" in observed for arm in ("baseline", "candidate"))
                  for i in range(len(protocol.warmups)))
    evaluator_hash = sha256(metrics.__file__)
    result = {
        "schema": 1,
        "evaluation_id": EvaluationReference(
            identity({name: result["generation_run_id"] for name, (_, result) in observed.items()}),
            identity(gold), evaluator_hash,
        ).id,
        "observation_id": identity({"warm": observed, "cold": cold_evidence}),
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
    if output.exists() or output.is_symlink():
        raise ValueError("evaluation output must be new")
    private_directory(output.parent)
    atomic_json(output, result)
    return {"evaluation_id": result["evaluation_id"], "qualification": result["qualification"],
            "output": str(output)}
