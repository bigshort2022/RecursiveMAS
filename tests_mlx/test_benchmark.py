import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from recursive_mas.contracts import identity
from recursive_mlx.admission import accelerator_lease
from recursive_mlx.benchmark.protocol import load_protocol
from recursive_mlx.bundle import manifest_v2, sha256, validate_bundle
from recursive_mlx.resources import admit

MEMORY = 256 * 1024**2
RESERVE = 4 * 1024**3


def _cli(case, *args, code=0):
    result = subprocess.run([sys.executable, "-B", "-m", "recursive_mlx", *map(str, args)],
                            timeout=120, capture_output=True, text=True)
    case.assertEqual(result.returncode, code, (result.stdout, result.stderr))
    return json.loads(result.stdout)


def _arm(bundle, **options):
    return {"bundle": str(bundle), "bundle_id": validate_bundle(bundle)[2],
            "cache": "ordinary", "compile_selection": False, "chunk_size": None,
            "solver_only": False, **options}


def _protocol(source, path, **comparison):
    row = {
        "schema": 2, "input": str(source), "input_sha256": sha256(source),
        "chat_date": "26 Jul 2024", "task": "math", "synthetic": True, "seed": 7,
        "warmups": ["warmup"], "warm_blocks": [["test"]], "cold_prompts": ["test"],
        "limits": {"rounds": 2, "latent_steps": 2, "max_tokens": 2, "max_context": 256,
                   "max_samples": 1000, "timeout_s": 120},
        "memory_budget_bytes": MEMORY, "reserve_bytes": RESERVE, **comparison,
    }
    path.write_text(json.dumps(row))
    return row


def _benchmark(case, protocol, output, *extra, code=0):
    return _cli(case, "benchmark", "--protocol", protocol, "--output", output,
                "--allow-unqualified", "--memory-budget-bytes", MEMORY, "--max-context", 256,
                "--max-tokens", 2, "--latent-steps", 2, "--rounds", 2, *extra, code=code)


def _inputs(root):
    source = root / "input.json"
    source.write_text('[{"id":"warmup","question":"1+1?"},{"id":"test","question":"2+2?"}]')
    gold = root / "gold.json"
    gold.write_text('{"test":"4"}')
    return source, gold


def _seal(root, data):
    path = root / "bundle.json"
    data["files"] = {p.relative_to(root).as_posix(): sha256(p)
                     for p in sorted(root.rglob("*")) if p.is_file() and p != path}
    path.write_text(json.dumps(manifest_v2(data, root)))
    return path


def _train_adapted_bundle(case, baseline_root, root):
    from test_qlora import _row, _write_jsonl

    resources = ["--memory-budget-bytes", MEMORY, "--timeout-s", 15]
    dataset = root / "role.jsonl"
    _write_jsonl(dataset, [_row(i) for i in range(8)])
    config = root / "train.json"
    config.write_text(json.dumps({
        "role": "planner", "model_dir": str(baseline_root / "planner"), "dataset": str(dataset),
        "microsteps": 2, "checkpoint_every": 1, "max_length": 128, "rank": 2,
    }))
    trained = root / "trained-role"
    _cli(case, "train-role", "--config", config, "--output", trained, *resources)
    adapted = root / "adapted"
    shutil.copytree(baseline_root, adapted)
    shutil.copytree(trained / "adapter", adapted / "planner-adapter")
    data = json.loads((adapted / "bundle.json").read_text())
    data["roles"]["planner"]["adapter"] = "planner-adapter"
    data["link_origin"] = "training_seed"
    return _train_bundle_links(case, adapted, data, root)


def _train_bundle_links(case, adapted, data, root, *, prefix=""):
    root.mkdir(exist_ok=True)
    config = root / "train-links.json"
    resources = ["--memory-budget-bytes", MEMORY, "--timeout-s", 15]
    seed = _seal(adapted, data)
    inner_input = root / "inner.jsonl"
    inner_input.write_text('{"input_ids":[1,2,3,4],"latent_mask":[0,0,1,1]}\n')
    markers = {}
    for role, row in data["roles"].items():
        config.write_text(json.dumps({
            "bundle": str(seed), "dataset": str(inner_input), "role": role,
            "updates": 1, "max_length": 32, "schedule": "constant", "warmup_steps": 0, "batch_size": 1, "accumulation_steps": 1,
        }))
        training = root / f"train-{role}"
        _cli(case, "train-inner", "--config", config, "--output", training, *resources)
        row["inner"] = f"{prefix}trained-{role}/inner_{role}.safetensors"
        markers[f"inner_{role}"] = f"{prefix}trained-{role}/link_manifest.json"
    for role in data["roles"]:
        shutil.copytree(root / f"train-{role}" / "links", adapted / f"{prefix}trained-{role}")
    _seal(adapted, data)
    slots = {"input_ids": [1, 2, 3, 4], "slot_index": 2, "assistant_start": 3}
    outer_input = root / "outer.jsonl"
    outer_input.write_text(json.dumps({"stages": {
        "planner": {"input_ids": [1, 2, 3], "assistant_start": 2}, "refiner": slots,
        "solver": slots, "feedback_planner": slots,
    }}) + "\n")
    config.write_text(json.dumps({
        "bundle": str(seed), "dataset": str(outer_input), "updates": 1, "max_length": 32,
        "rounds": 2, "max_latent_tokens": 1, "schedule": "constant", "warmup_steps": 0, "batch_size": 1,
    }))
    outer = root / "trained-outer"
    _cli(case, "train-outer", "--config", config, "--output", outer, *resources)
    shutil.copytree(outer / "links", adapted / f"{prefix}trained-outer")
    for edge in data["outer"]:
        data["outer"][edge] = f"{prefix}trained-outer/{edge}.safetensors"
        markers[edge] = f"{prefix}trained-outer/link_manifest.json"
    data.update(link_origin="trained", training_provenance=markers)
    return _seal(adapted, data)


class FrozenProtocolTests(unittest.TestCase):
    def test_rejects_mixed_and_unavailable_axes_before_model_admission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, _ = _inputs(root)
            protocol = root / "protocol.json"
            baseline = {"bundle": "float.json", "bundle_id": "a" * 64, "cache": "ordinary",
                        "compile_selection": False, "chunk_size": None, "solver_only": False}
            candidate = {**baseline, "bundle": "packed.json", "bundle_id": "b" * 64}
            for axis, rejected, message in (
                ("affine", {**candidate, "cache": "uncached"}, "exactly one comparison axis"),
                ("kv", candidate, "exactly one comparison axis"),
                ("kv", {**baseline, "cache": "kv4", "chunk_size": 1}, "exactly one comparison axis"),
                ("compile", {**baseline, "compile_selection": 1}, "boolean"),
                ("pytorch", candidate, "matched PyTorch"),
                ("fused", {**candidate, "cache": "uncached"}, "exactly one comparison axis"),
            ):
                with self.subTest(axis=axis, candidate=rejected):
                    _protocol(source, protocol, comparison=axis, arms={"baseline": baseline, "candidate": rejected})
                    with self.assertRaisesRegex(ValueError, message):
                        load_protocol(protocol)
            packed = {**baseline, "cache": "kv8"}
            # Packed caches chunk an unset prefill at 128 positions, so this pair runs identical work.
            _protocol(source, protocol, comparison="chunk",
                      arms={"baseline": packed, "candidate": {**packed, "chunk_size": 128}})
            with self.assertRaisesRegex(ValueError, "non-packed baseline"):
                load_protocol(protocol)
            _protocol(source, protocol, schema=True, comparison="affine",
                      arms={"baseline": baseline, "candidate": candidate})
            with self.assertRaisesRegex(ValueError, "invalid frozen benchmark protocol"):
                load_protocol(protocol)
            row = _protocol(source, protocol, comparison="affine",
                            arms={"baseline": baseline, "candidate": candidate})
            loaded = load_protocol(protocol)
            self.assertEqual(loaded.id, identity(row))
            # Independent oracle for the canonical identity contract (sorted keys, compact separators):
            # printf '%s' '{"arms":{"candidate":[1,2.5]},"chat_date":"26 Jul 2024","seed":7,"synthetic":true,"task":"math"}'
            #   | shasum -a 256
            self.assertEqual(
                identity({"task": "math", "seed": 7, "synthetic": True, "chat_date": "26 Jul 2024",
                          "arms": {"candidate": [1, 2.5]}}),
                "f73e210b36284115f7ba8f7c84a11a90dc1a32765e89757dbd8a32c41273f067",
            )
            with self.assertRaises(TypeError):
                loaded.arms["candidate"] = loaded.arms["baseline"]


    def test_bundles_with_different_roles_or_links_are_refused_with_a_clear_error(self):
        from types import SimpleNamespace

        from recursive_mlx.benchmark.protocol import describe_comparison

        protocol = SimpleNamespace(comparison="kv", arms={"baseline": SimpleNamespace(bundle_id="a"),
                                                          "candidate": SimpleNamespace(bundle_id="b")})
        base = {"roles": {"solver": {}}, "link_lineage": {"inner_solver": {}}}
        for other in ({"roles": {"solver": {}, "planner": {}}, "link_lineage": {"inner_solver": {}}},
                      {"roles": {"solver": {}}, "link_lineage": {"outer_12": {}}}):
            with self.subTest(other=other), self.assertRaisesRegex(ValueError, "same roles and links"):
                describe_comparison(protocol, {"a": (base, None), "b": (other, None)})

    def test_unscoreable_gold_is_refused_before_a_campaign_starts(self):
        from types import SimpleNamespace

        from recursive_mlx.benchmark.evaluate import load_gold

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gold = root / "gold.json"
            # "x=5" is an equation and "10\\%" a unit: both outside the strict math policy.
            gold.write_text(json.dumps({"a": "4", "b": "x=5", "d": "10\\%"}))
            frozen = SimpleNamespace(task="math", warm_blocks=(("a", "b"), ("c", "d")))
            with self.assertRaises(ValueError) as ctx:
                load_gold(gold, frozen)
            message = str(ctx.exception)
            self.assertIn("3 quality prompt(s)", message)
            for fragment in ("'b': unsupported", "'c': missing", "'d': unsupported"):
                self.assertIn(fragment, message)
            gold.write_text(json.dumps({"a": "B", "b": "E"}))
            with self.assertRaisesRegex(ValueError, "'b': unsupported"):
                load_gold(gold, SimpleNamespace(task="choice", warm_blocks=(("a", "b"),)))
            self.assertEqual(load_gold(gold, SimpleNamespace(task="choice", warm_blocks=(("a",),))),
                             {"a": "B", "b": "E"})

            source, _ = _inputs(root)
            protocol = root / "protocol.json"
            arm = {"bundle": "float.json", "bundle_id": "a" * 64, "cache": "ordinary",
                   "compile_selection": False, "chunk_size": None, "solver_only": False}
            _protocol(source, protocol, comparison="affine",
                      arms={"baseline": arm, "candidate": {**arm, "bundle": "b.json", "bundle_id": "b" * 64}})
            gold.write_text(json.dumps({"test": "x=4"}))
            output = root / "campaign"
            child = subprocess.run([sys.executable, "-B", "-m", "recursive_mlx.benchmark.campaign",
                                    "--protocol", protocol, "--gold", gold, "--output", output,
                                    "--trial-limit", "2", "--fixture"], capture_output=True, text=True, timeout=120)
            self.assertEqual(child.returncode, 2, child.stderr)
            self.assertIn("'test': unsupported", child.stderr)
            self.assertFalse(output.exists())

            # A real campaign never generates observations without a predeclared frozen evaluation plan.
            _protocol(source, protocol, comparison="affine", synthetic=False,
                      arms={"baseline": arm, "candidate": {**arm, "bundle": "b.json", "bundle_id": "b" * 64}})
            gold.write_text(json.dumps({"test": "4"}))
            real = [sys.executable, "-B", "-m", "recursive_mlx.benchmark.campaign", "--protocol", protocol,
                    "--gold", gold, "--output", output, "--trial-limit", "2"]
            child = subprocess.run(real, capture_output=True, text=True, timeout=120)
            self.assertEqual(child.returncode, 2, child.stderr)
            self.assertIn("require --evaluation-plan", child.stderr)
            self.assertFalse(output.exists())
            child = subprocess.run([*real, "--evaluation-plan", root / "plan.json"],
                                   capture_output=True, text=True, timeout=120)
            self.assertEqual(child.returncode, 2, child.stderr)
            self.assertNotIn("require --evaluation-plan", child.stderr)
            self.assertIn("operation timeout longer than the soak", child.stderr)
            self.assertFalse(output.exists())

    def test_real_campaign_and_soak_refuse_unpassable_size_or_deadline_before_loading(self):
        import io
        from contextlib import redirect_stderr
        from unittest import mock

        from recursive_mas.contracts import Budget, Limits, RunRequest
        from recursive_mlx.benchmark import campaign, soak

        # Oracle: with zero losses the one-sided 95% Clopper-Pearson bound is 1 - 0.05**(1/n), which is
        # 0.010019 at n=298 and 0.009969 at n=299 against the 1% margin; the soak floor is 1800 s plus 600 s.
        self.assertGreater(1 - 0.05 ** (1 / 298), 0.01)
        self.assertLessEqual(1 - 0.05 ** (1 / 299), 0.01)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arm = {"bundle": "float.json", "bundle_id": "a" * 64, "cache": "ordinary",
                   "compile_selection": False, "chunk_size": None, "solver_only": False}

            def frozen(prompts, timeout):
                warm = [[f"p{b}-{i}" for i in range(b, prompts, 5)] for b in range(5)]
                ids = ["w0", "w1", *(x for block in warm for x in block), *(f"c{i}" for i in range(10))]
                source = root / "input.json"
                source.write_text(json.dumps([{"id": x, "question": "2+2?"} for x in ids]))
                protocol = root / "protocol.json"
                raw = _protocol(source, protocol, comparison="affine", synthetic=False, warmups=["w0", "w1"],
                                warm_blocks=warm, cold_prompts=[f"c{i}" for i in range(10)],
                                limits={"rounds": 2, "latent_steps": 2, "max_tokens": 2, "max_context": 256,
                                        "max_samples": 1000, "timeout_s": timeout},
                                arms={"baseline": arm, "candidate": {**arm, "bundle": "b.json", "bundle_id": "b" * 64}})
                return protocol, raw

            for prompts, timeout, admitted in ((299, 2401, True), (298, 2401, False), (1000, 2400, False),
                                               (1000, 2399, False), (1000, 1801, False), (1000, 2400.5, True)):
                with self.subTest(prompts=prompts, timeout=timeout):
                    protocol, _ = frozen(prompts, timeout)
                    self.assertEqual(len({x for block in load_protocol(protocol).warm_blocks for x in block}), prompts)
                    stderr = io.StringIO()
                    reached = mock.Mock(side_effect=ValueError("preflight reached gold hashing"))
                    with mock.patch.object(campaign, "evaluation_inputs", reached), \
                            mock.patch.object(campaign.subprocess, "run", side_effect=AssertionError("ran a step")), \
                            redirect_stderr(stderr), self.assertRaises(SystemExit):
                        campaign.main(["--protocol", str(protocol), "--gold", str(root / "gold.json"),
                                       "--evaluation-plan", str(root / "plan.json"), "--output", str(root / "out"),
                                       "--trial-limit", "10"])
                    self.assertEqual(reached.called, admitted, stderr.getvalue())
                    self.assertFalse((root / "out").exists())

            for timeout, admitted in ((2401, True), (2400, False), (2399, False)):
                with self.subTest(soak_timeout=timeout):
                    protocol, raw = frozen(299, timeout)
                    limits = Limits(**raw["limits"])
                    request = RunRequest("soak", limits, config=str(protocol), output=str(root / "soak"),
                                         memory_budget_bytes=MEMORY, reserve_bytes=raw["reserve_bytes"],
                                         allow_unqualified=True, soak_duration_s=1800, soak_trial_limit=2)
                    loaded = mock.Mock(side_effect=RuntimeError("models would load here"))
                    with mock.patch.object(soak, "load_bundles", loaded):
                        if admitted:
                            with self.assertRaisesRegex(RuntimeError, "models would load here"):
                                soak.soak(request, Budget(limits), lambda _: None)
                        else:
                            with self.assertRaisesRegex(ValueError, "600 s allowance"):
                                soak.soak(request, Budget(limits), lambda _: None)
                    self.assertEqual(loaded.called, admitted)
                    self.assertFalse((root / "soak").exists())

    def test_real_campaign_exit_requires_every_mandatory_gate_and_keeps_the_evidence(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from types import SimpleNamespace
        from unittest import mock

        from recursive_mlx.benchmark import campaign
        from recursive_mlx.benchmark.evaluate import freeze_evaluation

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frozen = root / "frozen"
            frozen.mkdir()
            warm = [[f"p{b}-{i}" for i in range(60)] for b in range(5)]
            ids = ["w0", "w1", *(x for block in warm for x in block), *(f"c{i}" for i in range(10))]
            source = frozen / "input.json"
            source.write_text(json.dumps([{"id": x, "question": "2+2?"} for x in ids]))
            gold = frozen / "gold.json"
            gold.write_text(json.dumps({x: "4" for block in warm for x in block}))
            arm = {"bundle": "float.json", "bundle_id": "a" * 64, "cache": "ordinary",
                   "compile_selection": False, "chunk_size": None, "solver_only": False}

            def freeze(claim):
                protocol = frozen / f"protocol-{claim}.json"
                _protocol(source, protocol, comparison="affine", synthetic=False, warmups=["w0", "w1"],
                          warm_blocks=warm, cold_prompts=[f"c{i}" for i in range(10)],
                          limits={"rounds": 2, "latent_steps": 2, "max_tokens": 2, "max_context": 256,
                                  "max_samples": 1000, "timeout_s": 4000},
                          arms={"baseline": arm, "candidate": {**arm, "bundle": "b.json", "bundle_id": "b" * 64}},
                          **({} if claim is None else {"claim": claim}))
                plan = root / f"plan-{claim}.json"
                freeze_evaluation(protocol, gold, plan, policy="strict-exact-v1")
                return protocol, plan

            plans = {claim: freeze(claim) for claim in (None, "speed", "capacity")}
            self.assertEqual(load_protocol(plans[None][0]).claim, "speed")
            self.assertNotEqual(load_protocol(plans[None][0]).id, load_protocol(plans["speed"][0]).id)
            faster = {"median_speedup": 1.5, "median_speedup_lower95": 1.3, "p95_ratio": 0.8, "p95_ratio_upper95": 0.9}
            # A correct candidate that is 25% slower: its ratios are below 1 and its p95 ratio above 1.
            slower = {"median_speedup": 0.8, "median_speedup_lower95": 0.75, "p95_ratio": 1.25, "p95_ratio_upper95": 1.3}
            unmeasured = dict.fromkeys(slower)
            ok = {"quality": "pass", "parity": [], "soak": "completed_duration"}
            cases = (
                (None, {**ok, "timing": "pass", **faster}, 0, "pass"),
                ("speed", {**ok, "timing": "pass", **faster}, 0, "pass"),
                (None, {**ok, "quality": "inconclusive", "timing": "inconclusive", **faster}, 1, "inconclusive"),
                (None, {**ok, "timing": "fail", **slower}, 1, "fail"),
                ("speed", {**ok, "timing": "fail", **slower}, 1, "fail"),
                ("speed", {**ok, "timing": "inconclusive", **faster}, 1, "inconclusive"),
                (None, {**ok, "timing": "pass", "parity": ["p0-0"], **faster}, 1, "pass"),
                (None, {**ok, "timing": "pass", "soak": "inconclusive_trial_limit", **faster}, 1, "pass"),
                ("capacity", {**ok, "timing": "fail", **slower}, 0, "disclosed"),
                ("capacity", {**ok, "timing": "inconclusive", **slower}, 0, "disclosed"),
                ("capacity", {**ok, "timing": "pass", **faster}, 0, "disclosed"),
                ("capacity", {**ok, "timing": "inconclusive", **unmeasured}, 1, "not_measured"),
                ("capacity", {**ok, "quality": "inconclusive", "timing": "fail", **slower}, 1, "disclosed"),
                ("capacity", {**ok, "quality": "fail", "timing": "fail", **slower}, 1, "disclosed"),
                ("capacity", {**ok, "timing": "fail", "parity": ["p0-0"], **slower}, 1, "disclosed"),
                ("capacity", {**ok, "timing": "fail", "soak": "inconclusive_trial_limit", **slower}, 1, "disclosed"),
            )
            for index, (claim, outcome, code, timing_gate) in enumerate(cases):
                with self.subTest(claim=claim, outcome=outcome):
                    protocol, plan = plans[claim]
                    output = root / f"campaign-{index}"

                    def child(argv, **_):
                        step = argv[argv.index("recursive_mlx") + 1]
                        if step == "soak":
                            return SimpleNamespace(returncode=0, stdout=json.dumps({"status": outcome["soak"]}))
                        if step == "qualify":
                            score = Path(argv[argv.index("--output") + 1])
                            score.write_text(json.dumps({
                                "quality": {"status": outcome["quality"]},
                                "timing": {"status": outcome["timing"], **{key: outcome[key] for key in slower}},
                                "parity_failures": outcome["parity"], "observations": {"cold_parity_failures": []}}))
                            return SimpleNamespace(returncode=0, stdout=json.dumps({"output": str(score)}))
                        return SimpleNamespace(returncode=0, stdout="{}")

                    stdout = io.StringIO()
                    with mock.patch.object(campaign.subprocess, "run", side_effect=child), redirect_stdout(stdout):
                        result = campaign.main(["--protocol", str(protocol), "--gold", str(gold),
                                                "--evaluation-plan", str(plan), "--output", str(output),
                                                "--trial-limit", "10"])
                    summary = json.loads(stdout.getvalue())
                    self.assertEqual(result, code)
                    self.assertEqual(summary["qualification"],
                                     "requires_independent_gates" if code == 0 else "required_gates_not_passed")
                    self.assertEqual(summary["gates"]["quality"], outcome["quality"])
                    self.assertEqual(summary["gates"]["timing"], timing_gate)
                    self.assertEqual(summary["gates"]["parity"], "fail" if outcome["parity"] else "pass")
                    self.assertEqual(summary["gates"]["soak"],
                                     "pass" if outcome["soak"] == "completed_duration" else outcome["soak"])
                    latency = summary["latency"]
                    self.assertEqual(latency["claim"], claim or "speed")
                    self.assertEqual(latency["timing_status"], outcome["timing"])
                    self.assertEqual({key: latency[key] for key in slower}, {key: outcome[key] for key in slower})
                    if claim == "capacity":
                        self.assertIn("must not be reported as faster", latency["label"])
                    self.assertTrue((output / "evaluation.json").is_file())

            # Switching the claim of a frozen protocol changes its identity, so its frozen plan no longer binds it.
            speed_protocol, speed_plan = plans["speed"]
            row = json.loads(speed_protocol.read_text())
            speed_protocol.write_text(json.dumps({**row, "claim": "capacity"}))
            output = root / "campaign-switched"
            with mock.patch.object(campaign.subprocess, "run", side_effect=AssertionError("ran a step")), \
                    redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as refused:
                campaign.main(["--protocol", str(speed_protocol), "--gold", str(gold),
                               "--evaluation-plan", str(speed_plan), "--output", str(output), "--trial-limit", "10"])
            self.assertEqual(refused.exception.code, 2)
            self.assertIn("protocol", stderr.getvalue())
            self.assertFalse(output.exists())
            speed_protocol.write_text(json.dumps({**row, "claim": "latency"}))
            with self.assertRaisesRegex(ValueError, "claim must be speed or capacity"):
                load_protocol(speed_protocol)

    def test_published_schema_bounds_match_the_loader(self):
        schema = json.loads((Path(__file__).parents[1] / "qualification" / "protocol-v2.schema.json").read_text())
        limits = schema["properties"]["limits"]["properties"]
        byte_bound = schema["$defs"]["bytes"]["maximum"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, _ = _inputs(root)
            protocol = root / "protocol.json"
            arm = {"bundle": "float.json", "bundle_id": "a" * 64, "cache": "ordinary",
                   "compile_selection": False, "chunk_size": None, "solver_only": False}
            arms = {"baseline": arm, "candidate": {**arm, "bundle": "b.json", "bundle_id": "b" * 64}}
            base = {"rounds": 2, "latent_steps": 2, "max_tokens": 2, "max_context": 256,
                    "max_samples": 1000, "timeout_s": 120}
            for name in ("rounds", "latent_steps", "max_tokens", "max_context", "max_samples"):
                bound = limits[name]["maximum"]
                with self.subTest(limit=name):
                    _protocol(source, protocol, comparison="affine", arms=arms, limits={**base, name: bound})
                    self.assertEqual(getattr(load_protocol(protocol).limits, name), bound)
                    _protocol(source, protocol, comparison="affine", arms=arms, limits={**base, name: bound + 1})
                    with self.assertRaises(ValueError):
                        load_protocol(protocol)
            for name in ("memory_budget_bytes", "reserve_bytes"):
                with self.subTest(field=name):
                    _protocol(source, protocol, comparison="affine", arms=arms, **{name: byte_bound})
                    self.assertEqual(getattr(load_protocol(protocol), name), byte_bound)
                    _protocol(source, protocol, comparison="affine", arms=arms, **{name: byte_bound + 1})
                    with self.assertRaises(ValueError):
                        load_protocol(protocol)
            _protocol(source, protocol, comparison="affine", arms=arms, seed=1.0)
            with self.assertRaisesRegex(ValueError, "integer seed"):
                load_protocol(protocol)
            date_pattern = re.compile(schema["properties"]["chat_date"]["pattern"])
            # Llama-3.x date_string form "DD Mon YYYY": two-digit day and English month abbreviation.
            for date, valid in (("26 Jul 2024", True), ("01 Jan 2025", True), ("7 Jul 2024", False),
                                ("26 July 2024", False), ("2024-07-26", False), ("32 Jul 2024", False)):
                with self.subTest(chat_date=date):
                    self.assertEqual(bool(date_pattern.search(date)), valid)
                    _protocol(source, protocol, comparison="affine", arms=arms, chat_date=date)
                    if valid:
                        self.assertEqual(load_protocol(protocol).date, date)
                    else:
                        with self.assertRaises(ValueError):
                            load_protocol(protocol)


class BenchmarkIntegrationTests(unittest.TestCase):
    def test_tiny_worker_receipts_are_independently_scored(self):
        from test_runner import make_bundle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "bundle"
            models.mkdir()
            with accelerator_lease():
                admit(256 * 1024**2, 4 * 1024**3)
                manifest = make_bundle(models)
            source = root / "input.json"
            source.write_text('[{"id":"warmup","question":"1+1?"},{"id":"test","question":"2+2?"}]')
            gold = root / "gold.json"
            gold.write_text('{"test":"4"}')
            protocol = root / "protocol.json"
            protocol.write_text(json.dumps({
                "schema": 1, "bundle": str(manifest), "bundle_id": validate_bundle(manifest)[2],
                "input": str(source), "input_sha256": sha256(source), "chat_date": "26 Jul 2024",
                "task": "math", "synthetic": True, "seed": 7, "warmups": ["warmup"],
                "warm_blocks": [["test"]], "cold_prompts": ["test"],
                "policies": {"baseline": "uncached", "candidate": "ordinary"},
                "limits": {"rounds": 2, "latent_steps": 2, "max_tokens": 2, "max_context": 2048,
                           "max_samples": 1000, "timeout_s": 120},
                "memory_budget_bytes": 256 * 1024**2, "reserve_bytes": 4 * 1024**3,
            }))
            results = root / "reports"
            results.mkdir(mode=0o700)

            def cli(*args, code=0):
                result = subprocess.run([sys.executable, "-B", "-m", "recursive_mlx", *map(str, args)],
                                        timeout=120, capture_output=True, text=True)
                self.assertEqual(result.returncode, code, (result.stdout, result.stderr))
                return json.loads(result.stdout)

            args = ["benchmark", "--protocol", protocol, "--output", results / "warm",
                    "--allow-unqualified", "--memory-budget-bytes", str(256 * 1024**2),
                    "--max-tokens", 2, "--latent-steps", 2, "--rounds", 2]
            report = cli(*args)
            self.assertEqual(report["trial_count"], 4)
            for arm in ("baseline", "candidate"):
                cold_args = args.copy()
                cold_args[cold_args.index("--output") + 1] = results / f"cold-0-{arm}"
                cold = cli(*cold_args, "--cold-trial", f"0:{arm}")
                self.assertEqual(cold["worker_exit"], 0)
                self.assertEqual(cold["trial_count"], 1)
            self.assertEqual(report["worker_exit"], 0)
            self.assertEqual(cli(*args, code=1)["error"]["code"], "storage")
            trials = json.loads((results / "warm" / "trials.json").read_text())["trials"]
            matched = {row["arm"]: row for row in trials if row["sample_id"] == "test"}
            self.assertGreater(matched["baseline"]["decoder_positions"], matched["candidate"]["decoder_positions"])
            self.assertEqual(matched["baseline"]["output_tokens"], matched["candidate"]["output_tokens"])
            score = root / "score.json"
            result = cli("qualify", "--protocol", protocol, "--reports", results, "--gold", gold,
                         "--output", score)
            self.assertEqual(result["qualification"], "synthetic_only")
            evidence = json.loads(score.read_text())
            self.assertEqual(evidence["parity_failures"], [])
            self.assertEqual(len(evidence["samples"]), 2)
            self.assertTrue(all(row["gold_status"] == "ok" for row in evidence["samples"]))
            self.assertEqual(evidence["timing"]["cold_pairs"], 1)
            self.assertEqual(evidence["timing"]["incomplete_cold_pairs"], 0)
            self.assertIsNotNone(evidence["timing"]["cold_median_speedup"])
            operation = results / "cold-0-candidate" / "operation.json"
            row = json.loads(operation.read_text())
            operation.write_text(json.dumps({**row, "run_hash": "0" * 64}))
            result = cli("qualify", "--protocol", protocol, "--reports", results, "--gold", gold,
                         "--output", root / "bad-score.json", code=1)
            self.assertIn("matching completed operation", result["error"]["message"])
            operation.write_text(json.dumps(row))
            # A correctly hashed schema-1 receipt without stage records is invalid input, not a crash.
            sample = results / "warm" / f"sample-{identity(matched['baseline']['id'])}.json"
            record = json.loads(sample.read_text())
            original = record["result"]
            stageless = {k: v for k, v in original.items() if k != "stages"}
            for name, malformed in (("stageless", stageless), ("numeric-text", {**original, "text": 5}),
                                    ("list-text", {**original, "text": ["x"]})):
                with self.subTest(receipt=name):
                    sample.write_text(json.dumps({**record, "result": malformed, "result_hash": identity(malformed)}))
                    result = cli("qualify", "--protocol", protocol, "--reports", results, "--gold", gold,
                                 "--output", root / f"{name}-score.json", code=1)
                    self.assertEqual(result["error"],
                                     {"code": "ValueError", "message": "invalid benchmark trial receipts"})
                    self.assertFalse((root / f"{name}-score.json").exists())
            # A legacy receipt without decoded text (no tokenizer) stays valid and scores as empty text.
            textless = {**original, "text": None}
            sample.write_text(json.dumps({**record, "result": textless, "result_hash": identity(textless)}))
            self.assertEqual(cli("qualify", "--protocol", protocol, "--reports", results, "--gold", gold,
                                 "--output", root / "textless-score.json")["qualification"], "synthetic_only")

    def _joint_gate_downgrades_passing_timing(self, protocol, reports, gold, root):
        from unittest import mock

        from recursive_mlx.benchmark import evaluate as scoring
        from recursive_mlx.benchmark.report import TimingPair, paired_quality, paired_timing

        blocks = [[TimingPair(f"{b}-{i}", 2.0, 1.0) for i in range(20)] for b in range(5)]
        cold = [TimingPair(f"cold-{i}", 3.0, 1.5) for i in range(10)]
        passing = paired_timing(blocks, cold, warmups=2, seed=7, synthetic=False)
        self.assertEqual(passing.status, "pass")
        slower = [[TimingPair(f"{b}-{i}", 1.0, 2.0) for i in range(20)] for b in range(5)]
        failing = paired_timing(slower, [TimingPair(f"cold-{i}", 1.5, 3.0) for i in range(10)],
                                warmups=2, seed=7, synthetic=False)
        self.assertEqual(failing.status, "fail")
        # Ineligible evidence (quality not a pass) never yields a formal latency verdict in either direction.
        for timing, prompts, joint in ((passing, 100, "inconclusive"), (passing, 299, "pass"),
                                       (failing, 100, "inconclusive"), (failing, 299, "fail")):
            ids = tuple(map(str, range(prompts)))
            perfect = dict.fromkeys(ids, True)
            quality = paired_quality(ids, perfect, perfect, synthetic=False)
            with self.subTest(timing=timing.status, prompts=prompts), \
                    mock.patch.object(scoring, "paired_timing", return_value=timing), \
                    mock.patch.object(scoring, "paired_quality", return_value=quality):
                score = root / f"joint-{timing.status}-{prompts}.json"
                scoring.evaluate(protocol, reports, gold, score)
                evidence = json.loads(score.read_text())
                self.assertEqual(evidence["quality"]["status"], "inconclusive" if prompts == 100 else "pass")
                self.assertEqual(evidence["timing"]["status"], joint)
                self.assertEqual(evidence["timing"]["median_speedup"], timing.median_speedup)

    def test_same_bundle_axes_execute_independently_and_reject_forged_receipts(self):
        from test_runner import make_bundle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models"
            models.mkdir()
            with accelerator_lease():
                admit(MEMORY, RESERVE)
                manifest = make_bundle(models)
            source, gold = _inputs(root)
            protocol = root / "protocol.json"
            baseline = _arm(manifest)
            for axis, candidate in (
                ("kv", {"cache": "decode"}),
                ("compile", {"compile_selection": True}),
                ("chunk", {"chunk_size": 1}),
                ("single_solver", {"solver_only": True}),
            ):
                with self.subTest(axis=axis):
                    reports = root / axis
                    reports.mkdir()
                    _protocol(source, protocol, comparison=axis,
                              arms={"baseline": baseline, "candidate": {**baseline, **candidate}})
                    _benchmark(self, protocol, reports / "warm")
                    if axis == "compile":
                        for arm in ("baseline", "candidate"):
                            _benchmark(self, protocol, reports / f"cold-0-{arm}", "--cold-trial", f"0:{arm}")
                    trials = json.loads((reports / "warm" / "trials.json").read_text())
                    self.assertEqual(trials["residency"]["resident_bundle_count"], 1)
                    score = root / f"{axis}.json"
                    result = _cli(self, "qualify", "--protocol", protocol, "--reports", reports,
                                  "--gold", gold, "--output", score)
                    self.assertEqual(result["qualification"], "synthetic_only")
                    evidence = json.loads(score.read_text())
                    self.assertEqual(evidence["comparison"]["axis"], axis)
                    if axis == "compile":
                        self.assertEqual(evidence["timing"]["cold_pairs"], 1)
                        self.assertEqual(evidence["observations"]["warm_operation"]["operation"]["phase"], "warm")
                        self.assertEqual(len(evidence["observations"]["cold_operations"]), 2)
                        self.assertEqual(evidence["parity_failures"], [])
                        observed = [r for r in evidence["samples"] if r["arm"] == "candidate"][0]["dispatch"]
                        self.assertGreater(observed["calls"]["selection_wait_wall"], 0)
                        self.assertIsNone(observed["device_event_seconds"])
                        self.assertGreater(observed["selection_signatures"][0]["first_completed_call_wall_s"], 0)
                        self._joint_gate_downgrades_passing_timing(protocol, reports, gold, root)
                    if axis == "chunk":
                        self.assertEqual(evidence["parity_failures"], [])
                        self.assertEqual(evidence["observations"]["candidate_warm_prompts_with_split_prefill"], 1)
                    if axis == "kv":
                        self.assertEqual(evidence["parity_failures"], [])
                        work = {row["arm"]: row["work"] for row in evidence["samples"]}
                        self.assertGreater(work["candidate"]["planner"]["decoder_positions"],
                                           work["baseline"]["planner"]["decoder_positions"])
                        self.assertEqual(work["candidate"]["solver"]["decoder_positions"],
                                         work["baseline"]["solver"]["decoder_positions"])
                    if axis == "single_solver":
                        self.assertEqual(evidence["comparison"]["gate"], "task_quality")
                        self.assertFalse(evidence["comparison"]["equal_work"])
                        warm = next(t for t in trials["trials"] if t["arm"] == "candidate" and t["block"] == 0)
                        path = reports / "warm" / f"sample-{identity(warm['id'])}.json"
                        receipt = json.loads(path.read_text())
                        stages = receipt["result"]["stages"]
                        self.assertEqual(stages[0]["role"], "solver")
                        self.assertTrue(all(s["role"] in {"solver", "solver_answer_retry"} for s in stages))
                        # A solver-only arm executes no recursion rounds, whatever the configured limit.
                        self.assertEqual(receipt["result"]["rounds"], 0)
                        self.assertEqual({s["round"] for s in stages}, {0})
                        self.assertEqual(warm["completed_output_tokens"], sum(s["output_tokens"] for s in stages))
                        self.assertEqual(warm["final_output_tokens"],
                                         sum(len(receipt["result"][k]) for k in ("token_ids", "retry_token_ids")))
                        # Change the claimed mode and recompute the ordinary receipt hash.
                        receipt["result"]["solver_only"] = False
                        receipt["result_hash"] = identity(receipt["result"])
                        path.write_text(json.dumps(receipt))
                        error = _cli(self, "qualify", "--protocol", protocol, "--reports", reports,
                                     "--gold", gold, "--output", root / "bad.json", code=1)
                        self.assertIn("executed arm", error["error"]["message"])

    def test_cross_bundle_cli_attribution_requires_matching_sources_and_distinct_gates(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten

        from recursive_mlx.links import InnerLink, OuterLink
        from test_quantization import admitted_cpu, make_base
        from test_runner import make_bundle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, gold = _inputs(root)
            baseline_root, packed_root = root / "float", root / "packed"
            baseline_root.mkdir()
            with admitted_cpu():
                mx.random.seed(11)
                base_manifest = make_bundle(baseline_root)
                data = json.loads(base_manifest.read_text())
                shutil.rmtree(baseline_root / "planner")
                make_base(baseline_root / "planner", tied=True)
                for name, link in {
                    "planner.safetensors": InnerLink(64),
                    "outer_12.safetensors": OuterLink(64, 8),
                    "outer_31.safetensors": OuterLink(8, 64),
                }.items():
                    mx.save_safetensors(str(baseline_root / name), dict(tree_flatten(link.parameters())))
            _seal(baseline_root, data)
            shutil.copytree(baseline_root, packed_root, ignore=shutil.ignore_patterns("planner"))
            _cli(self, "quantize-base", "--source", baseline_root / "planner", "--output",
                 packed_root / "planner", "--bits", 4, "--memory-budget-bytes", MEMORY)
            packed_manifest = _seal(packed_root, data)
            protocol = root / "protocol.json"
            reports = root / "affine"
            reports.mkdir()
            raw = _protocol(source, protocol, comparison="affine",
                            arms={"baseline": _arm(base_manifest), "candidate": _arm(packed_manifest)})
            _benchmark(self, protocol, reports / "warm")
            _benchmark(self, protocol, reports / "cold-0-candidate", "--cold-trial", "0:candidate")
            self.assertEqual(
                json.loads((reports / "cold-0-candidate" / "trials.json").read_text())["residency"]["resident_bundle_count"],
                1,
            )
            score = root / "affine.json"
            _cli(self, "qualify", "--protocol", protocol, "--reports", reports, "--gold", gold, "--output", score)
            evidence = json.loads(score.read_text())
            comparison = evidence["comparison"]
            self.assertEqual(comparison["gate"], "task_quality")
            self.assertEqual(comparison["roles"]["planner"]["delta"], "affine")
            self.assertEqual(comparison["roles"]["critic"]["delta"], "unchanged")
            self.assertFalse(comparison["links"]["outer_12"]["weights_changed"])
            self.assertTrue(comparison["links"]["outer_12"]["endpoints_changed"])
            self.assertEqual(evidence["timing"]["incomplete_cold_pairs"], 1)
            warm_report = reports / "warm" / "trials.json"
            warm = json.loads(warm_report.read_text())
            self.assertEqual(warm["residency"]["resident_bundle_count"], 2)
            self.assertEqual(warm["residency"]["admitted_floor_bytes"],
                             sum(warm["residency"]["bundle_floors_bytes"].values()))
            warm["comparison"]["roles"]["planner"]["delta"] = "unchanged"
            warm_report.write_text(json.dumps(warm))
            error = _cli(self, "qualify", "--protocol", protocol, "--reports", reports, "--gold", gold,
                         "--output", root / "wrong-attribution.json", code=1)
            self.assertIn("attribution", error["error"]["message"])

            # Each declared reservation fits separately; the pair must be refused before load.
            large = {}
            for name, artifact in (("baseline", base_manifest), ("candidate", packed_manifest)):
                directory = root / f"large-{name}"
                shutil.copytree(artifact.parent, directory)
                declared = json.loads(artifact.read_text())
                declared["estimated_peak_bytes"] = 160 * 1024**2
                large[name] = _arm(_seal(directory, declared))
            _protocol(source, protocol, comparison="affine", arms=large)
            denied = _benchmark(self, protocol, root / "too-large", code=1)
            self.assertIn("resident bundles", denied["error"]["message"])
            self.assertFalse((root / "too-large").exists())

            # Alter only the claimed converter source, then seal a new valid manifest.
            spoof = root / "spoof"
            shutil.copytree(packed_root, spoof)
            conversion = spoof / "planner" / "conversion.json"
            wrong = json.loads(conversion.read_text())
            wrong["source_files"]["model.safetensors"] = "f" * 64
            wrong["source_sha256"] = identity(wrong["source_files"])
            conversion.write_text(json.dumps(wrong))
            raw["arms"]["candidate"] = _arm(_seal(spoof, data))
            protocol.write_text(json.dumps(raw))
            error = _benchmark(self, protocol, root / "wrong-source", code=1)
            self.assertIn("conversion source", error["error"]["message"])

            adapted = _train_adapted_bundle(self, packed_root, root)
            reports = root / "lora"
            reports.mkdir()
            _protocol(source, protocol, comparison="lora",
                      arms={"baseline": _arm(packed_manifest), "candidate": _arm(adapted)})
            _benchmark(self, protocol, reports / "warm")
            score = root / "lora.json"
            _cli(self, "qualify", "--protocol", protocol, "--reports", reports, "--gold", gold, "--output", score)
            comparison = json.loads(score.read_text())["comparison"]
            self.assertEqual(comparison["gate"], "held_out_and_downstream_links")
            self.assertEqual(comparison["roles"]["planner"]["delta"], "lora_enabled")
            self.assertEqual(comparison["roles"]["planner"]["baseline"]["weight_policy"], "affine4-g64")
            self.assertTrue(comparison["roles"]["planner"]["candidate"]["adapter_sha256"])
            self.assertTrue(comparison["links"]["outer_12"]["endpoints_changed"])
            self.assertTrue(comparison["links"]["outer_12"]["candidate"]["training_marker_sha256"])
            self.assertEqual(comparison["attribution"], "lora_and_retrained_links")

            # Fuse exactly the fitted planner, then retrain and bind all its
            # downstream endpoints before permitting the independent comparison.
            fused_root = root / "fused-artifacts"
            shutil.copytree(adapted.parent, fused_root)
            shutil.rmtree(fused_root / "planner")
            fusion = _cli(self, "fuse-role", "--base", adapted.parent / "planner", "--adapter",
                          adapted.parent / "planner-adapter", "--output", fused_root / "planner",
                          "--bits", 8, "--memory-budget-bytes", MEMORY)
            self.assertEqual(fusion["quantization"]["bits"], 8)
            fused_data = json.loads(adapted.read_text())
            for key in ("adapter", "adapter_base_sha256"):
                del fused_data["roles"]["planner"][key]
            fused_data["link_origin"] = "training_seed"
            fused = _train_bundle_links(self, fused_root, fused_data, root / "fused-training", prefix="post-fusion-")
            reports = root / "fused-campaign"
            reports.mkdir()
            _protocol(source, protocol, comparison="fused",
                      arms={"baseline": _arm(adapted), "candidate": _arm(fused)})
            _benchmark(self, protocol, reports / "warm")
            score = root / "fused.json"
            _cli(self, "qualify", "--protocol", protocol, "--reports", reports, "--gold", gold, "--output", score)
            comparison = json.loads(score.read_text())["comparison"]
            self.assertEqual(comparison["roles"]["planner"]["delta"], "requantized")
            self.assertEqual(comparison["attribution"], "fusion_and_retrained_links")
            self.assertFalse(comparison["equal_work"])

    def test_packed_kv_cli_records_observed_storage_not_weight_quantization(self):
        import dataclasses

        import mlx.core as mx
        from mlx.utils import tree_flatten

        from recursive_mlx.backend import tiny_backend
        from recursive_mlx.links import InnerLink, OuterLink
        from test_quantization import admitted_cpu
        from test_runner import make_bundle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models"
            models.mkdir()
            with admitted_cpu():
                mx.random.seed(17)
                manifest = make_bundle(models)
                data = json.loads(manifest.read_text())
                for role, family in (("planner", "qwen3"), ("critic", "llama"), ("solver", "qwen2")):
                    backend = tiny_backend(family, 128)
                    folder = models / data["roles"][role]["model"]
                    (folder / "config.json").write_text(json.dumps(dataclasses.asdict(backend.model.args)))
                    mx.save_safetensors(str(folder / "model.safetensors"), dict(tree_flatten(backend.model.parameters())))
                    mx.save_safetensors(str(models / f"{role}.safetensors"),
                                        dict(tree_flatten(InnerLink(128).parameters())))
                for file in data["outer"].values():
                    mx.save_safetensors(str(models / file), dict(tree_flatten(OuterLink(128, 128).parameters())))
            _seal(models, data)
            source, gold = _inputs(root)
            protocol = root / "protocol.json"
            baseline = _arm(manifest, chunk_size=128)
            reports = root / "kv4"
            reports.mkdir()
            _protocol(source, protocol, comparison="kv",
                      arms={"baseline": baseline, "candidate": {**baseline, "cache": "kv4"}})
            _benchmark(self, protocol, reports / "warm")
            score = root / "score.json"
            _cli(self, "qualify", "--protocol", protocol, "--reports", reports, "--gold", gold, "--output", score)
            evidence = json.loads(score.read_text())
            self.assertEqual(evidence["comparison"]["gate"], "task_quality")
            self.assertEqual(evidence["comparison"]["roles"]["planner"]["candidate"]["weight_policy"], "float")
            work = {row["arm"]: row["work"]["planner"] for row in evidence["samples"]}
            self.assertLess(work["candidate"]["peak_stage_cache_bytes"], work["baseline"]["peak_stage_cache_bytes"])
            trials = json.loads((reports / "warm" / "trials.json").read_text())["trials"]
            trial = next(row for row in trials if row["arm"] == "candidate")
            sample = json.loads((reports / "warm" / f"sample-{identity(trial['id'])}.json").read_text())
            self.assertEqual({stage["kv_bits"] for stage in sample["result"]["stages"]}, {4})
