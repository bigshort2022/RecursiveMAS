"""Exercise actual CLI dispatch for release-candidate campaign axes and soak."""
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from recursive_mas.contracts import identity
from test_benchmark import MEMORY, _arm, _benchmark, _cli, _inputs, _protocol
from test_quantization import make_base
from test_worker_profiles import build


class ReleaseCampaignTests(unittest.TestCase):
    def test_worker_soak_caps_trials_without_converting_repeats_to_quality(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = build(root / 'models')
            source, _ = _inputs(root)
            protocol = root / 'campaign.json'
            arm = _arm(bundle)
            raw = _protocol(source, protocol, comparison='kv', arms={'baseline': {**arm, 'cache': 'uncached'},
                                                                  'candidate': arm})
            args = ('soak', '--protocol', protocol, '--allow-unqualified', '--memory-budget-bytes', MEMORY,
                    '--max-context', 256, '--max-tokens', 2, '--latent-steps', 2, '--rounds', 2,
                    '--timeout-s', 120, '--duration-s', 100, '--trial-limit', 2)
            completed = _cli(self, *args, '--output', root / 'soak')
            self.assertEqual((completed['worker_exit'], completed['status'], completed['completed']),
                             (0, 'synthetic_only', 2))
            proof = json.loads((root / 'soak' / 'soak.json').read_text())
            self.assertEqual(proof['run_hash'], completed['run_hash'])
            self.assertEqual(len(proof['host_observations']), 2)
            self.assertGreater(proof['work']['decoder_positions'], 0)
            raw['synthetic'] = False
            protocol.write_text(json.dumps(raw))
            denied = _cli(self, *args, '--output', root / 'short-real', code=1)
            self.assertIn('at least 1800 seconds', denied['error']['message'])
            self.assertFalse((root / 'short-real').exists())

    def test_soak_observes_host_memory_without_readmitting_its_resident_models(self):
        from unittest import mock

        import mlx.core as mx

        from recursive_mas.contracts import Budget, Limits, RunRequest
        from recursive_mlx import resources
        from recursive_mlx.admission import CapacityError
        from recursive_mlx.benchmark.soak import soak

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = build(root / 'models')
            source, _ = _inputs(root)
            protocol = root / 'campaign.json'
            arm = _arm(bundle)
            raw = _protocol(source, protocol, comparison='kv', arms={'baseline': {**arm, 'cache': 'uncached'},
                                                                  'candidate': arm})
            limits = Limits(**raw['limits'])
            request = RunRequest('soak', limits, config=str(protocol), output=str(root / 'soak'),
                                 memory_budget_bytes=MEMORY, reserve_bytes=raw['reserve_bytes'],
                                 allow_unqualified=True, soak_duration_s=100, soak_trial_limit=2)
            budget = Budget(limits)
            budget.memory_budget_bytes = MEMORY

            # Once the worker's models are resident only about the budget itself is free,
            # so re-admitting budget + reserve would refuse the soak that already holds it.
            def probe(argv, timeout):
                if argv[0].endswith('sysctl'):
                    return str(100 * MEMORY).encode()
                return b'System-wide memory free percentage: 1%'

            memory_limit, cache_limit = mx.set_memory_limit(MEMORY), mx.set_cache_limit(0)
            try:
                with mock.patch.object(resources.subprocess, 'check_output', side_effect=probe):
                    with self.assertRaises(CapacityError):
                        resources.admit(MEMORY, raw['reserve_bytes'])
                    result = soak(request, budget, lambda _: None)
            finally:
                mx.set_memory_limit(memory_limit)
                mx.set_cache_limit(cache_limit)
            self.assertEqual(result['completed'], 2)
            proof = json.loads((root / 'soak' / 'soak.json').read_text())
            self.assertEqual([row['reported_free_percent'] for row in proof['host_observations']], [1, 1])

    def test_fixture_campaign_drives_warm_cold_soak_and_independent_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = build(root / "models")
            source, gold = _inputs(root)
            protocol, output = root / "profile.json", root / "run"
            _protocol(source, protocol, comparison="kv",
                      arms={"baseline": _arm(manifest, cache="uncached"), "candidate": _arm(manifest)})
            plan = root / "evaluation-plan.json"
            frozen = _cli(self, "freeze-evaluation", "--protocol", protocol, "--gold", gold,
                          "--output", plan, "--policy", "strict-math-v2")
            child = subprocess.run([
                sys.executable, "-B", "-m", "recursive_mlx.benchmark.campaign",
                "--protocol", str(protocol), "--gold", str(gold), "--output", str(output),
                "--evaluation-plan", str(plan),
                "--trial-limit", "2", "--fixture",
            ], text=True, capture_output=True, timeout=240)
            self.assertEqual(child.returncode, 0, (child.stdout, child.stderr))
            result = json.loads(child.stdout)
            self.assertEqual((result["qualification"], result["soak"]["status"]), ("synthetic_only", "synthetic_only"))
            score = json.loads((output / "evaluation.json").read_text())
            self.assertEqual(score["timing"]["incomplete_cold_pairs"], 0)
            self.assertEqual(score["evaluator_hash"], frozen["evaluator_hash"])
            self.assertEqual(score["evaluator_policy"], "strict-math-v2")
            self.assertEqual(score["evaluation_plan_id"], identity(frozen))
            # Every executed phase, warm and cold, carries the plan it was bound to before inference.
            phases = sorted(p for p in (output / "trials").iterdir() if (p / "run.json").is_file())
            self.assertEqual(len(phases), 3)
            for phase in phases:
                run = json.loads((phase / "run.json").read_text())
                self.assertEqual(run["identity"]["evaluation_plan_id"], identity(frozen))
            legacy_file = root / "legacy-score.json"
            legacy = _cli(self, "qualify", "--protocol", protocol, "--reports", output / "trials",
                          "--gold", gold, "--output", legacy_file, code=1)
            self.assertIn("not bound to this evaluation plan", legacy["error"]["message"])
            self.assertFalse(legacy_file.exists())
            gold.write_text('{"test":"5"}')
            invalid = root / "invalid-score.json"
            failed = _cli(self, "qualify", "--protocol", protocol, "--reports", output / "trials",
                          "--gold", gold, "--output", invalid, "--evaluation-plan", plan, code=1)
            self.assertIn("evaluation plan does not match", failed["error"]["message"])
            self.assertFalse(invalid.exists())

    def test_only_receipts_bound_before_inference_are_scored_under_their_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = build(root / "models")
            source, gold = _inputs(root)
            protocol = root / "profile.json"
            _protocol(source, protocol, comparison="kv",
                      arms={"baseline": _arm(manifest, cache="uncached"), "candidate": _arm(manifest)})

            def qualify(reports, plan, name, code=0):
                extra = ("--evaluation-plan", plan) if plan else ()
                out = _cli(self, "qualify", "--protocol", protocol, "--reports", reports, "--gold", gold,
                           "--output", root / name, *extra, code=code)
                self.assertEqual((root / name).exists(), code == 0)
                return out

            unbound = root / "unbound"
            unbound.mkdir()
            _benchmark(self, protocol, unbound / "warm")
            plan = root / "plan.json"
            frozen = _cli(self, "freeze-evaluation", "--protocol", protocol, "--gold", gold,
                          "--output", plan, "--policy", "strict-math-v2")
            # A plan frozen after inference cannot promote earlier receipts into prospective observations.
            late = qualify(unbound, plan, "late.json", code=1)
            self.assertIn("not bound to this evaluation plan", late["error"]["message"])
            qualify(unbound, None, "historical.json")

            bound = root / "bound"
            bound.mkdir()
            _benchmark(self, protocol, bound / "warm", "--evaluation-plan", plan)
            qualify(bound, plan, "prospective.json")
            report = json.loads((root / "prospective.json").read_text())
            self.assertEqual(report["evaluation_plan_id"], identity(frozen))
            run = json.loads((bound / "warm" / "run.json").read_text())
            self.assertEqual(run["identity"]["evaluation_plan_id"], identity(frozen))
            # Evaluation policy stays out of numerical generation identity.
            generation = [[row["generation_run_id"] for row in json.loads((r / "warm" / "trials.json").read_text())["trials"]]
                          for r in (unbound, bound)]
            self.assertEqual(generation[0], generation[1])

            self.assertIn("not bound", qualify(bound, None, "absent.json", code=1)["error"]["message"])
            other = root / "v1-plan.json"
            _cli(self, "freeze-evaluation", "--protocol", protocol, "--gold", gold,
                 "--output", other, "--policy", "strict-exact-v1")
            self.assertIn("not bound", qualify(bound, other, "other.json", code=1)["error"]["message"])
            # Reused receipts keep their bound plan and remain the same observation, never a new one.
            reused = root / "reused"
            reused.mkdir()
            shutil.copytree(bound / "warm", reused / "warm")
            self.assertIn("not bound", qualify(reused, other, "reused-other.json", code=1)["error"]["message"])
            qualify(reused, plan, "reused.json")
            copy = json.loads((root / "reused.json").read_text())
            self.assertEqual((copy["observation_id"], copy["evaluation_id"]),
                             (report["observation_id"], report["evaluation_id"]))

            changed = root / "changed.json"
            changed.write_text(json.dumps({**frozen, "answer_kinds": {"test": "solution_set"}}))
            self.assertIn("does not match", qualify(bound, changed, "changed-score.json", code=1)["error"]["message"])
            refused = _benchmark(self, protocol, root / "changed-run", "--evaluation-plan", changed, code=1)
            self.assertIn("does not match", refused["error"]["message"])
            self.assertFalse((root / "changed-run").exists())
            # No resume: an existing receipt root is never reopened, with or without a plan.
            _benchmark(self, protocol, bound / "warm", "--evaluation-plan", plan, code=1)

    def test_plan_records_solution_sets_declared_by_the_frozen_question(self):
        from recursive_mlx.benchmark.evaluate import evaluation_inputs
        from recursive_mlx.benchmark.protocol import load_protocol

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = build(root / "models")
            arms = {"baseline": _arm(manifest, cache="uncached"), "candidate": _arm(manifest)}
            cases = (("Find all solutions to $x^2 = x + 6.$ Enter all the solutions, separated by commas.",
                      {"test": "solution_set"}, True),
                     ("Find the ordered coordinates of the vertex.", {}, False))
            for index, (question, kinds, accepted) in enumerate(cases):
                with self.subTest(question=question):
                    source, gold = root / f"input-{index}.json", root / f"gold-{index}.json"
                    source.write_text(json.dumps([{"id": "warmup", "question": "1+1?"},
                                                  {"id": "test", "question": question}]))
                    gold.write_text('{"test": "-2, 3"}')
                    protocol, plan = root / f"protocol-{index}.json", root / f"plan-{index}.json"
                    _protocol(source, protocol, comparison="kv", arms=arms)
                    frozen = _cli(self, "freeze-evaluation", "--protocol", protocol, "--gold", gold,
                                  "--output", plan, "--policy", "strict-math-v2")
                    self.assertEqual(frozen["answer_kinds"], kinds)
                    _, grade, _ = evaluation_inputs(load_protocol(protocol), gold, plan)
                    self.assertEqual(grade("test", r"\boxed{3, -2}").correct, accepted)
                    self.assertTrue(grade("test", r"\boxed{-2, 3}").correct)
                    self.assertFalse(grade("test", r"\boxed{-2, 3, 4}").correct)

    def test_gold_preflight_uses_the_question_declared_kind_that_will_score_it(self):
        from recursive_mlx.benchmark.evaluate import evaluation_inputs, load_gold
        from recursive_mlx.benchmark.protocol import load_protocol

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = build(root / "models")
            arms = {"baseline": _arm(manifest, cache="uncached"), "candidate": _arm(manifest)}
            source, protocol = root / "input.json", root / "protocol.json"
            source.write_text(json.dumps([{"id": "warmup", "question": "1+1?"},
                                          {"id": "test", "question": "Solve $|x| < 3$. Express your answer in "
                                                                     "interval notation."}]))
            _protocol(source, protocol, comparison="kv", arms=arms)
            frozen_protocol = load_protocol(protocol)
            # An interval has ordered bounds and two endpoints, and a finite set is not an interval.
            for index, answer in enumerate(("(5, 2)", "(1, 2, 3)", r"\{-3, 3\}", r"\pm 3")):
                with self.subTest(gold=answer):
                    gold, plan = root / f"bad-gold-{index}.json", root / f"bad-plan-{index}.json"
                    gold.write_text(json.dumps({"test": answer}))
                    refused = _cli(self, "freeze-evaluation", "--protocol", protocol, "--gold", gold,
                                   "--output", plan, "--policy", "strict-math-v2", code=1)
                    self.assertIn("not scoreable", refused["error"]["message"])
                    self.assertFalse(plan.exists())
                    with self.assertRaisesRegex(ValueError, "not scoreable"):
                        load_gold(gold, frozen_protocol, policy="strict-math-v2", kinds={"test": "interval"})
                    if answer in ("(5, 2)", "(1, 2, 3)"):
                        load_gold(gold, frozen_protocol, policy="strict-math-v2")
            gold, plan = root / "gold.json", root / "plan.json"
            gold.write_text(json.dumps({"test": "(-3, 3)"}))
            frozen = _cli(self, "freeze-evaluation", "--protocol", protocol, "--gold", gold,
                          "--output", plan, "--policy", "strict-math-v2")
            self.assertEqual(frozen["answer_kinds"], {"test": "interval"})
            _, grade, _ = evaluation_inputs(frozen_protocol, gold, plan)
            self.assertTrue(grade("test", r"\boxed{x \in (-3, 3)}").correct)
            self.assertFalse(grade("test", r"\boxed{[-3, 3]}").correct)
            self.assertEqual(grade("test", r"\boxed{(-3, 3)}").gold_status, "ok")
            # Without the request, the same open-pair gold may be a point: interval answers stay unresolved.
            untyped, untyped_protocol = root / "untyped.json", root / "untyped-protocol.json"
            untyped.write_text(json.dumps([{"id": "warmup", "question": "1+1?"},
                                           {"id": "test", "question": "Find the ordered coordinates of the vertex."}]))
            _protocol(untyped, untyped_protocol, comparison="kv", arms=arms)
            untyped_plan = root / "untyped-plan.json"
            frozen = _cli(self, "freeze-evaluation", "--protocol", untyped_protocol, "--gold", gold,
                          "--output", untyped_plan, "--policy", "strict-math-v2")
            self.assertEqual(frozen["answer_kinds"], {})
            _, grade, _ = evaluation_inputs(load_protocol(untyped_protocol), gold, untyped_plan)
            for answer in (r"\boxed{x \in (-3, 3)}", r"\boxed{(-3, 0]\cup[0, 3)}"):
                with self.subTest(answer=answer):
                    score = grade("test", answer)
                    self.assertEqual((score.correct, score.prediction_status), (False, "unsupported"))
            self.assertTrue(grade("test", r"\boxed{(-3, 3)}").correct)
            self.assertEqual(grade("test", r"\boxed{(3, -3)}").prediction_status, "ok")

    def test_tied_head_float_exception_keeps_exact_artifact_coverage(self):
        from test_quantization import admitted_cpu

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / 'model', root / 'mixed'
            with admitted_cpu():
                make_base(source, tied=True)
            args = ('quantize-base', '--source', source, '--bits', 4, '--memory-budget-bytes', MEMORY)
            summary = _cli(self, *args, '--output', output, '--keep-float', 'model.embed_tokens')
            self.assertGreater(summary['coverage']['quantized_weights'], 0)
            proof = json.loads((output / 'conversion.json').read_text())
            self.assertEqual(proof['float_exceptions'], ['model.embed_tokens'])
            self.assertEqual(proof['modules']['model.embed_tokens']['mode'], 'float')
            self.assertEqual(proof['modules']['model.embed_tokens']['exclusion'], 'requested_float')
            self.assertNotIn('lm_head', proof['modules'])
            denied = _cli(self, *args, '--output', root / 'wrong', '--keep-float', 'lm_head', code=1)
            self.assertIn('preserving model.embed_tokens', denied['error']['message'])
            self.assertFalse((root / 'wrong').exists())

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'paired reference environment unavailable')
    def test_same_host_cpu_reference_worker_records_independent_runtime_and_exact_work(self):
        from test_reference_arm import make_reference_bundle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = make_reference_bundle(root / 'models')
            source, gold = _inputs(root)
            protocol, reports = root / 'protocol.json', root / 'reports'
            reports.mkdir()
            arm = _arm(bundle, cache='uncached')
            raw = _protocol(source, protocol, comparison='pytorch',
                            arms={'baseline': {**arm, 'backend': 'torch-cpu'}, 'candidate': arm})
            raw['limits']['max_context'] = 2048
            protocol.write_text(json.dumps(raw))
            _benchmark(self, protocol, reports / 'warm', '--max-context', 2048)
            root_record = reports / 'warm'
            warm = json.loads((root_record / 'trials.json').read_text())
            self.assertEqual(warm['residency']['resident_bundle_count'], 2)
            observed = {}
            for row in warm['trials']:
                if row['block'] == 0:
                    observed[row['arm']] = json.loads((root_record / f"sample-{identity(row['id'])}.json").read_text())['result']
            self.assertEqual(observed['baseline']['backend'], 'torch')
            self.assertEqual(observed['baseline']['device'], 'cpu')
            self.assertEqual(observed['candidate']['backend'], 'mlx')
            self.assertEqual(observed['baseline']['token_ids'], observed['candidate']['token_ids'])
            score = root / 'torch-score.json'
            result = _cli(self, 'qualify', '--protocol', protocol, '--reports', reports, '--gold', gold,
                          '--output', score)
            self.assertEqual(result['qualification'], 'synthetic_only')
            report = json.loads(score.read_text())
            self.assertEqual(report['comparison']['attribution'], 'same_host_backend_and_device')
            baseline = report['pytorch_baseline']
            self.assertEqual((baseline['device'], baseline['num_threads'], baseline['num_interop_threads']),
                             ('cpu', 1, 1))
            self.assertIn('intra-op threads=1', baseline['label'])
            self.assertIn('not tuned PyTorch performance', baseline['label'])
            self.assertEqual(report['parity_failures'], [])
