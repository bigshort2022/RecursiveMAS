import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from recursive_mlx.admission import accelerator_lease
from recursive_mlx.bundle import sha256, validate_bundle
from recursive_mlx.resources import admit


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
                                        timeout=12, capture_output=True, text=True)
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
