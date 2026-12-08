import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from mas_guide import cli, evaluate, report, steps
from mas_guide import state as st
from mas_guide.errors import StateError
from mas_guide.state import settings_hash

from tests_guide.test_steps import complete, fresh, receipt

SET_HASHES = {"math500": "a" * 64, "ito": "b" * 64}


def sets(results, bundle_id="c" * 64, settings=None, grader="9" * 64, mlx="0.29.0"):
    """Receipt details.sets from {set: (correct, n)}."""
    return {"sets": {
        name: {
            "n": n, "correct": correct, "accuracy": f"{correct / n:.4f}",
            "set_hash": SET_HASHES[name], "bundle_id": bundle_id,
            "settings_hash": settings or settings_hash(), "mlx_run_identity": "d" * 64,
            "mlx_runtime": {
                "port_version": "0.1", "mlx_enable_tf32": "0",
                "source": {evaluate.GRADER_SOURCE: grader, "engine.py": "8" * 64},
                "dependencies": {"mlx": mlx, "mlx-lm": "0.28.0"},
            },
        }
        for name, (correct, n) in results.items()
    }}


def schema_two(details, evaluator):
    """Schema 2 rows bind the independent evaluator hash and record no legacy grader source."""
    for row in details["sets"].values():
        row["evaluator_sha256"] = evaluator
        del row["mlx_runtime"]["source"][evaluate.GRADER_SOURCE]
    return details


def with_receipt(state, step_id, details):
    made = receipt(state, step_id)
    made["details"] = details
    steps.record_receipt(state, step_id, made)


def state_with(baseline=None, evaluation=None):
    state = fresh()
    complete(state, ["preflight", "smoke"])
    if baseline is not None:
        with_receipt(state, "baseline", baseline)
    if evaluation is not None:
        complete(state, ["inner_planner", "inner_critic", "inner_solver", "outer", "transfer"])
        with_receipt(state, "evaluation", evaluation)
    return state


class WilsonTest(unittest.TestCase):
    def test_known_values(self):
        for correct, n, expected in (
            (50, 100, ("0.4038", "0.5962")),
            (0, 10, ("0.0000", "0.2775")),
            (10, 10, ("0.7225", "1.0000")),
            (81, 263, ("0.2553", "0.3662")),
        ):
            with self.subTest(correct=correct, n=n):
                low, high = report.wilson(correct, n)
                self.assertEqual((f"{low:.4f}", f"{high:.4f}"), expected)
        self.assertEqual(report.Z95, 1.959963984540054)


class ReportTest(unittest.TestCase):
    def test_baseline_only(self):
        state = state_with(baseline=sets({"math500": (50, 100), "ito": (3, 12)}))
        out = report.report(state)
        self.assertNotIn("pass", json.dumps(out).replace("pass/fail", ""))
        self.assertEqual(list(out["sets"]), ["math500", "ito"])
        math = out["sets"]["math500"]
        self.assertEqual(math["evaluation"], None)
        self.assertEqual(math["difference"], None)
        self.assertEqual(math["baseline"]["status"], "done")
        self.assertEqual(math["baseline"]["accuracy"], "0.5000")
        self.assertEqual(math["baseline"]["wilson95"], ["0.4038", "0.5962"])
        self.assertEqual((math["baseline"]["n"], math["baseline"]["correct"]), (100, 50))

    def test_schema_two_sides_compare_on_their_evaluator_hash(self):
        baseline = schema_two(sets({"math500": (50, 100), "ito": (3, 12)}), "7" * 64)
        same = schema_two(sets({"math500": (60, 100), "ito": (6, 12)}), "7" * 64)
        out = report.report(state_with(baseline=baseline, evaluation=same))
        self.assertEqual(out["sets"]["math500"]["difference"], "+0.1000")
        self.assertEqual(out["sets"]["ito"]["evaluation"]["accuracy"], "0.5000")
        other = schema_two(sets({"math500": (60, 100), "ito": (6, 12)}), "6" * 64)
        with self.assertRaises(StateError) as ctx:
            report.report(state_with(baseline=baseline, evaluation=other))
        self.assertEqual(ctx.exception.code, "runtime_mismatch")

    def test_baseline_and_evaluation(self):
        state = state_with(
            baseline=sets({"math500": (50, 100), "ito": (3, 12)}),
            evaluation=sets({"math500": (62, 100), "ito": (2, 12)}, bundle_id="e" * 64),
        )
        out = report.report(state)
        math, ito = out["sets"]["math500"], out["sets"]["ito"]
        self.assertEqual(math["evaluation"]["accuracy"], "0.6200")
        self.assertEqual(math["evaluation"]["bundle_id"], "e" * 64)
        self.assertEqual(math["difference"], "+0.1200")
        self.assertEqual(ito["difference"], "-0.0833")
        low, high = report.wilson(62, 100)
        self.assertEqual(math["evaluation"]["wilson95"], [f"{low:.4f}", f"{high:.4f}"])
        self.assertIn("no pass/fail verdict", out["note"])
        self.assertEqual(out["warnings"], [])
        self.assertEqual(math["baseline"]["mlx_dependencies"],
                         {"mlx": "0.29.0", "mlx-lm": "0.28.0"})

    def test_other_grader_is_refused_other_versions_are_warned(self):
        base = sets({"math500": (50, 100), "ito": (3, 12)})
        other = sets({"math500": (62, 100), "ito": (2, 12)}, grader="0" * 64)
        with self.assertRaises(StateError) as ctx:
            report.report(state_with(baseline=base, evaluation=other))
        self.assertEqual(ctx.exception.code, "runtime_mismatch")
        self.assertIn(evaluate.GRADER_SOURCE, ctx.exception.message)
        other = sets({"math500": (62, 100), "ito": (2, 12)}, mlx="0.30.0")
        out = report.report(state_with(baseline=base, evaluation=other))
        self.assertEqual(out["warnings"],
                         ["MLX dependency mlx differs: Baseline 0.29.0, Evaluation 0.30.0"])
        self.assertEqual(out["sets"]["math500"]["difference"], "+0.1200")

    def test_runtime_source_and_port_drift_are_visible(self):
        base = sets({"math500": (50, 100), "ito": (3, 12)})
        other = sets({"math500": (62, 100), "ito": (2, 12)})
        for row in other["sets"].values():
            row["mlx_runtime"]["port_version"] = "0.2"
            row["mlx_runtime"]["source"]["engine.py"] = "7" * 64
        warnings = report.report(state_with(baseline=base, evaluation=other))["warnings"]
        self.assertEqual(len(warnings), 2)
        self.assertTrue(any("engine.py" in w for w in warnings))
        self.assertTrue(any("port version" in w for w in warnings))

    def test_refuses_different_settings_or_sets(self):
        base = sets({"math500": (50, 100), "ito": (3, 12)})
        other = sets({"math500": (62, 100), "ito": (2, 12)}, settings="f" * 64)
        with self.assertRaises(StateError) as ctx:
            report.report(state_with(baseline=base, evaluation=other))
        self.assertEqual(ctx.exception.code, "settings_mismatch")
        other = sets({"math500": (62, 100), "ito": (2, 12)})
        other["sets"]["ito"]["set_hash"] = "0" * 64
        with self.assertRaises(StateError) as ctx:
            report.report(state_with(baseline=base, evaluation=other))
        self.assertEqual(ctx.exception.code, "set_mismatch")

    def test_needs_a_baseline_receipt_with_both_sets(self):
        with self.assertRaises(StateError) as ctx:
            report.report(state_with())
        self.assertEqual(ctx.exception.code, "no_baseline")
        with self.assertRaises(StateError) as ctx:
            report.report(state_with(baseline=sets({"math500": (1, 2)})))
        self.assertEqual(ctx.exception.code, "invalid_receipt")
        no_runtime = sets({"math500": (1, 2), "ito": (1, 2)})
        del no_runtime["sets"]["ito"]["mlx_runtime"]
        with self.assertRaises(StateError) as ctx:
            report.report(state_with(baseline=no_runtime))
        self.assertEqual(ctx.exception.code, "invalid_receipt")


class ReportCliTest(unittest.TestCase):
    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            st.save_state(path, state_with(baseline=sets({"math500": (5, 10), "ito": (1, 4)})))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = cli.main(["report", "--state", str(path)])
            result = json.loads(out.getvalue())
        self.assertEqual(code, 0, result)
        self.assertEqual(result["state"], str(path))
        self.assertEqual(result["sets"]["ito"]["baseline"]["accuracy"], "0.2500")
        self.assertIsNone(result["sets"]["ito"]["evaluation"])


if __name__ == "__main__":
    unittest.main()
