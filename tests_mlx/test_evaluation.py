import unittest

from recursive_mas.metrics import score_choice, score_math
from recursive_mlx.benchmark.report import (
    TimingPair,
    exact_upper_loss_bound,
    paired_quality,
    paired_timing,
)


class StrictMathTests(unittest.TestCase):
    def test_exact_rationals_in_bounded_arithmetic(self):
        cases = (
            (r"Work here. Therefore $\boxed{-\frac{2+1}{2^2}}$.", "-0.75"),
            ("Final Answer: (3 - .5) / 2", "1.25e0"),
            ("-2^2", "-4"),
            (r"\(\frac{3}{2^{3}}\)", "0.375"),
            ("(-2)^2", "4"),
            ("1,234.50", "Work here.\n#### 2469/2"),
            ("0.1 + 0.2", "3/10"),
            ("1.00000000000000000000000001", "100000000000000000000000001/10^26"),
        )
        for prediction, gold in cases:
            with self.subTest(prediction=prediction, gold=gold):
                result = score_math(prediction, gold)
                self.assertTrue(result.correct)
                self.assertEqual((result.prediction_status, result.gold_status), ("ok", "ok"))

    def test_does_not_truncate_strip_digits_or_round(self):
        for prediction, gold in (("1.2", "1.9"), ("-2", "2"), ("1/2", "1/3"),
                                 ("1.00000000000000000000000001", "1")):
            with self.subTest(prediction=prediction, gold=gold):
                result = score_math(prediction, gold)
                self.assertFalse(result.correct)
                self.assertEqual(result.prediction_status, "ok")

    def test_unparseable_math_never_falls_back_to_a_number(self):
        cases = (
            ("", "missing"),
            (r"Final Answer: 2 \boxed{2", "malformed"),
            (r"\boxed{2}}", "malformed"),
            (r"\boxed{2} + 1", "malformed"),
            (r"1 + \boxed{2}", "malformed"),
            (r"\\boxed{2}", "malformed"),
            (r"\boxed{2}\boxed{2}", "ambiguous"),
            ("Final Answer: 2\n" + r"\boxed{3}", "ambiguous"),
            ("Final Answer: 2\nFinal Answer: 3", "ambiguous"),
            (r"\boxed{\sqrt{4}}", "unsupported"),
            ("answer is 2", "unsupported"),
            ("2/0", "malformed"),
            ("2 ^", "malformed"),
        )
        for prediction, status in cases:
            with self.subTest(prediction=prediction):
                result = score_math(prediction, "2")
                self.assertFalse(result.correct)
                self.assertEqual(result.prediction_status, status)
        self.assertEqual(score_math("2", "x=2").gold_status, "unsupported")
        self.assertFalse(score_math("2", "x=2").correct)

    def test_parser_budgets_report_failure_instead_of_evaluating(self):
        for prediction in (
            "(" * 40 + "1" + ")" * 40,
            "1e1000000000",
            "2 ^ (2 ^ (2 ^ 6))",
            "9" * 200,
            "1+" * 200 + "1",
            " " * 40_000 + "1",
        ):
            with self.subTest(length=len(prediction)):
                result = score_math(prediction, "1")
                self.assertFalse(result.correct)
                self.assertEqual(result.prediction_status, "limit_exceeded")


class StrictChoiceTests(unittest.TestCase):
    def test_explicit_unambiguous_choices(self):
        for prediction in ("a", "[A]", "(a).", r"Final Choice: $\boxed{A}$.",
                           r"Reasoning mentions B and C. Thus \boxed{A}."):
            with self.subTest(prediction=prediction):
                self.assertTrue(score_choice(prediction, "A").correct)
        self.assertTrue(score_choice("E", "E", choices="ABCDE").correct)
        self.assertEqual(score_choice("E", "E").gold_status, "unsupported")

    def test_no_default_prefix_scoring_or_ambiguous_choice(self):
        cases = (
            ("", "missing"),
            ("Unknown", "unsupported"),
            ("A plausible explanation", "unsupported"),
            ("A or B", "ambiguous"),
            ("A/B", "ambiguous"),
            ("[A)", "malformed"),
            ("Final Choice: A or B", "ambiguous"),
            ("Final Choice: A\nFinal Choice: B", "ambiguous"),
            (r"A or \boxed{B}", "ambiguous"),
            (r"(B) / \boxed{A}", "ambiguous"),
            ("Final Choice: B\n" + r"\boxed{A}", "ambiguous"),
            (r"\boxed{A or B}", "ambiguous"),
            (r"\boxed{A}\boxed{B}", "ambiguous"),
        )
        for prediction, status in cases:
            with self.subTest(prediction=prediction):
                result = score_choice(prediction, "A")
                self.assertFalse(result.correct)
                self.assertEqual(result.prediction_status, status)


class PairedQualityTests(unittest.TestCase):
    def test_exact_one_sided_binomial_bounds(self):
        self.assertAlmostEqual(exact_upper_loss_bound(0, 50), 0.05815507911697227)
        self.assertAlmostEqual(exact_upper_loss_bound(0, 500), 0.0059735515163496)
        # For n=2 and one loss, P(X <= 1) = 1 - p² = 0.05.
        self.assertAlmostEqual(exact_upper_loss_bound(1, 2), 0.95**0.5)
        self.assertEqual(exact_upper_loss_bound(2, 2), 1.0)
        upper = exact_upper_loss_bound(1, 500)
        self.assertAlmostEqual((1 - upper)**499 * (1 - upper + 500 * upper), 0.05)

    def test_zero_loss_qualification_requires_independent_prompt_count(self):
        ids = tuple(str(i) for i in range(500))
        # Zero losses pass only when 1 - 0.05**(1/n) <= 0.01, i.e. n >= 299.
        for n, status in ((50, "inconclusive"), (100, "inconclusive"), (298, "inconclusive"),
                          (299, "pass"), (500, "pass")):
            with self.subTest(n=n):
                selected = ids[:n]
                correct = dict.fromkeys(selected, True)
                self.assertEqual(paired_quality(selected, correct, correct, synthetic=False).status, status)
        with self.assertRaises(ValueError):
            paired_quality(("a",) * 500, {"a": True}, {"a": True}, synthetic=False)
        with self.assertRaises(ValueError):
            paired_quality(("a",), {"unplanned": True}, {"a": True}, synthetic=False)

    def test_failed_or_missing_arms_are_imputed_against_candidate(self):
        ids = ("both", "neither", "win", "loss", "missing_candidate", "missing_baseline",
               "missing_both", "candidate_observed", "baseline_observed")
        baseline = {"both": True, "neither": False, "win": False, "loss": True,
                    "missing_candidate": True, "candidate_observed": None,
                    "baseline_observed": False}
        candidate = {"both": True, "neither": False, "win": True, "loss": False,
                     "missing_candidate": None, "missing_baseline": False,
                     "candidate_observed": True}
        report = paired_quality(ids, baseline, candidate, synthetic=False)
        self.assertEqual(report.distinct_prompts, 9)
        self.assertEqual((report.both_correct, report.both_wrong, report.wins, report.losses), (2, 2, 1, 4))
        self.assertEqual((report.baseline_missing, report.candidate_missing), (3, 3))
        self.assertGreater(report.loss_upper95, report.losses / 9)
        self.assertNotEqual(report.status, "pass")

    def test_observed_losses_can_fail_even_when_candidate_has_more_wins(self):
        ids = [str(i) for i in range(100)]
        baseline = {prompt: i < 20 for i, prompt in enumerate(ids)}
        candidate = {prompt: i >= 20 for i, prompt in enumerate(ids)}
        report = paired_quality(ids, baseline, candidate, synthetic=False)
        self.assertEqual((report.wins, report.losses, report.status), (80, 20, "fail"))

    def test_no_evidence_and_synthetic_evidence_never_promote(self):
        empty = paired_quality((), {}, {}, synthetic=False)
        self.assertIsNone(empty.loss_upper95)
        self.assertEqual(empty.status, "inconclusive")
        ids = tuple(str(i) for i in range(500))
        correct = dict.fromkeys(ids, True)
        fixture = paired_quality(ids, correct, correct, synthetic=True)
        self.assertLess(fixture.loss_upper95, .01)
        self.assertEqual(fixture.status, "synthetic-only")


class PairedTimingTests(unittest.TestCase):
    def _report(self, blocks, *, cold=None, warmups=2, synthetic=False):
        if cold is None:
            cold = [TimingPair(f"cold-{i}", 10.0, 20.0) for i in range(10)]
        return paired_timing(blocks, cold, warmups=warmups, seed=42,
                             synthetic=synthetic, resamples=500)

    def test_constant_ratios_preserve_pairing_and_separate_cold_pairs(self):
        blocks = [[TimingPair(f"{block}-{i}", float(2**block * (i + 1)),
                              float(2**block * (i + 1)) / 2)
                   for i in range(20)] for block in range(5)]
        result = self._report(blocks)
        self.assertEqual(result.status, "pass")
        self.assertEqual((result.median_speedup, result.median_speedup_lower95), (2., 2.))
        self.assertEqual((result.p95_ratio, result.p95_ratio_upper95), (.5, .5))
        self.assertEqual((result.cold_median_speedup, result.cold_p95_ratio), (.5, 2.))
        self.assertEqual(self._report(blocks, synthetic=True).status, "synthetic-only")

    def test_bootstrap_resamples_whole_paired_blocks_not_individual_trials(self):
        # Two slow blocks out of five: P(>= 3 slow draws) = .31744, so
        # even though the point median is fast, the lower tail is slow.
        blocks = [[TimingPair(f"{block}-{i}", 1., 2. if block < 2 else .5)
                   for i in range(20)] for block in range(5)]
        result = self._report(blocks)
        self.assertEqual(result.median_speedup, 2.)
        self.assertEqual(result.median_speedup_lower95, .5)
        self.assertEqual(result.p95_ratio_upper95, 2.)
        self.assertNotEqual(result.status, "pass")

    def test_paired_median_is_not_the_ratio_of_arm_medians(self):
        timings = ((100., 1.), (2., 2.), (3., 3.), (4., 4.), (5., 100.))
        blocks = [[TimingPair(f"{block}-{i}", *timings[i % 5]) for i in range(20)]
                  for block in range(5)]
        result = self._report(blocks)
        self.assertEqual(result.median_speedup, 1.)
        self.assertEqual(result.status, "fail")

    def test_tail_gate_is_required_at_passing_median_speed(self):
        blocks = [[TimingPair(f"{block}-{i}", 4., 8.) if i >= 18
                   else TimingPair(f"{block}-{i}", 2., 1.)
                   for i in range(20)] for block in range(5)]
        result = self._report(blocks)
        self.assertEqual(result.median_speedup_lower95, 2.)
        self.assertEqual((result.p95_ratio, result.p95_ratio_upper95), (2., 2.))
        self.assertEqual(result.status, "fail")

    def test_confidence_boundary_is_strict_for_median_and_inclusive_for_tail(self):
        blocks = [[TimingPair(f"{block}-{i}", 1.1 if block < 2 else 1.2, 1.)
                   for i in range(20)] for block in range(5)]
        result = self._report(blocks)
        self.assertEqual((result.median_speedup, result.median_speedup_lower95), (1.2, 1.1))
        self.assertEqual(result.status, "inconclusive")
        tail_boundary = [[TimingPair(f"{block}-{i}", 10., 10.5) if i >= 18
                          else TimingPair(f"{block}-{i}", 1.2, 1.)
                          for i in range(20)] for block in range(5)]
        result = self._report(tail_boundary)
        self.assertEqual((result.median_speedup, result.p95_ratio_upper95), (1.2, 1.05))
        self.assertEqual(result.status, "pass")

    def test_nonfinite_and_nonpositive_durations_are_not_timing_observations(self):
        for seconds in (float("nan"), float("inf"), 0., -1., 10**1000):
            with self.subTest(seconds=seconds):
                with self.assertRaises(ValueError):
                    TimingPair("prompt", seconds, 1.)

    def test_incomplete_and_repeated_trials_cannot_supply_coverage(self):
        repeat = [[TimingPair(str(i), 2., 1.) for i in range(20)] for _ in range(5)]
        result = self._report(repeat)
        self.assertEqual((result.warm_pairs, result.distinct_warm_prompts), (100, 20))
        self.assertEqual(result.status, "inconclusive")
        complete = [[TimingPair(f"{block}-{i}", 2., 1.) for i in range(20)] for block in range(5)]
        self.assertEqual(self._report(complete, warmups=1).status, "inconclusive")
        self.assertEqual(self._report(complete, cold=[]).status, "inconclusive")
        cold = [TimingPair(f"cold-{i}", 2., 1.) for i in range(10)]
        cold[0] = TimingPair("cold-0", None, 1.)
        result = self._report(complete, cold=cold)
        self.assertEqual((result.cold_pairs, result.incomplete_cold_pairs), (10, 1))
        self.assertEqual((result.cold_median_speedup, result.status), (None, "inconclusive"))
        complete[0][0] = TimingPair("0-0", 2., None)
        incomplete = self._report(complete)
        self.assertEqual((incomplete.warm_pairs, incomplete.incomplete_warm_pairs), (100, 1))
        self.assertIsNone(incomplete.median_speedup_lower95)
        self.assertEqual(incomplete.status, "inconclusive")
