"""Tests for the Itô Set generator and the frozen ``inference/dataset/ito_v1.json``.

Generator tests need sympy and numpy (dev-time dependencies of the generator);
run them with::

    uv run --no-project --python 3.12 --with sympy==1.14.0 --with numpy==2.5.2 \\
        python -m unittest tests_guide.test_ito_set

The frozen-set tests are stdlib-only and always run.
"""

import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "generate_ito_set.py"
DATASET = ROOT / "inference" / "dataset" / "ito_v1.json"
INFERENCE_DIR = ROOT / "inference"

if str(INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(INFERENCE_DIR))

from inference_utils.answer_grading import grade_numeric  # noqa: E402

HAVE_SYMPY = all(importlib.util.find_spec(name) for name in ("sympy", "numpy"))
FAMILIES = ("ito_lemma", "bm_moments", "ito_isometry", "gbm", "ou", "qv_product")
FAMILY_COUNTS_500 = (84, 84, 83, 83, 83, 83)
INSTRUCTION = (
    "Give your final answer as a decimal number (at least 6 significant figures) "
    "inside \\boxed{}."
)
REJECTION_REASONS = {"duplicate", "magnitude", "monte_carlo", "precision", "discretisation"}


def _load_generator():
    spec = importlib.util.spec_from_file_location("generate_ito_set", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run_generator(out: Path, hash_seed: str, *extra: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONHASHSEED=hash_seed)
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--seed", "7", "--n", "12", "--mc-paths", "200000",
         "--out", str(out), *extra],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
    )


@unittest.skipUnless(HAVE_SYMPY, "sympy and numpy are needed to run the generator")
class GeneratorDeterminismTest(unittest.TestCase):
    def test_family_sizes(self):
        generator = _load_generator()
        self.assertEqual(generator.family_sizes(500), list(FAMILY_COUNTS_500))
        self.assertEqual(generator.family_sizes(7), [2, 1, 1, 1, 1, 1])
        self.assertEqual(generator.family_sizes(12), [2] * 6)

    def test_same_seed_is_byte_identical_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp, "a", "ito_v1.json"), Path(tmp, "b", "ito_v1.json")
            # Different hash seeds: output must not depend on set/dict hash order.
            for out, hash_seed in ((first, "1"), (second, "2")):
                result = _run_generator(out, hash_seed)
                self.assertEqual(result.returncode, 0, result.stderr)
            data = first.read_bytes()
            self.assertEqual(data, second.read_bytes())

            payload = json.loads(data)
            self.assertEqual(len(payload["problems"]), 12)
            self.assertEqual(payload["header"]["families"], dict.fromkeys(FAMILIES, 2))

            again = _run_generator(first, "1")
            self.assertNotEqual(again.returncode, 0)
            self.assertIn("refusing to overwrite", again.stderr)
            self.assertEqual(first.read_bytes(), data)

    def test_out_must_be_versioned(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = _run_generator(Path(tmp, "ito.json"), "0")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("ito_v<N>.json", result.stderr)


@unittest.skipUnless(HAVE_SYMPY, "sympy and numpy are needed to run the generator")
class HandCheckedFamilyTest(unittest.TestCase):
    """One problem per family against an independently written closed form."""

    @classmethod
    def setUpClass(cls):
        cls.g = _load_generator()
        cls.R = cls.g.sp.Rational

    def assert_matches(self, problem, expected: float, paths: int = 200_000):
        self.assertTrue(math.isclose(float(problem.exact), expected, rel_tol=1e-12))
        self.assertTrue(
            math.isclose(float(self.g.format_answer(problem.exact)), expected, rel_tol=1e-14)
        )
        self.assertTrue(problem.question.endswith(INSTRUCTION))
        rng = self.g.np.random.Generator(self.g.np.random.PCG64(2026))
        mc = problem.estimate(rng, paths)
        self.assertLessEqual(abs(mc.mean - expected), 4 * mc.se, mc)

    def test_ito_lemma_cube(self):
        # d(W^3) = 3 W^2 dW + 3 W dt
        w = 1.5
        cube = self.g.x**3
        self.assert_matches(self.g.ito_lemma_problem(cube, self.R(3, 2), "drift"), 3 * w)
        self.assert_matches(self.g.ito_lemma_problem(cube, self.R(3, 2), "diffusion"), 3 * w**2)

    def test_brownian_even_moment(self):
        # E[W_t^{2k}] = (2k-1)!! t^k
        t = 1.5
        problem = self.g.bm_shift_moment_problem(0, 4, self.R(3, 2))
        self.assert_matches(problem, 3 * t**2)
        self.assert_matches(self.g.bm_shift_moment_problem(0, 6, 1), 15.0, paths=2_000_000)
        # E[W_s^2 W_t^2] = s t + 2 s^2
        cross = self.g.bm_cross_moment_problem(2, 2, self.R(1, 2), 2)
        self.assert_matches(cross, 0.5 * 2 + 2 * 0.25)

    def test_ito_isometry_linear(self):
        # Var(∫_0^T (2s+1) dW_s) = ∫_0^T (2s+1)^2 ds = ((2T+1)^3 - 1) / 6
        T = 2.0
        problem = self.g.ito_isometry_problem(2 * self.g.s + 1, 2)
        self.assert_matches(problem, ((2 * T + 1) ** 3 - 1) / 6)

    def test_gbm_mean_and_variance(self):
        x0, mu, sigma, T = 2.0, 0.2, 0.4, 1.5
        args = (2, self.R(1, 5), self.R(2, 5), self.R(3, 2))
        self.assert_matches(self.g.gbm_problem(*args, "mean"), x0 * math.exp(mu * T))
        self.assert_matches(
            self.g.gbm_problem(*args, "variance"),
            x0**2 * math.exp(2 * mu * T) * (math.exp(sigma**2 * T) - 1),
        )

    def test_ou_mean_and_variance(self):
        x0, theta, mu, sigma, T = 2.0, 0.5, 1.0, 0.6, 2.0
        args = (2, self.R(1, 2), 1, self.R(3, 5), 2)
        decay = math.exp(-theta * T)
        self.assert_matches(self.g.ou_problem(*args, "mean"), x0 * decay + mu * (1 - decay))
        self.assert_matches(
            self.g.ou_problem(*args, "variance"),
            sigma**2 * (1 - math.exp(-2 * theta * T)) / (2 * theta),
        )

    def test_quadratic_variation_and_product_rule(self):
        g, R = self.g, self.R
        # d(t W_t) = W_t dt + t dW_t, so <tW>_T = ∫_0^T s^2 ds = T^3 / 3
        self.assert_matches(g.quadratic_variation_problem(g.t * g.x, 2), 8 / 3)
        # Product rule: d(XY) = X dY + Y dX + σ1 σ2 X Y dt
        x0, mu1, s1, y0, mu2, s2, T = 2.0, 0.1, 0.3, 3.0, -0.2, 0.5, 1.5
        pair = g.gbm_pair_product_problem(2, R(1, 10), R(3, 10), 3, R(-1, 5), R(1, 2), R(3, 2))
        self.assert_matches(pair, x0 * y0 * math.exp((mu1 + mu2 + s1 * s2) * T))
        # d(X W) = X dW + W dX + σ X dt, so E[X_T W_T] = x0 σ T e^{μ T}
        cross = g.gbm_brownian_product_problem(1, R(1, 5), R(3, 5), 1)
        self.assert_matches(cross, 1.0 * 0.6 * 1.0 * math.exp(0.2))
        # E[W_T ∫_0^T f dW] = ∫_0^T f(s) ds
        integral = g.brownian_integral_product_problem(3 * g.s**2 + 1, 2)
        self.assert_matches(integral, 8.0 + 2.0)


@unittest.skipUnless(HAVE_SYMPY, "sympy and numpy are needed to run the generator")
class WrongClosedFormTest(unittest.TestCase):
    """The Monte Carlo check rejects plausible but wrong closed forms."""

    @classmethod
    def setUpClass(cls):
        cls.g = _load_generator()
        cls.R = cls.g.sp.Rational

    def check(self, problem, claimed: float, paths: int = 1_000_000):
        rng = self.g.np.random.Generator(self.g.np.random.PCG64(99))
        return self.g.mc_rejection(claimed, problem.estimate(rng, paths))

    def test_gbm_mean_rejects_median_and_driftless_forms(self):
        x0, mu, sigma, T = 1.0, 0.2, 0.6, 1.0
        problem = self.g.gbm_problem(1, self.R(1, 5), self.R(3, 5), 1, "mean")
        self.assertIsNone(self.check(problem, x0 * math.exp(mu * T)))
        median = x0 * math.exp((mu - sigma**2 / 2) * T)
        self.assertEqual(self.check(problem, median), "monte_carlo")
        self.assertEqual(self.check(problem, x0), "monte_carlo")

    def test_ito_lemma_rejects_missing_correction(self):
        problem = self.g.ito_lemma_problem(self.g.x**3, 1, "drift")
        self.assertIsNone(self.check(problem, 3.0))
        self.assertEqual(self.check(problem, 0.0), "monte_carlo")  # no Itô correction
        self.assertEqual(self.check(problem, 6.0), "monte_carlo")  # f'' without the 1/2

    def test_isometry_rejects_square_of_integral(self):
        problem = self.g.ito_isometry_problem(2 * self.g.s + 1, 2)
        self.assertIsNone(self.check(problem, 124 / 6, paths=200_000))
        self.assertEqual(self.check(problem, 6.0**2, paths=200_000), "monte_carlo")


@unittest.skipUnless(HAVE_SYMPY, "sympy and numpy are needed to run the generator")
class FormatAnswerTest(unittest.TestCase):
    def test_normalised_decimal_strings(self):
        g = _load_generator()
        R = g.sp.Rational
        self.assertEqual(g.format_answer(R(1, 3)), "0.333333333333333")
        self.assertEqual(g.format_answer(3), "3")
        self.assertEqual(g.format_answer(R(-27, 8)), "-3.375")
        self.assertEqual(g.format_answer(R(1, 100000)), "1e-5")
        self.assertEqual(g.format_answer(R(-123, 10**7)), "-1.23e-5")
        self.assertEqual(g.format_answer(1234567), "1.234567e6")
        self.assertEqual(g.format_answer(R(999999, 1)), "999999")
        self.assertEqual(g.format_answer(g.sp.exp(1)), "2.71828182845905")
        with self.assertRaises(ValueError):
            g.format_answer(0)


class FrozenDatasetTest(unittest.TestCase):
    """The committed ito_v1.json (stdlib only)."""

    @classmethod
    def setUpClass(cls):
        cls.text = DATASET.read_text(encoding="utf-8")
        cls.data = json.loads(cls.text)
        cls.header = cls.data["header"]
        cls.problems = cls.data["problems"]

    def test_header(self):
        self.assertEqual(
            set(self.header),
            {"schema", "name", "version", "seed", "n", "mc_paths", "generator",
             "generator_sha256", "sympy", "numpy", "python", "families", "rejections"},
        )
        self.assertEqual(self.header["schema"], 1)
        self.assertEqual(self.header["name"], "ito")
        self.assertEqual(self.header["version"], 1)
        self.assertEqual(self.header["seed"], 20261129)
        self.assertEqual(self.header["n"], 500)
        self.assertEqual(self.header["mc_paths"], 1_000_000)
        self.assertEqual(self.header["generator"], "scripts/generate_ito_set.py")
        self.assertEqual(self.header["sympy"], "1.14.0")
        self.assertEqual(self.header["numpy"], "2.5.2")
        self.assertEqual(self.header["families"], dict(zip(FAMILIES, FAMILY_COUNTS_500)))
        self.assertEqual(set(self.header["rejections"]), set(FAMILIES))
        for counts in self.header["rejections"].values():
            self.assertEqual(set(counts), REJECTION_REASONS)
            self.assertTrue(all(isinstance(c, int) and c >= 0 for c in counts.values()))

    def test_generator_unchanged_since_generation(self):
        # Any edit to the generator forces a new version of the set.
        digest = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
        self.assertEqual(self.header["generator_sha256"], digest)

    def test_canonical_json(self):
        canonical = json.dumps(self.data, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
        self.assertEqual(self.text, canonical)

    def test_problems_unique_and_grouped_by_family(self):
        self.assertEqual(len(self.problems), 500)
        self.assertEqual(len({p["id"] for p in self.problems}), 500)
        self.assertEqual(len({p["question"] for p in self.problems}), 500)
        for problem in self.problems:
            self.assertEqual(
                set(problem), {"id", "family", "question", "answer", "answer_exact"}
            )
        self.assertEqual(
            Counter(p["family"] for p in self.problems),
            Counter(dict(zip(FAMILIES, FAMILY_COUNTS_500))),
        )
        order = [FAMILIES.index(p["family"]) for p in self.problems]
        self.assertEqual(order, sorted(order))

    def test_answers_are_gradable_decimals(self):
        for problem in self.problems:
            with self.subTest(id=problem["id"]):
                answer = problem["answer"]
                value = float(answer)
                self.assertTrue(math.isfinite(value))
                self.assertTrue(1e-6 <= abs(value) <= 1e6)
                self.assertNotRegex(answer, r"\.0*$|\.\d*0$|\.\d*0e")
                self.assertTrue(grade_numeric("\\boxed{" + answer + "}", value))

    def test_questions_end_with_boxed_instruction(self):
        for problem in self.problems:
            with self.subTest(id=problem["id"]):
                self.assertTrue(problem["question"].endswith(INSTRUCTION))
                self.assertNotIn("^{1}", problem["question"])


@unittest.skipUnless(HAVE_SYMPY, "sympy and numpy are needed to run the generator")
class FrozenAnswerExactTest(unittest.TestCase):
    def test_answer_is_formatted_answer_exact(self):
        g = _load_generator()
        problems = json.loads(DATASET.read_text(encoding="utf-8"))["problems"]
        for problem in problems:
            with self.subTest(id=problem["id"]):
                exact = g.sp.sympify(problem["answer_exact"])
                self.assertEqual(g.format_answer(exact), problem["answer"])


if __name__ == "__main__":
    unittest.main()
