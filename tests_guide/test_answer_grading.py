import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INFERENCE_DIR = ROOT / "inference"

if str(INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(INFERENCE_DIR))

from inference_utils import answer_grading  # noqa: E402


class TorchFreeImportTest(unittest.TestCase):
    def test_imports_with_torch_blocked(self):
        code = (
            "import sys\n"
            "sys.modules['torch'] = None\n"
            f"sys.path[:0] = [{str(INFERENCE_DIR)!r}, {str(ROOT)!r}]\n"
            "import inference_utils.answer_grading as g\n"
            "assert g.grade_numeric('\\\\boxed{1}', 1.0)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, cwd=INFERENCE_DIR,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class Math500EquivalenceTest(unittest.TestCase):
    def test_compares_non_arithmetic_answers_without_dropping_structure(self):
        cases = (
            (r"\text{Evelyn}", r"\boxed{Evelyn}", True),
            (r"\left(3,\frac{\pi}{2}\right)", r"\boxed{(3, \frac{\pi}{2})}", True),
            ("[-2,7]", r"\boxed{[-2, 7]}", True),
            (r"\sqrt{2}", r"\boxed{\sqrt{2}}", True),
            (r"2\sqrt{5}", r"\boxed{2\sqrt{7}}", False),
            ("12", "Work shown above.\nFinal Answer: 12", True),
            ("6", r"First guess \boxed{5}, then \boxed{6}", True),
            ("5", "I am not able to determine the answer.", False),
            ("7", "", False),
            ("10", "Because x is 10, the answer is 20.", False),
        )
        for gold, pred, expected in cases:
            with self.subTest(gold=gold, pred=pred):
                self.assertEqual(
                    answer_grading.compare_answers(gold, pred, "math500")[2], expected
                )

    def test_exact_rational_arithmetic(self):
        cases = (
            (r"\frac{14}{3}", r"Final Answer: \boxed{2 + \frac{5}{3} + 1}"),
            ("-3/2", r"\boxed{-\dfrac{1 + 2}{2}}"),
            ("3", r"\boxed{1 + 2 \times (5 - 4)}"),
            ("0.3", r"\boxed{0.1 + 0.2}"),
            ("10080", r"\boxed{10,\!080}"),
        )
        for gold, pred in cases:
            with self.subTest(gold=gold, pred=pred):
                self.assertTrue(
                    answer_grading.compare_answers(gold, pred, "HuggingFaceH4/MATH-500")[2]
                )

    def test_rejects_unequal_and_invalid_expressions(self):
        cases = (
            (r"\frac{3}{4}", r"\boxed{\frac{1}{4}}"),
            ("-2", r"\boxed{2}"),
            ("3.5", r"\boxed{3.9}"),
            ("3", r"\boxed{3 + 1}"),
            ("3", r"\boxed{3/0}"),
            ("3", r"\boxed{3; 9}"),
            ("3", r"\boxed{3 + sqrt(0)}"),
            ("(3, 4)", r"\boxed{(3, 7)}"),
            (r"\frac{1}{23}", r"\boxed{\frac{12}{3}}"),
            ("12", r"\boxed{1 2}"),
        )
        for gold, pred in cases:
            with self.subTest(gold=gold, pred=pred):
                self.assertFalse(answer_grading.compare_answers(gold, pred, "math500")[2])


@unittest.skipUnless(importlib.util.find_spec("torch"), "answer_utils needs torch")
class AnswerUtilsReexportTest(unittest.TestCase):
    def test_reexports_are_the_moved_objects(self):
        from inference_utils import answer_utils

        names = [
            "compare_answers",
            "ensure_choice_instruction",
            "extract_boxed_answer",
            "extract_choice_answer",
            "is_gemma_model_name",
            "is_choice_dataset",
            "is_gpqa_dataset",
            "is_medqa_dataset",
            "medqa_gold_to_choice",
            "soften_planner_format_instruction",
            "strip_choice_instruction_lines",
            "truncate_text_chars",
            "extract_pred_answer",
            "extract_gold_answer",
            "_dataset_key",
            "_ensure_text",
            "_is_math500_dataset",
            "_is_aime_dataset",
            "_is_gsm8k_dataset",
        ]
        for name in names:
            with self.subTest(name=name):
                self.assertIs(getattr(answer_utils, name), getattr(answer_grading, name))
        self.assertTrue(callable(answer_utils.format_latent_info))
        self.assertFalse(hasattr(answer_grading, "format_latent_info"))


class GradeNumericTest(unittest.TestCase):
    grade = staticmethod(answer_grading.grade_numeric)

    def test_decimal_matches(self):
        self.assertTrue(self.grade(r"so \boxed{0.25}", 0.25))

    def test_simple_fraction_matches(self):
        self.assertTrue(self.grade(r"\boxed{1/4}", 0.25))

    def test_latex_fraction_matches(self):
        self.assertTrue(self.grade(r"\boxed{\frac{1}{4}}", 0.25))
        self.assertTrue(self.grade(r"\boxed{-\dfrac{3}{2}}", -1.5))
        self.assertTrue(self.grade(r"\boxed{\frac{-1}{4}}", -0.25))

    def test_outside_relative_tolerance_fails(self):
        self.assertFalse(self.grade(r"\boxed{0.2501}", 0.25))

    def test_missing_box_fails(self):
        self.assertFalse(self.grade("The answer is 0.25", 0.25))

    def test_last_box_wins(self):
        self.assertTrue(self.grade(r"\boxed{3} then \boxed{0.25}", 0.25))
        self.assertFalse(self.grade(r"\boxed{0.25} then \boxed{3}", 0.25))

    def test_last_box_with_nested_braces_wins(self):
        text = r"\boxed{0.5} ... final \boxed{\frac{1}{4}}"
        self.assertFalse(self.grade(text, 0.5))
        self.assertTrue(self.grade(text, 0.25))
        text = r"\boxed{0.5} then \boxed{2.5 \times 10^{-3}}"
        self.assertTrue(self.grade(text, 0.0025))
        self.assertFalse(self.grade(text, 0.5))
        self.assertTrue(self.grade(r"\boxed{\frac{1}{4}} and \boxed{\frac{1}{2}}", 0.5))

    def test_unbalanced_last_box_fails(self):
        self.assertFalse(self.grade(r"\boxed{\frac{1}{4}", 0.25))

    def test_inner_signs_and_exponents_rejected_without_raising(self):
        self.assertFalse(self.grade(r"\boxed{-\frac{-1}{4}}", 0.25))
        self.assertFalse(self.grade(r"\boxed{+\frac{+1}{2}}", 0.5))
        self.assertFalse(self.grade(r"\boxed{2e3\times10^{2}}", 200000.0))
        self.assertFalse(self.grade(r"\boxed{1e3/2}", 500.0))
        self.assertFalse(self.grade(r"\boxed{1/-4}", -0.25))

    def test_whitespace_between_digits_rejected(self):
        self.assertFalse(self.grade(r"\boxed{2 3/4}", 5.75))
        self.assertFalse(self.grade(r"\boxed{1 2}", 12.0))
        self.assertFalse(self.grade(r"\boxed{3, 500}", 3500.0))
        self.assertTrue(self.grade(r"\boxed{1\,000}", 1000.0))

    def test_scientific_notation(self):
        self.assertTrue(self.grade(r"\boxed{2.5e-3}", 0.0025))
        self.assertTrue(self.grade(r"\boxed{2.5E+2}", 250.0))
        self.assertTrue(self.grade(r"\boxed{2.5 \times 10^{-3}}", 0.0025))

    def test_signs_and_math_mode(self):
        self.assertTrue(self.grade(r"\boxed{$-0.5$}", -0.5))
        self.assertTrue(self.grade(r"\boxed{+2}", 2.0))
        self.assertFalse(self.grade(r"\boxed{0.5}", -0.5))

    def test_absolute_tolerance_near_zero(self):
        self.assertTrue(self.grade(r"\boxed{0}", 0.0))
        self.assertTrue(self.grade(r"\boxed{1e-10}", 0.0))
        self.assertFalse(self.grade(r"\boxed{1e-6}", 0.0))

    def test_custom_tolerance(self):
        self.assertTrue(self.grade(r"\boxed{0.2501}", 0.25, rel_tol=1e-3))

    def test_thousands_separators(self):
        self.assertTrue(self.grade(r"\boxed{1,234.5}", 1234.5))
        self.assertFalse(self.grade(r"\boxed{0,25}", 0.25))
        self.assertFalse(self.grade(r"\boxed{1,2}", 12.0))

    def test_unparseable_fails(self):
        for text in (
            r"\boxed{}",
            r"\boxed{x}",
            r"\boxed{nan}",
            r"\boxed{inf}",
            r"\boxed{1e999}",
            r"\boxed{1/0}",
            r"\boxed{\frac{1}{0}}",
            r"\boxed{1_000}",
            r"\boxed{\sqrt{2}}",
            "",
            None,
        ):
            with self.subTest(text=text):
                self.assertFalse(self.grade(text, 1.0))


if __name__ == "__main__":
    unittest.main()
