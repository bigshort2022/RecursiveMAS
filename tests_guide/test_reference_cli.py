import importlib.util
import sys
import unittest
from pathlib import Path

INFERENCE_DIR = Path(__file__).resolve().parent.parent / "inference"


@unittest.skipUnless(importlib.util.find_spec("torch"), "reference runner needs torch")
class ReferenceCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if str(INFERENCE_DIR) not in sys.path:
            sys.path.insert(0, str(INFERENCE_DIR))
        import run

        cls.runner = run

    def build(self, *extra):
        args = self.runner.build_parser().parse_args(
            ["--style", "sequential_light", "--dataset", "math500", *extra]
        )
        return self.runner.build_common_cli(args, "math500", "test", 32, 1000)

    def test_default_samples(self):
        self.assertIn("--do_sample", self.build())

    def test_do_sample_zero_is_greedy(self):
        cli = self.build("--do_sample", "0")
        self.assertNotIn("--do_sample", cli)
        self.assertIn("--ans", cli)


if __name__ == "__main__":
    unittest.main()
