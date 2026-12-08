import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from inference import run
from inference.inference_utils.inference_mas_results import reference_result
from inference.load_from_repo import ResolvedMASPaths
from recursive_mas.catalog import FAMILY_EDGES, FAMILY_ROLES
from tests_guide.test_bundles import make_sources


class ReferenceCliTest(unittest.TestCase):
    def test_release_defaults_and_explicit_matched_settings(self):
        common = ["--style", "sequential_light", "--dataset", "math500"]
        legacy = run.parse_args(common)
        matched = run.parse_args([*common, "--do_sample=0", "--ans", "0", "--batch_size=1"])
        self.assertEqual((legacy.do_sample, legacy.ans, legacy.batch_size), (1, 1, 16))
        self.assertEqual((matched.do_sample, matched.ans, matched.batch_size), (0, 0, 1))
        self.assertEqual((matched.num_recursive_rounds, matched.latent_length, matched.max_new_tokens),
                         (3, 32, 1000))

    def test_aime_rollout_override_uses_the_explicit_argv(self):
        common = ["--style", "distillation", "--dataset", "aime25"]
        legacy = run.parse_args(common)
        matched = run.parse_args([*common, "--num_rollouts=1"])
        self.assertEqual((legacy.num_rollouts, matched.num_rollouts), (10, 1))

    def test_retry_budget_must_be_positive_or_the_family_default(self):
        import contextlib
        import io

        common = ["--style", "mixture", "--dataset", "math500"]
        self.assertEqual(run.parse_args(common).ans_max_new_tokens, -1)
        self.assertEqual(run.parse_args([*common, "--ans_max_new_tokens", "16"]).ans_max_new_tokens, 16)
        for invalid in ("0", "-2"):
            with self.subTest(value=invalid), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                run.parse_args([*common, "--ans_max_new_tokens", invalid])

    def test_local_resolver_never_acquires_missing_overrides(self):
        args = run.parse_args(["--style", "sequential_light", "--dataset", "math500"])
        with patch("inference.load_from_repo.snapshot_repo",
                   side_effect=AssertionError("Hub access attempted")):
            with self.assertRaisesRegex(FileNotFoundError, "planner"):
                run.execute(args, allow_download=False)

    def test_execute_passes_resolved_local_paths_and_unrounded_metric(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_sources(root)
            overrides = [arg for key in ("planner", "critic", "solver", "outer")
                         for arg in ("--ckpt_override", f"{key}={root / key}")]
            config = run.parse_args(["--style", "sequential_light", "--dataset", "math500",
                                     *overrides, "--do_sample", "0", "--ans", "0"])

            def boundary(args, paths, *, dataset_loader, report):
                self.assertEqual((args.do_sample, args.ans, args.latent_steps), (False, False, 32))
                self.assertEqual(paths.inner_adapter_paths["critic"].name, "adapter(math).pt")
                self.assertEqual(paths.repo_paths["solver"], (root / "solver").resolve())
                return reference_result(
                    "HuggingFaceH4/MATH-500", ["x", "y", "z"], ["1", "2", "3"],
                    [["\\boxed{1}", "", ""]], [42], [1], 1,
                    math_grades=[[("1", "1", True, "1", "1"),
                                  ("2", None, False, "2", ""),
                                  ("3", None, False, "3", "")]],
                )

            module = SimpleNamespace(build_parser=lambda **_: argparse.ArgumentParser(),
                                     execute=boundary)
            with patch.object(run, "_family_module", return_value=module):
                result = run.execute(config, allow_download=False)
            self.assertEqual(result.metric_name, "accuracy")
            self.assertEqual(result.metric_percent, 100.0 / 3)
            self.assertEqual(result.samples[0].raw_output, "\\boxed{1}")
            self.assertIsNone(result.samples[1].pred_answer_parsed)

    def test_execute_hands_each_family_its_reference_settings(self):
        # Oracle: the pinned release runner sets choice_old_prompt=2 for sequential GPQA, and for deliberation
        # quiet tools, the result log, and Tavily search with a fixed exhaustion file when keys are given.
        tavily = {"search_provider": "tavily", "tavily_keys_file": "keys.txt",
                  "tavily_exhausted_file": "/tmp/tavily_exhausted.txt", "tavily_sentinel_file": "sentinel"}
        search = ["--tavily_keys_file", "keys.txt", "--tavily_sentinel_file", "sentinel",
                  "--result_jsonl", "rows.jsonl"]
        cases = (
            ("sequential_light", "gpqa", [], {"choice_old_prompt": 2}),
            ("sequential_scaled", "gpqa", [], {"choice_old_prompt": 2}),
            ("sequential_light", "math500", [], {}),
            ("mixture", "gpqa", [], {}),
            ("distillation", "gpqa", [], {}),
            ("deliberation", "gpqa", ["--result_jsonl", "rows.jsonl"],
             {"quiet_tools": True, "result_jsonl": "rows.jsonl"}),
            ("deliberation", "math500", search, {"quiet_tools": True, "result_jsonl": "rows.jsonl"}),
            ("deliberation", "bamboogle", search, {"quiet_tools": True, "result_jsonl": "rows.jsonl", **tavily}),
            ("deliberation", "hotpotqa", search, {"quiet_tools": True, "result_jsonl": "rows.jsonl", **tavily}),
        )
        family_only = {"choice_old_prompt", "quiet_tools", "result_jsonl", *tavily}
        for style, dataset, extra, expected in cases:
            with self.subTest(style=style, dataset=dataset):
                received = []

                def boundary(args, paths, *, dataset_loader, report):
                    received.append(args)
                    return "result"

                module = SimpleNamespace(build_parser=lambda **_: argparse.ArgumentParser(), execute=boundary)
                config = run.parse_args(["--style", style, "--dataset", dataset, *extra])
                family = run.STYLE_SPECS[style]["family"]
                paths = SimpleNamespace(style=style, family=family, dataset=dataset)
                with patch.object(run, "_family_module", return_value=module) as chosen:
                    self.assertEqual(run.execute(config, resolved_paths=paths), "result")
                chosen.assert_called_once_with(family)
                args = vars(received[0])
                self.assertEqual({key: args[key] for key in family_only if key in args}, expected)
                self.assertEqual((args["dataset"], args["latent_steps"]), (dataset, config.latent_length))

    def test_main_writes_family_transcript_to_stderr_when_the_run_fails(self):
        import contextlib
        import io

        def boundary(args, paths, *, dataset_loader, report):
            report("[solver] sample 3 produced no boxed answer")
            raise RuntimeError("family failed")

        module = SimpleNamespace(build_parser=lambda **_: argparse.ArgumentParser(), execute=boundary)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_sources(root)
            overrides = [arg for key in ("planner", "critic", "solver", "outer")
                         for arg in ("--ckpt_override", f"{key}={root / key}")]
            stderr, stdout = io.StringIO(), io.StringIO()
            with patch.object(run, "_family_module", return_value=module), \
                    contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(stdout), \
                    self.assertRaisesRegex(RuntimeError, "family failed"):
                run.main(["--style", "sequential_light", "--dataset", "math500", *overrides])
        self.assertIn("[solver] sample 3 produced no boxed answer", stderr.getvalue())
        self.assertNotIn("sample 3", stdout.getvalue())


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "datasets", "transformers")),
                     "reference family fixture requires torch, datasets and transformers")
class ReferenceFamilyTest(unittest.TestCase):
    def test_all_families_return_post_retry_rollouts_and_legacy_artifacts(self):
        from inference.inference_utils import inference_mas as base

        stages = {
            "sequential": (("run_planner_latent_stage", "run_refiner_latent_stage"), "run_solver_latent_stage"),
            "mixture": (("run_hie_expert_latent_stage",), "run_hie_summarizer_text_stage"),
            "distillation": (("run_distill_expert_latent_stage",), "run_distill_learner_text_stage"),
            "deliberation": (("run_reflector_latent_stage",), "run_toolcaller_text_from_latent_stage"),
        }

        def dataset_loader(**_):
            return "HuggingFaceH4/MATH-500", ["one", "two"], ["1", "2"], None

        def latent(questions, **_):
            return [base.torch.zeros(1, 1) for _ in questions]

        for family, (latent_stages, final_stage) in stages.items():
            with self.subTest(family=family), ExitStack() as stack:
                module = run._family_module(family)
                folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                artifact = folder / "result.jsonl"
                paths = ResolvedMASPaths(
                    family, family, "math500", {},
                    {role: folder / role for role in FAMILY_ROLES[family]},
                    {role: folder / f"{role}.pt" for role in FAMILY_ROLES[family]},
                    {edge: folder / f"{edge}.pt" for edge in FAMILY_EDGES[family]},
                )
                args = module.build_parser(require_paths=False).parse_args([
                    "--dataset", "math500", "--device", "cpu", "--num_recursive_rounds", "1",
                    "--num_rollouts", "2", "--do_sample", "--ans", "--top_k", "11",
                    "--ans_max_new_tokens", "9", "--result_jsonl", str(artifact),
                ])
                for name in latent_stages:
                    stack.enter_context(patch.object(module, name, side_effect=latent))
                stack.enter_context(patch.object(
                    base, "render_inputs_for_logging", side_effect=lambda *, user_prompts, **_: user_prompts,
                ))
                stack.enter_context(patch.object(base.random, "seed"))
                stack.enter_context(patch.object(base.torch, "manual_seed"))
                stack.enter_context(patch.object(base.torch.cuda, "is_available", return_value=False))
                generated = iter((["working", "\\boxed{0}"], ["\\boxed{0}", "working"]))

                def final(*, generation_options, do_sample, **_):
                    self.assertEqual((generation_options.top_k, do_sample), (11, True))
                    outputs = next(generated)
                    return (outputs, []) if family == "deliberation" else outputs

                def retry(*, outputs, max_new_tokens, generation_options, **_):
                    self.assertEqual((max_new_tokens, generation_options.top_k), (9, 11))
                    return [f"retry \\boxed{{{i + 1}}}" if text == "working" else text
                            for i, text in enumerate(outputs)], 1

                stack.enter_context(patch.object(module, final_stage, side_effect=final))
                stack.enter_context(patch.object(base, "run_answer_retry_stage", side_effect=retry))
                transcript = []
                result = module.execute(args, paths, dataset_loader=dataset_loader, report=transcript.append)
                self.assertEqual((result.metric_name, result.metric_percent), ("pass@2", 100.0))
                self.assertEqual(result.per_rollout_num_correct, (1, 1))
                self.assertEqual(
                    [(row.sample_idx, row.rollout_idx, row.raw_output, row.correct) for row in result.samples],
                    [(0, 0, "retry \\boxed{1}", True), (0, 1, "\\boxed{0}", False),
                     (1, 0, "\\boxed{0}", False), (1, 1, "retry \\boxed{2}", True)],
                )
                written = [json.loads(line) for line in artifact.read_text().splitlines()]
                self.assertEqual([row["pass_at_k_correct"] for row in written[:-1]], [True, True])
                self.assertEqual((written[-1]["accuracy"], written[-1]["num_correct"]), (100.0, 2))
                self.assertIn("pass@2=100.00% (2/2)", transcript)


if __name__ == "__main__":
    unittest.main()
