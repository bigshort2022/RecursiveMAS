import copy
import dataclasses
import hashlib
import shlex
import sys
import unittest
from types import MappingProxyType
from unittest import mock

from mas_guide import cli
from mas_guide import state as st
from mas_guide import steps
from mas_guide.errors import StateError
from mas_guide.variants import sequential_light as sl

INFERENCE = {
    "ssh": "mini",
    "repo": "/Users/me/RecursiveMAS",
    "python": "/Users/me/RecursiveMAS/.venv/bin/python",
    "conversion_python": "/Users/me/convert-env/bin/python",
}
GPU = {"ssh": "gpu-box", "repo": "/home/me/Recursive MAS", "python": "/home/me/venv/bin/python"}
CREATED_AT = "2026-11-29T12:00:00+00:00"
DOWNSTREAM_OF_TRAINING = ("outer", "transfer", "evaluation")


def fresh(gpu=True):
    hosts = {"inference": dict(INFERENCE), "gpu": dict(GPU) if gpu else None, "mac_only": not gpu}
    state = st.new_state("sequential_light", hosts)
    steps.refresh(state)
    return state


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def receipt(state, step_id, salt="v1", outputs=None):
    step = sl.STEPS[step_id]
    if outputs is None:
        outputs = {path: sha(salt + path) for path in step.expected_artifacts}
    return {
        "schema": 1,
        "step": step_id,
        "host": step.host_role,
        "created_at": CREATED_AT,
        "inputs": steps.expected_inputs(state, step_id),
        "outputs": outputs,
        "details": {},
    }


def complete(state, step_ids=sl.STEP_IDS):
    for step_id in step_ids:
        steps.record_receipt(state, step_id, receipt(state, step_id))


def statuses(state):
    return {step_id: state["steps"][step_id]["status"] for step_id in sl.STEP_IDS}


class StepErrorAssertions(unittest.TestCase):
    def assertStateError(self, code, fn, *args):
        with self.assertRaises(StateError) as ctx:
            fn(*args)
        self.assertEqual(ctx.exception.code, code, ctx.exception.message)
        self.assertTrue(ctx.exception.message)
        return ctx.exception


class StepTableTest(unittest.TestCase):
    def test_dependencies_match_the_plan(self):
        table = {
            step_id: (step.backend, step.host_role, step.depends)
            for step_id, step in sl.STEPS.items()
        }
        self.assertEqual(table, {
            "preflight": ("none", "workstation", ()),
            "smoke": ("mlx", "inference", ("preflight",)),
            "baseline": ("mlx", "inference", ("smoke",)),
            "inner_planner": ("cuda", "gpu", ("preflight",)),
            "inner_critic": ("cuda", "gpu", ("preflight",)),
            "inner_solver": ("cuda", "gpu", ("preflight",)),
            "outer": ("cuda", "gpu", ("inner_planner", "inner_critic", "inner_solver")),
            "transfer": ("none", "workstation", ("outer",)),
            "evaluation": ("mlx", "inference", ("transfer", "baseline")),
        })

    def test_step_ids_are_steps_in_dag_order(self):
        self.assertEqual(sl.STEP_IDS, tuple(sl.STEPS))
        self.assertEqual(sl.STEP_IDS, (
            "preflight", "smoke", "baseline", "inner_planner", "inner_critic",
            "inner_solver", "outer", "transfer", "evaluation",
        ))
        for index, step_id in enumerate(sl.STEP_IDS):
            for dep in sl.STEPS[step_id].depends:
                self.assertLess(sl.STEP_IDS.index(dep), index, (step_id, dep))

    def test_expected_artifacts(self):
        self.assertEqual(sl.STEPS["inner_critic"].expected_artifacts, (
            "train/ckpts/seq_light/critic_math/adapter.pt",
            "train/ckpts/seq_light/critic_math/adapter_config.json",
            "train/ckpts/seq_light/critic_math/train_args.json",
        ))
        self.assertEqual(sl.STEPS["outer"].expected_artifacts, tuple(
            f"train/ckpts/seq_light/outer_math/{name}"
            for name in (
                "outer_12.pt", "outer_23.pt", "outer_31.pt", "outer_adapter_config.json",
                "train_args.json", "outerlink_config.json",
            )
        ))
        self.assertEqual(sl.STEPS["preflight"].expected_artifacts, ())
        self.assertEqual(sl.STEPS["smoke"].expected_artifacts, ())
        self.assertEqual(sl.STEPS["baseline"].expected_artifacts, (
            "guide_runs/baseline/math500/score.json", "guide_runs/baseline/ito/score.json",
        ))

        self.assertEqual(sl.STEPS["evaluation"].expected_artifacts, (
            "guide_runs/evaluation/math500/score.json", "guide_runs/evaluation/ito/score.json",
            "guide_runs/evaluation/provenance.json",
        ))

    def test_transfer_artifacts_are_the_trained_links_on_the_inference_host(self):
        links = "guide_runs/trained_links/train/ckpts/seq_light"
        self.assertEqual(sl.STEPS["transfer"].expected_artifacts, (
            *(f"{links}/{role}_math/{name}"
              for role in ("planner", "critic", "solver")
              for name in ("adapter.pt", "adapter_config.json")),
            *(f"{links}/outer_math/{name}"
              for name in ("outer_12.pt", "outer_23.pt", "outer_31.pt",
                           "outer_adapter_config.json")),
        ))
        for owner, path in sl.TRANSFER_FILES:
            self.assertIn(path, sl.STEPS[owner].expected_artifacts, owner)

    def test_step_rejects_bad_definitions(self):
        good = dict(
            id="x", backend="mlx", host_role="inference", depends=(), render_command=print
        )
        steps.Step(**good)
        for change in (
            {"backend": "rocm"},
            {"host_role": "laptop"},
            {"depends": ["preflight"]},
            {"render_command": None},
            {"planned_task": 3},
            {"expected_artifacts": ("/abs/file",)},
            {"expected_artifacts": ("a/../b",)},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                steps.Step(**{**good, **change})


class ReadinessTest(StepErrorAssertions):
    def test_readiness_propagates(self):
        state = fresh()
        self.assertEqual(statuses(state), {
            **{step_id: "pending" for step_id in sl.STEP_IDS}, "preflight": "ready",
        })
        complete(state, ["preflight"])
        self.assertEqual(
            [s for s, status in statuses(state).items() if status == "ready"],
            ["smoke", "inner_planner", "inner_critic", "inner_solver"],
        )
        complete(state, ["smoke", "inner_planner", "inner_critic"])
        self.assertEqual(state["steps"]["baseline"]["status"], "ready")
        self.assertEqual(state["steps"]["outer"]["status"], "pending")
        complete(state, ["inner_solver"])
        self.assertEqual(state["steps"]["outer"]["status"], "ready")

        steps.record_failure(state, "inner_solver")
        self.assertEqual(state["steps"]["inner_solver"]["status"], "failed")
        self.assertIsNotNone(state["steps"]["inner_solver"]["receipt"])
        self.assertEqual(state["steps"]["outer"]["status"], "pending")

    def test_refresh_leaves_done_stale_and_failed_alone(self):
        state = fresh()
        for step_id, status in (("preflight", "stale"), ("smoke", "failed"), ("baseline", "done")):
            state["steps"][step_id]["status"] = status
        steps.refresh(state)
        self.assertEqual(state["steps"]["preflight"]["status"], "stale")
        self.assertEqual(state["steps"]["smoke"]["status"], "failed")
        self.assertEqual(state["steps"]["baseline"]["status"], "done")
        self.assertEqual(state["steps"]["inner_planner"]["status"], "pending")

    def test_pending_step_is_not_ready(self):
        state = fresh()
        self.assertStateError("step_not_ready", steps.record_receipt, state, "outer",
                              receipt(state, "outer"))
        self.assertStateError("step_not_ready", steps.record_failure, state, "outer")
        self.assertEqual(state["steps"]["outer"], {"status": "pending", "receipt": None,
                                                   "quote": None})

    def test_stale_step_with_unfinished_dependency_is_not_ready(self):
        state = fresh()
        complete(state, ["preflight", "inner_planner", "inner_critic", "inner_solver", "outer"])
        steps.record_receipt(state, "inner_critic", receipt(state, "inner_critic", salt="v2"))
        steps.record_failure(state, "inner_critic")
        self.assertEqual(state["steps"]["outer"]["status"], "stale")
        self.assertStateError("step_not_ready", steps.record_receipt, state, "outer",
                              receipt(state, "outer"))

    def test_unknown_step(self):
        self.assertStateError("unknown_step", steps.expected_inputs, fresh(), "deploy")


class StalenessTest(StepErrorAssertions):
    def reverify_critic(self, state, adapter_hash):
        outputs = dict(state["steps"]["inner_critic"]["receipt"]["outputs"])
        outputs["train/ckpts/seq_light/critic_math/adapter.pt"] = adapter_hash
        new = receipt(state, "inner_critic", outputs=outputs)
        new["created_at"] = "2026-11-30T08:00:00Z"
        steps.record_receipt(state, "inner_critic", new)
        return new

    def test_new_critic_adapter_marks_training_dependents_stale_not_baseline(self):
        state = fresh()
        complete(state)
        before = copy.deepcopy(state)
        new = self.reverify_critic(state, sha("retrained critic"))
        expected = {step_id: "done" for step_id in sl.STEP_IDS}
        expected.update({step_id: "stale" for step_id in DOWNSTREAM_OF_TRAINING})
        self.assertEqual(statuses(state), expected)
        self.assertEqual(state["steps"]["inner_critic"]["receipt"], new)
        for step_id in DOWNSTREAM_OF_TRAINING + ("baseline",):
            self.assertEqual(state["steps"][step_id]["receipt"],
                             before["steps"][step_id]["receipt"])

    def test_identical_hashes_change_nothing(self):
        state = fresh()
        complete(state)
        before = copy.deepcopy(state)
        adapter = state["steps"]["inner_critic"]["receipt"]["outputs"][
            "train/ckpts/seq_light/critic_math/adapter.pt"
        ]
        new = self.reverify_critic(state, adapter)
        self.assertEqual(statuses(state), {step_id: "done" for step_id in sl.STEP_IDS})
        before["steps"]["inner_critic"]["receipt"] = new
        self.assertEqual(state, before)

    def test_only_done_dependents_become_stale(self):
        state = fresh()
        complete(state, ["preflight", "inner_planner", "inner_critic", "inner_solver"])
        steps.record_receipt(state, "inner_critic", receipt(state, "inner_critic", salt="v2"))
        self.assertEqual(state["steps"]["outer"]["status"], "ready")
        self.assertIsNone(state["steps"]["outer"]["receipt"])

    def test_reverifying_a_stale_step_leaves_its_dependents_stale(self):
        state = fresh()
        complete(state)
        self.reverify_critic(state, sha("retrained critic"))
        old_outer = state["steps"]["outer"]["receipt"]["outputs"]
        steps.record_receipt(state, "outer", receipt(state, "outer", outputs=dict(old_outer)))
        self.assertEqual(state["steps"]["outer"]["status"], "done")
        self.assertEqual(state["steps"]["transfer"]["status"], "stale")
        self.assertEqual(state["steps"]["evaluation"]["status"], "stale")
        steps.record_receipt(state, "outer", receipt(state, "outer", salt="v2"))
        self.assertEqual(state["steps"]["transfer"]["status"], "stale")
        self.assertEqual(state["steps"]["evaluation"]["status"], "stale")

    def test_staleness_passes_through_a_failed_step(self):
        state = fresh()
        complete(state)
        steps.record_failure(state, "outer")
        self.reverify_critic(state, sha("retrained critic"))
        self.assertEqual(state["steps"]["outer"]["status"], "failed")
        self.assertEqual(state["steps"]["transfer"]["status"], "stale")
        self.assertEqual(state["steps"]["evaluation"]["status"], "stale")
        self.assertEqual(state["steps"]["baseline"]["status"], "done")

    def test_receipt_against_old_upstream_outputs_is_rejected(self):
        state = fresh()
        complete(state, ["preflight", "inner_planner", "inner_critic", "inner_solver"])
        old_outer = receipt(state, "outer")
        steps.record_receipt(state, "inner_planner", receipt(state, "inner_planner", salt="v2"))
        error = self.assertStateError("inputs_mismatch", steps.record_receipt, state, "outer",
                                      old_outer)
        self.assertIn("inner_planner:train/ckpts/seq_light/planner_math/adapter.pt",
                      error.message)
        self.assertEqual(state["steps"]["outer"]["status"], "ready")

        missing = receipt(state, "outer")
        missing["inputs"].pop(next(iter(missing["inputs"])))
        self.assertStateError("inputs_mismatch", steps.record_receipt, state, "outer", missing)
        steps.record_receipt(state, "outer", receipt(state, "outer"))
        self.assertEqual(state["steps"]["outer"]["status"], "done")

    def test_expected_inputs_come_from_dependency_outputs(self):
        state = fresh()
        complete(state, ["preflight", "smoke"])
        self.assertEqual(steps.expected_inputs(state, "baseline"), {})
        complete(state, ["inner_planner", "inner_critic", "inner_solver"])
        inputs = steps.expected_inputs(state, "outer")
        self.assertEqual(len(inputs), 9)
        key = "inner_solver:train/ckpts/seq_light/solver_math/train_args.json"
        self.assertEqual(inputs[key], sha("v1train/ckpts/seq_light/solver_math/train_args.json"))


class ReceiptValidationTest(StepErrorAssertions):
    def setUp(self):
        self.state = fresh()
        complete(self.state, ["preflight"])
        self.step = sl.STEPS["inner_planner"]
        self.good = receipt(self.state, "inner_planner")

    def invalid(self, mutate):
        bad = copy.deepcopy(self.good)
        mutate(bad)
        return self.assertStateError("invalid_receipt", steps.validate_receipt, bad, self.step)

    def test_good_receipt_accepted(self):
        steps.validate_receipt(self.good, self.step)
        zulu = dict(self.good, created_at="2026-11-29T12:00:00Z")
        steps.validate_receipt(zulu, self.step)

    def test_bad_hashes_rejected(self):
        path = "train/ckpts/seq_light/planner_math/adapter.pt"
        for digest in ("abc", "A" * 64, "g" * 64, 7, None):
            with self.subTest(digest=digest):
                self.invalid(lambda r: r["outputs"].update({path: digest}))
                self.invalid(lambda r: r["inputs"].update({"preflight:x": digest}))

    def test_bad_output_paths_rejected(self):
        for path in (
            "/home/me/RecursiveMAS/train/ckpts/seq_light/planner_math/adapter.pt",
            "train/ckpts/../ckpts/seq_light/planner_math/adapter.pt",
            "../adapter.pt",
            "./train/ckpts/seq_light/planner_math/adapter.pt",
            "train\\ckpts\\adapter.pt",
            "",
        ):
            def swap(r, path=path):
                r["outputs"].pop("train/ckpts/seq_light/planner_math/adapter.pt")
                r["outputs"][path] = sha(path)
            with self.subTest(path=path):
                self.invalid(swap)

    def test_outputs_must_be_the_expected_artifacts(self):
        self.invalid(lambda r: r["outputs"].pop("train/ckpts/seq_light/planner_math/adapter.pt"))
        self.invalid(lambda r: r["outputs"].update({"train/extra.bin": sha("extra")}))

    def test_shape_rejected(self):
        self.assertStateError("invalid_receipt", steps.validate_receipt, [], self.step)
        self.invalid(lambda r: r.update(extra=1))
        self.invalid(lambda r: r.pop("details"))
        self.invalid(lambda r: r.update(schema=2))
        self.invalid(lambda r: r.update(schema=True))
        self.invalid(lambda r: r.update(step="inner_solver"))
        self.invalid(lambda r: r.update(host="inference"))
        self.invalid(lambda r: r.update(created_at="2026-11-29T12:00:00"))
        self.invalid(lambda r: r.update(created_at="2026-11-29T12:00:00+01:00"))
        self.invalid(lambda r: r.update(created_at="yesterday"))
        self.invalid(lambda r: r.update(created_at=0))
        self.invalid(lambda r: r.update(inputs=[]))
        self.invalid(lambda r: r.update(details="ok"))

    def test_record_receipt_validates(self):
        bad = dict(self.good, host="workstation")
        self.assertStateError("invalid_receipt", steps.record_receipt, self.state,
                              "inner_planner", bad)
        self.assertEqual(self.state["steps"]["inner_planner"]["status"], "ready")


def critic_unblocked():
    critic = dataclasses.replace(sl.ROLE_SPECS["critic"], training_backbone=sl.LLAMA32_1B)
    return mock.patch.object(
        sl, "ROLE_SPECS", MappingProxyType({**sl.ROLE_SPECS, "critic": critic})
    )


def actions(plan):
    return [(action["step"], action["reason"]) for action in plan["actions"]]


def blocked(plan):
    return [(entry["step"], entry["reason"]) for entry in plan["blocked"]]


class NextActionsTest(unittest.TestCase):
    def test_fresh_gpu_state_offers_preflight(self):
        state = fresh()
        plan = steps.next_actions(state)
        self.assertEqual(plan, {
            "done": 0, "total": 9,
            "actions": [{
                "step": "preflight", "reason": "ready",
                "command": sl.STEPS["preflight"].render_command(state),
            }],
            "blocked": [],
        })

    def test_ready_steps_in_order_and_unrunnable_ones_blocked(self):
        state = fresh()
        complete(state, ["preflight", "smoke"])
        plan = steps.next_actions(state)
        self.assertEqual(plan["done"], 2)
        self.assertEqual(actions(plan), [
            ("baseline", "ready"), ("inner_planner", "ready"), ("inner_solver", "ready"),
        ])
        self.assertEqual(
            [a["command"] for a in plan["actions"]],
            [sl.STEPS[s].render_command(state)
             for s in ("baseline", "inner_planner", "inner_solver")],
        )
        self.assertEqual(plan["blocked"], [
            {
                "step": "inner_critic", "reason": "role_blocked",
                "message": sl.ROLE_SPECS["critic"].training_backbone_reason,
            },
        ])
        with critic_unblocked():
            plan = steps.next_actions(state)
        self.assertEqual(actions(plan), [
            ("baseline", "ready"), ("inner_planner", "ready"), ("inner_critic", "ready"),
            ("inner_solver", "ready"),
        ])

    def test_stale_or_failed_step_comes_first_then_independent_ready_steps(self):
        state = fresh()
        complete(state, ["preflight", "smoke", "inner_planner", "inner_critic", "inner_solver",
                         "outer"])
        steps.record_receipt(state, "inner_solver", receipt(state, "inner_solver", salt="v2"))
        self.assertEqual(state["steps"]["baseline"]["status"], "ready")
        with critic_unblocked():
            plan = steps.next_actions(state)
        self.assertEqual(actions(plan), [("outer", "stale"), ("baseline", "ready")])
        self.assertEqual(blocked(plan), [])
        # Today the critic blocks the Outer Loop command; baseline still shows up.
        plan = steps.next_actions(state)
        self.assertEqual(actions(plan), [("baseline", "ready")])
        self.assertEqual(blocked(plan), [("outer", "role_blocked")])

        steps.record_failure(state, "inner_planner")
        plan = steps.next_actions(state)
        self.assertEqual(actions(plan), [("inner_planner", "failed"), ("baseline", "ready")])
        self.assertEqual(blocked(plan), [])

    def test_failed_step_does_not_hide_independent_ready_steps(self):
        state = fresh()
        complete(state, ["preflight"])
        steps.record_failure(state, "inner_planner")
        plan = steps.next_actions(state)
        self.assertEqual(
            actions(plan),
            [("inner_planner", "failed"), ("smoke", "ready"), ("inner_solver", "ready")],
        )
        self.assertEqual(blocked(plan), [("inner_critic", "role_blocked")])

    def test_ready_dependents_of_a_failed_step_are_not_offered(self):
        state = fresh()
        with critic_unblocked():
            complete(state, ["preflight", "inner_planner", "inner_critic", "inner_solver",
                             "outer"])
            steps.record_failure(state, "inner_planner")
            self.assertEqual(state["steps"]["transfer"]["status"], "ready")
            plan = steps.next_actions(state)
        self.assertEqual(actions(plan), [("inner_planner", "failed"), ("smoke", "ready")])
        self.assertEqual(blocked(plan), [])

    def test_every_independent_stale_or_failed_step_is_offered(self):
        state = fresh()
        complete(state, ["preflight"])
        steps.record_failure(state, "inner_planner")
        steps.record_failure(state, "inner_solver")
        plan = steps.next_actions(state)
        self.assertEqual(
            actions(plan),
            [("inner_planner", "failed"), ("inner_solver", "failed"), ("smoke", "ready")],
        )
        self.assertEqual(blocked(plan), [("inner_critic", "role_blocked")])

    def test_stale_or_failed_dependents_of_a_failed_step_are_not_offered(self):
        state = fresh()
        with critic_unblocked():
            complete(state, ["preflight", "inner_planner", "inner_critic", "inner_solver",
                             "outer"])
            steps.record_failure(state, "outer")
            steps.record_failure(state, "inner_planner")
            plan = steps.next_actions(state)
        self.assertEqual(actions(plan), [("inner_planner", "failed"), ("smoke", "ready")])
        self.assertEqual(blocked(plan), [])

    def test_stale_transfer_is_offered_and_hides_evaluation(self):
        state = fresh()
        complete(state)
        steps.record_receipt(state, "inner_critic", receipt(state, "inner_critic", salt="v2"))
        steps.record_receipt(state, "outer", receipt(state, "outer", salt="v2"))
        plan = steps.next_actions(state)
        self.assertEqual(actions(plan), [("transfer", "stale")])
        self.assertEqual(plan["actions"][0]["command"],
                         sl.STEPS["transfer"].render_command(state))
        self.assertEqual(blocked(plan), [])

    def test_mac_only_offers_only_preflight_and_smoke(self):
        state = fresh(gpu=False)
        plan = steps.next_actions(state)
        self.assertEqual(actions(plan), [("preflight", "ready")])
        mac_blocked = ["baseline", "inner_planner", "inner_critic", "inner_solver", "outer",
                       "transfer", "evaluation"]
        self.assertEqual([b["step"] for b in plan["blocked"]], mac_blocked)
        self.assertEqual({b["reason"] for b in plan["blocked"]}, {"blocked_mac_only"})

        complete(state, ["preflight"])
        plan = steps.next_actions(state)
        self.assertEqual(actions(plan), [("smoke", "ready")])
        self.assertEqual([b["step"] for b in plan["blocked"]], mac_blocked)

        complete(state, ["smoke"])
        plan = steps.next_actions(state)
        self.assertEqual((plan["done"], plan["actions"]), (2, []))
        self.assertEqual([b["step"] for b in plan["blocked"]], mac_blocked)

    def test_mac_only_hint_is_a_runnable_init_command(self):
        state = fresh(gpu=False)
        entries = steps.next_actions(state)["blocked"]
        hint = entries[0]["command"]
        self.assertTrue(all(entry["command"] == hint for entry in entries))
        self.assertEqual((hint["host"], hint["cwd"]), ("workstation", str(steps.WORKSTATION_REPO)))
        self.assertEqual(hint["argv"][:3], [sys.executable, "-m", "mas_guide"])
        for placeholder in ("HOST", "/ABS/REPO", "PYTHON"):
            self.assertIn(placeholder, hint["argv"])
            self.assertIn(placeholder, hint["display"])
        filled = {"HOST": "gpu-box", "/ABS/REPO": GPU["repo"], "PYTHON": GPU["python"]}
        args = cli.parser().parse_args([filled.get(a, a) for a in hint["argv"][3:]])
        self.assertEqual(args.command, "init")
        self.assertTrue(args.force)
        self.assertEqual(
            (args.inference_ssh, args.inference_repo, args.inference_python,
             args.conversion_python),
            (INFERENCE["ssh"], INFERENCE["repo"], INFERENCE["python"],
             INFERENCE["conversion_python"]),
        )
        self.assertEqual((args.gpu_ssh, args.gpu_repo, args.gpu_python),
                         ("gpu-box", GPU["repo"], GPU["python"]))


class RenderCommandTest(StepErrorAssertions):
    def test_preflight_and_smoke(self):
        state = fresh(gpu=False)
        argv = [sys.executable, "-m", "mas_guide", "preflight"]
        self.assertEqual(sl.STEPS["preflight"].render_command(state), {
            "host": "workstation", "cwd": str(steps.WORKSTATION_REPO), "argv": argv,
            "display": f"cd {shlex.quote(str(steps.WORKSTATION_REPO))} && {shlex.join(argv)}",
        })
        self.assertTrue((steps.WORKSTATION_REPO / "mas_guide" / "__main__.py").is_file())
        smoke = sl.STEPS["smoke"].render_command(state)
        self.assertEqual(smoke["host"], "inference")
        self.assertEqual(smoke["cwd"], INFERENCE["repo"])
        self.assertEqual(smoke["argv"], [INFERENCE["python"], "-m", "recursive_mlx", "smoke"])

    def test_inner_planner_argv(self):
        command = sl.STEPS["inner_planner"].render_command(fresh())
        argv = [
            GPU["python"], "train/train_inner.py",
            "--model_name_or_path", "train/backbones/planner",
            "--mas_design", "sequential",
            "--mas_role", "planner",
            "--grad_accum_steps", "1",
            "--adapter_type", "ln_res_adapter",
            "--mas_task", "math",
            "--dataset_name", "RecursiveMAS/Sequential-Math",
            "--max_steps", "20000",
            "--batch_size", "2",
            "--save_dir", "train/ckpts/seq_light/planner_math",
        ]
        download = [
            "hf", "download", "Qwen/Qwen3-1.7B",
            "--revision", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
            "--local-dir", "train/backbones/planner",
            "--include", "config.json",
            "--include", "generation_config.json",
            "--include", "model-00001-of-00002.safetensors",
            "--include", "model-00002-of-00002.safetensors",
            "--include", "model.safetensors.index.json",
            "--include", "tokenizer.json",
            "--include", "tokenizer_config.json",
            "--include", "vocab.json",
            "--include", "merges.txt",
        ]
        self.assertEqual(command, {
            "host": "gpu", "cwd": GPU["repo"], "argv": argv,
            "display": "cd '/home/me/Recursive MAS' && " + " ".join(argv),
            "setup": [{
                "host": "gpu", "cwd": GPU["repo"], "argv": download,
                "display": "cd '/home/me/Recursive MAS' && " + " ".join(download),
                "note": sl.BACKBONE_SETUP_NOTE,
            }],
        })
        self.assertIn("before the training command", sl.BACKBONE_SETUP_NOTE)

    def test_every_training_backbone_has_a_file_list(self):
        for role in ("planner", "solver"):
            pinned = sl.ROLE_SPECS[role].training_backbone
            files = sl.TRAINING_BACKBONE_FILES[pinned.repo]
            self.assertIn("config.json", files)
            self.assertTrue(any(name.endswith(".safetensors") for name in files), role)
        self.assertIn(sl.LLAMA32_1B.repo, sl.TRAINING_BACKBONE_FILES)

    def test_critic_uses_refiner_script_role(self):
        with critic_unblocked():
            command = sl.STEPS["inner_critic"].render_command(fresh())
        argv = command["argv"]
        self.assertEqual(argv[argv.index("--mas_role") + 1], "refiner")
        self.assertEqual(argv[argv.index("--model_name_or_path") + 1], "train/backbones/critic")
        [download] = command["setup"]
        self.assertEqual(download["argv"][:7], [
            "hf", "download", "meta-llama/Llama-3.2-1B-Instruct",
            "--revision", sl.LLAMA32_1B.revision, "--local-dir", "train/backbones/critic",
        ])

    def test_outer_argv(self):
        with critic_unblocked():
            command = sl.STEPS["outer"].render_command(fresh())
        self.assertEqual(command["host"], "gpu")
        self.assertEqual(command["cwd"], GPU["repo"])
        self.assertEqual(command["argv"], [
            GPU["python"], "train/train_outer.py",
            "--style", "sequential_light",
            "--agent1_model_name_or_path", "train/backbones/planner",
            "--agent2_model_name_or_path", "train/backbones/critic",
            "--agent3_model_name_or_path", "train/backbones/solver",
            "--agent1_inner_aligner_path", "train/ckpts/seq_light/planner_math",
            "--agent2_inner_aligner_path", "train/ckpts/seq_light/critic_math",
            "--agent3_inner_aligner_path", "train/ckpts/seq_light/solver_math",
            "--outer_adapter_type", "outer_ln_res_adapter",
            "--mas_task", "math",
            "--dataset_name", "RecursiveMAS/Sequential-Math",
            "--max_steps", "20000",
            "--batch_size", "2",
            "--save_dir", "train/ckpts/seq_light/outer_math",
        ])
        self.assertEqual(
            [setup["argv"][:3] for setup in command["setup"]],
            [["hf", "download", repo] for repo in (
                "Qwen/Qwen3-1.7B", "meta-llama/Llama-3.2-1B-Instruct",
                "Qwen/Qwen2.5-Math-1.5B-Instruct",
            )],
        )
        self.assertEqual({setup["host"] for setup in command["setup"]}, {"gpu"})
        self.assertEqual({setup["note"] for setup in command["setup"]}, {sl.BACKBONE_SETUP_NOTE})

    def test_transfer_is_a_workstation_guide_command(self):
        command = sl.STEPS["transfer"].render_command(fresh())
        self.assertEqual((command["host"], command["cwd"]),
                         ("workstation", str(steps.WORKSTATION_REPO)))
        self.assertEqual(command["argv"], [sys.executable, "-m", "mas_guide", "transfer"])
        self.assertNotIn("setup", command)

    def test_gpu_step_samples_follow_the_rendered_command(self):
        def flag(argv, name):  # a flag the command leaves out stays at 1 (no accumulation)
            return int(argv[argv.index(name) + 1]) if name in argv else 1

        with critic_unblocked():
            for step_id in ("inner_planner", "inner_critic", "inner_solver", "outer"):
                argv = sl.STEPS[step_id].render_command(fresh())["argv"]
                samples = (flag(argv, "--max_steps") * flag(argv, "--batch_size")
                           * flag(argv, "--grad_accum_steps"))
                self.assertEqual(sl.GPU_STEP_SAMPLES[step_id], samples, step_id)
                self.assertEqual(samples, 40000)
        self.assertEqual(
            set(sl.GPU_STEP_SAMPLES),
            {s for s in sl.STEP_IDS if sl.STEPS[s].host_role == "gpu"},
        )

    def test_critic_is_role_blocked(self):
        state = fresh()
        reason = sl.ROLE_SPECS["critic"].training_backbone_reason
        for step_id in ("inner_critic", "outer"):
            with self.subTest(step=step_id):
                error = self.assertStateError(
                    "role_blocked", sl.STEPS[step_id].render_command, state
                )
                self.assertEqual(error.message, reason)

    def test_gpu_steps_need_a_gpu_host(self):
        state = fresh(gpu=False)
        for step_id in ("inner_planner", "inner_critic", "outer"):
            with self.subTest(step=step_id):
                self.assertStateError("no_gpu_host", sl.STEPS[step_id].render_command, state)


if __name__ == "__main__":
    unittest.main()
