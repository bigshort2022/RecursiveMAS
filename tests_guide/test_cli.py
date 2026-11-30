import contextlib
import dataclasses
import hashlib
import io
import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import MappingProxyType
from unittest import mock

from mas_guide import cli
from mas_guide import state as st
from mas_guide import steps
from mas_guide.variants import sequential_light as sl
from mas_guide.variants.sequential_light import ROLE_SPECS, STEP_IDS

REPO = Path(__file__).resolve().parent.parent

INFERENCE_FLAGS = [
    "--inference-ssh", "mini",
    "--inference-repo", "/Users/me/RecursiveMAS",
    "--inference-python", "/Users/me/RecursiveMAS/.venv/bin/python",
    "--conversion-python", "/Users/me/convert-env/bin/python",
]
GPU_FLAGS = [
    "--gpu-ssh", "gpu-box",
    "--gpu-repo", "/home/me/RecursiveMAS",
    "--gpu-python", "/home/me/venv/bin/python",
]


def hosts(gpu):
    return {
        "inference": {
            "ssh": "mini", "repo": "/Users/me/RecursiveMAS",
            "python": "/Users/me/RecursiveMAS/.venv/bin/python",
            "conversion_python": "/Users/me/convert-env/bin/python",
        },
        "gpu": (
            {"ssh": "gpu-box", "repo": "/home/me/RecursiveMAS",
             "python": "/home/me/venv/bin/python"}
            if gpu else None
        ),
        "mac_only": not gpu,
    }


def record(state, step, salt):
    """Record a valid Receipt whose outputs hash to `salt`-dependent values."""
    artifacts = steps.get_step(state, step).expected_artifacts
    steps.record_receipt(state, step, {
        "schema": 1, "step": step, "host": steps.get_step(state, step).host_role,
        "created_at": "2026-11-29T12:00:00Z", "inputs": steps.expected_inputs(state, step),
        "outputs": {path: hashlib.sha256((salt + path).encode()).hexdigest() for path in artifacts},
        "details": {},
    })


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "guide" / "state.json"

    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(list(argv))
        text = out.getvalue()
        self.assertEqual(text.count("\n"), 1, text)
        return code, json.loads(text)

    def init(self, *extra):
        return self.run_cli("init", *INFERENCE_FLAGS, *extra, "--state", str(self.path))

    def test_no_args_without_state(self):
        code, out = self.run_cli("--state", str(self.path))
        self.assertEqual(code, 0)
        self.assertIn("description", out)
        self.assertFalse(out["state_exists"])
        self.assertTrue(any("python -m mas_guide init" in n for n in out["next"]))
        self.assertFalse(self.path.exists())

    def test_init_mac_only_then_status(self):
        code, out = self.init()
        self.assertEqual(code, 0, out)
        self.assertTrue(out["hosts"]["mac_only"])
        self.assertIsNone(out["hosts"]["gpu"])
        state = st.load_state(self.path)
        self.assertEqual(state["hosts"]["inference"]["ssh"], "mini")

        code, out = self.run_cli("status", "--state", str(self.path))
        self.assertEqual(code, 0, out)
        self.assertEqual(out["variant"], "sequential_light")
        self.assertEqual(out["settings_hash"], st.settings_hash())
        self.assertEqual(out["steps"], {
            **{step: "pending" for step in STEP_IDS}, "preflight": "ready",
        })
        self.assertEqual(list(out["steps"]), list(STEP_IDS))
        self.assertEqual(out["hosts"], state["hosts"])
        self.assertNotIn("next", out)

    def test_init_with_gpu(self):
        code, out = self.init(*GPU_FLAGS)
        self.assertEqual(code, 0, out)
        self.assertFalse(out["hosts"]["mac_only"])
        self.assertEqual(out["hosts"]["gpu"]["ssh"], "gpu-box")
        self.assertNotIn("conversion_python", out["hosts"]["gpu"])

    def test_partial_gpu_flags_are_usage_error(self):
        code, out = self.init("--gpu-ssh", "gpu-box")
        self.assertEqual(code, 2)
        self.assertEqual(out["error"]["code"], "usage")
        self.assertFalse(self.path.exists())

    def test_init_refuses_overwrite_without_force(self):
        self.assertEqual(self.init()[0], 0)
        code, out = self.init(*GPU_FLAGS)
        self.assertEqual(code, 1)
        self.assertEqual(out["error"]["code"], "state_exists")
        self.assertTrue(st.load_state(self.path)["hosts"]["mac_only"])

        code, out = self.init(*GPU_FLAGS, "--force")
        self.assertEqual(code, 0, out)
        self.assertFalse(st.load_state(self.path)["hosts"]["mac_only"])

    def test_init_relative_repo_rejected(self):
        flags = list(INFERENCE_FLAGS)
        flags[flags.index("--inference-repo") + 1] = "RecursiveMAS"
        code, out = self.run_cli("init", *flags, "--state", str(self.path))
        self.assertEqual(code, 1)
        self.assertEqual(out["error"]["code"], "invalid_state")
        self.assertFalse(self.path.exists())

    def test_status_without_state(self):
        code, out = self.run_cli("status", "--state", str(self.path))
        self.assertEqual(code, 1)
        self.assertEqual(out["error"]["code"], "state_missing")

    def test_status_with_unknown_schema(self):
        self.init()
        data = json.loads(self.path.read_text())
        data["schema"] = 7
        self.path.write_text(json.dumps(data))
        code, out = self.run_cli("status", "--state", str(self.path))
        self.assertEqual(code, 1)
        self.assertEqual(out["error"]["code"], "unsupported_schema")

    def test_no_args_with_state(self):
        self.init()
        code, out = self.run_cli("--state", str(self.path))
        self.assertEqual(code, 0, out)
        self.assertEqual(out["steps"]["preflight"], "ready")
        self.assertEqual(out["next"], ["python -m mas_guide next --state " + str(self.path)])

    def test_status_with_non_utf8_state(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b"\xff\xfe{")
        proc = subprocess.run(
            [sys.executable, "-m", "mas_guide", "status", "--state", str(self.path)],
            cwd=REPO, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(proc.stderr, "")
        self.assertEqual(json.loads(proc.stdout)["error"]["code"], "state_corrupt")

    def test_status_with_changed_settings(self):
        self.init()
        data = json.loads(self.path.read_text())
        data["settings_hash"] = "0" * 64
        self.path.write_text(json.dumps(data))
        code, out = self.run_cli("status", "--state", str(self.path))
        self.assertEqual(code, 1)
        self.assertEqual(out["error"]["code"], "settings_changed")

    def test_state_flag_before_command(self):
        self.init()
        code, out = self.run_cli("--state", str(self.path), "status")
        self.assertEqual(code, 0, out)
        self.assertEqual(out["state"], str(self.path))

    def test_unknown_command_is_usage_error(self):
        code, out = self.run_cli("bogus")
        self.assertEqual(code, 2)
        self.assertEqual(out["error"]["code"], "usage")

    def test_module_entry_point(self):
        proc = subprocess.run(
            [sys.executable, "-m", "mas_guide", "--state", str(self.path)],
            cwd=REPO, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("next", json.loads(proc.stdout))

    def engine_state(self, gpu, done=(), salt="v1"):
        """A state built through the engine, with receipts for the `done` Steps."""
        state = st.new_state("sequential_light", hosts(gpu))
        steps.refresh(state)
        for step in done:
            record(state, step, salt)
        return state

    def test_status_refreshes_without_saving(self):
        st.save_state(self.path, st.new_state("sequential_light", hosts(gpu=False)))
        code, out = self.run_cli("status", "--state", str(self.path))
        self.assertEqual(code, 0, out)
        self.assertEqual(out["steps"]["preflight"], "ready")
        self.assertEqual(st.load_state(self.path)["steps"]["preflight"]["status"], "pending")

    def test_hand_edited_receipt_is_a_structured_error(self):
        state = self.engine_state(gpu=True, done=("preflight", "inner_planner"))
        st.save_state(self.path, state)
        data = json.loads(self.path.read_text())
        del data["steps"]["inner_planner"]["receipt"]["outputs"]
        self.path.write_text(json.dumps(data))
        for command in ("status", "next"):
            code, out = self.run_cli(command, "--state", str(self.path))
            self.assertEqual(code, 1)
            self.assertEqual(out["error"]["code"], "invalid_state")
            self.assertIn("steps.inner_planner.receipt", out["error"]["message"])

    def test_next_mac_only_offers_preflight(self):
        self.init()
        code, out = self.run_cli("next", "--state", str(self.path))
        self.assertEqual(code, 0, out)
        self.assertEqual(out["state"], str(self.path))
        self.assertEqual((out["done"], out["total"]), (0, 9))
        argv = [sys.executable, "-m", "mas_guide", "preflight", "--state", str(self.path.resolve())]
        self.assertEqual(out["actions"], [{
            "step": "preflight", "reason": "ready",
            "command": {
                "host": "workstation", "cwd": str(REPO), "argv": argv,
                "display": f"cd {shlex.quote(str(REPO))} && {shlex.join(argv)}",
            },
        }])
        self.assertEqual(
            [b["step"] for b in out["blocked"]],
            [s for s in STEP_IDS if s not in ("preflight", "smoke")],
        )
        self.assertEqual({b["reason"] for b in out["blocked"]}, {"blocked_mac_only"})
        # The GPU Host hint is an init command aimed at this state file.
        hint = out["blocked"][0]["command"]
        self.assertEqual(hint["argv"][3:6], ["init", "--force", "--inference-ssh"])
        self.assertEqual(hint["argv"][-2:], ["--state", str(self.path.resolve())])
        filled = {"HOST": "gpu-box", "/ABS/REPO": "/home/me/RecursiveMAS",
                  "PYTHON": "/home/me/venv/bin/python"}
        code, out = self.run_cli(*[filled.get(a, a) for a in hint["argv"][3:]])
        self.assertEqual(code, 0, out)
        self.assertEqual(st.load_state(self.path)["hosts"], hosts(gpu=True))

    def test_next_with_gpu_renders_commands_and_reasons(self):
        st.save_state(self.path, self.engine_state(gpu=True, done=("preflight", "smoke")))
        code, out = self.run_cli("next", "--state", str(self.path))
        self.assertEqual(code, 0, out)
        self.assertEqual(out["done"], 2)
        actions = {a["step"]: a for a in out["actions"]}
        self.assertEqual(list(actions), ["baseline", "inner_planner", "inner_solver"])
        self.assertEqual(actions["baseline"]["command"]["host"], "inference")
        self.assertEqual(actions["baseline"]["command"]["argv"][1:5],
                         ["-m", "mas_guide", "evaluate", "baseline"])
        self.assertEqual(actions["inner_planner"]["command"]["host"], "gpu")
        self.assertEqual(actions["inner_planner"]["command"]["argv"][1], "train/train_inner.py")
        # The pinned Backbone download comes before the command, the check after it.
        [download] = actions["inner_planner"]["command"]["setup"]
        self.assertEqual(download["argv"][:3], ["hf", "download", "Qwen/Qwen3-1.7B"])
        self.assertEqual(actions["inner_planner"]["command"]["argv"][2:4],
                         ["--model_name_or_path", "train/backbones/planner"])
        self.assertEqual(
            actions["inner_planner"]["check"],
            f"python -m mas_guide check inner_planner --state {shlex.quote(str(self.path))}",
        )
        self.assertEqual(out["blocked"], [
            {
                "step": "inner_critic", "reason": "role_blocked",
                "message": ROLE_SPECS["critic"].training_backbone_reason,
            },
        ])

    def test_next_renders_a_stale_action(self):
        state = self.engine_state(
            gpu=True, done=("preflight", "inner_planner", "inner_critic", "inner_solver", "outer")
        )
        record(state, "inner_planner", "v2")
        st.save_state(self.path, state)
        critic = dataclasses.replace(ROLE_SPECS["critic"], training_backbone=sl.LLAMA32_1B)
        with mock.patch.object(
            sl, "ROLE_SPECS", MappingProxyType({**ROLE_SPECS, "critic": critic})
        ):
            code, out = self.run_cli("next", "--state", str(self.path))
        self.assertEqual(code, 0, out)
        self.assertEqual(out["blocked"], [])
        # The stale Step comes first; smoke does not depend on it and is offered too.
        self.assertEqual([(a["step"], a["reason"]) for a in out["actions"]],
                         [("outer", "stale"), ("smoke", "ready")])
        action = out["actions"][0]
        self.assertEqual(action["command"]["host"], "gpu")
        self.assertEqual(action["command"]["cwd"], "/home/me/RecursiveMAS")
        self.assertEqual(action["command"]["argv"][1:3], ["train/train_outer.py", "--style"])
        self.assertNotIn("--state", action["command"]["argv"])

        code, out = self.run_cli("next", "--state", str(self.path))
        self.assertEqual(code, 0, out)
        self.assertEqual([(a["step"], a["reason"]) for a in out["actions"]], [("smoke", "ready")])
        self.assertEqual([(b["step"], b["reason"]) for b in out["blocked"]],
                         [("outer", "role_blocked")])

    def test_next_without_state(self):
        code, out = self.run_cli("next", "--state", str(self.path))
        self.assertEqual(code, 1)
        self.assertEqual(out["error"]["code"], "state_missing")

    def test_mutating_commands_fail_fast_while_the_state_is_locked(self):
        self.init(*GPU_FLAGS)
        before = self.path.read_bytes()
        with st.state_lock(self.path):
            for argv in (
                ["check", "inner_planner"],
                ["preflight"],
                ["init", "--force", *INFERENCE_FLAGS],
            ):
                with self.subTest(argv=argv[0]):
                    code, out = self.run_cli(*argv, "--state", str(self.path))
                    self.assertEqual((code, out["error"]["code"]), (1, "state_locked"), out)
                    self.assertIn(str(self.path), out["error"]["message"])
            for command in ("status", "next"):
                code, out = self.run_cli(command, "--state", str(self.path))
                self.assertEqual(code, 0, out)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertTrue((self.path.parent / ".state.lock").exists())
        code, out = self.init("--force")
        self.assertEqual(code, 0, out)


if __name__ == "__main__":
    unittest.main()
