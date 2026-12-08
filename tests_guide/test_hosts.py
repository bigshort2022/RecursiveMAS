import contextlib
import copy
import io
import json
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mas_guide import cli, hosts, steps, verify
from mas_guide import state as st
from mas_guide.errors import StateError
from mas_guide.variants import sequential_light as sl

from tests_guide.test_steps import GPU, INFERENCE, critic_unblocked, receipt
from tests_guide.test_verify import (
    fake_inner, fake_outer, fake_smoke, mlx_installed, smoke_output,
)


def host_receipt(state, step_id, salt="v1"):
    """A Receipt as the host would print it, made by this checkout's guide code."""
    made = receipt(state, step_id, salt)
    made["details"] = {"guide_source_sha": verify.guide_source_sha(), "hostname": "gpu-box"}
    return made


def reply(code, payload=None, stderr=""):
    """A fake runner returning `payload` (JSON-encoded unless a str) and recording argv."""
    calls = []

    def runner(argv):
        calls.append(argv)
        stdout = payload if isinstance(payload, str) else json.dumps(payload) + "\n"
        return code, stdout, stderr

    runner.calls = calls
    return runner


class HostsTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "guide" / "state.json"

    def fresh(self, gpu=dict(GPU), done=("preflight",), inference=INFERENCE):
        state = st.new_state("sequential_light", {
            "inference": dict(inference), "gpu": gpu, "mac_only": gpu is None,
        })
        steps.refresh(state)
        for step_id in done:
            steps.record_receipt(state, step_id, receipt(state, step_id))
        st.save_state(self.path, state)
        return state

    def check(self, state, step_id, runner):
        return hosts.check(state, self.path, step_id, runner=runner)

    def assertCheckError(self, code, state, step_id, runner):
        with self.assertRaises(StateError) as ctx:
            self.check(state, step_id, runner)
        self.assertEqual(ctx.exception.code, code, ctx.exception.message)
        return ctx.exception.message

    def saved(self):
        return st.load_state(self.path)


class CheckTest(HostsTestCase):
    def test_ssh_command(self):
        self.assertEqual(hosts.ssh_argv("gpu-box", "true"),
                         ["ssh", "-o", "BatchMode=yes", "gpu-box", "true"])
        host = {"ssh": "gpu-box", "repo": "/home/me/Recursive MAS", "python": "/opt/py 3/python"}
        self.assertEqual(shlex.split(hosts.verify_command(host, "inner_planner")), [
            "cd", "/home/me/Recursive MAS", "&&", "/opt/py 3/python", "-m", "mas_guide",
            "verify", "inner_planner", "--root", "/home/me/Recursive MAS",
        ])

    def test_successful_check_records_done_and_saves(self):
        state = self.fresh()
        runner = reply(0, host_receipt(state, "inner_planner"))
        out = self.check(state, "inner_planner", runner)
        self.assertEqual(runner.calls,
                         [hosts.ssh_argv("gpu-box", hosts.verify_command(GPU, "inner_planner"))])
        self.assertEqual(out["step"], "inner_planner")
        self.assertEqual(out["status"], "done")
        self.assertEqual((out["host"], out["ssh"]), ("gpu", "gpu-box"))
        self.assertEqual(out["stale"], [])
        self.assertEqual(out["receipt"]["outputs"], host_receipt(state, "inner_planner")["outputs"])
        saved = self.saved()
        self.assertEqual(saved["steps"]["inner_planner"]["status"], "done")
        self.assertEqual(saved["steps"]["inner_planner"]["receipt"],
                         host_receipt(state, "inner_planner"))

    def test_changed_outputs_on_recheck_mark_dependents_stale(self):
        state = self.fresh()
        with critic_unblocked():
            for step_id in ("inner_planner", "inner_critic", "inner_solver", "outer"):
                self.check(state, step_id, reply(0, host_receipt(state, step_id)))
            self.assertEqual(self.saved()["steps"]["outer"]["status"], "done")
            out = self.check(state, "inner_planner",
                             reply(0, host_receipt(state, "inner_planner", salt="v2")))
        self.assertEqual(out["stale"], ["outer"])
        self.assertEqual(self.saved()["steps"]["outer"]["status"], "stale")

    def test_remote_verification_failures_record_failed(self):
        for code in ("config_mismatch", "missing_artifact", "invalid_config"):
            with self.subTest(code=code):
                state = self.fresh()
                error = {"error": {"code": code, "message": f"{code}: details here"}}
                message = self.assertCheckError(code, state, "inner_planner", reply(1, error))
                self.assertIn(f"{code}: details here", message)
                self.assertIn("gpu-box", message)
                self.assertEqual(self.saved()["steps"]["inner_planner"]["status"], "failed")

    def test_remote_refusal_leaves_state_unchanged(self):
        state = self.fresh()
        before = self.path.read_bytes()
        error = {"error": {"code": "role_blocked", "message": "critic: gated"}}
        message = self.assertCheckError("role_blocked", state, "inner_planner", reply(1, error))
        self.assertIn("critic: gated", message)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(state["steps"]["inner_planner"]["status"], "ready")

    def test_remote_usage_error_is_version_skew(self):
        state = self.fresh()
        before = self.path.read_bytes()
        error = {"error": {"code": "usage", "message": "invalid choice: 'verify'"}}
        message = self.assertCheckError("version_skew", state, "inner_planner", reply(2, error))
        self.assertIn("invalid choice: 'verify'", message)
        self.assertIn("older or different", message)
        self.assertEqual(self.path.read_bytes(), before)

    def test_transport_failures_are_ssh_failed_and_change_nothing(self):
        state = self.fresh()
        before = self.path.read_bytes()
        good = host_receipt(state, "inner_planner")
        cases = (
            reply(0, "Welcome to gpu-box!\n" + json.dumps(good)),
            reply(255, "", stderr="ssh: connect to host gpu-box port 22: Connection refused\n"),
            reply(1, "Traceback (most recent call last): ...", stderr="ImportError: boom\n"),
            reply(0, [good]),
            reply(1, good),  # a Receipt with a failing exit code is not trustworthy
            reply(0, {"error": {"code": "config_mismatch", "message": "x"}}),
        )
        for runner in cases:
            with self.subTest(stdout=runner(["probe"])[1][:40]):
                message = self.assertCheckError("ssh_failed", state, "inner_planner", runner)
                self.assertIn("gpu-box", message)
        self.assertIn("Connection refused", self.assertCheckError(
            "ssh_failed", state, "inner_planner", cases[1]))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(state["steps"]["inner_planner"]["status"], "ready")

    def test_default_runner_maps_timeout_and_missing_ssh_to_ssh_failed(self):
        argv = hosts.ssh_argv("gpu-box", hosts.verify_command(GPU, "inner_planner"))
        timeout = subprocess.TimeoutExpired(argv, 7)
        with mock.patch.object(hosts.subprocess, "run", side_effect=timeout) as run:
            with self.assertRaises(StateError) as ctx:
                hosts.run_ssh(argv, timeout=7)
        self.assertEqual(run.call_args.kwargs["timeout"], 7)
        self.assertEqual(ctx.exception.code, "ssh_failed")
        self.assertIn("timed out after 7 s", ctx.exception.message)
        with mock.patch.object(hosts.subprocess, "run", side_effect=FileNotFoundError("ssh")):
            with self.assertRaises(StateError) as ctx:
                hosts.run_ssh(argv)
        self.assertEqual(ctx.exception.code, "ssh_failed")
        done = subprocess.CompletedProcess(argv, 0, "out", "err")
        with mock.patch.object(hosts.subprocess, "run", return_value=done) as run:
            self.assertEqual(hosts.run_ssh(argv), (0, "out", "err"))
        self.assertEqual(run.call_args.kwargs["timeout"], hosts.SSH_TIMEOUT)

    def test_stale_step_must_be_rerun(self):
        state = self.fresh()
        with critic_unblocked():
            for step_id in ("inner_planner", "inner_critic", "inner_solver", "outer"):
                self.check(state, step_id, reply(0, host_receipt(state, step_id)))
            self.check(state, "inner_planner",
                       reply(0, host_receipt(state, "inner_planner", salt="v2")))
            before = self.path.read_bytes()
            # Same outer outputs as before, verified against the new planner adapter.
            message = self.assertCheckError("not_rerun", state, "outer",
                                            reply(0, host_receipt(state, "outer")))
            self.assertIn("upstream Steps changed", message)
            self.assertIn("next", message)
            self.assertEqual(self.path.read_bytes(), before)
            self.assertEqual(state["steps"]["outer"]["status"], "stale")
            out = self.check(state, "outer", reply(0, host_receipt(state, "outer", salt="v2")))
        self.assertEqual(out["status"], "done")
        self.assertEqual(self.saved()["steps"]["outer"]["status"], "done")

    def test_failed_step_with_changed_upstream_must_be_rerun(self):
        state = self.fresh()
        with critic_unblocked():
            for step_id in ("inner_planner", "inner_critic", "inner_solver", "outer"):
                self.check(state, step_id, reply(0, host_receipt(state, step_id)))
            error = {"error": {"code": "config_mismatch", "message": "outer config edited"}}
            self.assertCheckError("config_mismatch", state, "outer", reply(1, error))
            self.assertEqual(state["steps"]["outer"]["status"], "failed")
            # Config restored; the planner is re-trained and checked. Failed outer stays failed.
            self.check(state, "inner_planner",
                       reply(0, host_receipt(state, "inner_planner", salt="v2")))
            self.assertEqual(state["steps"]["outer"]["status"], "failed")
            before = self.path.read_bytes()
            self.assertCheckError("not_rerun", state, "outer",
                                  reply(0, host_receipt(state, "outer")))
            self.assertEqual(self.path.read_bytes(), before)
            out = self.check(state, "outer", reply(0, host_receipt(state, "outer", salt="v2")))
        self.assertEqual(out["status"], "done")

    def test_unchanged_inputs_and_outputs_are_accepted(self):
        state = self.fresh()
        with critic_unblocked():
            for step_id in ("inner_planner", "inner_critic", "inner_solver", "outer"):
                self.check(state, step_id, reply(0, host_receipt(state, step_id)))
            # Re-checking a done Step with nothing changed is fine.
            out = self.check(state, "outer", reply(0, host_receipt(state, "outer")))
            self.assertEqual((out["status"], out["stale"]), ("done", []))
            # The planner goes to v2 and back to v1: outer is stale, but its recorded inputs
            # match again, so its unchanged outputs are accepted.
            for salt in ("v2", "v1"):
                self.check(state, "inner_planner",
                           reply(0, host_receipt(state, "inner_planner", salt=salt)))
            self.assertEqual(state["steps"]["outer"]["status"], "stale")
            out = self.check(state, "outer", reply(0, host_receipt(state, "outer")))
        self.assertEqual(out["status"], "done")

    def test_version_skew_is_refused(self):
        state = self.fresh()
        before = self.path.read_bytes()
        skewed = host_receipt(state, "inner_planner")
        skewed["details"]["guide_source_sha"] = "0" * 64
        self.assertCheckError("version_skew", state, "inner_planner", reply(0, skewed))
        del skewed["details"]["guide_source_sha"]
        self.assertCheckError("version_skew", state, "inner_planner", reply(0, skewed))
        self.assertEqual(self.path.read_bytes(), before)

    def test_receipt_against_other_upstream_files_is_refused(self):
        state = self.fresh()
        with critic_unblocked():
            for step_id in ("inner_planner", "inner_critic", "inner_solver"):
                self.check(state, step_id, reply(0, host_receipt(state, step_id)))
            outer = host_receipt(state, "outer")
            outer["inputs"] = dict.fromkeys(outer["inputs"], "f" * 64)
            self.assertCheckError("inputs_mismatch", state, "outer", reply(0, outer))
        self.assertEqual(self.saved()["steps"]["outer"]["status"], "ready")

    def test_mac_only_refuses_every_remote_step_but_smoke(self):
        state = self.fresh(gpu=None)
        runner = reply(0, {})
        for step_id in ("inner_planner", "outer", "baseline", "evaluation"):
            with self.subTest(step=step_id):
                self.assertCheckError("blocked_mac_only", state, step_id, runner)
        self.assertEqual(runner.calls, [])
        # smoke passes the Mac-only gate and is verified on the Inference Host.
        runner = reply(0, host_receipt(state, "smoke"))
        self.assertEqual(self.check(state, "smoke", runner)["status"], "done")
        self.assertEqual(runner.calls,
                         [hosts.ssh_argv("mini", hosts.verify_command(INFERENCE, "smoke"))])

    def test_refusals_before_contacting_the_host(self):
        state = self.fresh(done=())
        runner = reply(0, {})
        self.assertCheckError("not_remote", state, "preflight", runner)
        self.assertCheckError("not_remote", state, "transfer", runner)
        self.assertCheckError("step_not_ready", state, "inner_planner", runner)
        self.assertCheckError("unknown_step", state, "inner_nobody", runner)
        broken = copy.deepcopy(state)
        broken["hosts"]["gpu"] = None  # inconsistent with mac_only; never saved
        self.assertCheckError("no_gpu_host", broken, "inner_planner", runner)
        self.assertEqual(runner.calls, [])


class EndToEndTest(HostsTestCase):
    """The fake runner runs the real host-side `verify` in-process against a temp repo."""

    def setUp(self):
        super().setUp()
        self.root = Path(self.tmp.name) / "gpu repo"
        self.root.mkdir()
        self.gpu = {"ssh": "gpu-box", "repo": str(self.root), "python": "/venv/bin/python"}
        self.inference = dict(INFERENCE, repo=str(self.root), python="/venv/bin/python")
        self.timeouts = []  # (Step, timeout) of each run_ssh call

    def runner(self, argv, timeout):
        cd, repo, conj, python, *rest = shlex.split(argv[4])
        self.assertEqual((cd, repo, conj, python), ("cd", str(self.root), "&&", "/venv/bin/python"))
        self.assertEqual(rest[:3], ["-m", "mas_guide", "verify"])
        self.timeouts.append((rest[3], timeout))
        ssh = {"inference": "mini", "gpu": "gpu-box"}[sl.STEPS[rest[3]].host_role]
        self.assertEqual(argv[:4], ["ssh", "-o", "BatchMode=yes", ssh])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(rest[2:])
        return code, out.getvalue(), ""

    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(hosts, "run_ssh", self.runner):
            code = cli.main([*argv, "--state", str(self.path)])
        return code, json.loads(out.getvalue())

    def test_inner_and_outer_verified_on_the_host_and_recorded(self):
        self.fresh(gpu=self.gpu)
        for role in sl.ROLES:
            fake_inner(self.root, role)
        fake_outer(self.root)
        with critic_unblocked():
            for step_id in ("inner_planner", "inner_critic", "inner_solver", "outer"):
                code, out = self.run_cli("check", step_id)
                self.assertEqual((code, out["status"]), (0, "done"), out)
            self.assertIn("python -m mas_guide next", out["next"][0])
            # A retrained planner adapter changes its outputs: outer becomes stale.
            fake_inner(self.root, "planner", salt="v2")
            code, out = self.run_cli("check", "inner_planner")
            self.assertEqual((code, out["stale"]), (0, ["outer"]))
            saved = self.saved()
            self.assertEqual(saved["steps"]["outer"]["status"], "stale")
            self.assertEqual(saved["steps"]["outer"]["receipt"]["details"]["hostname"],
                             verify.socket.gethostname())
            # Checking outer again without re-running it is refused.
            code, out = self.run_cli("check", "outer")
            self.assertEqual((code, out["error"]["code"]), (1, "not_rerun"))
            self.assertEqual(self.saved()["steps"]["outer"]["status"], "stale")
            fake_outer(self.root, salt="v2")
            code, out = self.run_cli("check", "outer")
        self.assertEqual((code, out["status"]), (0, "done"))
        # Training Steps hash their Backbone snapshots on the host: a longer SSH timeout.
        self.assertEqual({timeout for _, timeout in self.timeouts},
                         {hosts.TRAINING_SSH_TIMEOUT})
        self.assertGreaterEqual(hosts.TRAINING_SSH_TIMEOUT, 1800)

    def test_host_failure_is_recorded_as_failed(self):
        self.fresh(gpu=self.gpu)
        fake_inner(self.root, "planner", mas_role="refiner")
        code, out = self.run_cli("check", "inner_planner")
        self.assertEqual((code, out["error"]["code"]), (1, "config_mismatch"))
        self.assertEqual(self.saved()["steps"]["inner_planner"]["status"], "failed")
        fake_inner(self.root, "planner")
        code, out = self.run_cli("check", "inner_planner")
        self.assertEqual((code, out["status"]), (0, "done"))

    def test_failed_step_keeps_independent_steps_on_offer(self):
        self.fresh(gpu=self.gpu)
        code, out = self.run_cli("check", "inner_planner")
        self.assertEqual((code, out["error"]["code"]), (1, "missing_artifact"))
        code, out = self.run_cli("next")
        self.assertEqual(code, 0, out)
        self.assertEqual(
            [(a["step"], a["reason"]) for a in out["actions"]],
            [("inner_planner", "failed"), ("smoke", "ready"), ("inner_solver", "ready")],
        )
        self.assertEqual([(b["step"], b["reason"]) for b in out["blocked"]],
                         [("inner_critic", "role_blocked")])

    def test_role_blocked_on_the_host_leaves_state_unchanged(self):
        self.fresh(gpu=self.gpu)
        fake_inner(self.root, "critic")
        code, out = self.run_cli("check", "inner_critic")
        self.assertEqual((code, out["error"]["code"]), (1, "role_blocked"))
        self.assertEqual(self.saved()["steps"]["inner_critic"]["status"], "ready")

    def test_smoke_verified_on_the_inference_host_and_recorded(self):
        self.fresh(gpu=None, inference=self.inference)
        run = fake_smoke()
        with mlx_installed(), mock.patch.object(verify.subprocess, "run", run):
            code, out = self.run_cli("check", "smoke")
            self.assertEqual((code, out["status"]), (0, "done"), out)
            self.assertEqual(out["receipt"]["outputs"], {})
            details = self.saved()["steps"]["smoke"]["receipt"]["details"]
            self.assertEqual(details["mlx_enable_tf32"], "0")
            self.assertEqual(details["mlx_version"], "0.32.2")
            # Re-checking re-runs smoke; its Receipt has no outputs, so nothing goes stale.
            code, out = self.run_cli("check", "smoke")
        self.assertEqual((code, out["status"], out["stale"]), (0, "done", []), out)
        self.assertEqual(len(run.calls), 2)
        self.assertEqual(self.timeouts, [("smoke", hosts.SSH_TIMEOUT)] * 2)
        self.assertEqual(run.calls[0][1]["env"]["MLX_ENABLE_TF32"], "0")

    def test_failed_smoke_is_recorded_as_failed(self):
        no_solver = [s for s in smoke_output()["stages"] if s["role"] != "solver"]
        cases = {
            "nonzero exit": fake_smoke(1, "", "Traceback: metal broke"),
            "not JSON": fake_smoke(stdout="hello\n"),
            "missing role": fake_smoke(stdout=json.dumps(smoke_output(stages=no_solver))),
            "wrong qualification": fake_smoke(
                stdout=json.dumps(smoke_output(qualification="experimental"))),
            "timeout": fake_smoke(raises=subprocess.TimeoutExpired(["python"], 120)),
        }
        for name, run in cases.items():
            with self.subTest(case=name):
                self.fresh(gpu=self.gpu, inference=self.inference)
                with mlx_installed(), mock.patch.object(verify.subprocess, "run", run):
                    code, out = self.run_cli("check", "smoke")
                self.assertEqual((code, out["error"]["code"]), (1, "smoke_failed"), out)
                self.assertEqual(self.saved()["steps"]["smoke"]["status"], "failed")
        with mlx_installed(), mock.patch.object(verify.subprocess, "run", fake_smoke()):
            code, out = self.run_cli("check", "smoke")
        self.assertEqual((code, out["status"]), (0, "done"))
        self.assertEqual(self.saved()["steps"]["baseline"]["status"], "ready")


if __name__ == "__main__":
    unittest.main()
