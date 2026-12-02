import contextlib
import io
import json
import os
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mas_guide import cli, hosts, preflight, steps
from mas_guide import state as st
from mas_guide.errors import StateError
from mas_guide.quotes import catalog, quote
from mas_guide.variants import sequential_light as sl

from tests_guide.test_steps import GPU, INFERENCE

LICENCE = f"accept the licence at https://huggingface.co/{sl.QWEN3_17B.repo}"
BLOCKED = [{"role": "critic", "reason": "role_blocked", "detail": "gated"}]


def probe_reply(env, failed=(), blocked=(), python_ok=True):
    """A probe object as the host prints it; `failed` holds (name, detail) pairs."""
    checks = [{"name": f"import:{env}", "ok": True, "detail": "importable"}]
    checks += [{"name": name, "ok": False, "detail": detail} for name, detail in failed]
    ok = python_ok and not failed
    return {
        "env": env, "python": "3.12.12" if python_ok else "3.9.1", "python_ok": python_ok,
        "checks": checks, "blocked": list(blocked), "ok": ok,
    }


def runner_for(replies):
    """A fake SSH runner: `replies` maps env -> probe object, (code, stdout, stderr) or error."""
    calls = []

    def runner(argv):
        calls.append(argv)
        remote = shlex.split(argv[-1])
        env = remote[remote.index("--env") + 1]
        reply = replies[env]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, tuple):
            return reply
        return (0 if reply["ok"] else 1), json.dumps(reply) + "\n", ""

    runner.calls = calls
    return runner


def passing(gpu=True):
    replies = {"mlx": probe_reply("mlx"), "conversion": probe_reply("conversion")}
    if gpu:
        replies["cuda"] = probe_reply("cuda", blocked=BLOCKED)
    return replies


class PreflightTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "guide" / "state.json"
        which = mock.patch.object(preflight.shutil, "which", return_value="/usr/bin/ssh")
        self.which = which.start()
        self.addCleanup(which.stop)
        # Offline: the committed (empty) Compute Profiles, and any catalog fetch fails fast.
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(quote.PROFILES_ENV, None)
        fetch = mock.patch.object(catalog, "default_fetch", self.offline)
        fetch.start()
        self.addCleanup(fetch.stop)

    @staticmethod
    def offline(url, timeout):
        raise ConnectionRefusedError(61, "Connection refused (tests are offline)")

    def fresh(self, gpu=True):
        state = st.new_state("sequential_light", {
            "inference": dict(INFERENCE), "gpu": dict(GPU) if gpu else None, "mac_only": not gpu,
        })
        steps.refresh(state)
        st.save_state(self.path, state)
        return state

    def preflight(self, state, replies):
        runner = runner_for(replies)
        whole_run = preflight.whole_run_quote(self.path)
        return preflight.run(state, self.path, whole_run, runner=runner), runner.calls

    def saved(self):
        return st.load_state(self.path)


class PreflightTest(PreflightTestCase):
    def test_all_pass_records_receipt_and_unlocks_smoke(self):
        state = self.fresh()
        out, calls = self.preflight(state, passing())
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["failed"], [])
        self.assertEqual(out["blocked"], [{"host": "gpu", "ssh": GPU["ssh"], **BLOCKED[0]}])
        self.assertEqual(out["hosts"]["inference"]["mlx"], probe_reply("mlx"))
        self.assertEqual(out["hosts"]["inference"]["conversion"], probe_reply("conversion"))
        self.assertEqual(out["hosts"]["gpu"], probe_reply("cuda", blocked=BLOCKED))
        self.assertTrue(out["hosts"]["workstation"]["ok"])
        self.assertTrue(out["hosts"]["workstation"]["python_ok"])
        self.assertEqual(out["quote"]["status"], "no_compute_profile")
        self.assertIsNone(out["quote"]["catalog"])  # nothing to price: no download attempted
        self.assertEqual(out["quote"]["disclaimer"], quote.DISCLAIMER)
        self.assertEqual([shlex.split(argv[-1]) for argv in calls], [
            ["cd", INFERENCE["repo"], "&&", INFERENCE["python"], "-m", "mas_guide",
             "probe", "--env", "mlx", "--root", INFERENCE["repo"]],
            ["cd", INFERENCE["repo"], "&&", INFERENCE["conversion_python"], "-m", "mas_guide",
             "probe", "--env", "conversion", "--root", INFERENCE["repo"]],
            ["cd", GPU["repo"], "&&", GPU["python"], "-m", "mas_guide",
             "probe", "--env", "cuda", "--root", GPU["repo"]],
        ])
        self.assertEqual([argv[:4] for argv in calls], [
            hosts.ssh_argv(INFERENCE["ssh"], "x")[:4],
            hosts.ssh_argv(INFERENCE["ssh"], "x")[:4],
            hosts.ssh_argv(GPU["ssh"], "x")[:4],
        ])
        saved = self.saved()
        self.assertEqual(saved, state)
        record = saved["steps"]["preflight"]
        self.assertEqual(record["status"], "done")
        receipt = record["receipt"]
        steps.validate_receipt(receipt, sl.STEPS["preflight"])
        self.assertEqual((receipt["host"], receipt["inputs"], receipt["outputs"]),
                         ("workstation", {}, {}))
        self.assertEqual(receipt["details"], {"probes": out["hosts"], "quote": out["quote"]})
        self.assertEqual(saved["steps"]["smoke"]["status"], "ready")
        for role in sl.ROLES:
            self.assertEqual(saved["steps"][f"inner_{role}"]["status"], "ready")

    def test_mac_only_skips_the_gpu_probe(self):
        state = self.fresh(gpu=False)
        out, calls = self.preflight(state, passing(gpu=False))
        self.assertTrue(out["ok"], out)
        self.assertIsNone(out["hosts"]["gpu"])
        self.assertEqual(out["blocked"], [])
        self.assertEqual(len(calls), 2)
        self.assertTrue(all("--env cuda" not in argv[-1] for argv in calls))
        self.assertEqual(self.saved()["steps"]["smoke"]["status"], "ready")

    def test_gated_repo_failure_surfaces_the_licence_url(self):
        state = self.fresh()
        replies = passing()
        replies["mlx"] = probe_reply("mlx", failed=[(f"access:{sl.QWEN3_17B.repo}", LICENCE)])
        out, _ = self.preflight(state, replies)
        self.assertFalse(out["ok"])
        self.assertEqual(out["failed"], [{
            "host": "inference", "ssh": INFERENCE["ssh"], "env": "mlx",
            "check": f"access:{sl.QWEN3_17B.repo}", "detail": LICENCE,
        }])
        saved = self.saved()
        self.assertEqual(saved["steps"]["preflight"]["status"], "failed")
        self.assertIsNone(saved["steps"]["preflight"]["receipt"])
        self.assertEqual(saved["steps"]["smoke"]["status"], "pending")

    def test_every_failure_is_listed(self):
        state = self.fresh()
        self.which.return_value = None
        replies = {
            "mlx": probe_reply("mlx", failed=[("disk", "12 GB free"), ("hf_user", "log in")]),
            "conversion": probe_reply("conversion", python_ok=False),
            "cuda": probe_reply("cuda", failed=[("cuda", "not available")]),
        }
        out, _ = self.preflight(state, replies)
        self.assertEqual(
            [(f["host"], f["env"], f["check"]) for f in out["failed"]],
            [
                ("workstation", None, "ssh"),
                ("inference", "mlx", "disk"),
                ("inference", "mlx", "hf_user"),
                ("inference", "conversion", "python"),
                ("gpu", "cuda", "cuda"),
            ],
        )
        self.assertIn("3.9.1", out["failed"][3]["detail"])

    def test_ssh_failure_names_the_host_and_keeps_checking_others(self):
        state = self.fresh()
        replies = passing()
        replies["cuda"] = (255, "", "ssh: connect to host gpu-box port 22: Connection refused\n")
        out, calls = self.preflight(state, replies)
        self.assertFalse(out["ok"])
        self.assertEqual(len(calls), 3)
        [failure] = out["failed"]
        self.assertEqual((failure["host"], failure["ssh"], failure["env"], failure["check"]),
                         ("gpu", GPU["ssh"], "cuda", "ssh"))
        self.assertIn("Connection refused", failure["detail"])
        self.assertIn("255", failure["detail"])
        self.assertFalse(out["hosts"]["gpu"]["ok"])
        self.assertTrue(out["hosts"]["inference"]["mlx"]["ok"])
        self.assertEqual(self.saved()["steps"]["preflight"]["status"], "failed")

    def test_ssh_runner_error_is_a_failed_check(self):
        state = self.fresh()
        replies = passing()
        replies["mlx"] = StateError("ssh_failed", "ssh mini timed out after 300 s")
        out, _ = self.preflight(state, replies)
        [failure] = out["failed"]
        self.assertEqual((failure["host"], failure["env"], failure["check"]),
                         ("inference", "mlx", "ssh"))
        self.assertIn("timed out", failure["detail"])

    def test_remote_errors(self):
        state = self.fresh()
        replies = passing()
        usage = {"error": {"code": "usage", "message": "invalid choice: 'probe'"}}
        replies["cuda"] = (2, json.dumps(usage) + "\n", "")
        root = {"error": {"code": "invalid_root", "message": "--root /x is not a directory"}}
        replies["conversion"] = (1, json.dumps(root) + "\n", "")
        out, _ = self.preflight(state, replies)
        details = {f["env"]: (f["check"], f["detail"]) for f in out["failed"]}
        self.assertEqual(details["cuda"][0], "version_skew")
        self.assertIn("same commit", details["cuda"][1])
        self.assertEqual(details["conversion"][0], "invalid_root")
        self.assertIn("not a directory", details["conversion"][1])

    def test_probe_for_the_wrong_env_is_rejected(self):
        state = self.fresh()
        replies = passing()
        replies["conversion"] = probe_reply("mlx")
        out, _ = self.preflight(state, replies)
        [failure] = out["failed"]
        self.assertEqual((failure["env"], failure["check"]), ("conversion", "ssh"))

    def test_rerun_after_failure_records_done(self):
        state = self.fresh()
        replies = passing()
        replies["mlx"] = probe_reply("mlx", failed=[("disk", "low")])
        self.preflight(state, replies)
        state = self.saved()
        out, _ = self.preflight(state, passing())
        self.assertTrue(out["ok"])
        self.assertEqual(self.saved()["steps"]["preflight"]["status"], "done")

    def test_quote_failure_never_fails_preflight(self):
        state = self.fresh()
        for error, code, message in (
            (StateError("invalid_compute_profiles", "profiles.json: bad"),
             "invalid_compute_profiles", "profiles.json: bad"),
            (OSError("disk full"), "OSError", "disk full"),
        ):
            with mock.patch.object(quote, "compute", side_effect=error):
                whole_run = preflight.whole_run_quote(self.path)
            self.assertEqual(whole_run, {
                "status": "error",
                "error": {"code": code, "message": message},
                "disclaimer": quote.DISCLAIMER,
            })
        out = preflight.run(state, self.path, whole_run, runner=runner_for(passing()))
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["quote"], whole_run)
        receipt = self.saved()["steps"]["preflight"]["receipt"]
        self.assertEqual(receipt["details"]["quote"], out["quote"])


class PreflightCliTest(PreflightTestCase):
    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(list(argv))
        text = out.getvalue()
        self.assertEqual(text.count("\n"), 1, text)
        return code, json.loads(text)

    def test_success_and_failure_exit_codes(self):
        self.fresh(gpu=False)
        with mock.patch.object(hosts, "run_ssh", runner_for(passing(gpu=False))):
            code, out = self.run_cli("preflight", "--state", str(self.path))
        self.assertEqual(code, 0, out)
        self.assertTrue(out["ok"])
        self.assertEqual(out["next"], [f"python -m mas_guide next --state {self.path}"])
        self.assertEqual(out["state"], str(self.path))

        replies = passing(gpu=False)
        replies["mlx"] = probe_reply("mlx", failed=[("disk", "low")])
        with mock.patch.object(hosts, "run_ssh", runner_for(replies)):
            code, out = self.run_cli("preflight", "--state", str(self.path))
        self.assertEqual(code, 1, out)
        self.assertFalse(out["ok"])
        self.assertEqual(out["failed"][0]["check"], "disk")
        self.assertEqual(out["quote"]["status"], "no_compute_profile")
        self.assertEqual(out["next"], [f"python -m mas_guide preflight --state {self.path}"])

    def test_without_state(self):
        code, out = self.run_cli("preflight", "--state", str(self.path))
        self.assertEqual((code, out["error"]["code"]), (1, "state_missing"))

    def test_whole_run_quote_when_the_catalog_fetch_fails(self):
        profiles = Path(self.tmp.name) / "profiles.json"
        profiles.write_text(json.dumps({"schema": 1, "profiles": {
            step: {"A100-80GB": {"peak_vram_gib": 30, "sec_per_sample": 0.2,
                                 "measured_at": "2026-12-01T10:00:00+00:00", "evidence": "fixture"}}
            for step in sl.GPU_STEP_SAMPLES
        }}))
        os.environ[quote.PROFILES_ENV] = str(profiles)
        self.fresh()
        lock_free = []

        def fetch(url, timeout):
            # The catalog download must not run while preflight holds the state lock.
            try:
                with st.state_lock(self.path):
                    lock_free.append(True)
            except StateError:
                lock_free.append(False)
            raise ConnectionRefusedError(61, "Connection refused (tests are offline)")

        with mock.patch.object(hosts, "run_ssh", runner_for(passing())), \
                mock.patch.object(catalog, "default_fetch", fetch):
            code, out = self.run_cli("preflight", "--state", str(self.path))
        self.assertEqual(lock_free, [True])
        self.assertEqual(code, 0, out)
        self.assertTrue(out["ok"])
        q = out["quote"]
        self.assertEqual(q["status"], "incomplete")
        self.assertIsNone(q["total_on_demand"])
        self.assertEqual([(m["step"], m["reason"]) for m in q["missing"]],
                         [(step, "no_eligible_offer") for step in sl.GPU_STEP_SAMPLES])
        self.assertEqual([u["provider"] for u in q["catalog"]["unavailable"]], list(catalog.PROVIDERS))
        self.assertIsNone(q["price_date"])
        self.assertEqual(q["disclaimer"], quote.DISCLAIMER)
        receipt = st.load_state(self.path)["steps"]["preflight"]["receipt"]
        self.assertEqual(receipt["details"]["quote"], q)


if __name__ == "__main__":
    unittest.main()
