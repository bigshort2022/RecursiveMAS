import contextlib
import io
import json
import shlex
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mas_guide import cli, steps, transfer, verify
from mas_guide import state as st
from mas_guide.errors import StateError
from mas_guide.variants import sequential_light as sl

from tests_guide.test_steps import INFERENCE, critic_unblocked, receipt
from tests_guide.test_verify import fake_inner, fake_outer, sha_file

GPU_STEPS = ("inner_planner", "inner_critic", "inner_solver", "outer")
LINKS = "guide_runs/trained_links"
STAGING = "guide_runs/.trained_links.staging"


class FakeHosts:
    """Runs scp and ssh against two local directories standing in for the GPU Host and
    the Inference Host. Remote shell commands are the `rm -rf`, `mkdir -p` and `mv` the
    transfer sends, joined by `&&`; `verify` runs in-process with this checkout's code."""

    def __init__(self, test, gpu_root, inference_root, corrupt_on_upload=None,
                 fail_upload=None, fail_swap=False):
        self.test = test
        self.roots = {"gpu-box": gpu_root, "mini": inference_root}
        self.corrupt_on_upload = corrupt_on_upload  # path suffix tampered with in transit
        self.fail_upload = fail_upload  # path suffix whose upload fails
        self.fail_swap = fail_swap
        self.calls = []

    def __call__(self, argv):
        self.calls.append(list(argv))
        if argv[0] == "scp":
            return self.scp(argv)
        self.test.assertEqual(argv[:4], ["ssh", "-o", "BatchMode=yes", "mini"])
        words = shlex.split(argv[4])
        if words[0] == "cd":
            return self.verify(words)
        commands, current = [], []
        for word in words:
            if word == "&&":
                commands.append(current)
                current = []
            else:
                current.append(word)
        commands.append(current)
        for command in commands:
            if command[:2] == ["rm", "-rf"]:
                self.test.assertEqual(command[2], "--")
                for path in command[3:]:
                    self.inside(path)
                    shutil.rmtree(path, ignore_errors=True)
            elif command[:2] == ["mkdir", "-p"]:
                self.test.assertEqual(command[2], "--")
                for path in command[3:]:
                    Path(self.inside(path)).mkdir(parents=True, exist_ok=True)
            else:
                self.test.assertEqual(command[:2], ["mv", "--"], command)
                if self.fail_swap:
                    return 1, "", "mv: rename failed"
                source, dest = command[2:]
                Path(self.inside(source)).rename(self.inside(dest))
        return 0, "", ""

    def scp(self, argv):
        self.test.assertEqual(argv[:4], ["scp", "-s", "-o", "BatchMode=yes"])
        source, dest = argv[4], argv[5]
        uploading = dest.startswith("mini:")
        if uploading:
            dest = self.inside(dest.removeprefix("mini:"))
        else:
            self.test.assertTrue(source.startswith("gpu-box:"), argv)
            source = source.removeprefix("gpu-box:")
            self.test.assertTrue(source.startswith(str(self.roots["gpu-box"])))
        if uploading and self.fail_upload and dest.endswith(self.fail_upload):
            return 1, "", "scp: connection lost"
        if not Path(source).is_file() or not Path(dest).parent.is_dir():
            return 1, "", f"scp: {source}: No such file or directory"
        shutil.copyfile(source, dest)
        if uploading and self.corrupt_on_upload and dest.endswith(self.corrupt_on_upload):
            Path(dest).write_bytes(b"flipped in transit")
        return 0, "", ""

    def verify(self, words):
        cd, repo, conj, _python, *rest = words
        self.test.assertEqual((cd, repo, conj), ("cd", str(self.roots["mini"]), "&&"))
        self.test.assertEqual(rest[:4], ["-m", "mas_guide", "verify", "transfer"])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(rest[2:])
        return code, out.getvalue(), ""

    def inside(self, path):
        self.test.assertTrue(path.startswith(str(self.roots["mini"]) + "/"), path)
        return path


class TransferCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.gpu_root = self.tmp / "gpu repo"
        self.inference_root = self.tmp / "mini repo"
        self.gpu_root.mkdir()
        self.inference_root.mkdir()
        self.path = self.tmp / "guide" / "state.json"
        self.hosts = self.fake_hosts()

    def fake_hosts(self, **kwargs):
        return FakeHosts(self, self.gpu_root, self.inference_root, **kwargs)

    def fresh(self, gpu=True, done=("preflight", "smoke", "baseline", *GPU_STEPS)):
        """A saved state whose GPU Steps hold the Receipts `verify` made on the GPU repo."""
        state = st.new_state("sequential_light", {
            "inference": dict(INFERENCE, repo=str(self.inference_root)),
            "gpu": {"ssh": "gpu-box", "repo": str(self.gpu_root), "python": "/venv/bin/python"}
            if gpu else None,
            "mac_only": not gpu,
        })
        steps.refresh(state)
        for role in sl.ROLES:
            fake_inner(self.gpu_root, role)
        fake_outer(self.gpu_root)
        with critic_unblocked():
            for step_id in done:
                made = (verify.verify(step_id, self.gpu_root) if step_id in GPU_STEPS
                        else receipt(state, step_id))
                steps.record_receipt(state, step_id, made)
        st.save_state(self.path, state)
        return state

    def retrain(self, salt):
        """New Inner and Outer Loop outputs on the GPU Host, checked into `state`."""
        state = st.load_state(self.path)
        steps.refresh(state)
        for role in sl.ROLES:
            fake_inner(self.gpu_root, role, salt=salt)
        fake_outer(self.gpu_root, salt=salt)
        with critic_unblocked():
            for step_id in GPU_STEPS:
                steps.record_receipt(state, step_id, verify.verify(step_id, self.gpu_root))
        st.save_state(self.path, state)
        return state

    def run_transfer(self, state, hosts=None):
        return transfer.transfer(state, self.path, runner=hosts or self.hosts,
                                 workdir=self.tmp)

    def links_on_mini(self):
        root = self.inference_root / LINKS
        return {p.relative_to(root).as_posix(): sha_file(p)
                for p in root.rglob("*") if p.is_file()}

    def assertTransferFails(self, state, hosts=None, code="transfer_failed"):
        with self.assertRaises(StateError) as ctx:
            self.run_transfer(state, hosts)
        self.assertEqual(ctx.exception.code, code, ctx.exception.message)
        self.assertEqual(list(self.tmp.glob("mas-guide-transfer-*")), [], "temp dir left")
        self.assertFalse((self.inference_root / STAGING).exists(), "staging dir left")
        return ctx.exception.message

    def assertRefused(self, code, state, hosts=None):
        """Fails before the swap: the state is unchanged."""
        before = self.path.read_bytes()
        message = self.assertTransferFails(state, hosts, code)
        self.assertEqual(self.path.read_bytes(), before, "state changed")
        self.assertNotEqual(state["steps"]["transfer"]["status"], "done")
        return message


class TransferSuccessTest(TransferCase):
    def test_copies_checks_and_records_the_receipt(self):
        state = self.fresh()
        self.assertEqual(state["steps"]["transfer"]["status"], "ready")
        out = self.run_transfer(state)
        self.assertEqual((out["step"], out["status"], out["host"]),
                         ("transfer", "done", "workstation"))
        self.assertEqual((out["from"], out["to"]), ("gpu-box", "mini"))
        expected = {
            f"{LINKS}/{rel}": sha_file(self.gpu_root / rel) for _, rel in sl.TRANSFER_FILES
        }
        self.assertEqual(out["receipt"]["outputs"], expected)
        self.assertEqual(self.links_on_mini(),
                         {rel: sha_file(self.gpu_root / rel) for _, rel in sl.TRANSFER_FILES})
        self.assertFalse((self.inference_root / STAGING).exists())
        saved = st.load_state(self.path)
        made = saved["steps"]["transfer"]["receipt"]
        steps.validate_receipt(made, sl.STEPS["transfer"])
        self.assertEqual(made["outputs"], expected)
        self.assertEqual(made["inputs"], {
            f"outer:{path}": digest
            for path, digest in saved["steps"]["outer"]["receipt"]["outputs"].items()
        })
        self.assertEqual(made["details"]["guide_source_sha"], verify.guide_source_sha())
        self.assertEqual((made["details"]["gpu_ssh"], made["details"]["inference_ssh"]),
                         ("gpu-box", "mini"))
        # evaluation's dependencies (transfer, baseline) are now done.
        self.assertEqual(saved["steps"]["evaluation"]["status"], "ready")
        self.assertEqual(state["steps"]["evaluation"]["status"], "ready")
        self.assertEqual(list(self.tmp.glob("mas-guide-transfer-*")), [], "temp dir left")

    def test_exact_commands(self):
        self.run_transfer(self.fresh())
        calls = self.hosts.calls
        self.assertEqual(len(calls), 23)  # 10 downloads, prepare, 10 uploads, swap, verify
        downloads, (prepare,), uploads, (swap,), (check,) = (
            calls[:10], calls[10:11], calls[11:21], calls[21:22], calls[22:])
        self.assertEqual([c[4] for c in downloads],
                         [f"gpu-box:{self.gpu_root}/{rel}" for _, rel in sl.TRANSFER_FILES])
        staging = f"{self.inference_root}/{STAGING}"
        final = f"{self.inference_root}/{LINKS}"
        self.assertEqual([c[5] for c in uploads],
                         [f"mini:{staging}/{rel}" for _, rel in sl.TRANSFER_FILES])
        self.assertEqual(shlex.split(prepare[4]), [
            "rm", "-rf", "--", staging, "&&", "mkdir", "-p", "--",
            *(f"{staging}/train/ckpts/seq_light/{name}"
              for name in ("critic_math", "outer_math", "planner_math", "solver_math")),
        ])
        self.assertIn("'", prepare[4], "paths with spaces are quoted")
        self.assertEqual(shlex.split(swap[4]),
                         ["rm", "-rf", "--", final, "&&", "mv", "--", staging, final])
        self.assertEqual(shlex.split(check[4])[-4:],
                         ["verify", "transfer", "--root", str(self.inference_root)])

    def test_cli_transfer_and_next(self):
        self.fresh()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(["next", "--state", str(self.path)])
        plan = json.loads(out.getvalue())
        self.assertEqual(code, 0, plan)
        [action] = [a for a in plan["actions"] if a["step"] == "transfer"]
        self.assertEqual(action["command"]["host"], "workstation")
        self.assertNotIn("check", action)  # transfer records its own Receipt
        self.assertEqual(action["command"]["argv"][-4:],
                         ["mas_guide", "transfer", "--state", str(self.path.resolve())])
        out = io.StringIO()
        with contextlib.redirect_stdout(out), \
                mock.patch.object(transfer, "run_command", self.hosts):
            code = cli.main(["transfer", "--state", str(self.path)])
        result = json.loads(out.getvalue())
        self.assertEqual((code, result["status"]), (0, "done"), result)
        self.assertEqual(result["state"], str(self.path))
        self.assertIn("python -m mas_guide next", result["next"][0])

    def test_retransferring_the_same_files_keeps_evaluation_done(self):
        state = self.fresh()
        self.run_transfer(state)
        steps.record_receipt(state, "evaluation", receipt(state, "evaluation"))
        st.save_state(self.path, state)
        out = self.run_transfer(state)
        self.assertEqual(out["stale"], [])
        self.assertEqual(state["steps"]["evaluation"]["status"], "done")

    def test_retransfer_of_new_links_replaces_every_file(self):
        self.run_transfer(self.fresh())
        old = self.links_on_mini()
        (self.inference_root / LINKS / "leftover.txt").write_text("from an older layout")
        state = self.retrain("v2")
        out = self.run_transfer(state)
        self.assertEqual(out["status"], "done")
        new = self.links_on_mini()
        self.assertEqual(new, {rel: sha_file(self.gpu_root / rel)
                               for _, rel in sl.TRANSFER_FILES})
        self.assertTrue(all(new[rel] != old[rel] for rel in old if rel.endswith(".pt")))


class TransferAfterSwapFailureTest(TransferCase):
    """From the swap on, a failure leaves links that no Receipt describes: transfer is
    recorded failed (and saved) so `next` offers it again."""

    def assertMarkedFailed(self, state, hosts):
        message = self.assertTransferFails(state, hosts)
        self.assertIn("marked failed", message)
        self.assertEqual(state["steps"]["transfer"]["status"], "failed")
        saved = st.load_state(self.path)
        self.assertEqual(saved["steps"]["transfer"]["status"], "failed")
        steps.refresh(saved)
        self.assertIn(("transfer", "failed"),
                      [(a["step"], a["reason"]) for a in steps.next_actions(saved)["actions"]])
        return message, saved

    def test_failed_retransfer_after_a_successful_one_is_failed_not_done(self):
        state = self.fresh()
        self.run_transfer(state)
        first = st.load_state(self.path)["steps"]["transfer"]["receipt"]
        state = self.retrain("v2")
        corrupt = self.fake_hosts(corrupt_on_upload="solver_math/adapter.pt")
        message, saved = self.assertMarkedFailed(state, corrupt)
        self.assertIn(f"{LINKS}/train/ckpts/seq_light/solver_math/adapter.pt", message)
        # The last good Receipt is kept for comparison; the Step is not done.
        self.assertEqual(saved["steps"]["transfer"]["receipt"], first)

    def test_first_transfer_with_a_remote_hash_mismatch(self):
        state = self.fresh()
        self.assertMarkedFailed(
            state, self.fake_hosts(corrupt_on_upload="outer_math/outer_adapter_config.json"))

    def test_failed_swap(self):
        state = self.fresh()
        message, _ = self.assertMarkedFailed(state, self.fake_hosts(fail_swap=True))
        self.assertIn("mv: rename failed", message)

    def test_different_guide_code_on_the_inference_host(self):
        state = self.fresh()
        with mock.patch.object(verify, "guide_source_sha", side_effect=["remote", "local"]):
            message, _ = self.assertMarkedFailed(state, self.hosts)
        self.assertIn("version_skew", message)


class TransferRefusalTest(TransferCase):
    """Failures before the swap leave the state and the Inference Host's links unchanged."""

    def test_hash_mismatch_against_the_gpu_receipt(self):
        state = self.fresh()
        tampered = f"{sl.OUTER_SAVE_DIR}/outer_23.pt"
        (self.gpu_root / tampered).write_bytes(b"retrained without check")
        message = self.assertRefused("transfer_failed", state)
        self.assertIn(tampered, message)
        self.assertIn(state["steps"]["outer"]["receipt"]["outputs"][tampered], message)
        self.assertFalse(any(c[0] == "ssh" or c[-1].startswith("mini:")
                             for c in self.hosts.calls), "nothing sent to the Inference Host")

    def test_inner_file_checked_against_the_inner_receipt(self):
        state = self.fresh()
        tampered = f"{sl.inner_save_dir('critic')}/adapter_config.json"
        (self.gpu_root / tampered).write_text('{"adapter_type": "other"}')
        self.assertIn(tampered, self.assertRefused("transfer_failed", state))

    def test_download_failure_names_the_file(self):
        state = self.fresh()
        rel = f"{sl.inner_save_dir('planner')}/adapter.pt"
        (self.gpu_root / rel).unlink()
        message = self.assertRefused("transfer_failed", state)
        self.assertIn(f"copying {rel} from gpu-box", message)
        self.assertIn("No such file", message)

    def test_partial_upload_never_mixes_files_into_the_links(self):
        state = self.fresh()
        self.run_transfer(state)
        before = self.links_on_mini()
        state = self.retrain("v2")
        saved = self.path.read_bytes()
        flaky = self.fake_hosts(fail_upload="outer_math/outer_12.pt")
        message = self.assertRefused("transfer_failed", state, flaky)
        self.assertIn(f"copying {sl.OUTER_SAVE_DIR}/outer_12.pt to mini", message)
        self.assertIn("connection lost", message)
        # Earlier uploads of the new files went to staging only; the links are the old set.
        self.assertTrue(any(c[0] == "scp" and c[5].startswith("mini:") for c in flaky.calls))
        self.assertEqual(self.links_on_mini(), before)
        self.assertEqual(self.path.read_bytes(), saved)
        self.assertEqual(state["steps"]["transfer"]["status"], "stale")  # as retrain left it

    def test_mac_only_is_refused(self):
        state = self.fresh(gpu=False, done=("preflight", "smoke"))
        self.assertRefused("blocked_mac_only", state)
        self.assertEqual(self.hosts.calls, [])

    def test_outer_not_done_is_refused(self):
        state = self.fresh(done=("preflight", "inner_planner", "inner_critic", "inner_solver"))
        self.assertRefused("step_not_ready", state)
        self.assertEqual(self.hosts.calls, [])
        state = self.fresh()
        with critic_unblocked():
            steps.record_failure(state, "outer")
        st.save_state(self.path, state)
        self.assertRefused("step_not_ready", state)
        self.assertEqual(self.hosts.calls, [])


class VerifyOnInferenceTest(unittest.TestCase):
    """The reply of `verify transfer` on the Inference Host and how errors map."""

    INFERENCE = dict(INFERENCE, repo="/srv/mini repo")

    def reply(self, code, stdout):
        def runner(argv):
            self.assertEqual(argv[:4], ["ssh", "-o", "BatchMode=yes", "mini"])
            return code, stdout, "stderr text"
        return transfer._verify_on_inference(runner, self.INFERENCE)

    def assertReplyError(self, code, returncode, stdout):
        with self.assertRaises(StateError) as ctx:
            self.reply(returncode, stdout)
        self.assertEqual(ctx.exception.code, code, ctx.exception.message)
        return ctx.exception.message

    def test_remote_error_is_transfer_failed(self):
        error = {"error": {"code": "missing_artifact", "message": "transfer is missing x"}}
        message = self.assertReplyError("transfer_failed", 1, json.dumps(error))
        self.assertIn("missing_artifact: transfer is missing x", message)

    def test_usage_error_is_version_skew(self):
        error = {"error": {"code": "usage", "message": "invalid choice: 'transfer'"}}
        message = self.assertReplyError("version_skew", 2, json.dumps(error))
        self.assertIn("invalid choice", message)

    def test_non_json_is_ssh_failed(self):
        message = self.assertReplyError("ssh_failed", 255, "Permission denied (publickey)")
        self.assertIn("Permission denied", message)

    def test_good_reply_from_this_guide_code(self):
        good = {"outputs": {}, "details": {"guide_source_sha": verify.guide_source_sha()}}
        self.assertEqual(self.reply(0, json.dumps(good)), good)


if __name__ == "__main__":
    unittest.main()
