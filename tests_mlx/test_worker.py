"""Offline process-ownership tests; dry run never imports the numerical runtime."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from recursive_mas.contracts import Limits, RunRequest
from test_semantics import manifest_with_config


class OwnedWorkerTests(unittest.TestCase):
    def request(self, root):
        artifacts = root / "artifacts"
        artifacts.mkdir()
        manifest = manifest_with_config(artifacts)
        from recursive_mlx.bundle import manifest_v2

        manifest.write_text(json.dumps(manifest_v2(json.loads(manifest.read_text()), artifacts)))
        source = root / "input.json"
        source.write_text('[{"id":"a","question":"sample"}]', encoding="utf-8")
        return RunRequest(
            "infer", bundle=str(manifest), input=str(source), output=str(root / "out"),
            memory_budget_bytes=1024, dry_run=True,
        )

    def test_nonmain_thread_dry_run_uses_child_without_parent_mutation(self):
        from recursive_mlx.controller import run

        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
            root = Path(tmp)
            request = self.request(root)
            env = dict(os.environ)
            result = pool.submit(run, request).result(timeout=60)
            self.assertEqual(result.status, "ok", result.error)
            self.assertEqual(result.result["status"], "planned")
            self.assertEqual(result.worker_exit, 0)
            self.assertFalse((root / "out").exists())
            self.assertEqual(dict(os.environ), env)

    def test_deadline_and_preexisting_cancellation_never_report_success(self):
        from recursive_mlx.controller import run

        with tempfile.TemporaryDirectory() as tmp:
            request = self.request(Path(tmp))
            killed = run(replace(request, limits=Limits(timeout_s=0.000001)))
            self.assertEqual(killed.status, "deadline")
            stop = threading.Event()
            stop.set()
            cancelled = run(request, cancellation=stop)
            self.assertEqual(cancelled.status, "cancelled")
            self.assertIsNone(cancelled.worker_exit)

    def test_actual_cli_reports_worker_result_and_capacity_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = self.request(Path(tmp))
            cmd = [
                sys.executable, "-m", "recursive_mlx", "run", "--bundle", request.bundle,
                "--input", request.input, "--output", request.output,
                "--memory-budget-bytes", str(request.memory_budget_bytes), "--dry-run",
            ]
            child = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            self.assertEqual(child.returncode, 0, child.stderr)
            value = json.loads(child.stdout)
            self.assertEqual(value["status"], "planned")
            self.assertEqual(value["worker_exit"], 0)
            child = subprocess.run(
                cmd[:-1] + ["--allow-unqualified", "--host-reserve-bytes", str(2**62)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(child.returncode, 1, child.stderr)
            self.assertEqual(json.loads(child.stdout)["error"]["code"], "capacity")
            self.assertFalse(Path(request.output).exists())

    def test_cached_smoke_stream_agrees_with_authoritative_result(self):
        cmd = [
            sys.executable, "-B", "-m", "recursive_mlx", "smoke", "--cache", "ordinary",
            "--prefill-chunk-size", "1", "--stream-tokens", "--compile-selection", "--rounds", "3",
        ]
        child = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        self.assertEqual(child.returncode, 0, (child.stdout, child.stderr))
        result = json.loads(child.stdout)
        tokens = [event for row in child.stderr.splitlines() if row.startswith("{")
                  and (event := json.loads(row))["type"] == "token"]
        self.assertEqual([event["token_id"] for event in tokens], result["token_ids"])
        self.assertEqual([event["index"] for event in tokens], list(range(len(result["token_ids"]))))
        child = subprocess.run([*cmd, "--cache", "uncached"], capture_output=True, text=True, timeout=60)
        self.assertEqual(child.returncode, 1, child.stdout)
        self.assertIn("requires cached", json.loads(child.stdout)["error"]["message"])

    def test_cancelled_unresponsive_worker_is_reaped_despite_blocked_observer(self):
        import signal

        from recursive_mlx.admission import accelerator_lease
        from recursive_mlx.controller import run

        stop = threading.Event()
        release = threading.Event()
        child = []

        def on_event(event):
            if event["type"] == "worker_started":
                child.append(event["pid"])
                os.kill(event["pid"], signal.SIGSTOP)
                stop.set()
                release.wait(60)

        try:
            started = time.monotonic()
            result = run(
                RunRequest("smoke", Limits(timeout_s=120), memory_budget_bytes=256 * 1024**2,
                           cancel_grace_s=0.1),
                cancellation=stop, on_event=on_event,
            )
            # The observer stays blocked for 60 s; cancellation must not wait for it.
            self.assertLess(time.monotonic() - started, 30)
            self.assertEqual(result.status, "cancelled", result.error)
            self.assertEqual(result.worker_exit, -signal.SIGKILL)
            self.assertEqual(len(child), 1)
            with self.assertRaises(ProcessLookupError):
                os.kill(child[0], 0)
            with accelerator_lease():
                pass
        finally:
            release.set()

    def test_ok_terminal_frame_without_a_result_is_a_crashed_worker(self):
        import socket
        from types import SimpleNamespace

        from recursive_mlx import controller

        for frame, expected in ((b'{"schema": 1, "type": "terminal", "status": "ok"}\n', "crashed"),
                                (b'{"schema": 1, "type": "terminal", "status": "ok", "result": {}}\n', "ok")):
            with self.subTest(expected=expected):
                parent, child = socket.socketpair()
                with parent:
                    child.sendall(frame)
                    child.close()
                    process = SimpleNamespace(poll=lambda: 0, terminate=lambda: None, pid=-1, wait=lambda: 0)
                    status, code, _ = controller._exchange(
                        process, parent, controller._Events(None), time.monotonic() + 30, None, 0.1)
                self.assertEqual((status, code), (expected, 0))

    def test_cancellation_racing_completion_reports_committed_work_but_not_a_live_worker(self):
        import socket
        from types import SimpleNamespace
        from unittest import mock

        from recursive_mlx import controller

        ok = b'{"schema": 1, "type": "terminal", "status": "ok", "result": {"output": "published"}}\n'
        stopped = b'{"schema": 1, "type": "terminal", "status": "cancelled", "error": {"code": "cancelled"}}\n'
        # (frame, exit code once observed, cancellation requested, expected status). A worker still
        # running when its stop time expires is killed and never reported as finished work.
        cases = ((ok, 0, True, "ok"), (stopped, 1, True, "cancelled"), (ok, 1, True, "cancelled"),
                 (b"", 0, True, "cancelled"), (ok, None, False, "deadline"), (ok, None, True, "cancelled"))
        for frame, exit_code, cancel, expected in cases:
            running = exit_code is None
            with self.subTest(frame=frame, exit_code=exit_code, cancel=cancel):
                stop = threading.Event()
                if cancel:
                    stop.set()
                parent, child = socket.socketpair()
                with parent, mock.patch.object(controller, "_kill_group", return_value=-9) as kill:
                    child.sendall(frame)
                    child.close()
                    process = SimpleNamespace(poll=lambda code=exit_code: code, terminate=lambda: None, pid=-1)
                    status, code, terminal = controller._exchange(
                        process, parent, controller._Events(None),
                        time.monotonic() + (0.3 if running else 30), stop, 0.2 if running else 30)
                self.assertEqual(status, expected)
                self.assertEqual(kill.called, running)
                if expected == "ok":
                    self.assertEqual((code, terminal["result"]), (0, {"output": "published"}))
                else:
                    self.assertIsNone(terminal)

    def test_worker_reports_published_work_when_cancellation_lands_after_publication(self):
        import io
        import signal
        import socket
        from dataclasses import asdict
        from types import SimpleNamespace
        from unittest import mock

        from recursive_mas.contracts import Cancelled
        from recursive_mlx import worker

        request = asdict(RunRequest("smoke", Limits(timeout_s=30), memory_budget_bytes=256 * 1024**2))
        for published, expected in ((True, "ok"), (False, "cancelled")):
            with self.subTest(published=published):
                def execute(request, budget, emit):
                    os.kill(os.getpid(), signal.SIGTERM)
                    if published:
                        with self.assertRaises(Cancelled):
                            budget.check()
                        return {"output": "published"}
                    budget.check()
                    return {"output": "must not publish"}

                payload = json.dumps({**request, "deadline": time.monotonic() + 30}).encode()
                handlers = {signo: signal.getsignal(signo) for signo in (signal.SIGINT, signal.SIGTERM)}
                parent, child = socket.socketpair()
                try:
                    with parent, mock.patch.object(worker, "_execute", execute), \
                            mock.patch.object(sys, "argv", ["worker", str(child.detach())]), \
                            mock.patch.object(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(payload))), \
                            mock.patch.dict(os.environ):
                        code = worker.main()
                        frames = [json.loads(line) for line in parent.makefile("rb").read().splitlines()]
                finally:
                    for signo, handler in handlers.items():
                        signal.signal(signo, handler)
                terminal = frames[-1]
                self.assertEqual((terminal["type"], terminal["status"], code), ("terminal", expected, int(not published)))
                if published:
                    self.assertEqual(terminal["result"], {"output": "published"})

    def test_failing_observer_callback_does_not_stop_later_event_delivery(self):
        from recursive_mlx.controller import _Events

        seen = []

        def observer(event):
            seen.append(event)
            if event == "first":
                raise RuntimeError("observer failed")

        events = _Events(observer)
        events.send("first")
        events.send("second")
        events.close(time.monotonic() + 30)
        self.assertEqual(seen, ["first", "second"])

    def test_close_drains_queued_events_but_never_waits_past_the_deadline(self):
        from recursive_mlx.controller import _Events

        seen, release = [], threading.Event()

        def slow(event):
            time.sleep(0.05)
            seen.append(event)

        events = _Events(slow)
        for name in ("stopping", "stopped"):
            events.send(name)
        events.close(time.monotonic() + 30)
        self.assertEqual(seen, ["stopping", "stopped"])
        blocked = _Events(lambda event: release.wait(60))
        blocked.send("stuck")
        started = time.monotonic()
        try:
            blocked.close(started + 0.2)
            self.assertLess(time.monotonic() - started, 5)
            expired = _Events(lambda event: release.wait(60))
            expired.send("stuck")
            started = time.monotonic()
            expired.close(started - 1)
            self.assertLess(time.monotonic() - started, 1)
        finally:
            release.set()

    def test_exit_and_terminal_seen_before_stop_time_win_even_if_processed_after_it(self):
        import socket
        from types import SimpleNamespace
        from unittest import mock

        from recursive_mlx import controller

        event = b'{"schema": 1, "type": "event", "event": {"schema": 1, "type": "stage"}}\n'
        ok = b'{"schema": 1, "type": "terminal", "status": "ok", "result": {"output": "published"}}\n'

        class SlowEvents:
            # The observer stalls while the already-read terminal frame waits to be processed.
            def send(self, event):
                time.sleep(0.4)

        for late_exit, expected in ((False, "ok"), (True, "deadline")):
            with self.subTest(late_exit=late_exit):
                stop_by = time.monotonic() + 0.2
                parent, child = socket.socketpair()
                with parent, mock.patch.object(controller, "_kill_group", return_value=-9) as kill:
                    child.sendall(event + ok)
                    child.close()
                    poll = (lambda: 0 if time.monotonic() >= stop_by else None) if late_exit else (lambda: 0)
                    process = SimpleNamespace(poll=poll, terminate=lambda: None, pid=-1)
                    status, code, terminal = controller._exchange(process, parent, SlowEvents(), stop_by, None, 30)
                self.assertGreaterEqual(time.monotonic(), stop_by)
                self.assertEqual(status, expected)
                self.assertEqual(kill.called, late_exit)
                if late_exit:
                    self.assertIsNone(terminal)
                else:
                    self.assertEqual((code, terminal["result"]), (0, {"output": "published"}))

    def test_complete_ok_terminal_wins_over_an_exit_first_seen_after_the_stop_time(self):
        import socket
        from types import SimpleNamespace
        from unittest import mock

        from recursive_mlx import controller

        ok = b'{"schema": 1, "type": "terminal", "status": "ok", "result": {"output": "published"}}\n'
        failed = b'{"schema": 1, "type": "terminal", "status": "error", "error": {"code": "x"}}\n'
        # (frame, exit code, polls before the slow one, expected). The slow poll observes the exit only after the
        # stop time. A terminal frame already received before then is finished work; without one the deadline holds.
        cases = ((ok, 0, 1, "ok"), (ok, 0, 0, "deadline"), (b"", 0, 1, "deadline"), (failed, 1, 1, "deadline"),
                 (ok, 1, 1, "deadline"))
        for frame, exit_code, quick, expected in cases:
            with self.subTest(frame=frame, exit_code=exit_code, quick=quick):
                stop_by = time.monotonic() + 0.3
                polls = []

                def poll(exit_code=exit_code, quick=quick):
                    polls.append(None)
                    if len(polls) <= quick:
                        return None
                    time.sleep(max(0.0, stop_by - time.monotonic()) + 0.05)
                    return exit_code

                parent, child = socket.socketpair()
                with parent, mock.patch.object(controller, "_kill_group", return_value=-9) as kill:
                    child.sendall(frame)
                    child.close()
                    process = SimpleNamespace(poll=poll, terminate=lambda: None, pid=-1)
                    status, code, terminal = controller._exchange(
                        process, parent, controller._Events(None), stop_by, None, 30)
                self.assertGreaterEqual(time.monotonic(), stop_by)
                self.assertEqual(status, expected)
                self.assertEqual(kill.called, expected == "deadline")
                if expected == "ok":
                    self.assertEqual((code, terminal["result"]), (0, {"output": "published"}))
                else:
                    self.assertIsNone(terminal)

    def test_inherited_lease_survives_controller_fd_close(self):
        from recursive_mlx.admission import CapacityError, accelerator_lease

        with accelerator_lease() as lease:
            sleeper = subprocess.Popen(
                [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"],
                stdin=subprocess.PIPE, pass_fds=(lease,),
            )
        try:
            with self.assertRaises(CapacityError), accelerator_lease():
                self.fail("replacement unexpectedly acquired the live child's lease")
        finally:
            sleeper.communicate(timeout=5)
        with accelerator_lease():
            pass
