"""Dependency-light public API; no accelerator or process-global mutations."""

import json
import os
import queue
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from recursive_mas.contracts import RunOutcome, RunRequest, canonical

from .admission import CapacityError, accelerator_lease


MAX_FRAME = 64 * 1024
_ENV = ("HOME", "LANG", "LC_ALL", "LC_CTYPE", "PATH", "TMPDIR", "TZ")


class _Events:
    def __init__(self, callback):
        self.callback = callback
        self.queue = queue.Queue(maxsize=32)
        self.thread = None

    def _consume(self):
        while (event := self.queue.get()) is not None:
            try:
                self.callback(event)
            except Exception:
                continue  # A failing observer callback is not failed work; keep draining.

    def send(self, event):
        if self.callback is None:
            return
        if self.thread is None:
            self.thread = threading.Thread(target=self._consume, daemon=True)
            self.thread.start()
        try:
            self.queue.put_nowait(event)
        except queue.Full:
            pass

    def close(self, deadline):
        """Stop delivery, waiting briefly for queued events but never past the operation deadline."""
        if self.thread is not None:
            try:
                self.queue.put_nowait(None)
            except queue.Full:
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    pass
                self.queue.put_nowait(None)
            self.thread.join(max(0.0, min(1.0, deadline - time.monotonic())))


def _kill_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return process.wait()


def _completed(terminal, buffer, exit_code):
    return (not buffer and exit_code == 0 and terminal is not None and terminal.get("status") == "ok"
            and isinstance(terminal.get("result"), dict))


def _exchange(process, channel, events, deadline, cancellation, grace):
    buffer = bytearray()
    terminal = stopped = None
    stop_by = deadline
    channel_open = True
    exit_code = None
    while True:
        now = time.monotonic()
        if stopped is None and cancellation is not None and cancellation.is_set():
            stopped = "cancelled"
            stop_by = min(deadline, now + grace)
            events.send({"schema": 1, "type": "stopping", "reason": stopped})
            process.terminate()
        if exit_code is None:
            # Only an exit observed before the stop time is timely; then its frames may still be drained.
            if now >= stop_by:
                return stopped or "deadline", _kill_group(process), None
            exit_code = process.poll()
            if (exit_code is not None and time.monotonic() >= stop_by
                    and not _completed(terminal, buffer, exit_code)):
                return stopped or "deadline", _kill_group(process), None
        ready = channel_open and select.select(
            [channel], [], [], 0 if exit_code is not None else min(0.025, stop_by - now)
        )[0]
        if ready:
            chunk = channel.recv(MAX_FRAME)
            if not chunk:
                channel_open = False
            else:
                buffer.extend(chunk)
                while (end := buffer.find(b"\n")) >= 0:
                    if end >= MAX_FRAME:
                        raise ValueError("oversized worker IPC frame")
                    frame = json.loads(buffer[:end])
                    del buffer[: end + 1]
                    if not isinstance(frame, dict) or frame.get("schema") != 1:
                        raise ValueError("invalid worker IPC frame")
                    if frame.get("type") == "terminal" and terminal is None:
                        terminal = frame
                    elif frame.get("type") == "event" and terminal is None:
                        events.send(frame["event"])
                    else:
                        raise ValueError("unexpected worker IPC frame")
                if len(buffer) >= MAX_FRAME:
                    raise ValueError("oversized worker IPC frame")
                continue
        if exit_code is not None and not ready:
            if stopped and not _completed(terminal, buffer, exit_code):
                return stopped, exit_code, None
            if (buffer or terminal is None or (terminal.get("status") == "ok") != (exit_code == 0)
                    or (terminal.get("status") == "ok" and not isinstance(terminal.get("result"), dict))):
                return "crashed", exit_code, None
            return terminal["status"], exit_code, terminal
        if not channel_open and exit_code is None:
            time.sleep(min(0.01, max(0, stop_by - time.monotonic())))


def run(request: RunRequest, *, on_event=None, cancellation=None) -> RunOutcome:
    """Execute one finite request. Cancellation is a thread-safe Event-like object."""
    started = time.monotonic()
    deadline = started + request.limits.timeout_s

    def outcome(status, exit_code=None, frame=None, message=None):
        frame = frame or {}
        if status in ("cancelled", "deadline"):
            events.send({"schema": 1, "type": "stopped", "reason": status})
        if status != "ok" and message is None:
            message = {
                "cancelled": "operation cancelled",
                "deadline": "operation deadline exceeded",
                "crashed": "worker exited without a valid terminal record",
            }.get(status, "worker failed")
        return RunOutcome(
            status, time.monotonic() - started, exit_code, frame.get("result"),
            frame.get("error") or ({"code": status, "message": message} if message else None),
        )

    events = _Events(on_event)
    try:
        if cancellation is not None and cancellation.is_set():
            return outcome("cancelled")
        payload = asdict(request)
        for key in ("bundle", "input", "output", "config", "adapter"):
            if payload[key] is not None:
                payload[key] = os.path.abspath(payload[key])
        payload["deadline"] = deadline
        encoded = canonical(payload).encode()
        if len(encoded) > MAX_FRAME:
            return outcome("invalid", message="request exceeds the IPC byte limit")
        if time.monotonic() >= deadline:
            return outcome("deadline")
        metadata_only = request.dry_run or request.operation in ("migrate", "seal")
        lease = nullcontext(None) if metadata_only else accelerator_lease()
        with lease as lease_fd, tempfile.TemporaryFile() as source:
            source.write(encoded)
            source.seek(0)
            parent, child = socket.socketpair()
            with parent, child:
                if time.monotonic() >= deadline:
                    return outcome("deadline")
                pass_fds = (child.fileno(),) if lease_fd is None else (child.fileno(), lease_fd)
                process = subprocess.Popen(
                    [sys.executable, "-B", "-m", "recursive_mlx.worker", str(child.fileno())],
                    cwd=Path(__file__).resolve().parent.parent,
                    stdin=source,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env={name: os.environ[name] for name in _ENV if name in os.environ},
                    pass_fds=pass_fds,
                    start_new_session=True,
                )
                child.close()
                try:
                    return outcome(*_exchange(
                        process, parent, events, deadline, cancellation, request.cancel_grace_s
                    ))
                except (OSError, ValueError, KeyError) as exc:
                    return outcome("crashed", _kill_group(process), message=str(exc))
                finally:
                    if process.poll() is None:
                        _kill_group(process)
    except CapacityError as exc:
        return outcome("capacity", message=str(exc))
    except OSError as exc:
        return outcome("crashed", message=str(exc))
    finally:
        events.close(deadline)
