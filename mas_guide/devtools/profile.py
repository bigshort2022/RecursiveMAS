"""Compute Profile measurement (plan Task 5): peak VRAM and seconds per training sample.

Subcommands (`python -m mas_guide.devtools.profile <cmd>`; one JSON object on stdout,
`{"error": {"code", "message"}}` and exit 1 on failure, exit 2 on usage errors):

- `run --step <inner_planner|inner_critic|inner_solver|outer> --root <repo> --out <file>
  [--smi-index N]` (GPU Host, under its training Python, from the repo root): runs the
  Step's training script in this process (`runpy.run_path`) with the guide's rendered argv
  (`variants/sequential_light.py`), overriding `--max_steps 30` (60 training samples at
  batch size 2), `--save_dir guide_runs/profile/<step>` and `--log_every 1`. The outer Step
  also takes its `--agent{1,2,3}_inner_aligner_path` from the three inner profile runs'
  save dirs, so run the inner Steps first. In-process, `torch.cuda.max_memory_allocated`
  sees the script's allocations; a thread samples `nvidia-smi` memory.used every second;
  the script's stdout goes to stderr through a wrapper that timestamps its
  `step=N loss=...` lines (both trainers print one per optimizer step at `--log_every 1`).
  Seconds per sample are timed over steps 6..30, after the first 10 samples (warmup).
  The sampled card must be CUDA device 0: same name, same UUID when both nvidia-smi and
  torch report one, and an nvidia-smi peak no lower than torch's allocated peak; otherwise
  `gpu_mismatch`. A failing script gives `training_failed` with its traceback's last lines.
  Writes (never overwrites) and prints the measurement:
      {"step", "gpu_model" (canonical gpus.py id, else the raw device name),
       "peak_vram_gib" (max_memory_allocated), "peak_vram_gib_smi" (nvidia-smi peak),
       "sec_per_sample", "samples_timed", "measured_at", "evidence": {argv, GPU, driver,
       CUDA and torch versions, raw figures, step times, start/end UTC times, ...}}
- `merge --inputs <file...> [--profiles <compute_profiles.json>] --evidence <file>`
  (Workstation): validates each measurement, writes them into the Compute Profiles file
  in the schema `quote.load_profiles` accepts (`profiles[step][gpu] = {peak_vram_gib:
  the larger of the two peaks, sec_per_sample, measured_at, evidence: <evidence path>}`,
  both figures rounded up to 3 decimals) and the raw measurements to the evidence file,
  which must not exist yet. A measurement for a (Step, GPU) already in the file replaces it.
  The profiles file is replaced first; if the evidence file then cannot be written, the
  previous profiles file is put back.
"""

import importlib
import json
import math
import os
import re
import runpy
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime, timezone
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

from ..errors import StateError
from ..quotes import gpus, quote
from ..steps import WORKSTATION_REPO
from ..variants import sequential_light as sl
from . import Parser, cli_main, read_json, refuse_existing, write_new_json

GPU_STEPS = quote.GPU_STEPS
# 30 optimizer steps at batch size 2 = 60 training samples; the first 5 steps
# (10 samples) are warmup and not timed.
PROFILE_STEPS = 30
WARMUP_STEPS = 5
SAMPLES_PER_STEP = {
    **{f"inner_{role}": sl.TRAIN_BATCH_SIZE * sl.INNER_GRAD_ACCUM_STEPS for role in sl.ROLES},
    "outer": sl.TRAIN_BATCH_SIZE,
}
PROFILE_DIR = "guide_runs/profile"
SMI_INTERVAL_S = 1.0
SMI_TIMEOUT_S = 10
_GIB = 2**30
_ROUND = Decimal("0.001")
STEP_LINE = re.compile(r"step=(\d+) loss=")

# torch.cuda.get_device_properties(...).name -> canonical id in gpus.MODELS. A name not
# listed here stays raw in the measurement, and `merge` refuses it until it is added.
GPU_NAMES = {
    "NVIDIA A10": "A10",
    "NVIDIA A10G": "A10G",
    "NVIDIA A30": "A30",
    "NVIDIA A40": "A40",
    "NVIDIA A100-PCIE-40GB": "A100-40GB",
    "NVIDIA A100-SXM4-40GB": "A100-40GB",
    "NVIDIA A100 80GB PCIe": "A100-80GB",
    "NVIDIA A100-SXM4-80GB": "A100-80GB-SXM",
    "NVIDIA H100 PCIe": "H100-PCIe",
    "NVIDIA H100 80GB HBM3": "H100-SXM",
    "NVIDIA H100 NVL": "H100-NVL",
    "NVIDIA H200": "H200-SXM",
    "NVIDIA L4": "L4",
    "NVIDIA L40": "L40",
    "NVIDIA L40S": "L40S",
    "NVIDIA RTX A4000": "RTXA4000",
    "NVIDIA RTX A5000": "RTXA5000",
    "NVIDIA RTX A6000": "RTXA6000",
    "NVIDIA RTX 6000 Ada Generation": "RTX6000-Ada",
    "NVIDIA GeForce RTX 3090": "RTX3090",
    "NVIDIA GeForce RTX 4090": "RTX4090",
    "NVIDIA GeForce RTX 5090": "RTX5090",
    "Tesla T4": "T4",
    "Tesla V100-SXM2-16GB": "V100-16GB",
    "Tesla V100-SXM2-32GB": "V100-32GB",
}

_MEASUREMENT_KEYS = {
    "step", "gpu_model", "peak_vram_gib", "peak_vram_gib_smi", "sec_per_sample",
    "samples_timed", "measured_at", "evidence",
}
_EVIDENCE_KEYS = {
    "argv", "gpu_name", "driver_version", "cuda_version", "torch_version", "started_at",
    "ended_at",
}


# ---- pure helpers -------------------------------------------------------------------------


def canonical_gpu(device_name):
    """The gpus.py id of a torch device name, or the name itself when it is not mapped."""
    return GPU_NAMES.get(device_name, device_name)


def override_argv(argv, overrides):
    """`argv` with each `--flag value` in `overrides` replaced, or appended when absent."""
    out = list(argv)
    for flag, value in overrides.items():
        if flag in out:
            index = out.index(flag)
            if index + 1 >= len(out):
                raise ValueError(f"{flag} has no value in {argv!r}")
            out[index + 1] = value
        else:
            out += [flag, value]
    return out


def profile_argv(step, python):
    """The guide's rendered argv for `step`, with the profile run's overrides."""
    if step not in GPU_STEPS:
        raise StateError("unknown_step", f"{step!r} is not a GPU Step ({', '.join(GPU_STEPS)})")
    state = {"hosts": {"gpu": {"python": python, "repo": "."}}}
    rendered = sl.STEPS[step].render_command(state)  # role_blocked for a blocked Role
    overrides = {
        "--max_steps": str(PROFILE_STEPS),
        "--save_dir": f"{PROFILE_DIR}/{step}",
        "--log_every": "1",
    }
    if step == "outer":
        for agent, role in enumerate(sl.ROLES, start=1):
            overrides[f"--agent{agent}_inner_aligner_path"] = f"{PROFILE_DIR}/inner_{role}"
    return override_argv(rendered["argv"], overrides)


def parse_step_line(line):
    """N for a trainer's `step=N loss=...` log line, else None."""
    match = STEP_LINE.match(line)
    return int(match.group(1)) if match else None


def sec_per_sample(events, samples_per_step):
    """(seconds per training sample over steps WARMUP_STEPS+1..PROFILE_STEPS, samples timed).

    `events` are (step, clock time) pairs in log order; they must be exactly steps
    1..PROFILE_STEPS, which also proves the `--max_steps`/`--log_every` overrides took effect.
    """
    steps = [step for step, _ in events]
    if steps != list(range(1, PROFILE_STEPS + 1)):
        raise StateError(
            "bad_step_log",
            f"expected one `step=N loss=` line for each step 1..{PROFILE_STEPS}, got {steps}",
        )
    times = dict(events)
    elapsed = times[PROFILE_STEPS] - times[WARMUP_STEPS]
    samples = (PROFILE_STEPS - WARMUP_STEPS) * samples_per_step
    if not elapsed > 0:
        raise StateError("bad_step_log", "the timed steps took no time")
    return elapsed / samples, samples


def smi_memory_argv(index):
    return ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
            "-i", str(index)]


def smi_info_argv(index):
    return ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits", "-i", str(index)]


def parse_smi_memory(text):
    """MiB used, from one line of `nvidia-smi --query-gpu=memory.used` csv output."""
    lines = text.strip().splitlines()
    if len(lines) != 1 or not lines[0].strip().isdigit():
        raise ValueError(f"unexpected nvidia-smi memory output {text!r}")
    return int(lines[0].strip())


def parse_smi_info(text):
    """(name, driver version, total MiB) from one line of the name/driver/memory query."""
    lines = text.strip().splitlines()
    parts = lines[0].rsplit(",", 2) if len(lines) == 1 else []
    if len(parts) != 3 or not parts[2].strip().isdigit():
        raise ValueError(f"unexpected nvidia-smi info output {text!r}")
    return parts[0].strip(), parts[1].strip(), int(parts[2].strip())


def smi_uuid_argv(index):
    return ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", str(index)]


def normalize_uuid(value):
    """A GPU UUID as lowercase hex groups without nvidia-smi's `GPU-` prefix; None if absent.

    torch reports `get_device_properties(i).uuid` without the prefix, nvidia-smi with it.
    """
    if value is None:
        return None
    text = str(value).strip().lower()
    if len(text.splitlines()) > 1:
        raise ValueError(f"unexpected nvidia-smi uuid output {value!r}")
    return text.removeprefix("gpu-") or None


def run_smi(argv):
    return subprocess.run(
        argv, capture_output=True, text=True, timeout=SMI_TIMEOUT_S, check=True
    ).stdout


class StepClock:
    """A stdout stand-in that passes text to `stream` and timestamps `step=N` lines."""

    def __init__(self, stream, clock):
        self.stream = stream
        self.clock = clock
        self.events = []
        self._partial = ""

    def write(self, text):
        self.stream.write(text)
        *lines, self._partial = (self._partial + text).split("\n")
        for line in lines:
            step = parse_step_line(line)
            if step is not None:
                self.events.append((step, self.clock()))
        return len(text)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):  # encoding, isatty, fileno, ...
        return getattr(self.stream, name)


class SmiSampler:
    """Samples nvidia-smi memory.used at start, every `interval` seconds, and at stop."""

    def __init__(self, runner, index, interval):
        self.runner = runner
        self.argv = smi_memory_argv(index)
        self.interval = interval
        self.samples = []
        self.errors = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="smi-sampler", daemon=True)

    def start(self):
        self._sample()
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()
        self._sample()

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def _sample(self):
        try:
            self.samples.append(parse_smi_memory(self.runner(self.argv)))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            self.errors.append(f"{type(exc).__name__}: {exc}")


# ---- run (GPU Host) -----------------------------------------------------------------------


def run(step, root, out, smi_index=0, torch=None, runner=run_smi, clock=time.monotonic,
        interval=SMI_INTERVAL_S):
    """Measure one GPU Step in this process; writes and returns the measurement."""
    out = Path(out)
    refuse_existing(out)
    root = Path(root).resolve()
    argv = profile_argv(step, sys.executable)
    script = root / argv[1]
    if not script.is_file():
        raise StateError("not_a_repo", f"{script} does not exist; pass --root <repo>")
    if step == "outer":
        _check_inner_profiles(root)
    if torch is None:
        try:
            torch = importlib.import_module("torch")
        except ImportError as exc:
            raise StateError("no_torch", f"torch is not importable here: {exc}") from None
    if not torch.cuda.is_available():
        raise StateError("no_cuda", "torch.cuda.is_available() is False")
    props = torch.cuda.get_device_properties(0)
    try:
        smi_name, driver, smi_total_mib = parse_smi_info(runner(smi_info_argv(smi_index)))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise StateError("nvidia_smi_failed", f"{type(exc).__name__}: {exc}") from None
    if smi_name != props.name:
        raise StateError(
            "gpu_mismatch",
            f"nvidia-smi index {smi_index} is {smi_name!r} but CUDA device 0 is "
            f"{props.name!r}; pass the matching --smi-index",
        )
    # Same model name is not the same card on a multi-GPU host; compare UUIDs when both
    # sides report one.
    torch_uuid = normalize_uuid(getattr(props, "uuid", None))
    try:
        smi_uuid = normalize_uuid(runner(smi_uuid_argv(smi_index)))
    except (OSError, ValueError, subprocess.SubprocessError):
        smi_uuid = None
    if torch_uuid and smi_uuid and torch_uuid != smi_uuid:
        raise StateError(
            "gpu_mismatch",
            f"nvidia-smi index {smi_index} is GPU {smi_uuid} but CUDA device 0 is "
            f"{torch_uuid}; pass the matching --smi-index",
        )
    gpu_match = "uuid" if torch_uuid and smi_uuid else "name"
    torch.cuda.reset_peak_memory_stats(0)
    stdout = StepClock(sys.stderr, clock)
    sampler = SmiSampler(runner, smi_index, interval)
    saved = (sys.argv, list(sys.path), os.getcwd(), sys.stdout)
    started_at = _utc_now()
    t0 = clock()
    sampler.start()
    try:
        os.chdir(root)
        sys.path.insert(0, str(script.parent))
        sys.argv = argv[1:]
        sys.stdout = stdout
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise StateError("training_failed", f"{argv[1]} exited with {exc.code}") from None
    except Exception as exc:
        raise StateError(
            "training_failed", f"{type(exc).__name__}: {exc}\n{_traceback_tail()}"
        ) from None
    finally:
        sys.stdout = saved[3]
        os.chdir(saved[2])
        sys.argv = saved[0]
        sys.path[:] = saved[1]
        sampler.stop()
    ended_at = _utc_now()
    peak_bytes = torch.cuda.max_memory_allocated(0)
    seconds, timed = sec_per_sample(stdout.events, SAMPLES_PER_STEP[step])
    if not sampler.samples:
        raise StateError(
            "no_smi_samples", f"nvidia-smi gave no memory reading: {sampler.errors[:3]}"
        )
    smi_peak_mib = max(sampler.samples)
    # The card's used memory always includes what torch allocated on it; less means the
    # sampler watched another card.
    if smi_peak_mib * 2**20 < peak_bytes:
        raise StateError(
            "gpu_mismatch",
            f"nvidia-smi index {smi_index} peaked at {smi_peak_mib} MiB, below torch's "
            f"{peak_bytes} allocated bytes on CUDA device 0; pass the matching --smi-index",
        )
    measurement = {
        "step": step,
        "gpu_model": canonical_gpu(props.name),
        "peak_vram_gib": peak_bytes / _GIB,
        "peak_vram_gib_smi": smi_peak_mib / 1024,
        "sec_per_sample": seconds,
        "samples_timed": timed,
        "measured_at": ended_at,
        "evidence": {
            "argv": argv,
            "display": shlex.join(argv),
            "cwd": str(root),
            "runner": "in-process runpy.run_path by mas_guide.devtools.profile",
            "gpu_name": props.name,
            "gpu_total_memory_bytes": props.total_memory,
            "cuda_device_count": torch.cuda.device_count(),
            "smi_index": smi_index,
            "smi_name": smi_name,
            "smi_memory_total_mib": smi_total_mib,
            "gpu_uuid": torch_uuid,
            "smi_uuid": smi_uuid,
            "gpu_match": gpu_match,
            "driver_version": driver,
            "cuda_version": torch.version.cuda,
            "torch_version": torch.__version__,
            "max_memory_allocated_bytes": peak_bytes,
            "smi_peak_memory_used_mib": smi_peak_mib,
            "smi_samples": len(sampler.samples),
            "smi_errors": sampler.errors[:10],
            "smi_interval_s": interval,
            "profile_steps": PROFILE_STEPS,
            "warmup_steps": WARMUP_STEPS,
            "samples_per_step": SAMPLES_PER_STEP[step],
            "step_times_s": [[s, t - t0] for s, t in stdout.events],
            "started_at": started_at,
            "ended_at": ended_at,
        },
    }
    write_new_json(out, measurement)
    return measurement


def _check_inner_profiles(root):
    missing = [
        f"{PROFILE_DIR}/inner_{role}/{name}"
        for role in sl.ROLES
        for name in ("adapter.pt", "adapter_config.json")
        if not (root / PROFILE_DIR / f"inner_{role}" / name).is_file()
    ]
    if missing:
        raise StateError(
            "missing_inner_profile",
            f"the outer profile loads the inner profile runs' adapters; missing {missing}. "
            "Run `profile run` for each inner Step first",
        )


def _traceback_tail(lines=40):
    """The last `lines` lines of the traceback being handled."""
    return "\n".join(traceback.format_exc().splitlines()[-lines:])


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---- merge (Workstation) ------------------------------------------------------------------


def validate_measurement(data, where):
    """`data` if it is a well-formed `run` measurement of a canonical GPU, else StateError."""
    def bad(message):
        raise StateError("invalid_measurement", f"{where}: {message}")

    if not isinstance(data, dict) or set(data) != _MEASUREMENT_KEYS:
        bad(f"must be an object with exactly {', '.join(sorted(_MEASUREMENT_KEYS))}")
    step = data["step"]
    if step not in GPU_STEPS:
        bad(f"step {step!r} is not a GPU Step ({', '.join(GPU_STEPS)})")
    for key in ("peak_vram_gib", "peak_vram_gib_smi", "sec_per_sample"):
        value = data[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            bad(f"{key} must be a positive number, got {value!r}")
    expected = (PROFILE_STEPS - WARMUP_STEPS) * SAMPLES_PER_STEP[step]
    if type(data["samples_timed"]) is not int or data["samples_timed"] != expected:
        bad(f"samples_timed must be {expected}")
    try:
        moment = datetime.fromisoformat(data["measured_at"])
    except (TypeError, ValueError):
        moment = None
    if moment is None or moment.tzinfo is None:
        bad("measured_at must be an ISO-8601 time with a UTC offset")
    evidence = data["evidence"]
    if not isinstance(evidence, dict) or not _EVIDENCE_KEYS <= set(evidence):
        bad(f"evidence must be an object with at least {', '.join(sorted(_EVIDENCE_KEYS))}")
    argv = evidence["argv"]
    if not isinstance(argv, list) or not all(isinstance(a, str) for a in argv):
        bad("evidence.argv must be a list of strings")
    flags = dict(zip(argv, argv[1:]))
    if flags.get("--max_steps") != str(PROFILE_STEPS) or flags.get("--log_every") != "1":
        bad(f"evidence.argv must run --max_steps {PROFILE_STEPS} --log_every 1")
    if data["gpu_model"] not in gpus.MODELS:
        raise StateError(
            "unknown_gpu",
            f"{where}: gpu_model {data['gpu_model']!r} is not a canonical GPU id "
            "(mas_guide/quotes/gpus.py); add the device name to profile.GPU_NAMES or set "
            "gpu_model to the canonical id",
        )
    return data


def merge(inputs, profiles_path, evidence_path, now=None):
    """Write measurements into the Compute Profiles file and the evidence file."""
    profiles_path, evidence_path = Path(profiles_path), Path(evidence_path)
    refuse_existing(evidence_path)
    quote.load_profiles(profiles_path)  # the committed file must already be valid
    data = read_json(profiles_path, "invalid_compute_profiles")
    measurements = [validate_measurement(read_json(p, "invalid_measurement"), p) for p in inputs]
    if not measurements:
        raise StateError("invalid_measurement", "no measurements given")
    reference = _repo_relative(evidence_path)
    seen, written, replaced = set(), [], []
    for m in measurements:
        key = (m["step"], m["gpu_model"])
        if key in seen:
            raise StateError("duplicate_measurement", f"two measurements of {key[0]} on {key[1]}")
        seen.add(key)
        by_gpu = data["profiles"].setdefault(m["step"], {})
        if m["gpu_model"] in by_gpu:
            replaced.append(f"{key[0]}/{key[1]}")
        by_gpu[m["gpu_model"]] = {
            "peak_vram_gib": _round_up(max(m["peak_vram_gib"], m["peak_vram_gib_smi"])),
            "sec_per_sample": _round_up(m["sec_per_sample"]),
            "measured_at": m["measured_at"],
            "evidence": reference,
        }
        written.append(f"{key[0]}/{key[1]}")
    data["profiles"] = {
        step: dict(sorted(data["profiles"][step].items()))
        for step in GPU_STEPS if step in data["profiles"]
    }
    text = json.dumps(data, indent=2) + "\n"
    # Exactly the loader's validation, on exactly the bytes about to be written.
    quote.parse_profiles(json.loads(text, parse_float=Decimal), profiles_path)
    previous = profiles_path.read_bytes()
    _replace_text(profiles_path, text)
    try:
        write_new_json(evidence_path, {
            "schema": 1,
            "kind": "compute_profiles",
            "created_at": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
            "profiles_file": _repo_relative(profiles_path),
            "profile_steps": PROFILE_STEPS,
            "warmup_steps": WARMUP_STEPS,
            "measurements": measurements,
        })
    except BaseException:
        # No profile may cite an evidence file that was never written.
        _replace_text(profiles_path, previous.decode("utf-8"))
        raise
    return {"profiles": str(profiles_path), "evidence": str(evidence_path),
            "written": written, "replaced": replaced}


def _round_up(value):
    """`value` rounded up to 3 decimals: a Quote must never understate VRAM or runtime."""
    return float(Decimal(repr(value)).quantize(_ROUND, rounding=ROUND_CEILING))


def _repo_relative(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(WORKSTATION_REPO).as_posix()
    except ValueError:
        return str(path)


def _replace_text(path, text):
    fd, tmp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


# ---- CLI ----------------------------------------------------------------------------------


def parser():
    p = Parser(prog="python -m mas_guide.devtools.profile",
               description="Compute Profile measurement (plan Task 5).")
    p.set_defaults(command=None)
    sub = p.add_subparsers(dest="command")
    r = sub.add_parser("run", help="measure one GPU Step on this GPU Host")
    r.add_argument("--step", required=True, choices=GPU_STEPS)
    r.add_argument("--root", type=Path, default=Path.cwd())
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--smi-index", type=int, default=0)
    r.set_defaults(handler=lambda a: run(a.step, a.root, a.out, a.smi_index))
    m = sub.add_parser("merge", help="write measurements into the Compute Profiles file")
    m.add_argument("--inputs", type=Path, nargs="+", required=True)
    m.add_argument("--profiles", type=Path, default=quote.PROFILES_PATH)
    m.add_argument("--evidence", type=Path, required=True)
    m.set_defaults(handler=lambda a: merge(a.inputs, a.profiles, a.evidence))
    return p


OVERVIEW = {
    "tool": "compute_profile",
    "steps": list(GPU_STEPS),
    "next": [
        "python -m mas_guide.devtools.profile run --step inner_planner --root . "
        "--out guide_runs/profile/<gpu>-inner_planner.json",
    ],
}


def main(argv=None):
    return cli_main(parser(), OVERVIEW, argv)


if __name__ == "__main__":
    sys.exit(main())
