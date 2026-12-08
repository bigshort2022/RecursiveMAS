import contextlib
import io
import itertools
import json
import os
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from unittest import mock

from mas_guide.devtools import profile
from mas_guide.errors import StateError
from mas_guide.quotes import gpus, quote
from mas_guide.variants import sequential_light as sl

GIB = 2**30


def unblocked_backbone(role):
    """Stand-in for sl._training_backbone with every Role unblocked (its base Backbone)."""
    return sl.ROLE_SPECS[role].base


# Prints the trainers' log format and allocates through the (fake) torch it imports, so the
# test proves the script ran in the profiling process.
FAKE_TRAIN = textwrap.dedent('''
    import argparse, os, sys
    import torch

    def main():
        p = argparse.ArgumentParser()
        p.add_argument("--max_steps", type=int)
        p.add_argument("--log_every", type=int)
        p.add_argument("--save_dir")
        args, _ = p.parse_known_args()
        assert os.path.isfile("train/train_inner.py"), "cwd must be the repo root"
        import helper  # train/ is on sys.path, as for `python train/train_inner.py`
        print("loading model...")
        for step in range(1, args.max_steps + 1):
            torch.cuda.allocate(step * 2**28)
            if step % args.log_every == 0:
                sys.stdout.write("step=%d loss=" % step)
                print("0.5000", flush=True)
        os.makedirs(args.save_dir, exist_ok=True)
        open(os.path.join(args.save_dir, "adapter.pt"), "w").close()

    if __name__ == "__main__":
        main()
''')


def fake_torch(name="NVIDIA L40S", available=True, uuid=None):
    cuda = types.SimpleNamespace(peak=0, resets=[])

    def allocate(n):
        cuda.peak = max(cuda.peak, n)

    def reset(device):
        cuda.resets.append(device)
        cuda.peak = 0

    cuda.allocate = allocate
    cuda.is_available = lambda: available
    props = types.SimpleNamespace(name=name, total_memory=48 * GIB)
    if uuid is not None:
        props.uuid = uuid  # torch prints it without nvidia-smi's "GPU-" prefix
    cuda.get_device_properties = lambda d: props
    cuda.reset_peak_memory_stats = reset
    cuda.max_memory_allocated = lambda d: cuda.peak
    cuda.device_count = lambda: 1
    torch = types.ModuleType("torch")
    torch.cuda = cuda
    torch.version = types.SimpleNamespace(cuda="12.4")
    torch.__version__ = "2.6.0+cu124"
    return torch


def fake_smi(name="NVIDIA L40S", used=("1024", "20480"), uuid=None):
    """nvidia-smi stand-in: info and uuid queries, then the first memory reading, then
    the peak. Without `uuid` the uuid query fails, like an nvidia-smi that lacks it."""
    readings = itertools.chain([used[0]], itertools.repeat(used[1]))
    calls = []

    def runner(argv):
        calls.append(argv)
        if "--query-gpu=memory.used" in argv:
            return next(readings) + "\n"
        if "--query-gpu=uuid" in argv:
            if uuid is None:
                raise OSError("uuid query unsupported")
            return f"GPU-{uuid}\n"
        return f"{name}, 550.54.15, 46068\n"

    runner.calls = calls
    return runner


def counting_clock():
    counter = itertools.count()
    return lambda: float(next(counter))


class PureHelpersTest(unittest.TestCase):
    def test_parse_step_line(self):
        self.assertEqual(profile.parse_step_line("step=12 loss=0.1234"), 12)
        self.assertIsNone(profile.parse_step_line("[warn] step=3 loss=1"))
        self.assertIsNone(profile.parse_step_line("step=3"))
        self.assertIsNone(profile.parse_step_line("loading"))

    def test_step_clock_handles_split_writes_and_passes_text(self):
        sink = io.StringIO()
        clock = counting_clock()
        stream = profile.StepClock(sink, clock)
        stream.write("step=1 lo")
        stream.write("ss=0.5\nnoise\nstep=2 loss=0.4\nstep=3 ")
        stream.write("loss=0.3\n")
        self.assertEqual(stream.events, [(1, 0.0), (2, 1.0), (3, 2.0)])
        self.assertEqual(sink.getvalue(), "step=1 loss=0.5\nnoise\nstep=2 loss=0.4\nstep=3 loss=0.3\n")
        self.assertEqual(stream.getvalue(), sink.getvalue())  # other attributes delegate

    def test_sec_per_sample_skips_warmup(self):
        events = [(s, 10.0 + 2.0 * s) for s in range(1, 31)]
        seconds, samples = profile.sec_per_sample(events, 2)
        self.assertEqual(samples, 50)
        self.assertAlmostEqual(seconds, (2.0 * 25) / 50)

    def test_sec_per_sample_refuses_incomplete_logs(self):
        for events in ([(s, float(s)) for s in range(1, 30)],
                       [(s, float(s)) for s in range(10, 301, 10)],
                       [(s, 1.0) for s in range(1, 31)]):
            with self.subTest(events=events[:2]):
                with self.assertRaises(StateError) as ctx:
                    profile.sec_per_sample(events, 2)
                self.assertEqual(ctx.exception.code, "bad_step_log")

    def test_parse_smi(self):
        self.assertEqual(profile.parse_smi_memory(" 20480\n"), 20480)
        self.assertEqual(profile.parse_smi_info("NVIDIA L40S, 550.54.15, 46068\n"),
                         ("NVIDIA L40S", "550.54.15", 46068))
        for text in ("", "1\n2\n", "N/A", "-5"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                profile.parse_smi_memory(text)
        with self.assertRaises(ValueError):
            profile.parse_smi_info("NVIDIA L40S, 550")

    def test_sampler_keeps_peak_and_counts_failures(self):
        values = iter(["100", "oops", "300", "200"])
        sampler = profile.SmiSampler(lambda argv: next(values, "150"), 0, interval=3600)
        sampler.start()
        sampler._sample()
        sampler._sample()
        sampler.stop()
        self.assertEqual(sampler.samples, [100, 300, 200])
        self.assertEqual(len(sampler.errors), 1)
        self.assertEqual(sampler.argv[-2:], ["-i", "0"])

    def test_override_argv(self):
        argv = ["py", "x.py", "--max_steps", "20000", "--save_dir", "a"]
        self.assertEqual(
            profile.override_argv(argv, {"--max_steps": "30", "--log_every": "1"}),
            ["py", "x.py", "--max_steps", "30", "--save_dir", "a", "--log_every", "1"],
        )
        self.assertEqual(argv[3], "20000")
        with self.assertRaises(ValueError):
            profile.override_argv(["py", "--save_dir"], {"--save_dir": "b"})

    def test_profile_argv_reuses_rendered_command(self):
        argv = profile.profile_argv("inner_planner", "/py")
        rendered = sl.STEPS["inner_planner"].render_command(
            {"hosts": {"gpu": {"python": "/py", "repo": "."}}})["argv"]
        flags = dict(zip(argv[2::2], argv[3::2]))
        self.assertEqual(argv[:2], ["/py", "train/train_inner.py"])
        self.assertEqual(flags["--max_steps"], "30")
        self.assertEqual(flags["--save_dir"], "guide_runs/profile/inner_planner")
        self.assertEqual(flags["--log_every"], "1")
        self.assertEqual(flags["--mas_role"], "planner")
        self.assertEqual(flags["--batch_size"], str(sl.TRAIN_BATCH_SIZE))
        self.assertEqual(len(argv), len(rendered) + 2)

    def test_blocked_role_refused(self):
        for step in ("inner_critic", "outer"):
            with self.subTest(step=step), self.assertRaises(StateError) as ctx:
                profile.profile_argv(step, "/py")
            self.assertEqual(ctx.exception.code, "role_blocked")

    def test_outer_argv_uses_inner_profile_dirs(self):
        with mock.patch.object(sl, "_training_backbone", unblocked_backbone):
            argv = profile.profile_argv("outer", "/py")
        flags = dict(zip(argv[2::2], argv[3::2]))
        self.assertEqual(argv[1], "train/train_outer.py")
        self.assertEqual(flags["--agent2_inner_aligner_path"], "guide_runs/profile/inner_critic")
        self.assertEqual(flags["--save_dir"], "guide_runs/profile/outer")

    def test_gpu_names_are_canonical(self):
        self.assertLessEqual(set(profile.GPU_NAMES.values()), set(gpus.MODELS))
        self.assertEqual(profile.canonical_gpu("NVIDIA H100 80GB HBM3"), "H100-SXM")
        self.assertEqual(profile.canonical_gpu("NVIDIA Mystery"), "NVIDIA Mystery")


class RunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        train = self.root / "train"
        train.mkdir()
        (train / "train_inner.py").write_text(FAKE_TRAIN)
        (train / "train_outer.py").write_text(FAKE_TRAIN)
        (train / "helper.py").write_text("")
        self.out = self.root / "m.json"
        self.torch = fake_torch()
        modules = mock.patch.dict(sys.modules, {"torch": self.torch})
        modules.start()
        self.addCleanup(modules.stop)

    def tearDown(self):
        sys.modules.pop("helper", None)
        self.tmp.cleanup()

    def measure(self, step="inner_planner", runner=None, **kw):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            result = profile.run(step, self.root, self.out, torch=self.torch,
                                 runner=runner or fake_smi(), clock=counting_clock(),
                                 interval=0.001, **kw)
        return result, stderr.getvalue()

    def test_measures_in_process(self):
        state = (sys.argv, list(sys.path), os.getcwd(), sys.stdout)
        m, stderr = self.measure()
        self.assertEqual((sys.argv, sys.path, os.getcwd(), sys.stdout), state)
        self.assertIn("step=30 loss=0.5000", stderr)
        self.assertEqual(self.torch.cuda.resets, [0])
        self.assertEqual(m["step"], "inner_planner")
        self.assertEqual(m["gpu_model"], "L40S")
        self.assertEqual(m["peak_vram_gib"], 30 * 2**28 / GIB)
        self.assertEqual(m["peak_vram_gib_smi"], 20.0)
        # The clock ticks once at start and once per step line: steps 6..30 take 25 ticks.
        self.assertEqual(m["sec_per_sample"], 25 / 50)
        self.assertEqual(m["samples_timed"], 50)
        ev = m["evidence"]
        self.assertEqual(ev["argv"], profile.profile_argv("inner_planner", sys.executable))
        self.assertEqual((ev["driver_version"], ev["cuda_version"], ev["torch_version"]),
                         ("550.54.15", "12.4", "2.6.0+cu124"))
        self.assertEqual(ev["gpu_name"], "NVIDIA L40S")
        self.assertEqual(ev["step_times_s"][0], [1, 1.0])
        self.assertEqual(m["measured_at"], ev["ended_at"])
        self.assertTrue((self.root / "guide_runs/profile/inner_planner/adapter.pt").is_file())
        self.assertEqual(json.loads(self.out.read_text()), m)
        self.assertEqual(profile.validate_measurement(m, "m"), m)
        with self.assertRaises(StateError) as ctx:
            self.measure()
        self.assertEqual(ctx.exception.code, "output_exists")

    def test_script_failure_restores_state(self):
        (self.root / "train" / "train_inner.py").write_text(
            "def load():\n    raise RuntimeError('CUDA out of memory')\n\nload()\n")
        state = (sys.argv, list(sys.path), os.getcwd(), sys.stdout)
        with self.assertRaises(StateError) as ctx:
            self.measure()
        self.assertEqual(ctx.exception.code, "training_failed")
        message = ctx.exception.message
        self.assertIn("CUDA out of memory", message)
        self.assertIn("train_inner.py\", line 2, in load", message)  # the traceback tail
        self.assertEqual((sys.argv, sys.path, os.getcwd(), sys.stdout), state)
        self.assertFalse(self.out.exists())

    def test_traceback_tail_is_bounded(self):
        try:
            raise ValueError("\n".join(f"line {i}" for i in range(100)))
        except ValueError:
            tail = profile._traceback_tail()
        self.assertEqual(len(tail.splitlines()), 40)
        self.assertTrue(tail.endswith("line 99"))

    def test_gpu_mismatch_and_no_cuda_refused(self):
        with self.assertRaises(StateError) as ctx:
            self.measure(runner=fake_smi(name="NVIDIA A100-SXM4-80GB"))
        self.assertEqual(ctx.exception.code, "gpu_mismatch")
        self.torch.cuda.is_available = lambda: False
        with self.assertRaises(StateError) as ctx:
            self.measure()
        self.assertEqual(ctx.exception.code, "no_cuda")

    def test_matches_gpu_by_uuid_when_both_report_one(self):
        self.torch = fake_torch(uuid="7F9D2C1A-0000-1111-2222-333344445555")
        sys.modules["torch"] = self.torch
        with self.assertRaises(StateError) as ctx:
            self.measure(runner=fake_smi(uuid="00000000-0000-1111-2222-333344445555"))
        self.assertEqual(ctx.exception.code, "gpu_mismatch")
        self.assertFalse(self.out.exists())
        m, _ = self.measure(runner=fake_smi(uuid="7f9d2c1a-0000-1111-2222-333344445555"))
        self.assertEqual(m["evidence"]["gpu_match"], "uuid")
        self.assertEqual(m["evidence"]["gpu_uuid"], "7f9d2c1a-0000-1111-2222-333344445555")

    def test_falls_back_to_name_without_uuids(self):
        m, _ = self.measure(runner=fake_smi(uuid="7f9d2c1a-0000-1111-2222-333344445555"))
        self.assertEqual((m["evidence"]["gpu_match"], m["evidence"]["gpu_uuid"]), ("name", None))

    def test_smi_peak_below_torch_peak_means_wrong_card(self):
        # torch allocated 7.5 GiB on device 0, but the sampled card never passed 4 GiB.
        with self.assertRaises(StateError) as ctx:
            self.measure(runner=fake_smi(used=("1024", "4096")))
        self.assertEqual(ctx.exception.code, "gpu_mismatch")
        self.assertFalse(self.out.exists())

    def test_outer_needs_inner_profiles(self):
        with mock.patch.object(sl, "_training_backbone", unblocked_backbone):
            with self.assertRaises(StateError) as ctx:
                self.measure("outer")
            self.assertEqual(ctx.exception.code, "missing_inner_profile")
            for role in sl.ROLES:
                d = self.root / "guide_runs/profile" / f"inner_{role}"
                d.mkdir(parents=True)
                (d / "adapter.pt").write_text("")
                (d / "adapter_config.json").write_text("{}")
            m, _ = self.measure("outer")
        self.assertEqual(m["step"], "outer")

    def test_critic_refused(self):
        with self.assertRaises(StateError) as ctx:
            self.measure("inner_critic")
        self.assertEqual(ctx.exception.code, "role_blocked")


def measurement(step="inner_planner", gpu="L40S", peak=20.0, smi=21.5, sec=0.75):
    argv = profile.override_argv(["py", "train/train_inner.py"],
                                 {"--max_steps": "30", "--log_every": "1"})
    return {
        "step": step, "gpu_model": gpu, "peak_vram_gib": peak, "peak_vram_gib_smi": smi,
        "sec_per_sample": sec, "samples_timed": 50, "measured_at": "2026-12-01T10:00:00+00:00",
        "evidence": {"argv": argv, "gpu_name": "NVIDIA L40S", "driver_version": "550",
                     "cuda_version": "12.4", "torch_version": "2.6.0",
                     "started_at": "2026-12-01T09:50:00+00:00",
                     "ended_at": "2026-12-01T10:00:00+00:00"},
    }


class MergeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.profiles = self.root / "compute_profiles.json"
        self.profiles.write_text(json.dumps({"schema": 1, "profiles": {}}))
        self.evidence = self.root / "evidence" / "compute-profiles-2026-12-01.json"

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data))
        return path

    def test_merge_produces_loadable_profiles(self):
        a = self.write("a.json", measurement(peak=20.00001, smi=19.0, sec=0.12341))
        b = self.write("b.json", measurement(step="inner_solver", gpu="A100-80GB-SXM"))
        out = profile.merge([a, b], self.profiles, self.evidence)
        self.assertEqual(out["written"], ["inner_planner/L40S", "inner_solver/A100-80GB-SXM"])
        loaded = quote.load_profiles(self.profiles)
        planner = loaded["inner_planner"]["L40S"]
        self.assertEqual(str(planner.peak_vram_gib), "20.001")  # larger peak, rounded up
        self.assertEqual(str(planner.sec_per_sample), "0.124")
        self.assertEqual(planner.evidence, str(self.evidence.resolve()))
        self.assertEqual(str(loaded["inner_solver"]["A100-80GB-SXM"].peak_vram_gib), "21.5")
        evidence = json.loads(self.evidence.read_text())
        self.assertEqual(evidence["measurements"][0]["peak_vram_gib"], 20.00001)
        # A later merge replaces the (Step, GPU) profile but never the evidence file.
        c = self.write("c.json", measurement(sec=0.5))
        with self.assertRaises(StateError) as ctx:
            profile.merge([c], self.profiles, self.evidence)
        self.assertEqual(ctx.exception.code, "output_exists")
        out = profile.merge([c], self.profiles, self.root / "evidence" / "later.json")
        self.assertEqual(out["replaced"], ["inner_planner/L40S"])
        self.assertEqual(str(quote.load_profiles(self.profiles)["inner_planner"]["L40S"]
                             .sec_per_sample), "0.5")

    def test_evidence_inside_repo_is_repo_relative(self):
        self.assertEqual(
            profile._repo_relative(profile.WORKSTATION_REPO / "docs/evidence/x.json"),
            "docs/evidence/x.json",
        )

    def test_refuses_malformed_measurements(self):
        cases = {
            "extra key": lambda m: m.update(extra=1),
            "unknown step": lambda m: m.update(step="smoke"),
            "zero peak": lambda m: m.update(peak_vram_gib=0),
            "bool sec": lambda m: m.update(sec_per_sample=True),
            "string smi": lambda m: m.update(peak_vram_gib_smi="21"),
            "samples": lambda m: m.update(samples_timed=60),
            "naive time": lambda m: m.update(measured_at="2026-12-01T10:00:00"),
            "evidence keys": lambda m: m["evidence"].pop("driver_version"),
            "full-length run": lambda m: m["evidence"].update(argv=["py", "--max_steps", "20000"]),
        }
        for name, mutate in cases.items():
            data = measurement()
            mutate(data)
            with self.subTest(name), self.assertRaises(StateError) as ctx:
                profile.merge([self.write("m.json", data)], self.profiles, self.evidence)
            self.assertEqual(ctx.exception.code, "invalid_measurement")
        self.assertFalse(self.evidence.exists())

    def test_refuses_unknown_gpu_duplicates_and_overfull_peaks(self):
        raw = self.write("raw.json", measurement(gpu="NVIDIA Mystery"))
        a = self.write("a.json", measurement())
        big = self.write("big.json", measurement(smi=49.0))
        for inputs, code in (([raw], "unknown_gpu"), ([a, a], "duplicate_measurement"),
                             ([big], "invalid_compute_profiles")):
            with self.subTest(code), self.assertRaises(StateError) as ctx:
                profile.merge(inputs, self.profiles, self.evidence)
            self.assertEqual(ctx.exception.code, code)
        self.assertFalse(self.evidence.exists())
        self.assertEqual(json.loads(self.profiles.read_text()), {"schema": 1, "profiles": {}})

    def test_profiles_restored_when_evidence_write_fails(self):
        before = self.profiles.read_bytes()
        a = self.write("a.json", measurement())
        seen = []

        def failing_write(path, data):
            seen.append(json.loads(self.profiles.read_text()))  # profiles are written first
            raise OSError("disk full")

        with mock.patch.object(profile, "write_new_json", failing_write):
            with self.assertRaises(OSError):
                profile.merge([a], self.profiles, self.evidence)
        self.assertIn("L40S", seen[0]["profiles"]["inner_planner"])
        self.assertEqual(self.profiles.read_bytes(), before)
        self.assertFalse(self.evidence.exists())
        self.assertEqual([p.name for p in self.root.glob(".pending-*")], [])


class DriftGuardTest(unittest.TestCase):
    """`run` times the trainers' own `step=N loss=` lines; they must keep printing them."""

    def test_trainers_print_step_lines(self):
        root = Path(__file__).resolve().parent.parent
        for script in ("train/train_inner.py", "train/outer/sequential.py"):
            with self.subTest(script=script):
                text = (root / script).read_text()
                self.assertIn('print(f"step={global_step} loss=', text)
                self.assertIn("if global_step % args.log_every == 0:", text)
                self.assertIn('"--log_every"', text)
                self.assertIn('"--max_steps"', text)
        self.assertTrue(profile.parse_step_line("step=7 loss=0.1234"))


class CliTest(unittest.TestCase):
    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = profile.main(list(argv))
        return code, json.loads(out.getvalue())

    def test_overview_and_usage(self):
        code, out = self.run_main()
        self.assertEqual((code, out["steps"]), (0, list(quote.GPU_STEPS)))
        code, out = self.run_main("run", "--step", "smoke", "--out", "x")
        self.assertEqual((code, out["error"]["code"]), (2, "usage"))


if __name__ == "__main__":
    unittest.main()
