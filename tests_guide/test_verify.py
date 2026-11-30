import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib import metadata
from pathlib import Path
from unittest import mock

from mas_guide import cli, steps, verify
from mas_guide.errors import StateError
from mas_guide.variants import sequential_light as sl

from tests_guide.test_steps import critic_unblocked

GOOD_INNER_ARGS = {
    "planner": {
        "model_name_or_path": "train/backbones/planner",
        "mas_role": "planner",
        "mas_task": "math",
        "mas_design": "sequential",
        "max_steps": 20000,
        "batch_size": 2,
        "grad_accum_steps": 1,
        "dataset_name": "RecursiveMAS/Sequential-Math",
        "adapter_type": "ln_res_adapter",
        "save_dir": "train/ckpts/seq_light/planner_math",
    },
    "critic": {
        "model_name_or_path": "./train/backbones/critic",
        "mas_role": "refiner",
        "mas_task": "math",
        "mas_design": "sequential",
        "max_steps": 20000,
        "batch_size": 2,
        "grad_accum_steps": 1,
        "dataset_name": "RecursiveMAS/Sequential-Math",
        "adapter_type": "ln_res_adapter",
    },
    "solver": {
        "model_name_or_path": "train/backbones/solver",
        "mas_role": "solver",
        "mas_task": "math",
        "mas_design": "sequential",
        "max_steps": 20000,
        "batch_size": 2,
        "grad_accum_steps": 1,
        "dataset_name": "RecursiveMAS/Sequential-Math",
        "adapter_type": "ln_res_adapter",
    },
}
# Each role's training Backbone, also for the critic while it is blocked.
PINNED_BACKBONES = {"planner": sl.QWEN3_17B, "critic": sl.LLAMA32_1B,
                    "solver": sl.QWEN25_MATH_15B}
# Backbone files the Hub stores in LFS (etag = sha256); the rest are git blobs (etag = sha1).
LFS_SUFFIXES = (".safetensors",)


def smoke_output(**overrides):
    """What `python -m recursive_mlx smoke` prints (trimmed), with fields overridden."""
    stage = {"type": "stage_completed", "latent_steps": 2, "elapsed_s": 0.004}
    out = {
        "backend": "mlx",
        "rounds": 2,
        "token_ids": [3, 3, 3],
        "text": None,
        "answer_retry": False,
        "retry_token_ids": [],
        "stages": [
            dict(stage, role="planner", round=1),
            dict(stage, role="critic", round=1),
            dict(stage, role="solver_feedback", round=1),
            dict(stage, role="planner", round=2),
            dict(stage, role="critic", round=2),
            {"type": "stage_completed", "role": "solver", "round": 2, "output_tokens": 3,
             "answer_retry": False, "elapsed_s": 0.01},
        ],
        "elapsed_s": 0.05,
        "qualification": "synthetic_only",
        "peak_mlx_bytes": 123456,
    }
    out.update(overrides)
    return out


def fake_smoke(returncode=0, stdout=None, stderr="", raises=None):
    """A fake subprocess.run for the smoke re-run, recording its calls."""
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        if raises is not None:
            raise raises
        out = json.dumps(smoke_output()) + "\n" if stdout is None else stdout
        return subprocess.CompletedProcess(argv, returncode, out, stderr)

    run.calls = calls
    return run


MLX_VERSIONS = {"mlx": "0.32.2", "mlx-lm": "0.31.3"}


def fake_version(name):
    if name in MLX_VERSIONS:
        return MLX_VERSIONS[name]
    raise metadata.PackageNotFoundError(name)


@contextlib.contextmanager
def mlx_installed(versions=fake_version):
    with mock.patch.object(verify.metadata, "version", versions):
        yield


def write(root, relpath, content):
    path = Path(root) / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, (dict, list)):
        content = json.dumps(content)
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return path


def put_download(local_dir, name, data, revision):
    """Write a file and the `hf download --local-dir` metadata describing it."""
    data = data if isinstance(data, bytes) else data.encode()
    write(local_dir, name, data)
    if name.endswith(LFS_SUFFIXES):
        etag = hashlib.sha256(data).hexdigest()
    else:
        etag = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    write(local_dir, f".cache/huggingface/download/{name}.metadata",
          f"{revision}\n{etag}\n1795987724.0423129\n")


def fake_backbone(root, role, revision=None):
    """The role's pinned Backbone snapshot as `hf download --local-dir` leaves it."""
    pinned = PINNED_BACKBONES[role]
    local_dir = Path(root) / sl.backbone_dir(role)
    for name in sl.TRAINING_BACKBONE_FILES[pinned.repo]:
        put_download(local_dir, name, f"{role} {name}", revision or pinned.revision)


def fake_inner(root, role, salt="v1", config_type="ln_res_adapter", **overrides):
    """A fake Inner Loop save dir and Backbone snapshot under `root`; `config_type` is
    adapter_config.json's adapter_type, `overrides` change train_args.json fields."""
    save_dir = sl.inner_save_dir(role)
    write(root, f"{save_dir}/adapter.pt", f"{salt}-{role}-adapter-weights".encode())
    write(root, f"{save_dir}/adapter_config.json", {"adapter_type": config_type})
    write(root, f"{save_dir}/train_args.json", {**GOOD_INNER_ARGS[role], **overrides})
    # The full Backbone copy next to the adapter is never hashed.
    write(root, f"{save_dir}/model.safetensors", b"huge")
    fake_backbone(root, role)


def outer_config(root=None):
    config = {
        "agent1_model_name_or_path": "train/backbones/planner",
        "agent2_model_name_or_path": "train/backbones/critic/",
        "agent3_model_name_or_path": f"{root}/train/backbones/solver"
        if root else "train/backbones/solver",
        "agent1_inner_aligner_path": "train/ckpts/seq_light/planner_math",
        "agent2_inner_aligner_path": "train/ckpts/seq_light/critic_math/",
        "agent3_inner_aligner_path": f"{root}/train/ckpts/seq_light/solver_math"
        if root else "train/ckpts/seq_light/solver_math",
        "mas_task": "math",
        "num_recursive_rounds": 3,
        **{f"outer_{edge}_type": "outer_ln_res_adapter" for edge in ("12", "23", "31")},
    }
    return config


def fake_outer(root, salt="v1", config=None, max_steps=20000,
               dataset_name="RecursiveMAS/Sequential-Math", batch_size=2,
               outer_adapter_type="outer_ln_res_adapter"):
    for name in ("outer_12.pt", "outer_23.pt", "outer_31.pt"):
        write(root, f"{sl.OUTER_SAVE_DIR}/{name}", f"{salt}-{name}".encode())
    write(root, f"{sl.OUTER_SAVE_DIR}/outer_adapter_config.json",
          config if config is not None else outer_config(root))
    write(root, f"{sl.OUTER_SAVE_DIR}/train_args.json",
          {"style": "sequential_light", "max_steps": max_steps, "dataset_name": dataset_name,
           "batch_size": batch_size, "outer_adapter_type": outer_adapter_type})
    write(root, f"{sl.OUTER_SAVE_DIR}/outerlink_config.json", {"num_layers": 2})


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class VerifyTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "repo"
        self.root.mkdir()

    def assertVerifyError(self, code, step_id):
        with self.assertRaises(StateError) as ctx:
            verify.verify(step_id, self.root)
        self.assertEqual(ctx.exception.code, code, ctx.exception.message)
        return ctx.exception.message

    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(list(argv))
        text = out.getvalue()
        self.assertEqual(text.count("\n"), 1, text)
        return code, json.loads(text)


class InnerVerifyTest(VerifyTestCase):
    def test_correct_inner_checkpoint_yields_a_valid_receipt(self):
        fake_inner(self.root, "planner")
        receipt = verify.verify("inner_planner", self.root)
        steps.validate_receipt(receipt, sl.STEPS["inner_planner"])
        save_dir = self.root / sl.inner_save_dir("planner")
        self.assertEqual(receipt["host"], "gpu")
        self.assertEqual(receipt["inputs"], {})
        self.assertEqual(receipt["outputs"], {
            f"{sl.inner_save_dir('planner')}/{name}": sha_file(save_dir / name)
            for name in sl.INNER_ARTIFACTS
        })
        details = receipt["details"]
        self.assertEqual(details["guide_source_sha"], verify.guide_source_sha())
        self.assertTrue(details["hostname"])
        args_path = f"{sl.inner_save_dir('planner')}/train_args.json"
        self.assertEqual(details["checked"][args_path], {
            "model_name_or_path": "train/backbones/planner", "mas_role": "planner",
            "mas_task": "math", "mas_design": "sequential", "max_steps": 20000,
            "batch_size": 2, "grad_accum_steps": 1,
            "dataset_name": "RecursiveMAS/Sequential-Math", "adapter_type": "ln_res_adapter",
        })
        self.assertEqual(
            details["checked"][f"{sl.inner_save_dir('planner')}/adapter_config.json"],
            {"adapter_type": "ln_res_adapter"},
        )
        snapshot = details["checked"]["train/backbones/planner"]
        self.assertEqual((snapshot["repo"], snapshot["revision"]),
                         ("Qwen/Qwen3-1.7B", sl.QWEN3_17B.revision))
        self.assertEqual(set(snapshot["files"]),
                         set(sl.TRAINING_BACKBONE_FILES["Qwen/Qwen3-1.7B"]))
        shard = "model-00001-of-00002.safetensors"
        self.assertEqual(snapshot["files"][shard],
                         sha_file(self.root / "train/backbones/planner" / shard))

    def test_absolute_snapshot_path_is_accepted(self):
        fake_inner(self.root, "planner",
                   model_name_or_path=str(self.root / "train/backbones/planner"))
        receipt = verify.verify("inner_planner", self.root)
        steps.validate_receipt(receipt, sl.STEPS["inner_planner"])

    def test_cli_prints_the_receipt(self):
        fake_inner(self.root, "solver")
        code, out = self.run_cli("verify", "inner_solver", "--root", str(self.root))
        self.assertEqual(code, 0, out)
        steps.validate_receipt(out, sl.STEPS["inner_solver"])

    def test_wrong_mas_role_is_a_config_mismatch(self):
        fake_inner(self.root, "planner", mas_role="solver")
        code, out = self.run_cli("verify", "inner_planner", "--root", str(self.root))
        self.assertEqual(code, 1)
        self.assertEqual(out["error"]["code"], "config_mismatch")
        message = out["error"]["message"]
        for part in ("mas_role", '"planner"', '"solver"', "train_args.json"):
            self.assertIn(part, message)

    def test_each_checked_field_must_match(self):
        for field, wrong in (
            ("model_name_or_path", "Qwen/Qwen3-8B"),
            ("model_name_or_path", "Qwen/Qwen3-1.7B"),  # the Hub repo id, not the snapshot
            ("model_name_or_path", "train/backbones/solver"),
            ("model_name_or_path", 7),
            ("mas_task", "code"),
            ("mas_design", "mixture"),
            ("max_steps", 100),
            ("max_steps", "20000"),
            ("max_steps", 20000.0),
            ("batch_size", 4),
            ("grad_accum_steps", 2),
            ("dataset_name", "openai/gsm8k"),
            ("adapter_type", "res_adapter"),
        ):
            with self.subTest(field=field, wrong=wrong):
                fake_inner(self.root, "planner", **{field: wrong})
                self.assertIn(field, self.assertVerifyError("config_mismatch", "inner_planner"))

    def test_only_the_mlx_inner_layout_is_accepted(self):
        for wrong in ("res_adapter", "2layer_ln_res"):
            with self.subTest(wrong=wrong):
                fake_inner(self.root, "planner", config_type=wrong)
                message = self.assertVerifyError("config_mismatch", "inner_planner")
                self.assertIn("adapter_config.json", message)
                self.assertIn('"ln_res_adapter"', message)

    def test_missing_field_is_a_config_mismatch(self):
        fake_inner(self.root, "planner")
        args = GOOD_INNER_ARGS["planner"].copy()
        del args["mas_task"]
        write(self.root, f"{sl.inner_save_dir('planner')}/train_args.json", args)
        self.assertIn("mas_task", self.assertVerifyError("config_mismatch", "inner_planner"))

    def test_missing_adapter_is_a_missing_artifact(self):
        fake_inner(self.root, "planner")
        (self.root / sl.inner_save_dir("planner") / "adapter.pt").unlink()
        code, out = self.run_cli("verify", "inner_planner", "--root", str(self.root))
        self.assertEqual(code, 1)
        self.assertEqual(out["error"]["code"], "missing_artifact")
        self.assertIn(f"{sl.inner_save_dir('planner')}/adapter.pt", out["error"]["message"])

    def test_invalid_configs(self):
        cases = {
            "adapter_config.json": ("{not json", ["adapter"], {"other": 1}, {"adapter_type": ""}),
            "train_args.json": ("{not json", [1, 2], b"\xff\xfe"),
        }
        for name, contents in cases.items():
            for content in contents:
                with self.subTest(name=name, content=content):
                    fake_inner(self.root, "planner")
                    write(self.root, f"{sl.inner_save_dir('planner')}/{name}", content)
                    self.assertIn(name, self.assertVerifyError("invalid_config", "inner_planner"))

    def test_blocked_critic_is_role_blocked(self):
        fake_inner(self.root, "critic")
        self.assertVerifyError("role_blocked", "inner_critic")

    def test_unblocked_critic_uses_refiner_script_role(self):
        fake_inner(self.root, "critic")
        with critic_unblocked():
            receipt = verify.verify("inner_critic", self.root)
        steps.validate_receipt(receipt, sl.STEPS["inner_critic"])


class BackboneSnapshotTest(VerifyTestCase):
    """verify inner/outer checks the pinned Backbone snapshot training read."""

    def setUp(self):
        super().setUp()
        fake_inner(self.root, "planner")
        self.snapshot = self.root / "train/backbones/planner"

    def assertBackboneMismatch(self, *parts):
        message = self.assertVerifyError("backbone_mismatch", "inner_planner")
        for part in parts:
            self.assertIn(part, message)
        self.assertIn("hf download Qwen/Qwen3-1.7B --revision " + sl.QWEN3_17B.revision,
                      message)
        return message

    def test_wrong_commit(self):
        fake_backbone(self.root, "planner", revision="0" * 40)
        self.assertBackboneMismatch("config.json", "0" * 40, sl.QWEN3_17B.revision)

    def test_missing_snapshot_and_missing_file(self):
        (self.snapshot / "model-00002-of-00002.safetensors").unlink()
        self.assertBackboneMismatch("train/backbones/planner/model-00002-of-00002.safetensors",
                                    "missing")
        shutil.rmtree(self.snapshot)
        self.assertBackboneMismatch("train/backbones/planner is missing")

    def test_tampered_file(self):
        (self.snapshot / "model-00001-of-00002.safetensors").write_bytes(b"other weights")
        self.assertBackboneMismatch("model-00001-of-00002.safetensors", "sha256 differs")
        fake_backbone(self.root, "planner")
        (self.snapshot / "tokenizer_config.json").write_text("{}")
        self.assertBackboneMismatch("tokenizer_config.json", "git blob sha1 differs")

    def test_every_file_present_must_come_from_the_pinned_download(self):
        write(self.snapshot, "extra.safetensors", b"unpinned weights")
        self.assertBackboneMismatch("extra.safetensors", "no hf download metadata")

    def test_check_records_failure_codes(self):
        self.assertIn("backbone_mismatch", verify.FAILURE_CODES)

    def test_outer_checks_every_role_snapshot(self):
        for role in ("critic", "solver"):
            fake_inner(self.root, role)
        fake_outer(self.root)
        fake_backbone(self.root, "solver", revision="1" * 40)
        with critic_unblocked():
            message = self.assertVerifyError("backbone_mismatch", "outer")
        self.assertIn("train/backbones/solver/model.safetensors", message)


class OuterVerifyTest(VerifyTestCase):
    def setUp(self):
        super().setUp()
        for role in sl.ROLES:
            fake_inner(self.root, role)

    def test_correct_outer_yields_receipt_with_inner_hashes_as_inputs(self):
        fake_outer(self.root)
        with critic_unblocked():
            receipt = verify.verify("outer", self.root)
        steps.validate_receipt(receipt, sl.STEPS["outer"])
        self.assertEqual(receipt["inputs"], {
            f"inner_{role}:{path}": sha_file(self.root / path)
            for role in sl.ROLES
            for path in sl.STEPS[f"inner_{role}"].expected_artifacts
        })
        self.assertEqual(set(receipt["outputs"]), set(sl.STEPS["outer"].expected_artifacts))
        checked = receipt["details"]["checked"]
        self.assertEqual(
            checked[f"{sl.OUTER_SAVE_DIR}/outer_adapter_config.json"]["agent1_inner_aligner_path"],
            "train/ckpts/seq_light/planner_math",
        )
        self.assertEqual(checked[f"{sl.OUTER_SAVE_DIR}/train_args.json"],
                         {"max_steps": 20000, "dataset_name": "RecursiveMAS/Sequential-Math",
                          "batch_size": 2, "outer_adapter_type": "outer_ln_res_adapter"})
        config = checked[f"{sl.OUTER_SAVE_DIR}/outer_adapter_config.json"]
        self.assertEqual(config["outer_31_type"], "outer_ln_res_adapter")
        self.assertEqual(config["agent3_model_name_or_path"],
                         f"{self.root}/train/backbones/solver")
        self.assertEqual(
            {path: checked[path]["repo"] for path in checked if path.startswith("train/back")},
            {"train/backbones/planner": "Qwen/Qwen3-1.7B",
             "train/backbones/critic": "meta-llama/Llama-3.2-1B-Instruct",
             "train/backbones/solver": "Qwen/Qwen2.5-Math-1.5B-Instruct"},
        )

    def test_wrong_inner_path_is_a_config_mismatch(self):
        config = outer_config()
        config["agent3_inner_aligner_path"] = "train/ckpts/seq_light/planner_math"
        fake_outer(self.root, config=config)
        with critic_unblocked():
            message = self.assertVerifyError("config_mismatch", "outer")
        self.assertIn("agent3_inner_aligner_path", message)
        self.assertIn("solver_math", message)

    def test_wrong_backbone_task_steps_or_dataset_is_a_config_mismatch(self):
        for field, value in (
            ("agent2_model_name_or_path", "meta-llama/Llama-3.2-1B-Instruct"),
            ("agent1_model_name_or_path", "train/backbones/critic"),
            ("mas_task", "code"),
            ("agent1_inner_aligner_path", 7),
            ("outer_12_type", "outer_res_adapter"),
            ("outer_31_type", "outer_ln_adapter"),
        ):
            with self.subTest(field=field):
                fake_outer(self.root, config={**outer_config(), field: value})
                with critic_unblocked():
                    self.assertIn(field, self.assertVerifyError("config_mismatch", "outer"))
        fake_outer(self.root, max_steps=10)
        with critic_unblocked():
            self.assertIn("max_steps", self.assertVerifyError("config_mismatch", "outer"))
        fake_outer(self.root, batch_size=1)
        with critic_unblocked():
            self.assertIn("batch_size", self.assertVerifyError("config_mismatch", "outer"))
        fake_outer(self.root, dataset_name="openai/gsm8k")
        with critic_unblocked():
            message = self.assertVerifyError("config_mismatch", "outer")
        self.assertIn("dataset_name", message)
        self.assertIn("openai/gsm8k", message)
        fake_outer(self.root, outer_adapter_type="outer_adapter")
        with critic_unblocked():
            self.assertIn("outer_adapter_type",
                          self.assertVerifyError("config_mismatch", "outer"))

    def test_missing_outer_link_and_missing_inner_input(self):
        fake_outer(self.root)
        (self.root / sl.OUTER_SAVE_DIR / "outer_23.pt").unlink()
        with critic_unblocked():
            self.assertIn("outer_23.pt", self.assertVerifyError("missing_artifact", "outer"))
        fake_outer(self.root)
        (self.root / sl.inner_save_dir("solver") / "adapter.pt").unlink()
        with critic_unblocked():
            message = self.assertVerifyError("missing_artifact", "outer")
        self.assertIn("inner_solver", message)

    def test_outer_with_blocked_critic_is_role_blocked(self):
        fake_outer(self.root)
        self.assertVerifyError("role_blocked", "outer")


class SmokeVerifyTest(VerifyTestCase):
    def verify_smoke(self, run):
        with mlx_installed():
            return verify.verify("smoke", self.root, run=run)

    def assertSmokeFailed(self, run):
        with self.assertRaises(StateError) as ctx:
            self.verify_smoke(run)
        self.assertEqual(ctx.exception.code, "smoke_failed", ctx.exception.message)
        return ctx.exception.message

    def test_good_smoke_yields_a_valid_receipt(self):
        run = fake_smoke()
        receipt = self.verify_smoke(run)
        steps.validate_receipt(receipt, sl.STEPS["smoke"])
        self.assertEqual((receipt["step"], receipt["host"]), ("smoke", "inference"))
        self.assertEqual((receipt["inputs"], receipt["outputs"]), ({}, {}))
        details = receipt["details"]
        self.assertEqual(details["guide_source_sha"], verify.guide_source_sha())
        self.assertEqual(details["hostname"], verify.socket.gethostname())
        self.assertEqual((details["mlx_version"], details["mlx_lm_version"]),
                         ("0.32.2", "0.31.3"))
        self.assertEqual(details["mlx_enable_tf32"], "0")
        self.assertEqual(details["python"], sys.version.split()[0])
        self.assertEqual(set(details["platform"]), {"machine", "mac_ver"})
        self.assertEqual(details["peak_mlx_bytes"], 123456)
        self.assertEqual(details["elapsed_s"], 0.05)
        self.assertEqual(set(details), {
            "guide_source_sha", "hostname", "mlx_version", "mlx_lm_version",
            "mlx_enable_tf32", "python", "platform", "peak_mlx_bytes", "elapsed_s",
        })

    def test_smoke_reruns_under_this_python_with_tf32_disabled(self):
        run = fake_smoke()
        with mock.patch.dict(os.environ, {"MLX_ENABLE_TF32": "1", "USE_TORCH": "1", "KEEP": "x"}):
            self.verify_smoke(run)
        [(argv, kwargs)] = run.calls
        self.assertEqual(argv, [sys.executable, "-m", "recursive_mlx", "smoke"])
        self.assertEqual(Path(kwargs["cwd"]), self.root)
        self.assertEqual(kwargs["env"]["MLX_ENABLE_TF32"], "0")
        self.assertEqual(kwargs["env"]["USE_TORCH"], "0")
        self.assertEqual(kwargs["env"]["KEEP"], "x")
        self.assertEqual(kwargs["timeout"], verify.SMOKE_TIMEOUT)
        self.assertTrue(kwargs["capture_output"])
        self.assertIs(kwargs["stdin"], subprocess.DEVNULL)

    def test_bad_smoke_runs_fail(self):
        no_critic = [s for s in smoke_output()["stages"] if s["role"] != "critic"]
        cases = {
            "nonzero exit": fake_smoke(
                1, json.dumps({"error": {"code": "RuntimeError", "message": "metal broke"}}),
                "Traceback: metal broke",
            ),
            "not JSON": fake_smoke(stdout="hello\n"),
            "two objects": fake_smoke(stdout="{}\n{}\n"),
            "not an object": fake_smoke(stdout="[]\n"),
            "missing role": fake_smoke(stdout=json.dumps(smoke_output(stages=no_critic))),
            "no stages": fake_smoke(stdout=json.dumps(smoke_output(stages=[]))),
            "wrong qualification": fake_smoke(
                stdout=json.dumps(smoke_output(qualification="experimental"))),
            "wrong backend": fake_smoke(stdout=json.dumps(smoke_output(backend="torch"))),
            "wrong rounds": fake_smoke(stdout=json.dumps(smoke_output(rounds=1))),
            "no tokens": fake_smoke(stdout=json.dumps(smoke_output(token_ids=[]))),
            "bad token": fake_smoke(stdout=json.dumps(smoke_output(token_ids=[1, True]))),
            "no peak": fake_smoke(stdout=json.dumps(smoke_output(peak_mlx_bytes=0))),
            "bad elapsed": fake_smoke(stdout=json.dumps(smoke_output(elapsed_s="soon"))),
            "cannot start": fake_smoke(raises=FileNotFoundError("no python")),
        }
        for name, run in cases.items():
            with self.subTest(case=name):
                self.assertSmokeFailed(run)

    def test_failure_message_carries_reason_and_stderr_tail(self):
        message = self.assertSmokeFailed(fake_smoke(
            1, json.dumps({"error": {"code": "RuntimeError", "message": "metal broke"}}),
            "x" * 5000 + "Traceback: metal broke",
        ))
        self.assertIn("exited 1", message)
        self.assertIn("Traceback: metal broke", message)
        self.assertLess(len(message), 3000)
        message = self.assertSmokeFailed(
            fake_smoke(stdout=json.dumps(smoke_output(qualification="experimental"))))
        self.assertIn("qualification", message)

    def test_timeout_is_smoke_failed(self):
        argv = [sys.executable, "-m", "recursive_mlx", "smoke"]
        message = self.assertSmokeFailed(fake_smoke(
            raises=subprocess.TimeoutExpired(argv, verify.SMOKE_TIMEOUT, stderr=b"stuck")))
        self.assertIn("timed out", message)
        self.assertIn(str(verify.SMOKE_TIMEOUT), message)

    def test_missing_mlx_package_is_smoke_failed(self):
        def no_mlx_lm(name):
            if name == "mlx-lm":
                raise metadata.PackageNotFoundError(name)
            return "0.32.2"

        with mock.patch.object(verify.metadata, "version", no_mlx_lm):
            with self.assertRaises(StateError) as ctx:
                verify.verify("smoke", self.root, run=fake_smoke())
        self.assertEqual(ctx.exception.code, "smoke_failed")
        self.assertIn("mlx-lm", ctx.exception.message)

    def test_cli_prints_the_receipt(self):
        with mlx_installed(), mock.patch.object(verify.subprocess, "run", fake_smoke()):
            code, out = self.run_cli("verify", "smoke", "--root", str(self.root))
        self.assertEqual(code, 0, out)
        steps.validate_receipt(out, sl.STEPS["smoke"])


class VerifyRefusalTest(VerifyTestCase):
    def test_preflight_is_recorded_on_the_workstation(self):
        self.assertIn("not verified on a host", self.assertVerifyError("not_implemented", "preflight"))

    def test_unknown_step_and_bad_root(self):
        self.assertVerifyError("unknown_step", "inner_nobody")
        code, out = self.run_cli("verify", "inner_planner", "--root", str(self.root / "nope"))
        self.assertEqual((code, out["error"]["code"]), (1, "invalid_root"))

    def test_verify_never_reads_guide_state(self):
        fake_inner(self.root, "planner")
        bogus = Path(self.tmp.name) / "state.json"
        bogus.write_text("{corrupt")
        code, out = self.run_cli("--state", str(bogus), "verify", "inner_planner",
                                 "--root", str(self.root))
        self.assertEqual(code, 0, out)

    def test_guide_source_sha_tracks_python_sources(self):
        tree = Path(self.tmp.name) / "pkg"
        write(tree, "mas_guide/a.py", "x = 1\n")
        write(tree, "mas_guide/sub/b.py", "y = 2\n")
        write(tree, "mas_guide/notes.txt", "ignored")
        first = verify.guide_source_sha(tree / "mas_guide")
        write(tree, "mas_guide/notes.txt", "still ignored")
        self.assertEqual(verify.guide_source_sha(tree / "mas_guide"), first)
        # The same tree at another absolute path (another host's checkout) matches.
        other = Path(self.tmp.name) / "elsewhere" / "checkout"
        write(other, "mas_guide/a.py", "x = 1\n")
        write(other, "mas_guide/sub/b.py", "y = 2\n")
        self.assertEqual(verify.guide_source_sha(other / "mas_guide"), first)
        write(tree, "mas_guide/sub/b.py", "y = 3\n")
        self.assertNotEqual(verify.guide_source_sha(tree / "mas_guide"), first)


class TransferVerifyTest(VerifyTestCase):
    """verify transfer runs on the Inference Host and hashes the transferred links only."""

    def put_links(self):
        for _, rel in sl.TRANSFER_FILES:
            write(self.root, f"guide_runs/trained_links/{rel}", f"link {rel}")

    def test_receipt_hashes_the_transferred_links(self):
        self.put_links()
        code, out = self.run_cli("verify", "transfer", "--root", str(self.root))
        self.assertEqual(code, 0, out)
        steps.validate_receipt(out, sl.STEPS["transfer"])
        self.assertEqual(out["inputs"], {})  # outer's outputs live on the GPU Host
        self.assertEqual(out["outputs"], {
            f"guide_runs/trained_links/{rel}": sha_file(
                self.root / f"guide_runs/trained_links/{rel}")
            for _, rel in sl.TRANSFER_FILES
        })
        self.assertEqual(len(out["outputs"]), 10)

    def test_missing_link_is_a_missing_artifact(self):
        self.put_links()
        rel = "guide_runs/trained_links/train/ckpts/seq_light/outer_math/outer_31.pt"
        (self.root / rel).unlink()
        self.assertIn(rel, self.assertVerifyError("missing_artifact", "transfer"))


if __name__ == "__main__":
    unittest.main()
