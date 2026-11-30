import contextlib
import importlib.metadata
import io
import json
import shutil
import sys
import tempfile
import types
import unittest
from collections import namedtuple
from pathlib import Path
from unittest import mock

from mas_guide import cli, probe
from mas_guide.errors import StateError
from mas_guide.variants import sequential_light as sl

GB = 10**9
Usage = namedtuple("Usage", "total used free")
PINS = (
    "# comment\nmlx==0.32.2\nmlx-lm==0.31.3\n\n"
    "transformers==5.16.1  # inline\nsafetensors==0.8.0\n"
)
INSTALLED = {"mlx": "0.32.2", "mlx-lm": "0.31.3", "transformers": "5.16.1", "safetensors": "0.8.0"}
ALL_MODULES = (
    "mlx.core", "mlx_lm", "transformers", "safetensors", "torch", "accelerate", "datasets",
)


class HTTPError(Exception):
    def __init__(self, message, status):
        super().__init__(message)
        self.response = types.SimpleNamespace(status_code=status)


class RepositoryNotFoundError(HTTPError):
    pass


class GatedRepoError(RepositoryNotFoundError):
    pass


class LocalTokenNotFoundError(OSError):
    pass


def fake_hub(user="alice", failures=None, whoami_error=None):
    """A stand-in huggingface_hub: `failures` maps repo id -> exception auth_check raises."""
    failures = failures or {}
    hub = types.ModuleType("huggingface_hub")
    utils = types.ModuleType("huggingface_hub.utils")
    utils.GatedRepoError = GatedRepoError
    utils.RepositoryNotFoundError = RepositoryNotFoundError
    utils.LocalTokenNotFoundError = LocalTokenNotFoundError
    hub.utils = utils
    hub.calls = []

    def whoami(*args, **kwargs):
        hub.calls.append(("whoami", args, kwargs))
        if whoami_error is not None:
            raise whoami_error
        return {"type": "user"} if user is None else {"name": user, "type": "user"}

    def auth_check(repo_id, *args, **kwargs):
        hub.calls.append(("auth_check", (repo_id, *args), kwargs))
        if repo_id in failures:
            raise failures[repo_id]

    hub.whoami = whoami
    hub.auth_check = auth_check
    return hub


def fake_torch(cuda=True):
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: cuda,
        get_device_name=lambda index: "NVIDIA A100-SXM4-80GB",
        get_device_properties=lambda index: types.SimpleNamespace(total_memory=80 * 2**30),
    )
    return torch


class ProbeTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "requirements-mlx.txt").write_text(PINS, encoding="utf-8")

    def run_probe(self, env, *, modules=ALL_MODULES, broken=None, installed=INSTALLED,
                  free_gb=500, hub=None, torch=None):
        """Run the probe where only `modules` import; `broken` maps module -> import error."""
        available = {name: types.ModuleType(name) for name in modules}
        if "torch" in available:
            available["torch"] = fake_torch() if torch is None else torch
        hub = fake_hub() if hub is None else hub
        if hub is not False:
            available.update({"huggingface_hub": hub, "huggingface_hub.utils": hub.utils})
        available.update(broken or {})
        self.imported = []

        def import_module(name, package=None):
            self.imported.append(name)
            if name not in available:
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            if isinstance(available[name], BaseException):
                raise available[name]
            return available[name]

        def version(name):
            if name not in installed:
                raise importlib.metadata.PackageNotFoundError(name)
            return installed[name]

        self.disk = mock.Mock(return_value=Usage(1000 * GB, 0, free_gb * GB))
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(importlib, "import_module", import_module))
            stack.enter_context(mock.patch.object(importlib.metadata, "version", version))
            stack.enter_context(mock.patch.object(shutil, "disk_usage", self.disk))
            return probe.probe(env, self.root)

    def checks(self, out):
        return {c["name"]: c for c in out["checks"]}

    def failed(self, out):
        return {c["name"]: c["detail"] for c in out["checks"] if not c["ok"]}


class MlxProbeTest(ProbeTestCase):
    def test_all_checks_pass(self):
        hub = fake_hub()
        out = self.run_probe("mlx", hub=hub)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["env"], "mlx")
        self.assertEqual(out["python"], "%d.%d.%d" % sys.version_info[:3])
        self.assertTrue(out["python_ok"])
        self.assertEqual(out["blocked"], [])
        names = list(self.checks(out))
        for name in ("import:huggingface_hub", "import:mlx.core", "import:mlx_lm",
                     "import:transformers", "import:safetensors", "pin:mlx", "pin:mlx-lm",
                     "pin:transformers", "pin:safetensors", "disk", "hf_user"):
            self.assertIn(name, names)
        self.assertIn("alice", self.checks(out)["hf_user"]["detail"])
        self.disk.assert_called_once_with(self.root)
        checked = [(args, kwargs) for call, args, kwargs in hub.calls if call == "auth_check"]
        self.assertEqual(checked, [
            ((pinned.repo,), {"repo_type": "model"}) for pinned in sl.REFERENCE_REPOS.values()
        ])
        self.assertEqual(len(checked), 4)
        for label, pinned in sl.REFERENCE_REPOS.items():
            detail = self.checks(out)[f"access:{pinned.repo}"]["detail"]
            self.assertIn(pinned.revision, detail)
            self.assertIn(label, detail)
        json.dumps(out, allow_nan=False)

    def test_token_is_never_passed_or_printed(self):
        hub = fake_hub()
        out = self.run_probe("mlx", hub=hub)
        for _, args, kwargs in hub.calls:
            self.assertNotIn("token", kwargs)
        self.assertEqual([args for call, args, _ in hub.calls if call == "whoami"], [()])
        self.assertNotIn("token", json.dumps(out).lower())

    def test_pin_mismatches_and_missing_modules_are_named(self):
        installed = {**INSTALLED, "mlx-lm": "0.30.0"}
        del installed["safetensors"]
        modules = tuple(m for m in ALL_MODULES if m != "mlx_lm")
        out = self.run_probe("mlx", modules=modules, installed=installed)
        self.assertFalse(out["ok"])
        failed = self.failed(out)
        self.assertEqual(set(failed), {"import:mlx_lm", "pin:mlx-lm", "pin:safetensors"})
        self.assertIn("0.31.3", failed["pin:mlx-lm"])
        self.assertIn("0.30.0", failed["pin:mlx-lm"])
        self.assertIn("not installed", failed["pin:safetensors"])
        self.assertIn("requirements-mlx.txt", failed["import:mlx_lm"])

    def test_missing_requirements_file_fails(self):
        (self.root / "requirements-mlx.txt").unlink()
        failed = self.failed(self.run_probe("mlx"))
        self.assertIn("requirements-mlx.txt", failed["pins"])

    def test_low_disk_fails_against_threshold(self):
        out = self.run_probe("mlx", free_gb=sl.INFERENCE_DISK_GB - 1)
        self.assertFalse(out["ok"])
        self.assertIn(str(sl.INFERENCE_DISK_GB), self.failed(out)["disk"])
        out = self.run_probe("mlx", free_gb=sl.INFERENCE_DISK_GB)
        self.assertTrue(self.checks(out)["disk"]["ok"])

    def test_not_logged_in_says_hf_auth_login_on_this_host(self):
        hub = fake_hub(whoami_error=LocalTokenNotFoundError("no token"))
        with mock.patch.object(probe.socket, "gethostname", return_value="mini.local"):
            failed = self.failed(self.run_probe("mlx", hub=hub))
        self.assertIn("hf auth login", failed["hf_user"])
        self.assertIn("mini.local", failed["hf_user"])
        hub = fake_hub(whoami_error=HTTPError("401 Unauthorized", 401))
        self.assertIn("hf auth login", self.failed(self.run_probe("mlx", hub=hub))["hf_user"])

    def test_access_errors_are_mapped(self):
        planner, critic, solver, links = (p.repo for p in sl.REFERENCE_REPOS.values())
        hub = fake_hub(failures={
            planner: GatedRepoError("gated", 401),
            critic: HTTPError("403 Forbidden", 403),
            solver: RepositoryNotFoundError("404", 404),
            links: ConnectionError("Name or service not known"),
        })
        out = self.run_probe("mlx", hub=hub)
        self.assertFalse(out["ok"])
        failed = self.failed(out)
        self.assertIn(f"accept the licence at https://huggingface.co/{planner}",
                      failed[f"access:{planner}"])
        self.assertIn(f"accept the licence at https://huggingface.co/{critic}",
                      failed[f"access:{critic}"])
        self.assertIn("not found", failed[f"access:{solver}"])
        self.assertIn("Name or service not known", failed[f"access:{links}"])

    def test_old_hub_without_auth_check_fails_access_checks(self):
        hub = fake_hub()
        del hub.auth_check
        failed = self.failed(self.run_probe("mlx", hub=hub))
        self.assertTrue(all("auth_check" in failed[f"access:{p.repo}"]
                            for p in sl.REFERENCE_REPOS.values()))

    def test_missing_hub_skips_hub_checks(self):
        out = self.run_probe("mlx", hub=False)
        failed = self.failed(out)
        self.assertIn("import:huggingface_hub", failed)
        self.assertNotIn("hf_user", self.checks(out))

    def test_old_python_fails(self):
        with mock.patch.object(probe, "python_version", return_value=(3, 9, 18)):
            out = self.run_probe("mlx")
        self.assertEqual(out["python"], "3.9.18")
        self.assertFalse(out["python_ok"])
        self.assertFalse(out["ok"])

    def test_invalid_root(self):
        with self.assertRaises(StateError) as ctx:
            probe.probe("mlx", self.root / "missing")
        self.assertEqual(ctx.exception.code, "invalid_root")

    def test_every_required_module_is_really_imported(self):
        self.run_probe("mlx")
        for module in ("huggingface_hub", "mlx.core", "mlx_lm", "transformers", "safetensors"):
            self.assertIn(module, self.imported)

    def test_module_raising_on_import_fails_only_its_check(self):
        out = self.run_probe("mlx", broken={"transformers": RuntimeError("Metal device lost")})
        failed = self.failed(out)
        self.assertEqual(set(failed), {"import:transformers"})
        self.assertIn("RuntimeError: Metal device lost", failed["import:transformers"])
        for module in ("mlx.core", "mlx_lm", "safetensors"):
            self.assertTrue(self.checks(out)[f"import:{module}"]["ok"], module)
        self.assertIn("hf_user", self.checks(out))

    def test_hub_raising_on_import_is_a_failed_check(self):
        out = self.run_probe("mlx", broken={"huggingface_hub": RuntimeError("bad install")})
        failed = self.failed(out)
        self.assertEqual(set(failed), {"import:huggingface_hub"})
        self.assertIn("RuntimeError: bad install", failed["import:huggingface_hub"])
        self.assertNotIn("hf_user", self.checks(out))
        self.assertTrue(self.checks(out)["disk"]["ok"])
        json.dumps(out, allow_nan=False)

    def test_undecodable_requirements_file_fails(self):
        (self.root / "requirements-mlx.txt").write_bytes(b"\xff\xfemlx==0.32.2\n")
        failed = self.failed(self.run_probe("mlx"))
        self.assertEqual(set(failed), {"pins"})
        self.assertIn("requirements-mlx.txt", failed["pins"])

    def test_malformed_pin_line_fails(self):
        (self.root / "requirements-mlx.txt").write_text(PINS + "numpy>=2\n", encoding="utf-8")
        failed = self.failed(self.run_probe("mlx"))
        self.assertEqual(set(failed), {"pin:numpy>=2"})
        self.assertIn("not an exact name==version pin", failed["pin:numpy>=2"])

    def test_whoami_generic_failure_and_missing_name(self):
        hub = fake_hub(whoami_error=ConnectionError("read timed out"))
        failed = self.failed(self.run_probe("mlx", hub=hub))
        self.assertEqual(
            failed["hf_user"], "hf auth whoami failed: ConnectionError: read timed out"
        )
        failed = self.failed(self.run_probe("mlx", hub=fake_hub(user=None)))
        self.assertEqual(failed["hf_user"], "hf auth whoami returned no user name")


class ConversionProbeTest(ProbeTestCase):
    def test_needs_torch_and_mlx_without_disk_or_access_checks(self):
        hub = fake_hub()
        out = self.run_probe("conversion", hub=hub)
        self.assertTrue(out["ok"], out)
        self.assertEqual(
            [c["name"] for c in out["checks"]],
            ["import:huggingface_hub", "import:torch", "import:mlx.core", "hf_user"],
        )
        self.disk.assert_not_called()
        out = self.run_probe("conversion", modules=("mlx.core",))
        self.assertEqual(set(self.failed(out)), {"import:torch"})


class CudaProbeTest(ProbeTestCase):
    def test_all_checks_pass_and_blocked_roles_are_reported(self):
        hub = fake_hub()
        out = self.run_probe("cuda", hub=hub, torch=fake_torch())
        self.assertTrue(out["ok"], out)
        checks = self.checks(out)
        for name in ("import:torch", "import:accelerate", "import:datasets", "cuda", "disk"):
            self.assertTrue(checks[name]["ok"], name)
        self.assertIn("NVIDIA A100-SXM4-80GB", checks["cuda"]["detail"])
        self.assertIn("80.0 GiB", checks["cuda"]["detail"])
        expected = [
            ((spec.training_backbone.repo,), {"repo_type": "model"})
            for spec in sl.ROLE_SPECS.values() if spec.training_backbone is not None
        ] + [((repo,), {"repo_type": "dataset"}) for repo in sl.TRAIN_DATASET_REPOS]
        self.assertEqual(
            [(a, k) for call, a, k in hub.calls if call == "auth_check"], expected
        )
        self.assertEqual(out["blocked"], [{
            "role": "critic", "reason": "role_blocked",
            "detail": sl.ROLE_SPECS["critic"].training_backbone_reason,
        }])
        self.assertNotIn(f"access:{sl.LLAMA32_1B.repo}", checks)
        self.assertIn(sl.QWEN3_17B.revision, checks[f"access:{sl.QWEN3_17B.repo}"]["detail"])

    def test_dataset_licence_url(self):
        hub = fake_hub(failures={sl.TRAIN_DATASET: GatedRepoError("gated", 403)})
        failed = self.failed(self.run_probe("cuda", hub=hub, torch=fake_torch()))
        self.assertIn(
            f"accept the licence at https://huggingface.co/datasets/{sl.TRAIN_DATASET}",
            failed[f"access:{sl.TRAIN_DATASET}"],
        )

    def test_no_cuda_and_low_disk_fail(self):
        out = self.run_probe("cuda", torch=fake_torch(cuda=False), free_gb=sl.GPU_DISK_GB - 1)
        failed = self.failed(out)
        self.assertEqual(set(failed), {"cuda", "disk"})
        self.assertIn(str(sl.GPU_DISK_GB), failed["disk"])

    def test_without_torch_cuda_is_not_checked_beyond_import(self):
        out = self.run_probe("cuda", modules=("accelerate", "datasets"))
        self.assertEqual(set(self.failed(out)), {"import:torch"})
        self.assertNotIn("cuda", self.checks(out))

    def test_torch_raising_inside_cuda_check(self):
        torch = fake_torch()

        def broken(index):
            raise RuntimeError("CUDA driver version is insufficient")

        torch.cuda.get_device_name = broken
        out = self.run_probe("cuda", torch=torch)
        failed = self.failed(out)
        self.assertEqual(set(failed), {"cuda"})
        self.assertIn("RuntimeError: CUDA driver version is insufficient", failed["cuda"])
        self.assertTrue(self.checks(out)["disk"]["ok"])


class ProbeCliTest(ProbeTestCase):
    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(list(argv))
        text = out.getvalue()
        self.assertEqual(text.count("\n"), 1, text)
        return code, json.loads(text)

    def test_exit_status_follows_ok(self):
        passing = {"env": "mlx", "python": "3.12.0", "python_ok": True, "checks": [],
                   "blocked": [], "ok": True}
        with mock.patch.object(probe, "probe", return_value=passing) as fake:
            code, out = self.run_cli("probe", "--env", "mlx", "--root", str(self.root))
        fake.assert_called_once_with("mlx", self.root)
        self.assertEqual((code, out), (0, passing))
        failing = {**passing, "ok": False}
        with mock.patch.object(probe, "probe", return_value=failing):
            code, out = self.run_cli("probe", "--env", "mlx", "--root", str(self.root))
        self.assertEqual((code, out), (1, failing))

    def test_usage_and_root_errors(self):
        code, out = self.run_cli("probe", "--env", "rocm", "--root", str(self.root))
        self.assertEqual((code, out["error"]["code"]), (2, "usage"))
        code, out = self.run_cli("probe", "--env", "mlx")
        self.assertEqual((code, out["error"]["code"]), (2, "usage"))
        code, out = self.run_cli("probe", "--env", "mlx", "--root", str(self.root / "nope"))
        self.assertEqual((code, out["error"]["code"]), (1, "invalid_root"))

    def test_every_import_raising_still_prints_one_probe_object(self):
        def import_module(name, package=None):
            raise RuntimeError(f"cannot import {name}")

        with mock.patch.object(probe.importlib, "import_module", import_module):
            code, out = self.run_cli("probe", "--env", "cuda", "--root", str(self.root))
        self.assertEqual(code, 1)
        self.assertFalse(out["ok"])
        self.assertEqual(
            [(c["name"], c["ok"]) for c in out["checks"] if c["name"] != "disk"],
            [("import:huggingface_hub", False), ("import:torch", False),
             ("import:accelerate", False), ("import:datasets", False)],
        )
        self.assertEqual([item["role"] for item in out["blocked"]], ["critic"])


if __name__ == "__main__":
    unittest.main()
