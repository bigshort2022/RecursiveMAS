import contextlib
import dataclasses
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import MappingProxyType
from unittest import mock

from recursive_mlx.bundle import validate_bundle

from mas_guide import bundles, cli
from mas_guide.errors import StateError
from mas_guide.variants import sequential_light as sl

from tests_guide.test_bundles import EXPECTED_DIMS, HIDDEN, FakeRuns, make_sources


def critic_identical():
    """The critic as it will be once Task 3 finds its Backbone identical."""
    critic = dataclasses.replace(sl.ROLE_SPECS["critic"], backbone_identity="identical",
                                 training_backbone=sl.LLAMA32_1B)
    return mock.patch.object(
        sl, "ROLE_SPECS", MappingProxyType({**sl.ROLE_SPECS, "critic": critic})
    )


def outer_adapter_config(**overrides):
    config = {"mas_task": "math", "num_recursive_rounds": 3}
    for _, edge in sl.OUTER_LINKS.files:
        src, dst = {"outer_12": ("planner", "critic"), "outer_23": ("critic", "solver"),
                    "outer_31": ("solver", "planner")}[edge]
        config[f"{edge}_in_dim"] = HIDDEN[src]
        config[f"{edge}_out_dim"] = HIDDEN[dst]
        config[f"{edge}_type"] = "outer_ln_res_adapter"
    config.update(overrides)
    return config


def make_links(links):
    """The ten files the transfer Step leaves under guide_runs/trained_links."""
    for _, rel in sl.TRANSFER_FILES:
        path = links / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if rel.endswith("/adapter_config.json"):
            path.write_text(json.dumps({"adapter_type": "ln_res_adapter"}))
        elif rel.endswith("/outer_adapter_config.json"):
            path.write_text(json.dumps(outer_adapter_config()))
        else:
            path.write_bytes(f"trained {rel}".encode())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TrainedCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        sources = self.tmp / "sources"
        make_sources(sources)
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        self.reference_dir = self.tmp / "reference"
        reference = bundles.reference(sources, self.reference_dir, "/conv/bin/python",
                                      repo=self.repo, run=FakeRuns())
        self.reference = self.reference_dir / "bundle.json"
        self.reference_id = reference["bundle_id"]
        self.links = self.tmp / "mini repo" / "guide_runs" / "trained_links"
        make_links(self.links)
        self.parent = self.tmp / "bundles"
        self.parent.mkdir()
        self.out = self.parent / "trained"

    def build(self, runs=None):
        self.runs = runs or FakeRuns()
        with critic_identical():
            return bundles.trained(self.reference, self.links, self.out, "/conv/bin/python",
                                   repo=self.repo, run=self.runs)

    def assert_fails(self, code, runs=None, build=None):
        with self.assertRaises(StateError) as caught:
            if build is None:
                self.build(runs)
            else:
                build()
        self.assertEqual(caught.exception.code, code, caught.exception.message)
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.parent.iterdir()), [], "staging left behind")
        return caught.exception.message


class TrainedSuccessTest(TrainedCase):
    def setUp(self):
        super().setUp()
        self.result = self.build()
        self.manifest = json.loads((self.out / "bundle.json").read_text())

    def test_manifest_passes_validate_bundle(self):
        data, _, bundle_id = validate_bundle(self.out / "bundle.json")
        self.assertEqual(self.result["bundle_id"], bundle_id)
        self.assertNotEqual(bundle_id, self.reference_id)
        self.assertEqual(data["source"], "trained")
        self.assertEqual(data["variant"], "sequential_light")
        self.assertEqual(data["reference_bundle_id"], self.reference_id)
        self.assertEqual(self.result["reference_bundle_id"], self.reference_id)
        self.assertNotIn("outer_revision", data)
        for role in sl.ROLES:
            self.assertEqual(data["roles"][role], {
                "model": role,
                "inner": f"links/{role}-inner/weights.safetensors",
                "revision": sl.ROLE_SPECS[role].reference.revision,
            })

    def test_records_the_transferred_files_sha256(self):
        expected = {rel: sha(self.links / rel) for _, rel in sl.TRANSFER_FILES}
        self.assertEqual(self.manifest["trained_links"], expected)
        self.assertEqual(self.result["trained_links"], expected)
        self.assertEqual(len(expected), 10)

    def test_reuses_the_reference_backbone_files(self):
        reference = json.loads(self.reference.read_text())
        for role in sl.ROLES:
            model = self.out / role
            self.assertEqual(sorted(p.name for p in model.iterdir()),
                             sorted(sl.REFERENCE_MODEL_FILES))
            for name in sl.REFERENCE_MODEL_FILES:
                rel = f"{role}/{name}"
                self.assertEqual(self.manifest["files"][rel], reference["files"][rel])
                self.assertTrue((self.out / rel).samefile(self.reference_dir / rel))

    def test_converts_the_six_trained_links(self):
        converts = [argv for argv, _ in self.runs.calls if argv[3] == "convert-link"]
        seen = {}
        for argv in converts:
            rel = Path(argv[5]).relative_to(self.out.parent)
            seen[Path(*rel.parts[1:]).as_posix()] = (argv[7], int(argv[9]), int(argv[11]))
        self.assertEqual(seen, EXPECTED_DIMS)
        self.assertEqual(
            {Path(argv[4]).relative_to(self.links).as_posix() for argv in converts},
            {rel for _, rel in sl.TRANSFER_FILES if rel.endswith(".pt")},
        )
        self.assertEqual(self.runs.calls[-1][0][3], "inspect")

    def test_summary(self):
        on_disk = [p for p in self.out.rglob("*") if p.is_file() and p.name != "bundle.json"]
        self.assertEqual(self.result["files"], len(on_disk))
        self.assertEqual(self.result["bytes"], sum(p.stat().st_size for p in on_disk))
        self.assertEqual(self.result["bundle"], str(self.out / "bundle.json"))
        self.assertEqual(self.result["estimated_peak_bytes"],
                         self.manifest["estimated_peak_bytes"])
        self.assertEqual(sorted(self.parent.iterdir()), [self.out])


class TrainedFailureTest(TrainedCase):
    def test_blocked_critic_is_refused(self):
        def today():
            return bundles.trained(self.reference, self.links, self.out, "/conv/bin/python",
                                   repo=self.repo, run=FakeRuns())

        self.assertIn("critic", self.assert_fails("role_blocked", build=today))

    def test_outer_dimension_mismatch(self):
        config = self.links / sl.OUTER_SAVE_DIR / "outer_adapter_config.json"
        config.write_text(json.dumps(outer_adapter_config(outer_23_out_dim=2048)))
        message = self.assert_fails("config_mismatch")
        self.assertIn("outer_23", message)
        self.assertIn("1536", message)
        self.assertEqual(self.runs.calls, [])

    def test_only_the_mlx_link_layouts_are_accepted(self):
        inner = self.links / sl.inner_save_dir("critic") / "adapter_config.json"
        inner.write_text(json.dumps({"adapter_type": "res_adapter"}))
        message = self.assert_fails("config_mismatch")
        self.assertIn("'res_adapter'", message)
        self.assertIn("'ln_res_adapter'", message)
        self.assertEqual(self.runs.calls, [])
        inner.write_text(json.dumps({"adapter_type": "ln_res_adapter"}))
        config = self.links / sl.OUTER_SAVE_DIR / "outer_adapter_config.json"
        config.write_text(json.dumps(outer_adapter_config(outer_31_type="outer_res_adapter")))
        message = self.assert_fails("config_mismatch")
        self.assertIn("outer_31_type", message)
        self.assertEqual(self.runs.calls, [])

    def test_cheap_checks_come_before_hashing_the_reference(self):
        config = self.links / sl.OUTER_SAVE_DIR / "outer_adapter_config.json"
        config.write_text(json.dumps(outer_adapter_config(outer_12_in_dim=1536)))
        hashed = mock.patch.object(bundles, "validate_bundle",
                                   side_effect=AssertionError("hashed the reference"))
        with hashed as validate:
            self.assert_fails("config_mismatch")
        validate.assert_not_called()
        (self.links / sl.inner_save_dir("planner") / "adapter.pt").unlink()
        with hashed as validate:
            self.assert_fails("missing_artifact")
        validate.assert_not_called()

    def test_outer_dimensions_must_be_positive_ints(self):
        config = self.links / sl.OUTER_SAVE_DIR / "outer_adapter_config.json"
        for bad in ({"outer_12_in_dim": "2048"}, {"outer_31_out_dim": 0}, {"mas_task": "code"}):
            with self.subTest(bad=bad):
                config.write_text(json.dumps(outer_adapter_config(**bad)))
                code = "config_mismatch" if "mas_task" in bad else "invalid_config"
                self.assert_fails(code)

    def test_tampered_reference_is_refused(self):
        (self.reference_dir / "solver" / "tokenizer.json").write_bytes(b"tampered")
        message = self.assert_fails("reference_invalid")
        self.assertIn("checksum mismatch", message)

    def test_reference_must_be_a_pinned_reference_bundle(self):
        manifest = json.loads(self.reference.read_text())
        manifest["roles"]["planner"]["revision"] = "f" * 40
        self.reference.write_text(json.dumps(manifest))
        self.assertIn("f" * 40, self.assert_fails("reference_invalid"))
        manifest["roles"]["planner"]["revision"] = sl.ROLE_SPECS["planner"].reference.revision
        manifest["source"] = "trained"
        self.reference.write_text(json.dumps(manifest))
        self.assertIn("'trained'", self.assert_fails("reference_invalid"))

    def test_missing_transferred_link(self):
        rel = f"{sl.inner_save_dir('solver')}/adapter.pt"
        (self.links / rel).unlink()
        self.assertIn(rel, self.assert_fails("missing_artifact"))

    def test_link_changing_during_the_build(self):
        message = self.assert_fails("source_mismatch", FakeRuns(wrong_source="outer_31"))
        self.assertIn(f"{sl.OUTER_SAVE_DIR}/outer_31.pt", message)

    def test_inspect_failure_leaves_nothing(self):
        self.assertIn("inspect said no", self.assert_fails("inspect_failed",
                                                           FakeRuns(fail_inspect=True)))

    def test_existing_out(self):
        self.out.mkdir()
        with self.assertRaises(StateError) as caught:
            self.build()
        self.assertEqual(caught.exception.code, "bundle_exists")
        self.assertEqual(self.runs.calls, [])


class TrainedCliTest(TrainedCase):
    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(list(argv))
        return code, json.loads(out.getvalue())

    def test_error_is_structured(self):
        code, out = self.run_cli(
            "bundle", "trained", "--reference", str(self.reference), "--links",
            str(self.links), "--out", str(self.out), "--conversion-python", "/conv/bin/python",
        )
        self.assertEqual((code, out["error"]["code"]), (1, "role_blocked"))

    def test_requires_its_arguments(self):
        code, out = self.run_cli("bundle", "trained", "--reference", str(self.reference))
        self.assertEqual((code, out["error"]["code"]), (2, "usage"))


if __name__ == "__main__":
    unittest.main()
