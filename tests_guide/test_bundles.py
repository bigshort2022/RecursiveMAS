import contextlib
import errno
import hashlib
import io
import json
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from recursive_mas.contracts import identity
from recursive_mlx.bundle import validate_bundle

from mas_guide import bundles, cli
from mas_guide.errors import StateError
from mas_guide.variants import sequential_light as sl

MODEL_TYPES = {"planner": "qwen3", "critic": "llama", "solver": "qwen2"}
HIDDEN = {"planner": 2048, "critic": 2048, "solver": 1536}
# Files the Hub stores in LFS (their .metadata etag is the content sha256); the rest are
# plain git blobs (etag = git blob sha1).
LFS = {
    "model.safetensors", "tokenizer.json", sl.INNER_LINK_FILE,
    *(name for name, _ in sl.OUTER_LINKS.files),
}
EXPECTED_DIMS = {
    **{f"links/{role}-inner": ("inner", HIDDEN[role], HIDDEN[role]) for role in sl.ROLES},
    "links/outer_12": ("outer", 2048, 2048),
    "links/outer_23": ("outer", 2048, 1536),
    "links/outer_31": ("outer", 1536, 2048),
}


def git_blob_sha1(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def put(source_dir, name, data, revision, lfs=None):
    """Write a downloaded file and the `hf download --local-dir` metadata describing it."""
    if isinstance(data, str):
        data = data.encode()
    (source_dir / name).write_bytes(data)
    lfs = name in LFS if lfs is None else lfs
    etag = hashlib.sha256(data).hexdigest() if lfs else git_blob_sha1(data)
    meta = source_dir / ".cache" / "huggingface" / "download" / f"{name}.metadata"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(f"{revision}\n{etag}\n1795987724.0423129\n")


def innerlink_config(role):
    files = {name: name for name in ("model.safetensors", "adapter_config.json",
                                     "chat_template.jinja", "config.json",
                                     "generation_config.json", "tokenizer.json",
                                     "tokenizer_config.json")}
    return {
        "format_version": 1, "paradigm": "sequential", "variant": "light",
        "role": role.title(),
        "tasks": {
            "math": {"adapter.pt": "adapter(math).pt", **files},
            "code": {"adapter.pt": "adapter(code).pt", **files},
        },
    }


def outerlink_config():
    edges = (("outer_12", "Planner", "Critic", 2048, 2048),
             ("outer_23", "Critic", "Solver", 2048, 1536),
             ("outer_31", "Solver", "Planner", 1536, 2048))
    names = {edge: name for name, edge in sl.OUTER_LINKS.files}
    return {
        "format_version": 1, "paradigm": "sequential", "variant": "light",
        "tasks": {"math": {"task": "math", "adapters": [
            {"legacy_key": key, "legacy_filename": f"{key}.pt", "filename": names[key],
             "source_role": src, "target_role": dst, "adapter_type": "outer_ln_res_adapter",
             "in_dim": n, "out_dim": m}
            for key, src, dst, n, m in edges
        ]}},
    }


def make_sources(root):
    """A complete fake `--sources` tree as the four `hf download` commands leave it."""
    for role in sl.ROLES:
        d = root / role
        d.mkdir(parents=True)
        rev = sl.ROLE_SPECS[role].reference.revision
        put(d, "config.json", json.dumps(
            {"model_type": MODEL_TYPES[role], "hidden_size": HIDDEN[role]}), rev)
        for name in sl.REFERENCE_MODEL_FILES:
            if name != "config.json":
                put(d, name, "{}" if name.endswith(".json") else f"{role} {name}", rev)
        put(d, sl.INNER_LINK_FILE, f"{role} inner torch weights", rev)
        put(d, sl.INNERLINK_CONFIG, json.dumps(innerlink_config(role)), rev)
    d = root / "outer"
    d.mkdir()
    rev = sl.OUTER_LINKS.repo.revision
    put(d, sl.OUTERLINK_CONFIG, json.dumps(outerlink_config()), rev)
    for name, edge in sl.OUTER_LINKS.files:
        put(d, name, f"{edge} torch weights", rev)


def tiny_safetensors():
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    return struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.0)


class FakeRuns:
    """Replaces subprocess.run: convert-link writes a valid destination; inspect runs the
    real validate_bundle in-process."""

    def __init__(self, fail_convert=None, fail_inspect=False, on_inspect=None,
                 wrong_source=None):
        self.calls = []
        self.fail_convert = fail_convert
        self.fail_inspect = fail_inspect
        self.on_inspect = on_inspect
        self.wrong_source = wrong_source  # link whose conversion.json reports another source

    def __call__(self, argv, **kwargs):
        self.calls.append((list(argv), kwargs))
        if argv[3] == "convert-link":
            src, dst, kind, n, m = argv[4], Path(argv[5]), argv[7], int(argv[9]), int(argv[11])
            if self.fail_convert and dst.name == self.fail_convert:
                return subprocess.CompletedProcess(argv, 1, '{"error": {}}', "torch exploded")
            dst.mkdir(parents=True)  # convert-link creates the destination's parents
            weights = tiny_safetensors()
            (dst / "weights.safetensors").write_bytes(weights)
            record = {"schema": 1, "kind": kind, "in_dim": n, "out_dim": m,
                      "source_sha256": ("0" * 64 if dst.name == self.wrong_source else
                                        hashlib.sha256(Path(src).read_bytes()).hexdigest()),
                      "sha256": hashlib.sha256(weights).hexdigest(),
                      "dtypes": {"w": "mlx.core.float32"}}
            (dst / "conversion.json").write_text(json.dumps(record))
            return subprocess.CompletedProcess(argv, 0, json.dumps(record), "")
        assert argv[3] == "inspect", argv
        if self.on_inspect:
            self.on_inspect()
        if self.fail_inspect:
            return subprocess.CompletedProcess(argv, 1, '{"error": {}}', "inspect said no")
        data, _, bundle_id = validate_bundle(argv[4])
        out = {"bundle_id": bundle_id, "style": data["style"], "integrity": "verified",
               "estimated_peak_bytes": data["estimated_peak_bytes"],
               "qualification": "unqualified"}
        return subprocess.CompletedProcess(argv, 0, json.dumps(out), "")


class BundleCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.sources = self.tmp / "sources"
        make_sources(self.sources)
        self.parent = self.tmp / "bundles"
        self.parent.mkdir()
        self.out = self.parent / "reference"
        self.repo = self.tmp / "repo"
        self.repo.mkdir()

    def build(self, runs=None):
        self.runs = runs or FakeRuns()
        return bundles.reference(self.sources, self.out, "/conv/bin/python",
                                 repo=self.repo, run=self.runs)

    def assert_fails(self, code, runs=None):
        with self.assertRaises(StateError) as caught:
            self.build(runs)
        self.assertEqual(caught.exception.code, code, caught.exception.message)
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.parent.iterdir()), [], "staging left behind")
        return caught.exception.message


class ReferenceSuccessTest(BundleCase):
    def setUp(self):
        super().setUp()
        self.result = self.build()
        self.manifest = json.loads((self.out / "bundle.json").read_text())

    def test_manifest_passes_validate_bundle(self):
        data, root, bundle_id = validate_bundle(self.out / "bundle.json")
        self.assertEqual(self.result["bundle_id"], bundle_id)
        self.assertEqual(self.result["bundle"], str(self.out / "bundle.json"))
        self.assertEqual(data["schema"], 2)
        self.assertEqual(data["style"], "sequential_light")
        self.assertEqual(data["source"], "reference")
        self.assertEqual(data["variant"], "sequential_light")
        self.assertIn("not a measurement", data["estimate_note"])
        self.assertEqual(data["outer_revision"], sl.OUTER_LINKS.repo.revision)

    def test_roles_and_outer_point_at_converted_links(self):
        for role in sl.ROLES:
            row = self.manifest["roles"][role]
            self.assertEqual(row["model"], role)
            self.assertEqual(row["inner"], f"links/{role}-inner/weights.safetensors")
            self.assertEqual(row["revision"], sl.ROLE_SPECS[role].reference.revision)
            # Effective model contract: identity of the pinned revision and the role directory's file hashes.
            staged = {p.relative_to(self.out / role).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (self.out / role).rglob("*") if p.is_file()}
            expected = identity({"revision": sl.ROLE_SPECS[role].reference.revision, "files": staged})
            self.assertEqual(row["effective_model"], expected)
            lineage = self.manifest["link_lineage"][f"inner_{role}"]
            self.assertEqual((lineage["source"], lineage["target"]), (expected, expected))
        self.assertEqual(self.manifest["outer"], {
            edge: f"links/{edge}/weights.safetensors" for edge in ("outer_12", "outer_23", "outer_31")
        })

    def test_every_file_hashed(self):
        on_disk = {
            p.relative_to(self.out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in self.out.rglob("*") if p.is_file() and p.name != "bundle.json"
        }
        self.assertEqual(self.manifest["files"], on_disk)
        for rel in EXPECTED_DIMS:
            self.assertIn(f"{rel}/conversion.json", on_disk)
        self.assertEqual(self.result["files"], len(on_disk))
        self.assertEqual(self.result["bytes"], sum(
            (self.out / rel).stat().st_size for rel in on_disk))

    def test_model_dirs_hold_exactly_the_model_files(self):
        self.assertEqual(sorted(p.name for p in self.out.iterdir()),
                         ["bundle.json", "critic", "links", "planner", "solver"])
        for role in sl.ROLES:
            model = self.out / role
            self.assertEqual(sorted(p.name for p in model.iterdir()),
                             sorted(sl.REFERENCE_MODEL_FILES))
            src = self.sources / role / "model.safetensors"
            self.assertEqual((model / "model.safetensors").read_bytes(), src.read_bytes())
            # Same filesystem: hardlinked, not copied.
            self.assertTrue((model / "model.safetensors").samefile(src))

    def test_converter_gets_dims_from_configs(self):
        converts = [(argv, kw) for argv, kw in self.runs.calls if argv[3] == "convert-link"]
        seen = {}
        for argv, kwargs in converts:
            self.assertEqual(argv[:4], ["/conv/bin/python", "-m", "recursive_mlx", "convert-link"])
            self.assertEqual(kwargs["cwd"], self.repo)
            rel = Path(argv[5]).relative_to(self.out.parent)
            rel = Path(*rel.parts[1:]).as_posix()  # strip the staging directory name
            seen[rel] = (argv[7], int(argv[9]), int(argv[11]))
            self.assertEqual(argv[6], "--kind")
            self.assertEqual((argv[8], argv[10]), ("--in-dim", "--out-dim"))
        self.assertEqual(seen, EXPECTED_DIMS)
        sources = {Path(argv[4]).relative_to(self.sources).as_posix() for argv, _ in converts}
        self.assertEqual(sources, {
            *(f"{role}/{sl.INNER_LINK_FILE}" for role in sl.ROLES),
            *(f"outer/{name}" for name, _ in sl.OUTER_LINKS.files),
        })

    def test_inspect_runs_on_staged_bundle_last(self):
        argv, kwargs = self.runs.calls[-1]
        self.assertEqual(argv[0], sys.executable)
        self.assertEqual(argv[1:4], ["-m", "recursive_mlx", "inspect"])
        self.assertEqual(Path(argv[4]).name, "bundle.json")
        self.assertNotEqual(Path(argv[4]).parent, self.out)
        self.assertEqual(kwargs["cwd"], self.repo)

    def test_summary(self):
        links = sum((self.out / f"{rel}/weights.safetensors").stat().st_size
                    for rel in EXPECTED_DIMS)
        models = sum((self.out / role / "model.safetensors").stat().st_size for role in sl.ROLES)
        expected = -(-(models + links) * 12 // 10) + 2 * 1024**3
        self.assertEqual(self.result["estimated_peak_bytes"], expected)
        self.assertEqual(self.manifest["estimated_peak_bytes"], expected)
        self.assertEqual(self.result["revisions"], {
            label: pinned.revision for label, pinned in sl.REFERENCE_REPOS.items()})
        self.assertEqual(sorted(self.parent.iterdir()), [self.out])


class ReferenceFailureTest(BundleCase):
    def test_revision_mismatch(self):
        meta = self.sources / "solver/.cache/huggingface/download/config.json.metadata"
        lines = meta.read_text().splitlines()
        meta.write_text("\n".join(["0" * 40, *lines[1:]]) + "\n")
        message = self.assert_fails("source_mismatch")
        self.assertIn("solver/config.json", message)
        self.assertIn(sl.ROLE_SPECS["solver"].reference.revision, message)

    def test_lfs_etag_mismatch(self):
        (self.sources / "planner/model.safetensors").write_bytes(b"tampered")
        self.assertIn("planner/model.safetensors", self.assert_fails("source_mismatch"))

    def test_git_blob_etag_mismatch(self):
        (self.sources / "outer" / sl.OUTERLINK_CONFIG).write_text("{}")
        self.assertIn("outer/outerlink_config.json", self.assert_fails("source_mismatch"))

    def test_missing_file(self):
        (self.sources / "critic/tokenizer.json").unlink()
        self.assertIn("critic/tokenizer.json", self.assert_fails("source_mismatch"))

    def test_missing_metadata(self):
        name = sl.OUTER_LINKS.files[0][0]
        (self.sources / f"outer/.cache/huggingface/download/{name}.metadata").unlink()
        self.assertIn(f"outer/{name}", self.assert_fails("source_mismatch"))

    def test_existing_out(self):
        self.out.mkdir()
        with self.assertRaises(StateError) as caught:
            self.build()
        self.assertEqual(caught.exception.code, "bundle_exists")
        self.assertEqual(list(self.parent.iterdir()), [self.out])
        self.assertEqual(list(self.out.iterdir()), [])
        self.assertEqual(self.runs.calls, [])

    def test_converter_failure_leaves_nothing(self):
        message = self.assert_fails("conversion_failed", FakeRuns(fail_convert="outer_23"))
        self.assertIn("torch exploded", message)

    def test_inspect_failure_leaves_nothing(self):
        message = self.assert_fails("inspect_failed", FakeRuns(fail_inspect=True))
        self.assertIn("inspect said no", message)

    def test_converted_source_must_match_verified_etag(self):
        message = self.assert_fails("source_mismatch", FakeRuns(wrong_source="solver-inner"))
        self.assertIn("solver/adapter(math).pt", message)

    def test_outer_dims_must_match_hidden_size(self):
        config = outerlink_config()
        config["tasks"]["math"]["adapters"][1]["out_dim"] = 2048  # solver is 1536
        put(self.sources / "outer", sl.OUTERLINK_CONFIG, json.dumps(config),
            sl.OUTER_LINKS.repo.revision)
        message = self.assert_fails("config_mismatch")
        self.assertIn("outer_23", message)
        self.assertEqual(self.runs.calls, [])

    def test_inner_link_file_must_match_innerlink_config(self):
        config = innerlink_config("critic")
        config["tasks"]["math"]["adapter.pt"] = "adapter(code).pt"
        put(self.sources / "critic", sl.INNERLINK_CONFIG, json.dumps(config),
            sl.ROLE_SPECS["critic"].reference.revision)
        self.assertIn("critic", self.assert_fails("config_mismatch"))

    def test_outer_config_shape_errors_are_structured(self):
        def broken(change):
            config = outerlink_config()
            change(config)
            return config

        cases = {
            "non-dict tasks": broken(lambda c: c.update(tasks=[])),
            "non-dict math": broken(lambda c: c["tasks"].update(math="x")),
            "non-list adapters": broken(lambda c: c["tasks"]["math"].update(adapters={})),
            "non-dict entry": broken(lambda c: c["tasks"]["math"]["adapters"].append(3)),
            "non-int dim": broken(lambda c: c["tasks"]["math"]["adapters"][0].update(in_dim="2048")),
            "unhashable key": broken(lambda c: c["tasks"]["math"]["adapters"][0].update(legacy_key=[1])),
            "unknown key": broken(lambda c: c["tasks"]["math"]["adapters"][0].update(legacy_key="outer_99")),
        }
        for label, config in cases.items():
            with self.subTest(label):
                put(self.sources / "outer", sl.OUTERLINK_CONFIG, json.dumps(config),
                    sl.OUTER_LINKS.repo.revision)
                self.assert_fails("invalid_config")

    def test_inner_config_shape_errors_are_structured(self):
        for tasks in ([], {"math": "adapter(math).pt"}):
            with self.subTest(tasks=tasks):
                put(self.sources / "solver", sl.INNERLINK_CONFIG, json.dumps({"tasks": tasks}),
                    sl.ROLE_SPECS["solver"].reference.revision)
                self.assert_fails("invalid_config")

    def test_staged_model_file_must_match_its_etag(self):
        def tampering_link(src, dst):
            shutil.copyfile(src, dst)
            if Path(dst).name == "model.safetensors" and Path(dst).parent.name == "critic":
                with open(dst, "ab") as stream:
                    stream.write(b"changed after the check")

        with mock.patch.object(bundles.os, "link", side_effect=tampering_link):
            message = self.assert_fails("source_mismatch")
        self.assertIn("critic/model.safetensors", message)
        self.assertEqual(self.runs.calls, [])

    def test_out_appearing_during_build(self):
        runs = FakeRuns(on_inspect=self.out.mkdir)
        with self.assertRaises(StateError) as caught:
            self.build(runs)
        self.assertEqual(caught.exception.code, "bundle_exists")
        self.assertEqual(list(self.parent.iterdir()), [self.out], "staging left behind")
        self.assertEqual(list(self.out.iterdir()), [])


class CopyFallbackTest(BundleCase):
    def test_cross_device_copies_and_validates(self):
        cross = OSError(errno.EXDEV, "Invalid cross-device link")
        with mock.patch.object(bundles.os, "link", side_effect=cross) as link:
            result = self.build()
        self.assertTrue(link.called)
        _, _, bundle_id = validate_bundle(self.out / "bundle.json")
        self.assertEqual(result["bundle_id"], bundle_id)
        for role in sl.ROLES:
            staged = self.out / role / "model.safetensors"
            src = self.sources / role / "model.safetensors"
            self.assertFalse(staged.samefile(src))
            self.assertEqual(staged.read_bytes(), src.read_bytes())


class DownloadsTest(unittest.TestCase):
    def test_four_pinned_downloads_with_includes(self):
        out = bundles.reference_downloads(Path("/data/sources"))
        commands = out["downloads"]
        self.assertEqual([c["label"] for c in commands], list(sl.REFERENCE_REPOS))
        for c, (label, pinned) in zip(commands, sl.REFERENCE_REPOS.items()):
            subdir, files = sl.REFERENCE_SOURCES[label]
            argv = c["argv"]
            self.assertEqual(argv[:3], ["hf", "download", pinned.repo])
            self.assertEqual(argv[argv.index("--revision") + 1], pinned.revision)
            self.assertEqual(argv[argv.index("--local-dir") + 1], f"/data/sources/{subdir}")
            # hf's --include takes one pattern per flag.
            includes = [argv[i + 1] for i, a in enumerate(argv) if a == "--include"]
            self.assertEqual(includes, list(files))
            self.assertEqual(c["command"], shlex.join(argv))
        planner = sl.REFERENCE_SOURCES["planner"][1]
        self.assertEqual(set(planner), {*sl.REFERENCE_MODEL_FILES, "adapter(math).pt",
                                        "innerlink_config.json"})
        outer = sl.REFERENCE_SOURCES["outer_links"]
        self.assertEqual(outer[0], "outer")
        self.assertEqual(set(outer[1]), {"outerlink_config.json",
                                         *(name for name, _ in sl.OUTER_LINKS.files)})
        self.assertTrue(all("(math)" in n for n in outer[1] if n.endswith(".pt")))
        self.assertIn("bundle reference --sources /data/sources", out["next"][0])
        self.assertIn("hf >= 1.0", out["note"])
        self.assertIn("--include", out["note"])


class BundleCliTest(unittest.TestCase):
    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(list(argv))
        return code, json.loads(out.getvalue())

    def test_reference_downloads(self):
        code, out = self.run_cli("bundle", "reference-downloads", "--sources", "/data/src")
        self.assertEqual(code, 0)
        self.assertEqual(len(out["downloads"]), 4)

    def test_bundle_requires_subcommand(self):
        code, out = self.run_cli("bundle")
        self.assertEqual(code, 2)
        self.assertEqual(out["error"]["code"], "usage")

    def test_reference_error_is_structured(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out = self.run_cli("bundle", "reference", "--sources", tmp, "--out", tmp,
                                     "--conversion-python", "/conv/bin/python")
        self.assertEqual(code, 1)
        self.assertEqual(out["error"]["code"], "bundle_exists")


if __name__ == "__main__":
    unittest.main()
