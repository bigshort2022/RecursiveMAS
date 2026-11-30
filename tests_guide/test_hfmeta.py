import hashlib
import tempfile
import unittest
from pathlib import Path

from mas_guide import hfmeta
from mas_guide.variants.sequential_light import PinnedRepo

PINNED = PinnedRepo("org/model", "a" * 40)


def blob_sha1(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class HfMetaCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "snapshot"
        self.dir.mkdir()

    def put(self, name, data, lfs, commit=PINNED.revision, etag=None):
        """A file and the metadata `hf download --local-dir` writes for it."""
        (self.dir / name).write_bytes(data)
        if etag is None:
            etag = hashlib.sha256(data).hexdigest() if lfs else blob_sha1(data)
        meta = self.dir / hfmeta.METADATA_DIR / f"{name}.metadata"
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(f"{commit}\n\"{etag}\"\n1795987724.04\n")
        return etag

    def check(self, name):
        return hfmeta.check_file(self.dir, name, PINNED, f"snap/{name}")


class CheckFileTest(HfMetaCase):
    def test_lfs_and_git_files_at_the_pinned_commit(self):
        lfs = self.put("model.safetensors", b"weights", lfs=True)
        git = self.put("config.json", b"{}", lfs=False)
        self.assertEqual(self.check("model.safetensors"), (lfs, None))
        self.assertEqual(self.check("config.json"), (git, None))

    def test_commit_mismatch(self):
        self.put("config.json", b"{}", lfs=False, commit="b" * 40)
        etag, problem = self.check("config.json")
        self.assertIsNone(etag)
        self.assertIn("snap/config.json was downloaded at revision " + "b" * 40, problem)
        self.assertIn(f"pinned {PINNED.revision} of org/model", problem)

    def test_lfs_sha256_mismatch(self):
        self.put("model.safetensors", b"weights", lfs=True)
        (self.dir / "model.safetensors").write_bytes(b"other weights")
        self.assertIn("snap/model.safetensors sha256 differs", self.check("model.safetensors")[1])

    def test_git_blob_mismatch(self):
        self.put("config.json", b"{}", lfs=False)
        (self.dir / "config.json").write_bytes(b'{"x": 1}')
        self.assertIn("snap/config.json git blob sha1 differs", self.check("config.json")[1])

    def test_missing_file_metadata_and_bad_etag(self):
        self.assertEqual(self.check("absent.json"), (None, "snap/absent.json is missing"))
        (self.dir / "loose.json").write_bytes(b"{}")
        self.assertIn("has no hf download metadata", self.check("loose.json")[1])
        self.put("odd.json", b"{}", lfs=False, etag="W/not-a-hash")
        self.assertIn("unrecognised etag", self.check("odd.json")[1])


class CheckSnapshotTest(HfMetaCase):
    def test_complete_snapshot(self):
        etags = {name: self.put(name, name.encode(), lfs=name.endswith(".safetensors"))
                 for name in ("config.json", "model.safetensors")}
        self.assertEqual(
            hfmeta.check_snapshot(self.dir, ("config.json", "model.safetensors"), PINNED, "s"),
            ([], etags),
        )

    def test_missing_required_file_and_extra_unpinned_file(self):
        self.put("config.json", b"{}", lfs=False)
        (self.dir / "extra.safetensors").write_bytes(b"unpinned")
        problems, verified = hfmeta.check_snapshot(
            self.dir, ("config.json", "model.safetensors"), PINNED, "s")
        self.assertEqual(set(verified), {"config.json"})
        self.assertEqual(sorted(problems), [
            "s/extra.safetensors has no hf download metadata "
            f"({self.dir / hfmeta.METADATA_DIR / 'extra.safetensors.metadata'})",
            "s/model.safetensors is missing",
        ])

    def test_missing_snapshot_dir(self):
        self.assertEqual(
            hfmeta.check_snapshot(self.dir / "nope", ("config.json",), PINNED, "s"),
            (["s is missing"], {}),
        )


if __name__ == "__main__":
    unittest.main()
