import contextlib
import io
import json
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mas_guide.devtools import backbone_identity
from mas_guide.variants import sequential_light

TOOL = Path(backbone_identity.__file__)

F32 = {"dtype": "F32", "shape": [2], "data": struct.pack("<2f", 1.0, 2.0)}


def write_safetensors(path, tensors, metadata=None):
    header, blob, offset = {}, b"", 0
    if metadata is not None:
        header["__metadata__"] = metadata
    for name, t in tensors.items():
        header[name] = {
            "dtype": t["dtype"],
            "shape": t["shape"],
            "data_offsets": [offset, offset + len(t["data"])],
        }
        blob += t["data"]
        offset += len(t["data"])
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + blob)


def tensors(**overrides):
    base = {
        "a.weight": dict(F32),
        "b.weight": {"dtype": "BF16", "shape": [3], "data": b"\x01\x02\x03\x04\x05\x06"},
    }
    base.update(overrides)
    return base


class BackboneIdentityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ref = self.root / "ref"
        self.base = self.root / "base"
        self.ref.mkdir()
        self.base.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def run_tool(self, *extra):
        argv = ["--role", "planner", "--reference", str(self.ref), "--base", str(self.base), *extra]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = backbone_identity.main(argv)
        return code, json.loads(out.getvalue())

    def test_identical_single_files(self):
        write_safetensors(self.ref / "model.safetensors", tensors(), metadata={"format": "pt"})
        write_safetensors(self.base / "model.safetensors", tensors())
        code, out = self.run_tool(
            "--reference-repo", "R", "--reference-revision", "a" * 40,
            "--base-repo", "B", "--base-revision", "b" * 40,
        )
        self.assertEqual(code, 0)
        self.assertEqual(out["status"], "identical")
        self.assertEqual(out["role"], "planner")
        self.assertEqual(out["reference_repo"], "R")
        self.assertEqual(out["base_revision"], "b" * 40)
        self.assertEqual(out["tensor_count"], 2)
        self.assertEqual(out["differing"], [])
        self.assertEqual(out["only_in_reference"], [])
        self.assertEqual(out["only_in_base"], [])
        self.assertIn("compared_at", out)

    def test_flipped_byte(self):
        write_safetensors(self.ref / "model.safetensors", tensors())
        flipped = dict(F32, data=struct.pack("<2f", 1.0, 3.0))
        write_safetensors(self.base / "model.safetensors", tensors(**{"a.weight": flipped}))
        code, out = self.run_tool()
        self.assertEqual(code, 0)
        self.assertEqual(out["status"], "different")
        self.assertEqual(out["differing"], [{"name": "a.weight", "reason": "bytes"}])

    def test_dtype_mismatch(self):
        write_safetensors(self.ref / "model.safetensors", tensors())
        write_safetensors(
            self.base / "model.safetensors",
            tensors(**{"a.weight": dict(F32, dtype="I32")}),
        )
        _, out = self.run_tool()
        self.assertEqual(out["differing"], [{"name": "a.weight", "reason": "dtype"}])

    def test_shape_mismatch(self):
        write_safetensors(self.ref / "model.safetensors", tensors())
        write_safetensors(
            self.base / "model.safetensors",
            tensors(**{"a.weight": dict(F32, shape=[1, 2])}),
        )
        _, out = self.run_tool()
        self.assertEqual(out["differing"], [{"name": "a.weight", "reason": "shape"}])

    def test_extra_tensor_only_in_reference(self):
        write_safetensors(self.ref / "model.safetensors", tensors(**{"lm_head.weight": dict(F32)}))
        write_safetensors(self.base / "model.safetensors", tensors())
        _, out = self.run_tool()
        self.assertEqual(out["status"], "different")
        self.assertEqual(out["only_in_reference"], ["lm_head.weight"])
        self.assertEqual(out["only_in_base"], [])
        self.assertEqual(out["differing"], [])

    def write_sharded_base(self, weight_map=None, shards=None, index=None):
        full = tensors()
        shards = shards or {
            "model-00001-of-00002.safetensors": {"a.weight": full["a.weight"]},
            "model-00002-of-00002.safetensors": {"b.weight": full["b.weight"]},
        }
        for name, content in shards.items():
            write_safetensors(self.base / name, content)
        if index is None:
            index = {
                "metadata": {"total_size": 14},
                "weight_map": weight_map or {
                    "a.weight": "model-00001-of-00002.safetensors",
                    "b.weight": "model-00002-of-00002.safetensors",
                },
            }
        (self.base / "model.safetensors.index.json").write_text(json.dumps(index))

    def flip_byte(self, path, name, position):
        raw = bytearray(path.read_bytes())
        (n,) = struct.unpack("<Q", raw[:8])
        start, end = json.loads(raw[8 : 8 + n])[name]["data_offsets"]
        raw[8 + n + (start if position == "first" else end - 1)] ^= 0xFF
        path.write_bytes(bytes(raw))

    def assert_cli_error(self):
        proc = subprocess.run(
            [sys.executable, str(TOOL), "--role", "planner",
             "--reference", str(self.ref), "--base", str(self.base)],
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertEqual(proc.stderr, "")
        err = json.loads(proc.stdout)["error"]
        self.assertTrue(err["code"])
        self.assertTrue(err["message"])
        return err

    def test_sharded_base_matches_single_reference(self):
        write_safetensors(self.ref / "model.safetensors", tensors())
        self.write_sharded_base()
        code, out = self.run_tool()
        self.assertEqual(code, 0)
        self.assertEqual(out["status"], "identical")
        self.assertEqual(out["tensor_count"], 2)

    def test_flip_last_byte_of_last_tensor(self):
        write_safetensors(self.ref / "model.safetensors", tensors())
        write_safetensors(self.base / "model.safetensors", tensors())
        self.flip_byte(self.base / "model.safetensors", "b.weight", "last")
        calls = []
        real = backbone_identity.tensor_sha256

        def counting(*args, **kwargs):
            calls.append(args[0])
            return real(*args, **kwargs)

        with mock.patch.object(backbone_identity, "tensor_sha256", counting):
            code, out = self.run_tool()
        self.assertEqual(code, 0)
        self.assertEqual(out["status"], "different")
        self.assertEqual(out["differing"], [{"name": "b.weight", "reason": "bytes"}])
        # Every common tensor is hashed once on each side.
        self.assertEqual(out["tensor_count"], 2)
        self.assertEqual(len(calls), 2 * out["tensor_count"])

    def test_flip_first_byte_of_first_tensor(self):
        write_safetensors(self.ref / "model.safetensors", tensors())
        write_safetensors(self.base / "model.safetensors", tensors())
        self.flip_byte(self.base / "model.safetensors", "a.weight", "first")
        _, out = self.run_tool()
        self.assertEqual(out["differing"], [{"name": "a.weight", "reason": "bytes"}])

    def test_shape_not_a_list_is_json_error(self):
        write_safetensors(self.ref / "model.safetensors", tensors(**{"a.weight": dict(F32, shape=5)}))
        write_safetensors(self.base / "model.safetensors", tensors())
        self.assert_cli_error()

    def test_negative_shape_is_json_error(self):
        write_safetensors(self.ref / "model.safetensors", tensors(**{"a.weight": dict(F32, shape=[-2])}))
        write_safetensors(self.base / "model.safetensors", tensors())
        self.assert_cli_error()

    def test_non_string_weight_map_value_is_json_error(self):
        write_safetensors(self.ref / "model.safetensors", tensors())
        self.write_sharded_base(weight_map={"a.weight": 1, "b.weight": "model-00002-of-00002.safetensors"})
        self.assert_cli_error()

    def test_list_top_level_index_is_json_error(self):
        write_safetensors(self.ref / "model.safetensors", tensors())
        self.write_sharded_base(index=[])
        self.assert_cli_error()

    def test_shard_tensor_missing_from_weight_map_is_error(self):
        write_safetensors(self.ref / "model.safetensors", tensors())
        full = tensors()
        self.write_sharded_base(shards={
            "model-00001-of-00002.safetensors": {"a.weight": full["a.weight"], "c.weight": dict(F32)},
            "model-00002-of-00002.safetensors": {"b.weight": full["b.weight"]},
        })
        self.assert_cli_error()

    def test_weight_map_name_missing_from_shard_is_error(self):
        write_safetensors(self.ref / "model.safetensors", tensors())
        self.write_sharded_base(weight_map={
            "a.weight": "model-00001-of-00002.safetensors",
            "b.weight": "model-00002-of-00002.safetensors",
            "c.weight": "model-00002-of-00002.safetensors",
        })
        self.assert_cli_error()

    def test_shard_path_outside_directory_is_error(self):
        write_safetensors(self.ref / "model.safetensors", tensors())
        write_safetensors(self.root / "x", {"b.weight": tensors()["b.weight"]})
        self.write_sharded_base(weight_map={
            "a.weight": "model-00001-of-00002.safetensors",
            "b.weight": "../x",
        })
        self.assert_cli_error()

    def test_data_offsets_past_end_of_file_is_error(self):
        write_safetensors(self.ref / "model.safetensors", tensors())
        write_safetensors(self.base / "model.safetensors", tensors())
        path = self.base / "model.safetensors"
        path.write_bytes(path.read_bytes()[:-1])
        self.assert_cli_error()

    def test_zero_tensor_models_are_error(self):
        write_safetensors(self.ref / "model.safetensors", {}, metadata={"format": "pt"})
        write_safetensors(self.base / "model.safetensors", {})
        self.assert_cli_error()

    def test_corrupt_header_exits_1_with_json_error(self):
        (self.ref / "model.safetensors").write_bytes(struct.pack("<Q", 10) + b"{not json}")
        write_safetensors(self.base / "model.safetensors", tensors())
        proc = subprocess.run(
            [sys.executable, str(TOOL), "--role", "planner",
             "--reference", str(self.ref), "--base", str(self.base)],
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 1)
        err = json.loads(proc.stdout)["error"]
        self.assertIn("code", err)
        self.assertIn("message", err)

    def test_missing_args_is_usage_error(self):
        proc = subprocess.run(
            [sys.executable, str(TOOL), "--role", "planner"], capture_output=True, text=True
        )
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(json.loads(proc.stdout)["error"]["code"], "usage")


class SequentialLightDataTest(unittest.TestCase):
    def test_roles_have_pinned_revisions(self):
        sha = re.compile(r"^[0-9a-f]{40}$")
        self.assertEqual(sequential_light.ROLES, ("planner", "critic", "solver"))
        for name in sequential_light.ROLES:
            role = sequential_light.ROLE_SPECS[name]
            self.assertRegex(role.base.revision, sha)
            self.assertRegex(role.reference.revision, sha)
        self.assertRegex(sequential_light.OUTER_LINKS.repo.revision, sha)

    def test_script_role_names_critic_refiner(self):
        self.assertEqual(sequential_light.SCRIPT_ROLE["critic"], "refiner")

    def test_outer_link_mapping(self):
        self.assertEqual(
            dict(sequential_light.OUTER_LINKS.files),
            {
                "Planner-Critic-Outerlink(math).pt": "outer_12",
                "Critic-Solver-Outerlink(math).pt": "outer_23",
                "Solver-Planner-Outerlink(math).pt": "outer_31",
            },
        )
        self.assertEqual(len(sequential_light.OUTER_LINKS.files), 3)

    def test_role_tables_are_read_only(self):
        with self.assertRaises(TypeError):
            sequential_light.SCRIPT_ROLE["critic"] = "critic"
        with self.assertRaises(TypeError):
            sequential_light.ROLE_SPECS["planner"] = None

    def test_role_specs_agree_with_evidence(self):
        evidence_path = Path(__file__).resolve().parent.parent / "docs/evidence/backbone-identity.json"
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        self.assertEqual(evidence["variant"], "sequential_light")
        self.assertEqual(set(evidence["roles"]), set(sequential_light.ROLE_SPECS))
        for name, spec in sequential_light.ROLE_SPECS.items():
            with self.subTest(role=name):
                record = evidence["roles"][name]
                status = record["status"]
                self.assertEqual(spec.backbone_identity, status)
                expected_backbone = {
                    "identical": spec.base,
                    "different": spec.reference,
                    "blocked": None,
                }[status]
                self.assertEqual(spec.training_backbone, expected_backbone)
                for key, value in (
                    ("reference_repo", spec.reference.repo),
                    ("reference_revision", spec.reference.revision),
                    ("base_repo", spec.base.repo),
                    ("base_revision", spec.base.revision),
                ):
                    if key in record:
                        self.assertEqual(record[key], value, key)


if __name__ == "__main__":
    unittest.main()
