import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from recursive_mas.contracts import Budget, Cancelled, Limits
from recursive_mlx.admission import CapacityError
from recursive_mlx.bundle import sha256
from recursive_mlx.training import artifacts

from test_quantization import admitted_cpu, convert, make_base


TARGET = "model.layers.0.self_attn.q_proj"


def make_adapter(base, output, *, role="planner"):
    from recursive_mlx.backend import load_backend

    loaded = load_backend(base)
    loader = artifacts.loader_config(loaded.model, targets=("self_attn.q_proj",), num_layers=1,
                                     rank=2, scale=2.0, dropout=0.4)
    specs = artifacts.expected_tensors(loaded.model, loader)
    weights = {
        key: ((mx.arange(spec["shape"][0] * spec["shape"][1], dtype=mx.float32) % 9 - 4) / 64).reshape(spec["shape"])
        for key, spec in specs.items()
    }
    return artifacts.publish_adapter(output, base=artifacts.base_identity(base), role=role, loader=loader,
                                     receipt={"test_fixture": True}, weights=weights, budget=Budget(Limits()))


def fuse(base, adapter, destination, *, bits=None, budget=None, emit=lambda event: None):
    from recursive_mlx.fusion import fuse_base

    return fuse_base(base, adapter, destination, bits=bits, budget=budget or Budget(Limits()), emit=emit)


def inventories(*directories):
    return [{p.name: sha256(p) for p in directory.iterdir()} for directory in directories]


class FusionTests(unittest.TestCase):
    def test_float_merge_matches_effective_weights_and_unfused_logits(self):
        from recursive_mlx.backend import load_backend
        from recursive_mlx.fusion import verify_fused

        with tempfile.TemporaryDirectory() as d, admitted_cpu():
            root = Path(d)
            base, adapter, output = (root / name for name in ("base", "adapter", "float"))
            make_base(base, tied=True, sharded=True)
            proof = make_adapter(base, adapter)
            before = inventories(base, adapter)
            report = fuse(base, adapter, output)
            self.assertEqual(inventories(base, adapter), before)
            self.assertEqual(report["source_files"], before[0])
            self.assertEqual(report["adapter_manifest_sha256"], before[1][artifacts.MANIFEST])
            self.assertEqual(report["adapter_sha256"], proof["adapter_sha256"])
            self.assertEqual(report["role"], "planner")
            self.assertIsNone(report["quantization"])
            self.assertEqual(report["targets"], [TARGET])
            config = json.loads((output / "config.json").read_text())
            self.assertEqual(verify_fused(output, inventories(output)[0], config), report)
            self.assertNotIn("quantization", config)
            self.assertNotIn("quantization_config", config)

            unfused = load_backend(base, adapter_path=adapter, role="planner", adapter_base_sha256=proof["base_sha256"])
            merged = load_backend(output)
            source = dict(unfused.model.named_modules())[TARGET]
            target = dict(merged.model.named_modules())[TARGET]
            self.assertIs(type(target), nn.Linear)
            expected = source.linear.weight + source.scale * (source.lora_a @ source.lora_b).T
            self.assertTrue(mx.allclose(target.weight, expected, rtol=1e-6, atol=1e-7).item())
            self.assertFalse(mx.array_equal(target.weight, source.linear.weight).item())
            ids = mx.array([[2, 1, 2]])
            self.assertTrue(mx.allclose(merged.model(ids), unfused.model(ids), rtol=1e-4, atol=1e-5).item())
            self.assertEqual(merged.tokenizer.encode("hello"), unfused.tokenizer.encode("hello"))
            messages = [{"role": "user", "content": "hello"}]
            self.assertEqual(merged.tokenizer.apply_chat_template(messages, tokenize=False),
                             unfused.tokenizer.apply_chat_template(messages, tokenize=False))
            manifest = output / "fusion.json"
            manifest.write_text(json.dumps({**report, "base_sha256": "0" * 64}))
            with self.assertRaisesRegex(ValueError, "base identity"):
                verify_fused(output, inventories(output)[0], config)
            # A plausible fusion record cannot claim a different inventory at bundle admission.
            report["files"]["config.json"] = "0" * 64
            manifest.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "inventory"):
                verify_fused(output, inventories(output)[0], config)

    def test_packed_source_is_dequantized_before_merge_and_optional_requantization(self):
        from recursive_mlx.backend import load_backend

        with tempfile.TemporaryDirectory() as d, admitted_cpu():
            root = Path(d)
            float_base, base, adapter = (root / name for name in ("source", "packed", "adapter"))
            make_base(float_base, tied=False)
            convert(float_base, base, bits=4)
            proof = make_adapter(base, adapter)
            adapted = load_backend(base, adapter_path=adapter, role="planner", adapter_base_sha256=proof["base_sha256"])
            source = dict(adapted.model.named_modules())[TARGET]
            packed = source.linear
            self.assertIs(type(packed), nn.QuantizedLinear)
            linear = mx.dequantize(packed.weight, packed.scales, packed.biases, group_size=64, bits=4)
            expected = linear + (source.scale * (source.lora_a @ source.lora_b).T).astype(linear.dtype)
            for bits in (None, 4, 8):
                with self.subTest(bits=bits):
                    output = root / f"merged-{bits}"
                    report = fuse(base, adapter, output, bits=bits)
                    self.assertEqual(report["source_quantization"], {"mode": "affine", "bits": 4, "group_size": 64})
                    self.assertEqual(report["source_files"]["conversion.json"], sha256(base / "conversion.json"))
                    merged = load_backend(output)
                    target = dict(merged.model.named_modules())[TARGET]
                    self.assertEqual(set(merged.tokenizer.eos_token_ids), {1})
                    self.assertEqual(merged.model.args.rope_theta, 23456.0)
                    if bits is None:
                        self.assertIs(type(target), nn.Linear)
                        self.assertIs(type(merged.model.model.embed_tokens), nn.Embedding)
                        self.assertTrue(mx.allclose(target.weight, expected, rtol=1e-6, atol=1e-7).item())
                        ids = mx.array([[2, 1, 2]])
                        self.assertTrue(mx.allclose(merged.model(ids), adapted.model(ids), rtol=1e-4, atol=1e-5).item())
                    else:
                        self.assertEqual(report["quantization"], {"bits": bits, "group_size": 64, "mode": "affine"})
                        self.assertIs(type(target), nn.QuantizedLinear)
                        self.assertIs(type(merged.model.lm_head), nn.QuantizedLinear)
                        # Use the pinned merge multiplication order when asserting exact packed codes.
                        effective = linear + ((source.scale * source.lora_b.T) @ source.lora_a.T).astype(linear.dtype)
                        for got, want in zip((target.weight, target.scales, target.biases),
                                             mx.quantize(effective, group_size=64, bits=bits)):
                            self.assertTrue(mx.array_equal(got, want).item())

    def test_requantization_keeps_the_base_declared_float_embedding_and_tied_logits(self):
        from recursive_mlx.backend import load_backend
        from recursive_mlx.quantization import convert_base

        with tempfile.TemporaryDirectory() as d, admitted_cpu():
            root = Path(d)
            float_base, base, adapter = (root / name for name in ("source", "packed", "adapter"))
            make_base(float_base, tied=True)
            convert_base(float_base, base, bits=4, budget=Budget(Limits()), emit=lambda event: None,
                         keep_float=["model.embed_tokens"])
            declared = load_backend(base).model.model.embed_tokens
            self.assertIs(type(declared), nn.Embedding)
            make_adapter(base, adapter)
            for bits in (None, 4):
                with self.subTest(bits=bits):
                    output = root / f"merged-{bits}"
                    report = fuse(base, adapter, output, bits=bits)
                    self.assertEqual(report["float_exceptions"], ["model.embed_tokens"])
                    embedding = load_backend(output).model.model.embed_tokens
                    self.assertIs(type(embedding), nn.Embedding)
                    self.assertTrue(mx.array_equal(embedding.weight, declared.weight).item())
                    if bits is not None:
                        self.assertEqual(report["modules"]["model.embed_tokens"]["exclusion"], "requested_float")
                        self.assertIs(type(dict(load_backend(output).model.named_modules())[TARGET]),
                                      nn.QuantizedLinear)

    def test_rejects_overlap_unverified_adapter_remote_inputs_and_small_budget(self):
        with tempfile.TemporaryDirectory() as d, admitted_cpu():
            root = Path(d)
            base, adapter, output = (root / name for name in ("base", "adapter", "output"))
            make_base(base, tied=True)
            make_adapter(base, adapter)
            alias = root / "alias"
            alias.symlink_to(adapter, target_is_directory=True)
            for dest in (base, adapter, base / "child", alias / "child", root):
                with self.subTest(dest=dest), self.assertRaisesRegex(ValueError, "overlap"):
                    fuse(base, adapter, dest)
            with self.assertRaisesRegex(ValueError, "local"):
                fuse("https://example.invalid/model", adapter, output)
            with self.assertRaisesRegex(ValueError, "bits"):
                fuse(base, adapter, output, bits=True)
            budget = Budget(Limits())
            budget.memory_budget_bytes = (base / "model.safetensors").stat().st_size
            with self.assertRaisesRegex(CapacityError, "footprint"):
                fuse(base, adapter, output, budget=budget)
            metadata = base / "generation_config.json"
            original = metadata.read_text()
            metadata.write_text('{"eos_token_id": 2}')
            with self.assertRaisesRegex(ValueError, "adapter base hash mismatch"):
                fuse(base, adapter, output)
            metadata.write_text(original)
            receipt = adapter / artifacts.RECEIPT
            receipt.write_text("{}")
            with self.assertRaisesRegex(ValueError, "adapter file hash mismatch"):
                fuse(base, adapter, output)
            self.assertFalse(output.exists())
            self.assertFalse((base / "child").exists())
            self.assertFalse((adapter / "child").exists())

    def test_cancellation_mutation_and_destination_race_leave_no_partial_output(self):
        with tempfile.TemporaryDirectory() as d, admitted_cpu():
            root = Path(d)
            base, adapter, output = (root / name for name in ("base", "adapter", "output"))
            make_base(base, tied=True)
            make_adapter(base, adapter)
            cancelled = False

            def cancel(event):
                nonlocal cancelled
                if event["phase"] == "reloaded":
                    self.assertFalse(output.exists())
                    cancelled = True

            with self.assertRaises(Cancelled):
                fuse(base, adapter, output, budget=Budget(Limits(), cancelled=lambda: cancelled), emit=cancel)
            self.assertEqual(set(root.iterdir()), {base, adapter})

            def reserve(event):
                if event["phase"] == "reloaded":
                    output.mkdir()

            with self.assertRaises(FileExistsError):
                fuse(base, adapter, output, emit=reserve)
            self.assertEqual(list(output.iterdir()), [])
            output.rmdir()

            def mutate(event):
                if event["phase"] == "reloaded":
                    (base / "generation_config.json").write_text('{"eos_token_id": 2}')

            with self.assertRaisesRegex(ValueError, "base changed"):
                fuse(base, adapter, output, emit=mutate)
            self.assertEqual(set(root.iterdir()), {base, adapter})
