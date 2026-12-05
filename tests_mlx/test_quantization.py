import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from recursive_mas.contracts import Budget, Cancelled, Limits
from recursive_mlx.admission import CapacityError, accelerator_lease
from recursive_mlx.bundle import sha256
from recursive_mlx.resources import admit


@contextmanager
def admitted_cpu():
    with accelerator_lease():
        admit(256 * 1024**2, 4 * 1024**3)
        with mx.stream(mx.cpu):
            yield


def make_base(directory, *, tied, width=64, sharded=False, duplicate_head=None,
              rope_parameters={"rope_type": "default", "rope_theta": 23456.0}):
    from mlx_lm.models.qwen3 import Model, ModelArgs
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    directory.mkdir()
    config = {
        "model_type": "qwen3",
        "hidden_size": width,
        "num_hidden_layers": 1,
        "intermediate_size": 80,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": width // 2,
        "rms_norm_eps": 1e-6,
        "vocab_size": 32,
        "max_position_embeddings": 128,
        "tie_word_embeddings": tied,
        "rope_parameters": rope_parameters,
    }
    if rope_parameters is None:
        config["rope_theta"] = 23456.0
    model = Model(ModelArgs.from_dict({**config, "rope_theta": 23456.0}))
    weights = dict(tree_flatten(model.parameters()))
    if duplicate_head is not None:
        embedding = weights["model.embed_tokens.weight"]
        weights["lm_head.weight"] = embedding if duplicate_head == "exact" else embedding + 1
    if sharded:
        index = {}
        keys = sorted(weights)
        for i in (0, 1):
            name = f"model-{i + 1:05}-of-00002.safetensors"
            shard = {key: weights[key] for key in keys[i::2]}
            mx.save_safetensors(str(directory / name), shard)
            index.update(dict.fromkeys(shard, name))
        (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    else:
        mx.save_safetensors(str(directory / "model.safetensors"), weights)
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "generation_config.json").write_text('{"eos_token_id": 1}')
    raw = Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1, "hello": 2}, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", eos_token="[EOS]")
    tokenizer.chat_template = ("{% for message in messages %}{{ message['content'] }}{% endfor %}"
                               "{% if add_generation_prompt %} hello{% endif %}")
    tokenizer.save_pretrained(directory)


def convert(source, output, *, bits=4, budget=None, emit=lambda event: None):
    from recursive_mlx.quantization import convert_base

    return convert_base(source, output, bits=bits, budget=budget or Budget(Limits()), emit=emit)


class QuantizationTests(unittest.TestCase):
    def test_null_rope_parameters_keep_the_effective_config_comparable(self):
        from recursive_mlx.backend import load_backend
        from recursive_mlx.benchmark.protocol import _check_conversion

        def files(folder):
            return {p.name: sha256(p) for p in folder.iterdir()}

        def role(model):
            return {"model": model, "revision": "r", "hidden_size": 64}

        with tempfile.TemporaryDirectory() as d, admitted_cpu():
            root = Path(d)
            source, output = root / "float", root / "affine"
            # Transformers writes an explicit null when a model has no RoPE parameter block.
            make_base(source, tied=True, rope_parameters=None)
            convert(source, output, bits=4)
            _check_conversion((files(source), files(output)), role("float"), role("affine"), (root, root))
            self.assertEqual(load_backend(output).model.args.rope_theta, 23456.0)
            changed = json.loads((output / "config.json").read_text())
            changed["rope_theta"] = 10000.0
            (output / "config.json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "changed effective config"):
                _check_conversion((files(source), files(output)), role("float"), role("affine"), (root, root))

    def test_reload_tied_affine4_and_untied_affine8_with_actual_coverage(self):
        from mlx_lm.utils import load_model

        from recursive_mlx.backend import load_backend

        with tempfile.TemporaryDirectory() as d, admitted_cpu():
            root = Path(d)
            for bits, tied in ((4, True), (8, False)):
                with self.subTest(bits=bits, tied=tied):
                    source, output = root / f"float-{bits}", root / f"affine-{bits}"
                    make_base(source, tied=tied, sharded=not tied,
                              duplicate_head="exact" if tied else None)
                    before = {p.name: sha256(p) for p in source.iterdir()}
                    record = convert(source, output, bits=bits)
                    self.assertEqual(json.loads((output / "conversion.json").read_text()), record)
                    self.assertEqual(record["source_files"], before)
                    self.assertEqual({p.name: sha256(p) for p in source.iterdir()}, before)
                    self.assertEqual(record["files"], {
                        p.name: sha256(p) for p in output.iterdir() if p.name != "conversion.json"
                    })
                    self.assertEqual(record["quantization"], {"mode": "affine", "bits": bits, "group_size": 64})
                    loaded = load_backend(output)
                    embedding = loaded.model.model.embed_tokens
                    self.assertIsInstance(embedding, nn.QuantizedEmbedding)
                    self.assertEqual(embedding.weight.dtype, mx.uint32)
                    self.assertEqual((embedding.mode, embedding.bits, embedding.group_size), ("affine", bits, 64))
                    self.assertEqual(embedding.weight.shape, (32, 64 * bits // 32))
                    self.assertEqual(loaded.width, 64)
                    self.assertEqual(loaded.model.args.rope_theta, 23456.0)
                    self.assertEqual(loaded.model.args.tie_word_embeddings, tied)
                    if tied:
                        pinned, _ = load_model(output, lazy=True)
                        self.assertEqual(pinned.args.rope_theta, 23456.0)
                    self.assertEqual(record["tie_word_embeddings"], tied)
                    if tied:
                        self.assertNotIn("lm_head", record["modules"])
                    else:
                        self.assertIsInstance(loaded.model.lm_head, nn.QuantizedLinear)
                    row = record["modules"]["model.embed_tokens"]
                    self.assertEqual(row["logical_shape"], [32, 64])
                    self.assertEqual(row["stored_shape"], list(embedding.weight.shape))
                    self.assertEqual(row["stored_bytes"], sum(v.nbytes for v in embedding.parameters().values()))
                    down = record["modules"]["model.layers.0.mlp.down_proj"]
                    self.assertEqual(down["logical_shape"], [64, 80])
                    self.assertEqual(down["stored_shape"], [64, 80])
                    self.assertEqual(down["exclusion"], "non_group_divisible")
                    self.assertIsInstance(loaded.model.model.layers[0].mlp.down_proj, nn.Linear)
                    # Independent oracle: every stored affine group reproduces its float source
                    # group within one quantization step of that group's own range.
                    float_weights = {}
                    for shard in source.glob("*.safetensors"):
                        float_weights.update(mx.load(str(shard)))
                    packed = [(name, module) for name, module in loaded.model.named_modules()
                              if isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding))]
                    self.assertTrue(packed)
                    for name, module in packed:
                        original = float_weights[f"{name}.weight"]
                        restored = mx.dequantize(module.weight, module.scales, module.biases,
                                                 group_size=64, bits=bits)
                        groups = original.reshape(-1, 64)
                        step = (groups.max(axis=1, keepdims=True) - groups.min(axis=1, keepdims=True)) / (2**bits - 1)
                        error = mx.abs(restored.reshape(-1, 64) - groups)
                        self.assertTrue(mx.all(error <= step + 1e-6).item(), name)
                    self.assertEqual(record["coverage"]["stored_bytes"], sum(
                        v.nbytes for _, v in tree_flatten(loaded.model.parameters())
                    ))
                    self.assertGreater(record["coverage"]["effective_bits_per_weight"], bits)
                    self.assertEqual(loaded.tokenizer.encode("hello"), [2])
                    self.assertEqual(set(loaded.tokenizer.eos_token_ids), {1})
                    messages = [{"role": "user", "content": "hello"}]
                    self.assertEqual(loaded.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    ), "hello hello")
                    states = loaded.hidden(loaded.embed([2, 1]))
                    logits = loaded.logits(states)
                    self.assertEqual(logits.shape, (1, 2, 32))
                    self.assertTrue(mx.all(mx.isfinite(logits)).item())
                    self.assertTrue(mx.allclose(logits, loaded.model(mx.array([[2, 1]]))).item())

    def test_rejects_overlap_existing_destination_and_wrong_bits(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "source"
            source.mkdir()
            alias = root / "source-alias"
            alias.symlink_to(source, target_is_directory=True)
            nested = [root, source, source / "child", alias / "child"]
            if (root / "SOURCE").is_dir():
                nested.append(root / "SOURCE" / "child")
            for dest in nested:
                with self.subTest(dest=dest), self.assertRaisesRegex(ValueError, "overlap"):
                    convert(source, dest)
            existing = root / "occupied"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                convert(source, existing)
            with self.assertRaisesRegex(ValueError, "bits"):
                convert(source, root / "wrong", bits=2)
            self.assertEqual(list(existing.iterdir()), [])
            self.assertFalse((source / "child").exists())

    def test_rejects_executable_and_mixed_model_payloads(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source, output = root / "source", root / "output"
            source.mkdir()
            config = source / "config.json"
            original = '{"model_type":"qwen3"}'
            executable = root / "must-not-execute.py"
            marker = root / "executed"
            executable.write_text(f"open({str(marker)!r}, 'w').close()\n")
            for extra, pattern in (({"model_file": str(executable)}, "model_file"),
                                   ({"auto_map": {}}, "auto_map"),
                                   ({"quantization_config": {"bits": 8}}, "float")):
                with self.subTest(extra=extra):
                    config.write_text(json.dumps({**json.loads(original), **extra}))
                    with self.assertRaisesRegex(ValueError, pattern):
                        convert(source, output)
                    self.assertFalse(output.exists())
            config.write_text(original)
            self.assertFalse(marker.exists())
            for name in ("pytorch_model.bin", "adapter.safetensors", "custom_model.py", "nested"):
                with self.subTest(name=name):
                    unexpected = source / name
                    if name == "nested":
                        unexpected.mkdir()
                    else:
                        unexpected.write_text("not a declared model payload")
                    try:
                        with self.assertRaisesRegex(ValueError, "payload"):
                            convert(source, output)
                    finally:
                        unexpected.rmdir() if unexpected.is_dir() else unexpected.unlink()
                    self.assertFalse(output.exists())
            (source / "vocab.json").symlink_to(executable)
            with self.assertRaisesRegex(ValueError, "payload"):
                convert(source, output)
            self.assertFalse(output.exists())

    def test_publication_leaves_no_manifest_on_cancel_mutation_or_race(self):
        with tempfile.TemporaryDirectory() as d, admitted_cpu():
            root = Path(d)
            source, output = root / "source", root / "output"
            make_base(source, tied=True)
            cancelled = False

            def cancel_after_reload(event):
                nonlocal cancelled
                if event.get("phase") == "reloaded":
                    self.assertFalse(output.exists())
                    cancelled = True

            with self.assertRaises(Cancelled):
                convert(source, output, budget=Budget(Limits(), cancelled=lambda: cancelled),
                        emit=cancel_after_reload)
            self.assertEqual({p.name for p in root.iterdir()}, {"source"})

            def mutate_before_publish(event):
                if event.get("phase") == "reloaded":
                    (source / "generation_config.json").write_text('{"eos_token_id": 2}')

            with self.assertRaisesRegex(ValueError, "source changed"):
                convert(source, output, emit=mutate_before_publish)
            self.assertEqual({p.name for p in root.iterdir()}, {"source"})

            def reserve_before_publish(event):
                if event.get("phase") == "reloaded":
                    output.mkdir()
                    (output / "owned").write_text("don't replace")

            with self.assertRaises(FileExistsError):
                convert(source, output, emit=reserve_before_publish)
            self.assertEqual([p.name for p in output.iterdir()], ["owned"])
            self.assertEqual((output / "owned").read_text(), "don't replace")

    def test_unsupported_embedding_width_cannot_publish_quantized_base(self):
        with tempfile.TemporaryDirectory() as d, admitted_cpu():
            root = Path(d)
            source, output = root / "source", root / "output"
            make_base(source, tied=True, width=48)
            with self.assertRaisesRegex(ValueError, "embedding.*group"):
                convert(source, output)
            self.assertFalse(output.exists())

    def test_malformed_untied_head_cannot_publish(self):
        with tempfile.TemporaryDirectory() as d, admitted_cpu():
            root = Path(d)
            source, output = root / "source", root / "output"
            make_base(source, tied=False)
            weight_file = source / "model.safetensors"
            weights = mx.load(str(weight_file))
            weights.pop("lm_head.weight")
            weights = {name: value + 0 for name, value in weights.items()}
            mx.eval(weights)
            mx.save_safetensors(str(weight_file), weights)
            with self.assertRaisesRegex(ValueError, "lm_head"):
                convert(source, output)
            self.assertFalse(output.exists())

    def test_conflicting_tied_head_and_wrong_shard_index_are_rejected(self):
        with tempfile.TemporaryDirectory() as d, admitted_cpu():
            root = Path(d)
            source, output = root / "conflict", root / "output"
            make_base(source, tied=True, duplicate_head="conflicting")
            with self.assertRaisesRegex(ValueError, "tied lm_head disagrees"):
                convert(source, output)
            source = root / "indexed"
            make_base(source, tied=False, sharded=True)
            index = source / "model.safetensors.index.json"
            index.write_text('{"weight_map":{"lm_head.weight":"../wrong.safetensors"}}')
            with self.assertRaisesRegex(ValueError, "index does not match"):
                convert(source, output)
            self.assertFalse(output.exists())

    def test_declared_budget_cannot_admit_weights_larger_than_itself(self):
        with tempfile.TemporaryDirectory() as d, admitted_cpu():
            root = Path(d)
            source, output = root / "source", root / "output"
            make_base(source, tied=True)
            budget = Budget(Limits())
            budget.memory_budget_bytes = 1
            with self.assertRaisesRegex(CapacityError, "source weights.*memory budget"):
                convert(source, output, budget=budget)
            self.assertFalse(output.exists())
