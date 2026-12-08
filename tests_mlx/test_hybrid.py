import importlib.util
import unittest

import mlx.core as mx

from recursive_mas.contracts import Budget, Limits
from recursive_mlx.backend import tiny_backend


def setUpModule():
    # These exactness checks hold only under the runtime's FP32 contract (worker.py and
    # runner.py require MLX_ENABLE_TF32=0). MLX latches TF32 per process at the first
    # matmul and defaults it on, so probe the effective GEMM precision on the default
    # device: 1 + 2**-12 is exact in FP32 but rounds to 1.0 with TF32's 10-bit mantissa.
    value = 1 + 2**-12
    if not mx.all(mx.full((16, 16), value) @ mx.eye(16) == value).item():
        raise RuntimeError("FP32 matmul runs at TF32 precision; start Python with MLX_ENABLE_TF32=0")


class HybridTests(unittest.TestCase):
    def test_sliding_and_recurrent_positions_match_fresh_history(self):
        for family in ('gemma3_text', 'qwen3_5', 'mistral'):
            with self.subTest(family=family):
                mx.random.seed(13)
                model = tiny_backend(family, 16)
                prefix = model.embed([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
                eager = model.hidden(prefix)[:, -1:]
                cache = model.new_cache()
                budget = Budget(Limits(max_context=64))
                actual = model.prefill_embeddings(prefix, cache=cache, chunk_size=3, budget=budget)
                self.assertTrue(mx.allclose(eager, actual, atol=1e-5, rtol=1e-4).item())
                for token in (11, 12, 13, 14):
                    item = model.embed([token])
                    actual = model.append_embeddings(item, cache=cache, expected_offset=token - 1, budget=budget)
                    prefix = mx.concatenate((prefix, item), axis=1)
                    eager = model.hidden(prefix)[:, -1:]
                    self.assertTrue(mx.allclose(eager, actual, atol=1e-5, rtol=1e-4).item())
                self.assertEqual(cache.offset, 14)
                self.assertGreater(cache.nbytes, 0)
                with self.assertRaisesRegex(ValueError, 'full-history'):
                    model.new_cache(kv_bits=4)

    def test_frozen_hybrid_models_preserve_continuous_input_gradients(self):
        for family in ('gemma3_text', 'qwen3_5', 'mistral'):
            with self.subTest(family=family):
                model = tiny_backend(family, 16)
                model.enable_input_gradients()
                value = model.embed([1, 2, 3, 4, 5])
                grads = mx.grad(lambda x: mx.sum(model.logits(model.hidden(x))[:, -1, :3]))(value)
                self.assertTrue(mx.all(mx.isfinite(grads)).item())
                self.assertGreater(mx.sum(mx.abs(grads[:, :1])).item(), 0)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "same-weight Gemma oracle requires the pinned Torch reference environment")
class GemmaReferenceScalingTests(unittest.TestCase):
    """Oracle: Transformers Gemma3 scales token embeddings only; inputs_embeds (latents) pass unscaled."""

    def test_text_and_latent_inputs_match_same_weight_transformers(self):
        import numpy as np
        import torch
        from mlx.utils import tree_flatten
        from transformers import Gemma3ForCausalLM, Gemma3TextConfig

        mx.random.seed(21)
        native = tiny_backend("gemma3_text", 16)
        config = Gemma3TextConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1, head_dim=8, rms_norm_eps=1e-6, sliding_window=8, query_pre_attn_scalar=8,
            layer_types=["sliding_attention", "full_attention"], max_position_embeddings=128,
            rope_parameters={"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                             "full_attention": {"rope_type": "default", "rope_theta": 10000.0}},
            tie_word_embeddings=True, attn_implementation="eager",
        )
        reference = Gemma3ForCausalLM(config).eval()
        decoder = {name: value for name, value in tree_flatten(native.model.parameters()) if name.startswith("model.")}
        targets = dict(reference.named_parameters())
        self.assertEqual(set(decoder), set(targets))
        with torch.no_grad():
            for name, value in decoder.items():
                targets[name].copy_(torch.from_numpy(np.array(value)))

        tokens = [1, 2, 3, 4]
        latents = np.random.default_rng(5).normal(0, 1.5, (1, 2, 16)).astype(np.float32)
        with torch.no_grad():
            text = reference.get_input_embeddings()(torch.tensor([tokens]))
            expected = reference.model(inputs_embeds=torch.cat((text, torch.from_numpy(latents)), dim=1)
                                       ).last_hidden_state.numpy()
        np.testing.assert_allclose(np.array(native.embed(tokens)), text.numpy(), rtol=1e-6, atol=1e-6)
        embeds = mx.concatenate((native.embed(tokens), mx.array(latents)), axis=1)
        np.testing.assert_allclose(np.array(native.hidden(embeds)), expected, rtol=1e-4, atol=1e-4)

        cache = native.new_cache()
        budget = Budget(Limits(max_context=64))
        native.prefill_embeddings(embeds[:, :5], cache=cache, chunk_size=2, budget=budget)
        last = native.append_embeddings(embeds[:, 5:], cache=cache, expected_offset=5, budget=budget)
        np.testing.assert_allclose(np.array(last), expected[:, -1:], rtol=1e-4, atol=1e-4)


class GemmaRopeLayoutTests(unittest.TestCase):
    """Oracle: the per-layer Gemma3 RoPE layout written by the pinned Transformers 5.16.1."""

    def test_per_layer_gemma_rope_maps_to_the_fields_mlx_lm_reads(self):
        from recursive_mlx.backend import legacy_rope

        pinned = {"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                  "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1000000.0},
                  "rope_type": "default", "rope_theta": None}
        expected = {"rope_theta": 1000000.0, "rope_scaling": {"rope_type": "linear", "factor": 8.0},
                    "rope_local_base_freq": 10000.0}
        for family in ("gemma3", "gemma3_text"):
            with self.subTest(family=family):
                self.assertEqual(legacy_rope(pinned, family), expected)
                self.assertEqual(legacy_rope({k: pinned[k] for k in ("sliding_attention", "full_attention")}, family),
                                 expected)
        self.assertEqual(legacy_rope({"rope_type": "default", "rope_theta": 5e5}, "qwen3"),
                         {"rope_theta": 5e5, "rope_scaling": None})
        for broken in ({**pinned, "sliding_attention": {"rope_type": "linear", "factor": 2.0, "rope_theta": 1e4}},
                       {**pinned, "rope_theta": 5.0}, {**pinned, "partial_rotary_factor": 0.5},
                       {"rope_type": "default", "rope_theta": None}, ["rope"]):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                legacy_rope(broken, "gemma3")
        with self.assertRaises(ValueError):
            legacy_rope(pinned, "qwen3")


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "same-weight Gemma oracle requires the pinned Torch reference environment")
class GemmaScaledRopeTests(unittest.TestCase):
    def test_scaled_rope_from_text_and_wrapper_configs_matches_same_weight_transformers(self):
        import json
        import tempfile
        from pathlib import Path

        import numpy as np
        import torch
        from safetensors.torch import save_file
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import Gemma3ForCausalLM, Gemma3TextConfig, PreTrainedTokenizerFast

        from recursive_mlx.backend import load_backend

        torch.manual_seed(3)
        config = Gemma3TextConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1, head_dim=8, rms_norm_eps=1e-6, sliding_window=8, query_pre_attn_scalar=8,
            layer_types=["sliding_attention", "full_attention"], max_position_embeddings=128,
            rope_parameters={"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                             "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1000000.0}},
            tie_word_embeddings=True, attn_implementation="eager",
        )
        reference = Gemma3ForCausalLM(config).eval()
        tokens = list(range(1, 13))
        with torch.no_grad():
            expected = reference.model(input_ids=torch.tensor([tokens])).last_hidden_state.numpy()
        weights = {k: v.contiguous() for k, v in reference.state_dict().items() if not k.startswith("lm_head")}
        text = {**config.to_dict(), "model_type": "gemma3_text", "sliding_window_pattern": 2}
        layouts = {"gemma3_text": (text, weights),
                   "gemma3": ({"model_type": "gemma3", "text_config": text, "vocab_size": 32},
                              {f"language_model.{k}": v for k, v in weights.items()})}
        for layout, (saved, tensors) in layouts.items():
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                (root / "config.json").write_text(json.dumps(saved))
                save_file(tensors, str(root / "model.safetensors"))
                raw = Tokenizer(WordLevel({f"t{i}": i for i in range(32)}, unk_token="t0"))
                raw.pre_tokenizer = Whitespace()
                PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="t0", eos_token="t1").save_pretrained(root)
                backend = load_backend(root)
                with mx.stream(mx.cpu):
                    hidden = backend.hidden(backend.embed(tokens))
                np.testing.assert_allclose(np.array(hidden), expected, rtol=1e-4, atol=1e-4)
