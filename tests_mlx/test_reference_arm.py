"""Independent Torch benchmark execution on small local, same-weight decoders."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from recursive_mas.contracts import Budget, Limits
from recursive_mlx.bundle import manifest_v2, sha256, validate_bundle

_DATE = "26 Jul 2024"
_QUESTION = "What is 3 + 4?"


def _seal(root, data):
    manifest = root / "bundle.json"
    data["files"] = {p.relative_to(root).as_posix(): sha256(p)
                     for p in root.rglob("*") if p.is_file() and p != manifest}
    manifest.write_text(json.dumps(manifest_v2(data, root)), encoding="utf-8")
    return manifest


def _vocab():
    from tokenizers.pre_tokenizers import ByteLevel

    return {token: index for index, token in enumerate([*sorted(ByteLevel.alphabet()), "<eos>", r"\boxed{7}"])}


def make_reference_bundle(root, *, stop_early=False, boxed=False):
    """Save three real Transformers models and six DenseLinks in native layout."""
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as ByteDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import (LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast,
                              Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM)

    def linear(state, name, in_dim, out_dim):
        state[name + ".weight"] = torch.randn(out_dim, in_dim) * 0.1
        state[name + ".bias"] = torch.randn(out_dim) * 0.01

    def norm(state, name, width):
        state[name + ".weight"] = 1 + torch.randn(width) * 0.1
        state[name + ".bias"] = torch.randn(width) * 0.01

    vocab = _vocab()
    data = {"schema": 2, "style": "sequential_light", "roles": {}, "outer": {},
            "estimated_peak_bytes": 8 * 1024**2}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(77)
        for role, width, cfg_cls, model_cls in (
            ("planner", 8, Qwen3Config, Qwen3ForCausalLM),
            ("critic", 12, LlamaConfig, LlamaForCausalLM),
            ("solver", 16, Qwen2Config, Qwen2ForCausalLM),
        ):
            directory = root / role
            directory.mkdir(parents=True)
            cfg = cfg_cls(hidden_size=width, intermediate_size=2 * width, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=1, vocab_size=len(vocab) + 8,
                          max_position_embeddings=2048, rms_norm_eps=1e-6,
                          rope_parameters={"rope_type": "default", "rope_theta": 12345.0},
                          tie_word_embeddings=role == "planner", eos_token_id=vocab["7"],
                          **({"head_dim": width // 2} if role != "solver" else {}))
            model = model_cls(cfg)
            if role == "solver":
                # Make the last token drive an unambiguous greedy transition. The
                # other decoder weights remain real and nonzero, including attention.
                embedding = model.get_input_embeddings().weight
                head = model.get_output_embeddings().weight
                head.zero_()
                first = "<eos>" if stop_early else r"\boxed{7}" if boxed else "7"
                transitions = {"!": first, "{": "7", "7": "}" if stop_early else "7",
                               "}": "<eos>", r"\boxed{7}": "<eos>"}
                for axis, (source, target) in enumerate(transitions.items()):
                    embedding[vocab[source]].zero_()
                    embedding[vocab[source], axis] = 4
                    head[vocab[target], axis] = 4
            model.save_pretrained(directory, max_shard_size=5000 if role == "planner" else "5GB")
            raw = Tokenizer(BPE(vocab, []))
            raw.pre_tokenizer = ByteLevel(add_prefix_space=False)
            raw.decoder = ByteDecoder()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>")
            tokenizer.chat_template = (
                "{{ date_string }}\n{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}\n{% endfor %}"
                "{% if add_generation_prompt %}assistant!{% endif %}"
            )
            tokenizer.save_pretrained(directory)
            state = {}
            for key in ("proj1", "proj2"):
                linear(state, key, width, width)
            for key in ("pre_ln", "post_ln"):
                norm(state, key, width)
            inner = f"inner_{role}.safetensors"
            save_file(state, root / inner)
            data["roles"][role] = {"model": role, "inner": inner, "revision": "synthetic-fixture"}
        for edge, src, dst in (("outer_12", 8, 12), ("outer_23", 12, 16), ("outer_31", 16, 8)):
            state = {}
            norm(state, "ln_source", src)
            norm(state, "ln_target", dst)
            linear(state, "proj1", src, dst * 2)
            linear(state, "proj2", dst * 2, dst)
            linear(state, "residual_proj", src, dst)
            data["outer"][edge] = path = f"{edge}.safetensors"
            save_file(state, root / path)
    return _seal(root, data)


@unittest.skipUnless(importlib.util.find_spec("torch"), "reference arm requires pinned Torch")
class ReferenceArmTests(unittest.TestCase):
    def test_earliest_eos_and_plain_solver_retry_use_real_ids(self):
        from recursive_mlx.benchmark.reference import load_reference

        with tempfile.TemporaryDirectory() as tmp:
            data, root, _ = validate_bundle(make_reference_bundle(Path(tmp), stop_early=True), schema=2)
            budget = Budget(Limits(rounds=2, latent_steps=3, max_tokens=4, max_context=1024))
            result = load_reference(root, data, budget)(_QUESTION, budget, chat_date=_DATE, task="math")
        vocab = _vocab()
        self.assertEqual(result["token_ids"], [vocab["<eos>"]])
        self.assertEqual(result["retry_token_ids"], [vocab["7"], vocab["}"], vocab["<eos>"]])
        self.assertTrue(result["text"].endswith(r"\boxed{7}"))
        self.assertTrue(result["answer_retry"])
        self.assertEqual([(stage["role"], stage["round"]) for stage in result["stages"]], [
            ("planner", 1), ("critic", 1), ("solver_feedback", 1), ("planner", 2),
            ("critic", 2), ("solver", 2), ("solver_answer_retry", 2),
        ])
        solver, retry = result["stages"][-2:]
        self.assertEqual(solver["decoder_positions"], solver["consumed_positions"])
        prefilled = retry["consumed_positions"] - 2
        self.assertEqual(retry["decoder_positions"], 3 * prefilled + 3)
        self.assertTrue(all(s["cache_bytes"] == s["prefill_chunks"] == 0 for s in result["stages"]))

    @unittest.skipUnless(importlib.util.find_spec("mlx"), "same-work fixture requires pinned MLX")
    def test_same_weights_prompt_and_work_match_native_uncached(self):
        import mlx.core as mx
        from recursive_mlx.benchmark.reference import load_reference
        from recursive_mlx.runner import execute_sample, load_roles

        with tempfile.TemporaryDirectory() as tmp:
            data, root, _ = validate_bundle(make_reference_bundle(Path(tmp)), schema=2)
            budget = Budget(Limits(rounds=2, latent_steps=2, max_tokens=3, max_context=1024))
            reference = load_reference(root, data, budget)(_QUESTION, budget, chat_date=_DATE, task="math")
            with mx.stream(mx.cpu):
                native = execute_sample(*load_roles(root, data, budget, 256 * 1024**2),
                                        _QUESTION, budget, chat_date=_DATE, cache="uncached")
        self.assertEqual(reference["token_ids"], [_vocab()["7"]] * 3)
        self.assertEqual(reference["retry_token_ids"], [_vocab()["7"]] * 16)
        for key in ("token_ids", "retry_token_ids", "text", "answer_retry", "rounds", "cache_policy"):
            self.assertEqual(reference[key], native[key], key)
        self.assertEqual([{k: v for k, v in s.items() if k != "elapsed_s"} for s in reference["stages"]],
                         [{k: v for k, v in s.items() if k != "elapsed_s"} for s in native["stages"]])

    @unittest.skipUnless(importlib.util.find_spec("mlx"), "same-work fixture requires pinned MLX")
    def test_choice_task_uses_final_choice_retry_in_both_arms(self):
        import mlx.core as mx
        from recursive_mlx.benchmark.reference import load_reference
        from recursive_mlx.runner import execute_sample, load_roles

        with tempfile.TemporaryDirectory() as tmp:
            data, root, _ = validate_bundle(make_reference_bundle(Path(tmp), boxed=True), schema=2)
            budget = Budget(Limits(rounds=2, latent_steps=2, max_tokens=3, max_context=1024))
            run = load_reference(root, data, budget)
            math = run(_QUESTION, budget, chat_date=_DATE, task="math")
            reference = run(_QUESTION, budget, chat_date=_DATE, task="choice")
            with mx.stream(mx.cpu):
                native = execute_sample(*load_roles(root, data, budget, 256 * 1024**2), _QUESTION, budget,
                                        chat_date=_DATE, cache="uncached", task="choice")
        # A numeric box is a final math answer but not an option letter, so only the
        # choice task retries, with the reference "Final Choice" suffix.
        self.assertFalse(math["answer_retry"])
        self.assertTrue(reference["answer_retry"])
        self.assertTrue(reference["text"].startswith("\\boxed{7}\nFinal Choice: \\boxed{"))
        for key in ("token_ids", "retry_token_ids", "text", "answer_retry"):
            self.assertEqual(reference[key], native[key], key)
        self.assertEqual([{k: v for k, v in s.items() if k != "elapsed_s"} for s in reference["stages"]],
                         [{k: v for k, v in s.items() if k != "elapsed_s"} for s in native["stages"]])

    def test_explicit_mps_reference_preserves_cpu_greedy_ids(self):
        import torch
        from recursive_mlx.admission import accelerator_lease
        from recursive_mlx.benchmark.reference import load_reference
        from recursive_mlx.resources import admit

        if not torch.backends.mps.is_available():
            self.skipTest("MPS is unavailable on this host")
        import subprocess
        import sys

        # The MPS arm sets a process-wide allocator cap, so it runs in an owned child process.
        probe = (
            "import json, sys\n"
            "from recursive_mas.contracts import Budget, Limits\n"
            "from recursive_mlx.benchmark.reference import load_reference\n"
            "from recursive_mlx.bundle import validate_bundle\n"
            "path, question, date = sys.argv[1:]\n"
            "data, root, _ = validate_bundle(path, schema=2)\n"
            "limits = Limits(rounds=2, latent_steps=2, max_tokens=3, max_context=1024)\n"
            "run = load_reference(root, data, Budget(limits), device='mps', memory_budget_bytes=256 * 1024**2)\n"
            "result = run(question, Budget(limits), chat_date=date, task='math')\n"
            "print(json.dumps({k: result[k] for k in ('device', 'token_ids', 'retry_token_ids')}))\n"
        )
        with tempfile.TemporaryDirectory() as tmp, accelerator_lease():
            admit(256 * 1024**2, 4 * 1024**3)
            bundle = make_reference_bundle(Path(tmp), stop_early=True)
            data, root, _ = validate_bundle(bundle, schema=2)
            limits = Limits(rounds=2, latent_steps=2, max_tokens=3, max_context=1024)
            cpu = load_reference(root, data, Budget(limits))(_QUESTION, Budget(limits), chat_date=_DATE, task="math")
            child = subprocess.run([sys.executable, "-c", probe, str(bundle), _QUESTION, _DATE],
                                   capture_output=True, text=True, timeout=120)
        self.assertEqual(child.returncode, 0, child.stderr[-2000:])
        mps = json.loads(child.stdout.splitlines()[-1])
        self.assertEqual(mps["device"], "mps")
        self.assertEqual([cpu["token_ids"], cpu["retry_token_ids"]],
                         [mps["token_ids"], mps["retry_token_ids"]])

    def test_mps_allocator_refuses_allocations_beyond_the_declared_budget(self):
        import subprocess
        import sys

        import torch
        from recursive_mlx.benchmark.reference import cap_mps_allocations

        if not torch.backends.mps.is_available():
            self.skipTest("MPS is unavailable on this host")
        for budget in (0, 3 * torch.mps.recommended_max_memory()):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                cap_mps_allocations(torch, budget)
        # The cap is process-wide, so probe it in an owned child with small bounded allocations.
        probe = (
            "import torch\n"
            "from recursive_mlx.benchmark.reference import cap_mps_allocations\n"
            "cap_mps_allocations(torch, 64 * 1024**2)\n"
            "small = torch.ones(4 * 1024**2, dtype=torch.uint8, device='mps'); torch.mps.synchronize()\n"
            "try:\n"
            "    big = torch.ones(256 * 1024**2, dtype=torch.uint8, device='mps'); torch.mps.synchronize()\n"
            "except RuntimeError as exc:\n"
            "    print('refused', 'out of memory' in str(exc).lower())\n"
            "else:\n"
            "    print('allowed')\n"
        )
        child = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=120)
        self.assertEqual(child.stdout.strip(), "refused True", child.stderr[-2000:])

    def test_mps_memory_counts_torch_once_and_never_mlx_allocations(self):
        import subprocess
        import sys

        import torch

        if not torch.backends.mps.is_available():
            self.skipTest("MPS is unavailable on this host")
        probe = (
            "import json, torch, mlx.core as mx\n"
            "from recursive_mlx.benchmark.reference import mps_memory\n"
            "MB = 1024**2\n"
            "base = mps_memory(torch, mx)\n"
            "tensor = torch.ones(8 * MB, dtype=torch.uint8, device='mps')\n"
            "with_torch = mps_memory(torch, mx)\n"
            "array = mx.ones((64 * MB,), dtype=mx.uint8); mx.eval(array)\n"
            "with_mlx = mps_memory(torch, mx)\n"
            "print(json.dumps([base, with_torch, with_mlx]))\n"
        )
        child = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=120)
        self.assertEqual(child.returncode, 0, child.stderr[-2000:])
        base, with_torch, with_mlx = json.loads(child.stdout.splitlines()[-1])
        mib = 1024**2
        # An 8 MiB uint8 tensor is exactly 8 MiB of Torch tensor bytes, and Torch reserves at least that.
        self.assertEqual(with_torch[0] - base[0], 8 * mib)
        self.assertGreaterEqual(with_torch[1], with_torch[0])
        # A 64 MiB MLX array changes neither Torch figure: MLX is not counted as Torch memory.
        self.assertEqual(with_mlx[0], with_torch[0])
        self.assertLess(abs(with_mlx[1] - with_torch[1]), mib)

    def test_reference_and_mlx_admit_the_same_exact_context_fit(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        from recursive_mlx.backend import tiny_backend
        from recursive_mlx.batching import greedy_batch
        from recursive_mlx.benchmark.reference import _greedy, _Role, _UncachedStage

        torch.manual_seed(5)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
                                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                             max_position_embeddings=64)).eval()
        role = _Role(torch, model, None)
        prompt = role.embed([1, 2, 3])
        # A decode of N tokens consumes P + N - 1 positions and a latent stage of L steps P + L - 1.
        for count in (1, 4):
            exact = Budget(Limits(max_tokens=4, max_context=3 + count - 1))
            over = Budget(Limits(max_tokens=4, max_context=3 + count - 2))
            with self.subTest(count=count):
                with torch.no_grad():
                    stage, tokens = _greedy(role, prompt, count, None, exact)
                self.assertEqual((len(tokens), stage.consumed), (count, 3 + count - 1))
                _UncachedStage(role, prompt, count, exact)
                for build in (lambda: _greedy(role, prompt, count, None, over),
                              lambda: _UncachedStage(role, prompt, count, over)):
                    with self.assertRaisesRegex(ValueError, "context budget exceeded"):
                        build()
                greedy_batch(tiny_backend(), [[1, 2, 3]], count, None, exact)
                with self.assertRaisesRegex(ValueError, "context budget exceeded"):
                    greedy_batch(tiny_backend(), [[1, 2, 3]], count, None, over)

    def test_boxed_output_skips_retry_and_context_is_not_truncated(self):
        from recursive_mlx.benchmark.reference import load_reference

        with tempfile.TemporaryDirectory() as tmp:
            data, root, _ = validate_bundle(make_reference_bundle(Path(tmp), boxed=True), schema=2)
            budget = Budget(Limits(latent_steps=1, max_tokens=3, max_context=1024))
            run = load_reference(root, data, budget)
            result = run(_QUESTION, budget, chat_date=_DATE, task="math")
            self.assertFalse(result["answer_retry"])
            self.assertEqual(result["token_ids"], [_vocab()[r"\boxed{7}"], _vocab()["<eos>"]])
            bounded = Budget(Limits(max_context=8))
            with self.assertRaisesRegex(ValueError, "context budget"):
                run(_QUESTION, bounded, chat_date=_DATE, task="math")

    def test_rejects_resealed_unmatchable_model_link_and_tokenizer_payloads(self):
        import torch
        from safetensors.torch import load_file, save_file
        from recursive_mlx.benchmark.reference import load_reference

        for bad in ("link", "model", "tokenizer"):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                data, _, _ = validate_bundle(make_reference_bundle(root), schema=2)
                if bad == "link":
                    path = root / data["roles"]["planner"]["inner"]
                    state = load_file(path)
                    state["proj1.weight"] = torch.full_like(state["proj1.weight"], float("nan"))
                    updated = path.with_suffix(".updated")
                    save_file(state, updated)
                    updated.replace(path)
                    error = "finite"
                elif bad == "model":
                    path = root / "solver" / "model.safetensors"
                    state = load_file(path)
                    del state["model.layers.0.self_attn.q_proj.bias"]
                    updated = path.with_suffix(".updated")
                    save_file(state, updated)
                    updated.replace(path)
                    error = "all decoder parameters"
                else:
                    path = root / "planner" / "tokenizer_config.json"
                    cfg = json.loads(path.read_text(encoding="utf-8"))
                    cfg["tokenizer_file"] = "../critic/tokenizer.json"
                    path.write_text(json.dumps(cfg), encoding="utf-8")
                    error = "local tokenizer"
                data, root, _ = validate_bundle(_seal(root, data), schema=2)
                with self.assertRaisesRegex(ValueError, error):
                    load_reference(root, data, Budget(Limits()))
