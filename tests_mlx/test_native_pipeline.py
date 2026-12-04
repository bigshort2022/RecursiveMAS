"""End-to-end conversion, adapted artifacts and owned inference on tiny local models."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from recursive_mas.contracts import Limits, RunRequest
from recursive_mlx.controller import run


class NativePipelineTest(unittest.TestCase):
    def test_cli_quantize_train_role_and_nonmain_cached_inference(self):
        from mlx.utils import tree_flatten
        import mlx.core as mx

        from recursive_mlx.links import InnerLink, OuterLink
        from test_qlora import _row, _write_jsonl
        from test_quantization import admitted_cpu, make_base
        from test_runner import make_bundle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "bundle"
            bundle.mkdir(mode=0o700)
            source = root / "float"
            with admitted_cpu():
                manifest = make_bundle(bundle)
                make_base(source, tied=True)
                layout_data = json.loads(manifest.read_text())
                manifest.unlink()
                shutil.rmtree(bundle / "planner")
                for path, module in {
                    "planner.safetensors": InnerLink(64),
                    "outer_12.safetensors": OuterLink(64, 8),
                    "outer_31.safetensors": OuterLink(8, 64),
                }.items():
                    mx.save_safetensors(str(bundle / path), dict(tree_flatten(module.parameters())))

            def cli(*args, expected=0):
                result = subprocess.run([sys.executable, "-B", "-m", "recursive_mlx", *map(str, args)],
                                        timeout=120, capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, (result.stdout, result.stderr))
                return json.loads(result.stdout)

            resources = ["--memory-budget-bytes", 256 * 1024**2, "--timeout-s", 15]
            converted = cli("quantize-base", "--source", source, "--output", bundle / "planner",
                            "--bits", 4, *resources)
            self.assertEqual(converted["logical_width"], 64)
            self.assertEqual(converted["quantization"]["bits"], 4)
            layout = root / "layout.json"
            data = {name: layout_data[name] for name in ("roles", "outer", "estimated_peak_bytes")}
            for row in data["roles"].values():
                for key in ("hidden_size", "effective_model", "weight_policy"):
                    row.pop(key, None)
            layout.write_text(json.dumps(data))
            cli("seal-bundle", "--layout", layout, "--output", bundle)
            dataset = root / "source.jsonl"
            _write_jsonl(dataset, [_row(i) for i in range(8)])
            config = root / "training.json"
            config.write_text(json.dumps({
                "role": "planner", "model_dir": str(bundle / "planner"), "dataset": str(dataset),
                "microsteps": 2, "checkpoint_every": 1, "max_length": 128, "rank": 2,
            }))
            train = root / "training"
            trained = cli("train-role", "--config", config, "--output", train, *resources)
            self.assertEqual(trained["worker_exit"], 0)
            self.assertTrue((train / "adapter" / "adapter_manifest.json").is_file())
            self.assertTrue((train / "checkpoint-1" / "manifest.json").is_file())

            questions = root / "questions.json"
            questions.write_text('[{"id":"p1","question":"Try 1 + 1?"}]')
            args = RunRequest(
                "infer", Limits(rounds=2, latent_steps=2, max_tokens=2, max_context=256, timeout_s=10),
                bundle=str(bundle / "bundle.json"), input=str(questions), output=str(root / "run"),
                memory_budget_bytes=256 * 1024**2, allow_unqualified=True,
                chat_date="26 Jul 2024", cache="ordinary",
            )
            original = dict(os.environ)
            with ThreadPoolExecutor(1) as threads:
                result = threads.submit(run, args).result(timeout=120)
            self.assertEqual(result.status, "ok", result.error)
            self.assertEqual(result.result["completed"], 1)
            receipt = json.loads(next((root / "run").glob("sample-*.json")).read_text())["result"]
            self.assertEqual(receipt["cache_policy"], "ordinary")
            self.assertGreater(receipt["stages"][0]["cache_bytes"], 0)
            self.assertEqual(dict(os.environ), original)

            adapted = root / "seed"
            shutil.copytree(bundle, adapted)
            (adapted / "bundle.json").unlink()
            shutil.copytree(train / "adapter", adapted / "planner-adapter")
            data["roles"]["planner"]["adapter"] = "planner-adapter"
            layout.write_text(json.dumps(data))
            denied = cli("seal-bundle", "--layout", layout, "--output", adapted, expected=1)
            self.assertIn("post-adapter", denied["error"]["message"])
            data["link_origin"] = "training_seed"
            layout.write_text(json.dumps(data))
            cli("seal-bundle", "--layout", layout, "--output", adapted)
            from dataclasses import replace
            denied = run(replace(args, bundle=str(adapted / "bundle.json"), output=str(root / "seed-run")))
            self.assertIn("training-seed", denied.error["message"])

            from recursive_mas.catalog import SEQUENTIAL_EDGES

            inner_source = root / "inner.jsonl"
            inner_source.write_text('{"input_ids":[1,2,3,4],"latent_mask":[0,0,1,1]}\n')
            markers = {}
            next_seed = root / "inner-seed"
            shutil.copytree(adapted, next_seed)
            (next_seed / "bundle.json").unlink()
            for role, row in data["roles"].items():
                config.write_text(json.dumps({
                    "bundle": str(adapted / "bundle.json"), "dataset": str(inner_source),
                    "role": role, "updates": 1, "max_length": 32, "schedule": "constant", "warmup_steps": 0, 
                    "batch_size": 1, "accumulation_steps": 1,
                }))
                training = root / f"train-inner-{role}"
                self.assertEqual(cli("train-inner", "--config", config, "--output", training,
                                     *resources)["updates"], 1)
                local = f"trained-{role}"
                shutil.copytree(training / "links", next_seed / local)
                row["inner"] = f"{local}/inner_{role}.safetensors"
                markers[f"inner_{role}"] = f"{local}/link_manifest.json"
            layout.write_text(json.dumps(data))
            cli("seal-bundle", "--layout", layout, "--output", next_seed)

            slots = {"input_ids": [1, 2, 3, 4], "slot_index": 2, "assistant_start": 3}
            outer_input = root / "outer.jsonl"
            outer_input.write_text(json.dumps({"stages": {
                "planner": {"input_ids": [1, 2, 3], "assistant_start": 2},
                "refiner": slots, "solver": slots, "feedback_planner": slots,
            }}) + "\n")
            config.write_text(json.dumps({
                "bundle": str(next_seed / "bundle.json"), "dataset": str(outer_input),
                "updates": 1, "max_length": 32, "rounds": 2, "max_latent_tokens": 1,
                "schedule": "constant", "warmup_steps": 0, "batch_size": 1,
            }))
            outer_output = root / "train-outer"
            self.assertEqual(cli("train-outer", "--config", config, "--output", outer_output,
                                 *resources)["updates"], 1)
            final = root / "final"
            shutil.copytree(next_seed, final)
            (final / "bundle.json").unlink()
            shutil.copytree(outer_output / "links", final / "trained-outer")
            for edge in SEQUENTIAL_EDGES:
                data["outer"][edge] = f"trained-outer/{edge}.safetensors"
                markers[edge] = "trained-outer/link_manifest.json"
            data["link_origin"] = "trained"
            data["training_provenance"] = markers
            layout.write_text(json.dumps(data))
            cli("seal-bundle", "--layout", layout, "--output", final)
            adapted_result = run(replace(args, bundle=str(final / "bundle.json"), output=str(root / "adapted-inference")))
            self.assertEqual(adapted_result.status, "ok", adapted_result.error)
            self.assertEqual(adapted_result.result["completed"], 1)
