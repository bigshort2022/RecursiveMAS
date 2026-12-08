"""Durability and exact continuation using the pinned backend, without models."""

import errno
import hashlib
import io
import json
import os
import random
import select
import signal
import stat
import subprocess
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

try:
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np
    from mlx.utils import tree_flatten, tree_unflatten
except ImportError:
    mx = None

from recursive_mlx.training import checkpoint


_CRASH_WORKER = """
import os
import signal
import sys
from pathlib import Path

import mlx.core as mx
from recursive_mlx.training import checkpoint as c

mx.set_default_device(mx.cpu)
root, phase = sys.argv[1:]
rename = os.rename

def crash_boundary(src, dst):
    if Path(dst) != Path(root):
        return rename(src, dst)
    if phase == "after":
        rename(src, dst)
    print("at checkpoint publication", flush=True)
    signal.pause()
    raise AssertionError("worker must be killed")

os.rename = crash_boundary
c.save_checkpoint(
    root,
    identity=c.CheckpointIdentity(
        "role", "a" * 64, "b" * 64, "c" * 64, "d" * 64,
        c.CheckpointRuntime.current("e" * 64),
    ),
    progress=c.TrainingProgress(4, 2, 2, 0, (0, 1, 3, 2), 4, {"position": 2}),
    trainable={"adapter.weight": mx.array([9.0, 8.0])},
    optimizer_tensors={"step": mx.array(2, dtype=mx.uint64)},
)
"""


@unittest.skipIf(mx is None, "requires native MLX and NumPy")
class TrainingCheckpointTests(unittest.TestCase):
    def setUp(self):
        original_device = mx.default_device()
        mx.set_default_device(mx.cpu)
        self.addCleanup(mx.set_default_device, original_device)
        python_state, numpy_state, mlx_key = random.getstate(), np.random.get_state(), mx.random.state[0]
        self.addCleanup(random.setstate, python_state)
        self.addCleanup(np.random.set_state, numpy_state)
        self.addCleanup(lambda: mx.random.state[0].__setitem__(slice(None), mlx_key))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "update-2"
        self.identity = checkpoint.CheckpointIdentity(
            "role", "a" * 64, "b" * 64, "c" * 64, "d" * 64,
            checkpoint.CheckpointRuntime.current("e" * 64),
        )
        self.progress = checkpoint.TrainingProgress(
            microstep=4, update=2, accumulation_steps=2, sampler_epoch=0,
            sampler_permutation=(2, 0, 4, 1, 3, 5, 6, 7), sampler_cursor=4,
            schedule_state={"position": 2, "nested": [(0.1, 0.2), {"$type": "tuple", "items": [3]}]},
            step_history=({"loss": 0.5, "samples": (4, 1)},),
        )
        self.weights = {"adapter.weight": mx.array([1.0, -1.0])}
        self.optimizer = {"step": mx.array(2, dtype=mx.uint64), "row.m": mx.array([0.4, 0.5])}

    def save(self, **overrides):
        args = dict(identity=self.identity, progress=self.progress, trainable=self.weights,
                    optimizer_tensors=self.optimizer, optimizer_state={"counter": (0, 2)})
        checkpoint.save_checkpoint(self.path, **(args | overrides))

    def load(self, **overrides):
        args = dict(expected_identity=self.identity, expected_trainable=self.weights)
        return checkpoint.load_checkpoint(self.path, **(args | overrides))

    def test_round_trip_includes_schedule_history_and_distinct_tuple_list_types(self):
        self.save(trainable=iter(self.weights.items()), optimizer_tensors=iter(self.optimizer.items()))
        restored = self.load(expected_optimizer=self.optimizer)
        self.assertEqual(restored.progress, self.progress)
        self.assertEqual(restored.optimizer_state, {"counter": (0, 2)})
        self.assertEqual(restored.trainable["adapter.weight"].tolist(), [1.0, -1.0])
        self.assertEqual(restored.optimizer_tensors["step"].item(), 2)
        self.assertEqual(restored.optimizer_tensors["step"].dtype, mx.uint64)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o700)
        self.assertEqual({p.name for p in self.path.iterdir()}, {"manifest.json", "state.json", "tensors.safetensors"})
        self.assertTrue(all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in self.path.iterdir()))
        with self.assertRaises(FrozenInstanceError):
            self.identity.dataset_sha256 = "f" * 64

    def test_actual_adamw_trajectory_restarts_with_all_random_streams_and_next_batches(self):
        def step(weights, optimizer, progress, generator):
            start = progress.sampler_cursor
            batch = progress.sampler_permutation[start:start + progress.accumulation_steps]
            optimizer.learning_rate = 0.05 / (progress.schedule_state["position"] + 1)
            gradients = sum(batch) + random.random() + np.random.random() + generator.random()
            gradients = gradients * mx.random.uniform(shape=(2,))
            weights = optimizer.apply_gradients({"w": gradients}, weights)
            mx.eval(weights, optimizer.state)
            progress = replace(progress, microstep=progress.microstep + len(batch),
                               update=progress.update + 1, sampler_cursor=start + len(batch),
                               schedule_state={"position": progress.update + 1})
            return weights, progress, batch

        random.seed(5)
        random.gauss(0, 1)  # Include a cached Gaussian in each host RNG state.
        np.random.seed(6)
        np.random.normal()
        mx.random.seed(7)
        generator = np.random.Generator(np.random.MT19937(8))
        optimizer = optim.AdamW(0.05, betas=(0.9, 0.95), bias_correction=True)
        weights = {"w": mx.array([1.0, -1.0])}
        initial = replace(self.progress, microstep=0, update=0, sampler_cursor=0,
                          schedule_state={"position": 0}, step_history=())
        weights, progress, _ = step(weights, optimizer, initial, generator)
        weights, progress, _ = step(weights, optimizer, progress, generator)
        self.save(progress=progress, trainable=weights, optimizer_tensors=tree_flatten(optimizer.state),
                  numpy_generator=generator)
        expected, expected_progress, expected_batch = step(weights, optimizer, progress, generator)
        expected_optimizer = dict(tree_flatten(optimizer.state))
        next_gaussians = (random.gauss(0, 1), np.random.normal())

        random.seed(15)
        np.random.seed(16)
        mx.random.seed(17)
        old_python, old_numpy, old_mlx = random.getstate(), np.random.get_state(), mx.random.state[0].tolist()
        restored = self.load(expected_trainable=weights)
        self.assertEqual(random.getstate(), old_python)
        self.assertEqual(np.random.get_state()[1].tolist(), old_numpy[1].tolist())
        self.assertEqual(mx.random.state[0].tolist(), old_mlx)
        with self.assertRaisesRegex(ValueError, "generator"):
            restored.restore_rng(np.random.default_rng(20))
        self.assertEqual(random.getstate(), old_python)
        self.assertEqual(mx.random.state[0].tolist(), old_mlx)

        new_generator = np.random.Generator(np.random.MT19937(18))
        new_optimizer = optim.AdamW(0.05, betas=(0.9, 0.95), bias_correction=True)
        new_optimizer.state = tree_unflatten(list(restored.optimizer_tensors.items()))
        restored.restore_rng(new_generator)
        actual, actual_progress, batch = step(dict(restored.trainable), new_optimizer, restored.progress, new_generator)
        self.assertEqual(batch, expected_batch)
        self.assertEqual(actual_progress, expected_progress)
        self.assertTrue(mx.array_equal(actual["w"], expected["w"]).item())
        self.assertEqual((random.gauss(0, 1), np.random.normal()), next_gaussians)
        for name, tensor in tree_flatten(new_optimizer.state):
            self.assertTrue(mx.array_equal(tensor, expected_optimizer[name]).item(), name)

    def test_invalid_boundaries_and_non_permutations_are_not_saved(self):
        invalid = (
            {"microstep": 5}, {"update": 3}, {"accumulation_steps": 0},
            {"sampler_permutation": (1, 1)}, {"sampler_cursor": 9}, {"sampler_epoch": True},
            {"schedule_state": {"lr": float("nan")}},
            {"schedule_state": {"callback": lambda: None}},
        )
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.save(progress=replace(self.progress, **changes))
        self.assertFalse((self.path / "manifest.json").exists())
        self.save()

    def test_load_checks_identity_version_and_tensor_keys_shapes_and_dtypes(self):
        self.save()
        for overrides in (
            {"expected_identity": replace(self.identity, tokenizer_sha256="f" * 64)},
            {"expected_identity": replace(self.identity, runtime=replace(self.identity.runtime, mlx="0.0"))},
            {"expected_trainable": {"wrong": mx.zeros(2)}},
            {"expected_trainable": {"adapter.weight": mx.zeros(3)}},
            {"expected_trainable": {"adapter.weight": mx.zeros(2, dtype=mx.float16)}},
            {"expected_optimizer": {"step": mx.zeros(2), "row.m": mx.zeros(2)}},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.load(**overrides)
        manifest = self.path / "manifest.json"
        value = json.loads(manifest.read_bytes())
        for version in (True, 2):
            with self.subTest(version=version):
                manifest.write_text(json.dumps(value | {"schema_version": version}))
                with self.assertRaisesRegex(ValueError, "version"):
                    self.load()

    def test_corrupted_state_and_tensor_files_are_rejected(self):
        self.save()
        for name in ("state.json", "tensors.safetensors"):
            p = self.path / name
            original = p.read_bytes()
            p.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "digest"):
                self.load()
            p.write_bytes(original)
        # Even with a matching digest, unknown tagged types and bad host RNG are invalid.
        state = self.path / "state.json"
        manifest = self.path / "manifest.json"
        valid_state = json.loads(state.read_bytes())
        valid_manifest = json.loads(manifest.read_bytes())
        def write(changes):
            altered = json.dumps(valid_state | changes).encode()
            state.write_bytes(altered)
            value = valid_manifest | {"files": valid_manifest["files"] | {"state.json": hashlib.sha256(altered).hexdigest()}}
            manifest.write_text(json.dumps(value))

        words = valid_state["python_rng"]["items"][1]["items"]

        def rng(version=3, words=words):
            # random.getstate(): (version 3, 624 Mersenne Twister words plus a position <= 624, gaussian)
            return {"$type": "tuple", "items": [version, {"$type": "tuple", "items": words}, None]}

        write({"python_rng": rng()})
        self.assertEqual(self.load().progress, self.progress)
        with self.subTest(changes="unknown tagged type"), self.assertRaises(ValueError):
            write({"optimizer_state": {"$type": "object", "items": ["os.system", "anything"]}})
            self.load()
        for name, bad in (("untagged list", [3, [0], None]), ("short word list", rng(words=words[:-1])),
                          ("position past 624", rng(words=[*words[:-1], 625])),
                          ("word above 32 bits", rng(words=[2**32, *words[1:]])), ("version", rng(version=2))):
            with self.subTest(changes=name), self.assertRaisesRegex(ValueError, "invalid Python RNG state"):
                write({"python_rng": bad})
                self.load()

    def test_warm_start_only_loads_matching_weights_and_leaves_rng_untouched(self):
        warm = self.root / "adapter.safetensors"
        mx.save_safetensors(warm, self.weights)
        before = (random.getstate(), np.random.get_state()[1].tolist(), mx.random.state[0].tolist())
        loaded = checkpoint.load_warm_start(warm, expected_trainable=self.weights)
        self.assertEqual(loaded["adapter.weight"].tolist(), [1.0, -1.0])
        self.assertEqual((random.getstate(), np.random.get_state()[1].tolist(), mx.random.state[0].tolist()), before)
        with self.assertRaises(ValueError):
            checkpoint.load_warm_start(warm, expected_trainable={"adapter.weight": mx.zeros((1, 2))})
        with self.assertRaises(ValueError):
            checkpoint.load_checkpoint(warm, expected_identity=self.identity, expected_trainable=self.weights)
        self.save()
        with self.assertRaises(ValueError):
            checkpoint.load_warm_start(self.path / "tensors.safetensors", expected_trainable=self.weights)

    def test_checkpoint_paths_are_private_and_publish_only_once(self):
        self.root.chmod(0o755)
        self.addCleanup(self.root.chmod, 0o700)
        with self.assertRaisesRegex(ValueError, "private"):
            self.save()
        self.root.chmod(0o700)
        self.save()
        with self.assertRaises(FileExistsError):
            self.save(trainable={"adapter.weight": mx.zeros(2)})
        self.assertEqual(self.load().trainable["adapter.weight"].tolist(), [1.0, -1.0])
        symlink = self.root / "pretend-checkpoint"
        symlink.symlink_to(self.path, target_is_directory=True)
        with self.assertRaises(ValueError):
            checkpoint.load_checkpoint(symlink, expected_identity=self.identity, expected_trainable=self.weights)
        p = self.path / "state.json"
        copy = self.root / "state.json"
        p.rename(copy)
        p.symlink_to(copy)
        with self.assertRaises(ValueError):
            self.load()

    def test_prepublication_storage_faults_never_leave_ready_marker(self):
        for phase in ("file_fsync", "directory_fsync", "manifest_replace"):
            with self.subTest(phase=phase):
                self.path = self.root / phase
                fsync, replace_file = os.fsync, os.replace

                def fail_sync(fd):
                    is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
                    if phase == ("directory_fsync" if is_dir else "file_fsync"):
                        raise OSError(errno.ENOSPC, phase)
                    return fsync(fd)

                def fail_replace(src, dst):
                    if phase == "manifest_replace" and Path(dst).name == "manifest.json":
                        raise OSError(errno.ENOSPC, phase)
                    return replace_file(src, dst)

                with patch.object(os, "fsync", fail_sync), patch.object(os, "replace", fail_replace):
                    with self.assertRaises(OSError):
                        self.save()
                self.assertFalse((self.path / "manifest.json").exists())
                with self.assertRaises(ValueError):
                    self.load()

    def test_short_json_writes_do_not_publish_a_manifest(self):
        fdopen = os.fdopen

        for file_prefix in (b'{"generator_rng"', b'{"files"'):
            with self.subTest(file_prefix=file_prefix):
                self.path = self.root / file_prefix.hex()

                class ShortWrite(io.BufferedRandom):
                    def write(self, data):
                        if bytes(data).startswith(file_prefix):
                            return super().write(data[:-1])
                        return super().write(data)

                def short_write(fd, mode):
                    return ShortWrite(fdopen(fd, mode, buffering=0))

                with patch.object(os, "fdopen", short_write), self.assertRaises(OSError):
                    self.save()
                self.assertFalse((self.path / "manifest.json").exists())

    def test_post_rename_failed_fsync_is_uncertain_until_validated_and_synced(self):
        fsync = os.fsync
        parent = os.stat(self.path.parent).st_ino
        synced, failing = [], [True]

        def record_sync(fd):
            inode = os.fstat(fd)
            if stat.S_ISDIR(inode.st_mode):
                synced.append(inode.st_ino)
                if failing[0] and inode.st_ino == parent and (self.path / "manifest.json").exists():
                    raise OSError(errno.EIO, "late parent directory fsync")
            return fsync(fd)

        with patch.object(os, "fsync", record_sync):
            with self.assertRaises(checkpoint.CheckpointDurabilityError):
                self.save()
            published = os.stat(self.path).st_ino
            self.assertIn(published, synced)
            synced.clear()
            with self.assertRaises(checkpoint.CheckpointDurabilityError):
                self.load()
            self.assertEqual(synced, [published, parent])
            failing[0] = False
            synced.clear()
            self.assertEqual(self.load().progress, self.progress)
            self.assertEqual(synced, [published, parent])
        with self.assertRaises(FileExistsError):
            self.save()
        self.assertEqual(self.load().progress, self.progress)

    def test_killed_writer_never_occupies_or_overwrites_a_checkpoint_name(self):
        stable = self.path
        self.save()
        # The worker is paused at the rename that publishes the staged directory as checkpoint-N.
        for update, phase in ((3, "before"), (4, "after")):
            with self.subTest(phase=phase):
                self.path = self.root / f"checkpoint-{update}"
                with subprocess.Popen(
                    [sys.executable, "-c", _CRASH_WORKER, str(self.path), phase],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                ) as child:
                    try:
                        ready, _, _ = select.select([child.stdout], [], [], 60)
                        self.assertTrue(ready, "writer did not reach publication boundary")
                        self.assertEqual(child.stdout.readline(), "at checkpoint publication\n")
                    finally:
                        if child.poll() is None:
                            child.kill()
                        _, errors = child.communicate(timeout=60)
                    self.assertEqual(child.returncode, -signal.SIGKILL, errors)
                if phase == "before":
                    # Interrupted private staging leaves the name free, so training can resume and save it.
                    self.assertFalse(os.path.lexists(self.path))
                    checkpoint.require_unpublished(self.root, [update])
                    self.save()
                    self.assertEqual(self.load().trainable["adapter.weight"].tolist(), [1.0, -1.0])
                else:
                    with self.assertRaises(FileExistsError):
                        checkpoint.require_unpublished(self.root, [update])
                    with self.assertRaises(FileExistsError):
                        self.save()
                    restored = self.load()
                    self.assertEqual(restored.trainable["adapter.weight"].tolist(), [9.0, 8.0])
                    self.assertEqual(restored.progress.sampler_permutation, (0, 1, 3, 2))
        self.path = stable
        self.assertEqual(self.load().trainable["adapter.weight"].tolist(), [1.0, -1.0])

if __name__ == "__main__":
    unittest.main()
