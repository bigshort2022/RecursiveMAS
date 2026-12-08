"""Exact worker-local continuation at an optimizer-update boundary.

A checkpoint is an immutable child of an existing private local directory. The
manifest is its commit record; bare training state and adapter weights are not
resumable. Loading is side-effect free until the caller explicitly restores RNG.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import stat
import sys
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    import mlx.core as mx
    import numpy as np


_SCHEMA_VERSION = 1
_MANIFEST = "manifest.json"
_STATE = "state.json"
_TENSORS = "tensors.safetensors"
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_UINT32_MAX = (1 << 32) - 1
_MLX_RNG = "rng.mlx"
_NUMPY_GENERATORS = ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64")

TensorInput = Mapping[str, "mx.array"] | Iterable[tuple[str, "mx.array"]]


class CheckpointError(ValueError):
    """A checkpoint is incomplete, invalid, or incompatible with the run."""


class CheckpointDurabilityError(OSError):
    """The manifest may be visible but successful publication was not confirmed."""


def _digest(value: str) -> None:
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        raise CheckpointError("checkpoint identity and inventory require lowercase SHA-256 digests")


@dataclass(frozen=True, slots=True)
class CheckpointRuntime:
    python: str
    mlx: str
    numpy: str
    mlx_lm: str | None
    environment_sha256: str

    def __post_init__(self) -> None:
        required = (self.python, self.mlx, self.numpy)
        if self.mlx_lm is not None:
            required += (self.mlx_lm,)
        if any(type(value) is not str or not value.strip() for value in required):
            raise CheckpointError("checkpoint runtime versions must be nonempty strings")
        _digest(self.environment_sha256)

    @classmethod
    def current(cls, environment_sha256: str) -> CheckpointRuntime:
        """Capture installed versions; the caller supplies the runtime/source lock digest."""
        try:
            mlx_lm = version("mlx-lm")
        except PackageNotFoundError:
            mlx_lm = None
        return cls(f"{sys.implementation.name}-{platform.python_version()}", version("mlx"),
                   version("numpy"), mlx_lm, environment_sha256)


@dataclass(frozen=True, slots=True)
class CheckpointIdentity:
    operation: str
    model_sha256: str
    dataset_sha256: str
    tokenizer_sha256: str
    config_sha256: str
    runtime: CheckpointRuntime

    def __post_init__(self) -> None:
        if type(self.operation) is not str or not self.operation.strip():
            raise CheckpointError("checkpoint operation must be a nonempty string")
        for value in (self.model_sha256, self.dataset_sha256, self.tokenizer_sha256, self.config_sha256):
            _digest(value)
        if type(self.runtime) is not CheckpointRuntime:
            raise CheckpointError("checkpoint requires a typed runtime identity")


@dataclass(frozen=True, slots=True)
class TrainingProgress:
    """Counters at the completed update; cursor points to the next sampler index."""

    microstep: int
    update: int
    accumulation_steps: int
    sampler_epoch: int
    sampler_permutation: tuple[int, ...]
    sampler_cursor: int
    schedule_state: dict
    step_history: tuple[dict, ...] = ()

    def __post_init__(self) -> None:
        counters = (self.microstep, self.update, self.accumulation_steps, self.sampler_epoch, self.sampler_cursor)
        if (
            not all(type(n) is int and n >= 0 for n in counters)
            or not self.accumulation_steps
            or self.microstep != self.update * self.accumulation_steps
        ):
            raise CheckpointError("checkpoint must be at a completed optimizer-update boundary")
        permutation = self.sampler_permutation
        if type(permutation) is not tuple or not permutation or self.sampler_cursor > len(permutation):
            raise CheckpointError("invalid sampler permutation or cursor")
        seen = bytearray(len(permutation))
        for index in permutation:
            if not _integer(index, len(permutation) - 1) or seen[index]:
                raise CheckpointError("sampler order must be a permutation of dataset indices")
            seen[index] = 1
        if type(self.schedule_state) is not dict or type(self.step_history) is not tuple or any(
            type(record) is not dict for record in self.step_history
        ):
            raise CheckpointError("schedule state and step history must contain JSON records")


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    identity: CheckpointIdentity
    progress: TrainingProgress
    trainable: dict[str, mx.array]
    optimizer_tensors: dict[str, mx.array]
    optimizer_state: dict
    _mlx_rng: mx.array
    _python_rng: tuple
    _numpy_rng: tuple
    _generator_rng: dict | None

    def restore_rng(self, numpy_generator: np.random.Generator | None = None) -> None:
        """Apply validated RNG state immediately before the next stochastic step."""
        import mlx.core as mx
        import numpy as np

        expected = None if self._generator_rng is None else self._generator_rng["bit_generator"]
        if _generator_name(numpy_generator) != expected:
            raise CheckpointError("checkpoint NumPy generator must match the supplied generator")
        if numpy_generator is not None:
            numpy_generator.bit_generator.state = self._generator_rng
        random.setstate(self._python_rng)
        np.random.set_state(self._numpy_rng)
        # MLX's state sequence is read-only, but its current key array can be updated in place.
        mx.random.state[0][:] = self._mlx_rng


def _fields(value, names, label: str) -> dict:
    if type(value) is not dict or value.keys() != set(names):
        raise CheckpointError(f"invalid checkpoint {label} fields")
    return value


def _typed_fields(value, cls) -> dict:
    return _fields(value, (field.name for field in fields(cls)), cls.__name__)


def _check_runtime(identity: CheckpointIdentity) -> None:
    if type(identity) is not CheckpointIdentity:
        raise CheckpointError("checkpoint requires a typed run identity")
    if identity.runtime != CheckpointRuntime.current(identity.runtime.environment_sha256):
        raise CheckpointError("checkpoint runtime does not match the installed runtime versions")


def _integer(value, upper: int) -> bool:
    return type(value) is int and 0 <= value <= upper


def _finite(value) -> bool:
    return type(value) is float and math.isfinite(value)


def _json_scalar(value) -> bool:
    return value is None or type(value) in (str, bool, int) or _finite(value)


def _encode(value):
    if _json_scalar(value):
        return value
    if type(value) is tuple:
        return {"$type": "tuple", "items": [_encode(item) for item in value]}
    if type(value) is list:
        return [_encode(item) for item in value]
    if type(value) is dict and all(type(key) is str for key in value):
        members = {key: _encode(item) for key, item in value.items()}
        return {"$type": "dict", "items": members} if "$type" in value else members
    raise CheckpointError("training metadata must contain only finite JSON values and tuples")


def _decode(value):
    if _json_scalar(value):
        return value
    if type(value) is list:
        return [_decode(item) for item in value]
    if type(value) is dict:
        if "$type" not in value:
            return {key: _decode(item) for key, item in value.items()}
        _fields(value, ("$type", "items"), "tagged JSON")
        kind, items = value["$type"], value["items"]
        if kind == "tuple" and type(items) is list:
            return tuple(_decode(item) for item in items)
        if kind == "dict" and type(items) is dict:
            return {key: _decode(item) for key, item in items.items()}
    raise CheckpointError("invalid tagged JSON training metadata")


def _json_bytes(value) -> bytes:
    try:
        return (json.dumps(_encode(value), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    except RecursionError as exc:
        raise CheckpointError("training metadata is cyclic or too deeply nested") from exc


def _read_json(payload: bytes):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise CheckpointError("duplicate checkpoint JSON field")
            result[key] = value
        return result

    try:
        return _decode(json.loads(payload, object_pairs_hook=unique))
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise CheckpointError("invalid checkpoint JSON") from exc


def _python_rng_state(value) -> tuple:
    if type(value) is tuple and len(value) == 3:
        version_number, words, gaussian = value
        if (
            type(version_number) is int and version_number == 3
            and type(words) is tuple and len(words) == 625
            and all(_integer(word, _UINT32_MAX) for word in words)
            and words[-1] <= 624 and (gaussian is None or _finite(gaussian))
        ):
            return value
    raise CheckpointError("invalid Python RNG state")


def _numpy_rng_state(value) -> tuple:
    import numpy as np

    if type(value) is tuple and len(value) == 5:
        kind, words, position, cached, gaussian = value
        if (
            kind == "MT19937" and type(words) is list and len(words) == 624
            and all(_integer(word, _UINT32_MAX) for word in words)
            and _integer(position, 624) and _integer(cached, 1) and _finite(gaussian)
        ):
            return kind, np.array(words, dtype=np.uint32), position, cached, gaussian
    raise CheckpointError("invalid NumPy global RNG state")


def _generator_name(generator) -> str | None:
    import numpy as np

    if generator is None:
        return None
    if type(generator) is np.random.Generator:
        cls = type(generator.bit_generator)
        if cls.__name__ in _NUMPY_GENERATORS and cls is getattr(np.random, cls.__name__):
            return cls.__name__
    raise CheckpointError("unsupported NumPy generator")


def _generator_snapshot(value):
    import numpy as np

    if type(value) is dict:
        return {key: _generator_snapshot(item) for key, item in value.items()}
    return value.tolist() if type(value) is np.ndarray else value


def _validate_generator(state: dict | None) -> None:
    import numpy as np

    if state is None:
        return
    if type(state) is not dict or state.get("bit_generator") not in _NUMPY_GENERATORS:
        raise CheckpointError("invalid NumPy generator state")
    name = state["bit_generator"]
    reference = getattr(np.random, name)(0)

    def validate(value, exemplar):
        if type(exemplar) is dict:
            if type(value) is dict and value.keys() == exemplar.keys():
                for key, item in exemplar.items():
                    validate(value[key], item)
                return
        elif type(exemplar) is np.ndarray:
            maximum = np.iinfo(exemplar.dtype).max
            if type(value) is list and len(value) == exemplar.size and all(
                _integer(item, maximum) for item in value
            ):
                return
        elif type(exemplar) is str and type(value) is str and value == exemplar:
            return
        elif type(exemplar) is int and _integer(value, (1 << 128) - 1):
            return
        raise CheckpointError("invalid NumPy generator state")

    validate(state, reference.state)
    if (name == "MT19937" and state["state"]["pos"] > 624) or (name == "Philox" and state["buffer_pos"] > 4):
        raise CheckpointError("invalid NumPy generator cursor")
    if "has_uint32" in state and state["has_uint32"] > 1:
        raise CheckpointError("invalid NumPy generator cached draw flag")
    try:
        reference.state = state
    except (TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError("invalid NumPy generator state") from exc
    if _generator_snapshot(reference.state) != state:
        raise CheckpointError("NumPy generator state does not round-trip exactly")


def _private_directory(path: Path) -> None:
    try:
        mode = path.lstat()
    except FileNotFoundError as exc:
        raise CheckpointError(f"missing checkpoint directory: {path}") from exc
    if not stat.S_ISDIR(mode.st_mode) or mode.st_uid != os.geteuid() or mode.st_mode & 0o077:
        raise CheckpointError(f"checkpoint directory must be an owner-private real directory: {path}")


def _regular_file(path: Path, *, private: bool = True) -> BinaryIO:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except (FileNotFoundError, IsADirectoryError) as exc:
        raise CheckpointError(f"missing checkpoint payload: {path.name}") from exc
    except OSError as exc:
        if exc.errno != errno.ELOOP:
            raise
        raise CheckpointError(f"symlink checkpoint payload is not allowed: {path.name}") from exc
    try:
        entry = os.fstat(fd)
        forbidden = 0o077 if private else 0o022
        if not stat.S_ISREG(entry.st_mode) or entry.st_uid != os.geteuid() or entry.st_mode & forbidden:
            raise CheckpointError(f"unsafe permissions or file type for checkpoint payload: {path.name}")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sync_publication(root: Path) -> None:
    try:
        _sync_directory(root)
    except OSError as exc:
        raise CheckpointDurabilityError("checkpoint manifest is visible but directory fsync failed") from exc


def _write_json(stream: BinaryIO, payload: bytes) -> None:
    if stream.write(payload) != len(payload):
        raise OSError(errno.EIO, "short checkpoint JSON write")


def _atomic_payload(path: Path, write, *, hash_contents: bool = True) -> str | None:
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w+b") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
            digest = None
            if hash_contents:
                stream.seek(0)
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        os.replace(temporary, path)
        return digest
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _named(tensors: TensorInput) -> dict[str, mx.array]:
    import mlx.core as mx

    result = {}
    for key, value in tensors.items() if isinstance(tensors, Mapping) else tensors:
        if type(key) is not str or not key or "\x00" in key or key in result or not isinstance(value, mx.array):
            raise CheckpointError("expected unique names and MLX arrays in checkpoint tensors")
        result[key] = value
    return result


def _match_tensors(actual: dict[str, mx.array], expected: TensorInput, label: str) -> None:
    template = _named(expected)
    if actual.keys() != template.keys():
        raise CheckpointError(f"checkpoint {label} tensor names do not match")
    for name, value in actual.items():
        exemplar = template[name]
        if value.shape != exemplar.shape or value.dtype != exemplar.dtype:
            raise CheckpointError(f"checkpoint {label} tensor shape or dtype does not match: {name}")


def _load_tensors(stream: BinaryIO):
    import mlx.core as mx

    try:
        return mx.load(stream, format="safetensors")
    except (ValueError, RuntimeError) as exc:
        raise CheckpointError("invalid safetensors checkpoint payload") from exc


def require_unpublished(output: str | Path, updates: Iterable[int]) -> None:
    """Refuse before training when a checkpoint this run would publish already exists."""
    for update in updates:
        path = Path(output) / f"checkpoint-{update}"
        if os.path.lexists(path):
            raise FileExistsError(
                f"{path} already exists; resume from the latest valid checkpoint or use a new output directory"
            )


def save_checkpoint(
    path: str | Path, *, identity: CheckpointIdentity, progress: TrainingProgress,
    trainable: TensorInput, optimizer_tensors: TensorInput, optimizer_state: dict | None = None,
    numpy_generator: np.random.Generator | None = None,
) -> None:
    """Publish once at a completed boundary; no save may overwrite an existing path."""
    import mlx.core as mx
    import numpy as np

    root = Path(path)
    _private_directory(root.parent)
    _check_runtime(identity)
    if type(progress) is not TrainingProgress:
        raise CheckpointError("expected typed training progress")
    if optimizer_state is None:
        optimizer_state = {}
    if type(optimizer_state) is not dict:
        raise CheckpointError("optimizer metadata must be a JSON record")
    weights = _named(trainable)
    if not weights:
        raise CheckpointError("an exact checkpoint requires trainable tensors")
    tensors = {f"trainable.{key}": value for key, value in weights.items()}
    tensors.update((f"optimizer.{key}", value) for key, value in _named(optimizer_tensors).items())
    tensors[_MLX_RNG] = mx.random.state[0]
    _generator_name(numpy_generator)
    kind, words, position, cached, gaussian = np.random.get_state()
    payload = _json_bytes({
        "progress": {field.name: getattr(progress, field.name) for field in fields(progress)},
        "optimizer_state": optimizer_state,
        "python_rng": random.getstate(),
        "numpy_rng": (kind, words.tolist(), position, cached, gaussian),
        "generator_rng": None if numpy_generator is None else _generator_snapshot(numpy_generator.bit_generator.state),
    })
    if os.path.lexists(root):
        raise FileExistsError(f"{root} already exists")
    stage = Path(tempfile.mkdtemp(prefix=f".pending-{root.name}-", dir=root.parent))
    try:
        inventory = {
            _TENSORS: _atomic_payload(stage / _TENSORS, lambda stream: mx.save_safetensors(stream, tensors)),
            _STATE: _atomic_payload(stage / _STATE, lambda stream: _write_json(stream, payload)),
        }
        manifest = _json_bytes({"schema_version": _SCHEMA_VERSION, "identity": asdict(identity), "files": inventory})
        _atomic_payload(stage / _MANIFEST, lambda stream: _write_json(stream, manifest), hash_contents=False)
        _sync_directory(stage)
        if os.path.lexists(root):
            raise FileExistsError(f"{root} already exists")
        os.rename(stage, root)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    _sync_publication(root.parent)


def load_checkpoint(
    path: str | Path, *, expected_identity: CheckpointIdentity, expected_trainable: TensorInput,
    expected_optimizer: TensorInput | None = None,
) -> LoadedCheckpoint:
    """Verify and reconstruct exact state without mutating the model, optimizer or RNG.

    Supply an optimizer tensor template when the caller can predict populated slots.
    A visible manifest after a storage fault must pass validation and a new fsync.
    """
    import mlx.core as mx

    root = Path(path)
    _private_directory(root.parent)
    _private_directory(root)
    _check_runtime(expected_identity)
    with _regular_file(root / _MANIFEST) as stream:
        manifest = _fields(_read_json(stream.read()), ("schema_version", "identity", "files"), "manifest")
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != _SCHEMA_VERSION:
        raise CheckpointError("unsupported checkpoint schema version")
    identity_fields = _typed_fields(manifest["identity"], CheckpointIdentity)
    runtime = CheckpointRuntime(**_typed_fields(identity_fields["runtime"], CheckpointRuntime))
    identity = CheckpointIdentity(**(identity_fields | {"runtime": runtime}))
    if identity != expected_identity:
        raise CheckpointError("checkpoint run identity does not match")
    inventory = _fields(manifest["files"], (_STATE, _TENSORS), "file inventory")
    for digest in inventory.values():
        _digest(digest)
    with _regular_file(root / _STATE) as stream:
        payload = stream.read()
    if hashlib.sha256(payload).hexdigest() != inventory[_STATE]:
        raise CheckpointError("checkpoint state digest does not match")
    state = _fields(_read_json(payload), ("progress", "optimizer_state", "python_rng", "numpy_rng", "generator_rng"), "state")
    progress = TrainingProgress(**_typed_fields(state["progress"], TrainingProgress))
    if type(state["optimizer_state"]) is not dict:
        raise CheckpointError("invalid optimizer metadata")
    python_rng = _python_rng_state(state["python_rng"])
    numpy_rng = _numpy_rng_state(state["numpy_rng"])
    _validate_generator(state["generator_rng"])

    trainable, optimizer = {}, {}
    with _regular_file(root / _TENSORS) as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != inventory[_TENSORS]:
            raise CheckpointError("checkpoint safetensors digest does not match")
        stream.seek(0)
        tensors = _load_tensors(stream)
        mlx_rng = tensors.pop(_MLX_RNG, None)
        if mlx_rng is None or mlx_rng.shape != (2,) or mlx_rng.dtype != mx.uint32:
            raise CheckpointError("invalid checkpoint MLX RNG key")
        for key, tensor in tensors.items():
            namespace, _, name = key.partition(".")
            if not name or "\x00" in name or namespace not in ("trainable", "optimizer"):
                raise CheckpointError("invalid checkpoint tensor namespace")
            (trainable if namespace == "trainable" else optimizer)[name] = tensor
        if not trainable:
            raise CheckpointError("an exact checkpoint requires trainable tensors")
        _match_tensors(trainable, expected_trainable, "trainable")
        if expected_optimizer is not None:
            _match_tensors(optimizer, expected_optimizer, "optimizer")
        mx.eval(tensors, mlx_rng)
    _sync_publication(root)
    _sync_publication(root.parent)
    return LoadedCheckpoint(identity, progress, trainable, optimizer, state["optimizer_state"],
                            mlx_rng, python_rng, numpy_rng, state["generator_rng"])


def load_warm_start(path: str | Path, *, expected_trainable: TensorInput) -> dict[str, mx.array]:
    """Load only adapter weights; optimizer, schedule, RNG and data state stay fresh."""
    import mlx.core as mx

    target = Path(path)
    if target.suffix != ".safetensors":
        raise CheckpointError("warm-start requires a standalone safetensors adapter file")
    with _regular_file(target, private=False) as stream:
        weights = _load_tensors(stream)
        if not weights:
            raise CheckpointError("warm-start requires adapter tensors")
        _match_tensors(weights, expected_trainable, "warm-start")
        mx.eval(weights)
    return weights
