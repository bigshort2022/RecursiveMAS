"""Strict local configuration for the bounded role-SFT worker."""

import json
import math
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from recursive_mas.contracts import chat_date, identity

ROLES = ("planner", "critic", "solver")
_LAYER_PATH = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*(?:\.[a-zA-Z_][a-zA-Z_0-9]*)*")


def _local(root, value, *, directory):
    if type(value) is not str or not value.strip() or "://" in value:
        raise ValueError("training inputs must be explicit local paths")
    path = root / value
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"training input must be a pre-acquired local {'directory' if directory else 'file'}")
    return path.resolve(strict=True)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate training configuration key")
        result[key] = value
    return result


@dataclass(frozen=True, slots=True)
class RoleConfig:
    role: str
    model_dir: Path
    dataset: Path
    microsteps: int
    task: str = "math"
    seed: int = 0
    split_seed: int = 0
    solver_pre_question: bool = False
    chat_date: str = "26 Jul 2024"
    max_length: int = 1024
    batch_size: int = 1
    accumulation_steps: int = 1
    eval_every: int = 0
    checkpoint_every: int = 0
    rank: int = 8
    scale: float = 20.0
    dropout: float = 0.0
    num_layers: int | None = None
    targets: tuple[str, ...] = ("self_attn.q_proj", "self_attn.v_proj")
    optimizer: str = "adamw"
    learning_rate: float = 1e-4
    schedule: str = "constant"
    recompute: bool = False
    resume: Path | None = None
    warm_start: Path | None = None

    @classmethod
    def read(cls, path):
        path = Path(path)
        if not path.is_file() or path.stat().st_size > 64 * 1024:
            raise ValueError("training configuration must be an explicit local JSON file of at most 64 KiB")
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        required = {"role", "model_dir", "dataset", "microsteps"}
        if type(data) is not dict or not required <= data.keys() <= {field.name for field in fields(cls)}:
            raise ValueError("invalid role training configuration fields")
        for name in ("model_dir", "dataset", "resume", "warm_start"):
            if name in required or data.get(name) is not None:
                data[name] = _local(path.resolve().parent, data[name], directory=name != "dataset")
        if "targets" in data:
            if type(data["targets"]) is not list:
                raise ValueError("targets must be an array of exact block-relative paths")
            data["targets"] = tuple(data["targets"])
        return cls(**data)

    def __post_init__(self):
        if self.role not in ROLES or self.task not in ("math", "choice"):
            raise ValueError("unsupported native role or task")
        if self.optimizer not in ("adam", "adamw") or self.schedule not in ("constant", "cosine"):
            raise ValueError("unsupported role optimizer or learning-rate schedule")
        if self.resume is not None and self.warm_start is not None:
            raise ValueError("exact resume and warm_start are mutually exclusive")
        if type(self.recompute) is not bool or self.recompute:
            raise ValueError("role gradient recomputation is not qualified; recompute must be false")
        if type(self.solver_pre_question) is not bool:
            raise ValueError("solver_pre_question must be boolean")
        chat_date(self.chat_date)
        for name, low, high in (
            ("seed", 0, 2**32 - 1), ("split_seed", 0, 2**32 - 1), ("microsteps", 1, 10_000),
            ("max_length", 2, 32_768), ("batch_size", 1, 32), ("accumulation_steps", 1, 1024),
            ("eval_every", 0, 10_000), ("checkpoint_every", 0, 10_000), ("rank", 1, 256),
        ):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in {low}..{high}")
        if self.num_layers is not None and (type(self.num_layers) is not int or not 1 <= self.num_layers <= 1024):
            raise ValueError("num_layers must select at least one block")
        for name in ("microsteps", "eval_every", "checkpoint_every"):
            if getattr(self, name) % self.accumulation_steps:
                raise ValueError(f"{name} must divide into complete accumulation windows")
        for name in ("scale", "dropout", "learning_rate"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not (0 < self.scale <= 1e4 and 0 <= self.dropout < 1 and 0 < self.learning_rate <= 1):
            raise ValueError("invalid scale, dropout or learning_rate")
        if (not self.targets or len(self.targets) > 16
                or any(type(key) is not str or not _LAYER_PATH.fullmatch(key) for key in self.targets)
                or len(set(self.targets)) != len(self.targets)):
            raise ValueError("targets must be distinct exact block-relative paths")

    @property
    def effective(self):
        """Exclude source locations and restart mechanism from exact-state identity."""
        return {key: value for key, value in asdict(self).items()
                if key not in {"model_dir", "dataset", "resume", "warm_start"}}

    @property
    def sha256(self):
        return identity({"domain": "role-sft-config-v1", **self.effective})
