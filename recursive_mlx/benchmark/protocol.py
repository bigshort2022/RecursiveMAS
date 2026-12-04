"""Immutable inputs and finite schedules for matched cache comparisons."""

import json
from dataclasses import dataclass
from pathlib import Path
from random import Random

from recursive_mas.contracts import Limits, chat_date, identity
from recursive_mlx.bundle import sha256


CACHE_POLICIES = ("uncached", "latent", "decode", "ordinary")


@dataclass(frozen=True)
class Trial:
    id: str
    sample_id: str
    block: int
    arm: str
    cache: str


@dataclass(frozen=True)
class Protocol:
    id: str
    bundle: Path
    bundle_id: str
    input: Path
    input_sha256: str
    date: str
    task: str
    synthetic: bool
    seed: int
    warmups: tuple[str, ...]
    warm_blocks: tuple[tuple[str, ...], ...]
    cold_prompts: tuple[str, ...]
    policies: dict
    limits: Limits
    memory_budget_bytes: int
    reserve_bytes: int

    def schedule(self, cold_trial=None):
        if cold_trial is not None:
            index, separator, arm = cold_trial.partition(":")
            if not separator or not index.isdecimal() or arm not in self.policies:
                raise ValueError("cold-trial must be a planned index:arm")
            number = int(index)
            if not 0 <= number < len(self.cold_prompts):
                raise ValueError("cold trial index is outside the frozen protocol")
            return [Trial(f"cold:{number}:{arm}", self.cold_prompts[number], -2, arm, self.policies[arm])]
        rng = Random(self.seed)
        schedule = []
        for block, prompts in enumerate((self.warmups, *self.warm_blocks), start=-1):
            for pos, sample_id in enumerate(prompts):
                arms = list(self.policies)
                rng.shuffle(arms)
                schedule.extend(Trial(f"warm:{block}:{pos}:{arm}", sample_id, block, arm,
                                      self.policies[arm]) for arm in arms)
        return schedule


def _json(path, maximum=8 * 1024**2):
    if not path.is_file() or path.stat().st_size > maximum:
        raise ValueError("benchmark inputs must be bounded regular JSON files")
    return json.loads(path.read_text(encoding="utf-8"))


def load_protocol(path):
    path = Path(path).resolve()
    raw = _json(path, 1024**2)
    expected = {
        "schema", "bundle", "bundle_id", "input", "input_sha256", "chat_date", "task",
        "synthetic", "seed", "warmups", "warm_blocks", "cold_prompts", "policies",
        "limits", "memory_budget_bytes", "reserve_bytes",
    }
    if type(raw) is not dict or set(raw) != expected or raw["schema"] != 1:
        raise ValueError("invalid frozen benchmark protocol fields")
    if type(raw["synthetic"]) is not bool or type(raw["seed"]) is not int:
        raise ValueError("benchmark requires an explicit synthetic flag and integer seed")
    if any(type(raw[key]) is not int or raw[key] <= 0 for key in ("memory_budget_bytes", "reserve_bytes")):
        raise ValueError("benchmark requires explicit positive memory budget and reserve")
    limits = Limits(**raw["limits"])
    if raw["task"] not in ("math", "choice"):
        raise ValueError("unsupported benchmark task")
    policies = raw["policies"]
    if (type(policies) is not dict or set(policies) != {"baseline", "candidate"}
            or any(policy not in CACHE_POLICIES for policy in policies.values())
            or policies["baseline"] == policies["candidate"]):
        raise ValueError("benchmark requires two distinct supported cache policies")
    warmups = raw["warmups"]
    blocks = raw["warm_blocks"]
    cold = raw["cold_prompts"]

    def ids(values):
        return type(values) is list and all(isinstance(s, str) and 0 < len(s) <= 256 for s in values)

    if (not ids(warmups) or len(warmups) > 16 or not ids(cold) or len(cold) > 100
            or type(blocks) is not list or not 1 <= len(blocks) <= 64
            or not all(ids(block) and block for block in blocks)
            or sum(map(len, blocks)) > 1000):
        raise ValueError("benchmark schedule exceeds prompt, warmup or trial bounds")
    seen = [sample for block in blocks for sample in block]
    if len(seen) != len(set(seen)):
        raise ValueError("warm timing blocks must use distinct prompt IDs")
    bundle = (path.parent / raw["bundle"]).resolve()
    source = (path.parent / raw["input"]).resolve()
    if not source.is_file() or source.stat().st_size > 8 * 1024**2 or sha256(source) != raw["input_sha256"]:
        raise ValueError("benchmark input hash mismatch")
    return Protocol(
        identity(raw), bundle, raw["bundle_id"], source, raw["input_sha256"], chat_date(raw["chat_date"]),
        raw["task"], raw["synthetic"], raw["seed"], tuple(warmups), tuple(map(tuple, blocks)), tuple(cold),
        {key: policies[key] for key in ("baseline", "candidate")},
        limits, raw["memory_budget_bytes"], raw["reserve_bytes"],
    )
