"""Frozen model, input and one-axis comparison contracts."""

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from types import MappingProxyType

from recursive_mas.catalog import style_topology
from recursive_mas.contracts import AFFINE_KV, Limits, chat_date, identity
from recursive_mlx.bundle import sha256, validate_bundle


CACHE_POLICIES = ("uncached", "latent", "decode", "ordinary")
_PACKED_CACHE = tuple(AFFINE_KV)
_ARMS = ("baseline", "candidate")
_AXES = {
    "kv": "cache", "compile": "compile_selection", "chunk": "chunk_size",
    "single_solver": "solver_only", "affine": "bundle_id", "lora": "bundle_id",
    "fused": "bundle_id", "pytorch": "backend",
}
_COMMON_FIELDS = {
    "schema", "input", "input_sha256", "chat_date", "task", "synthetic", "seed",
    "warmups", "warm_blocks", "cold_prompts", "limits", "memory_budget_bytes", "reserve_bytes",
}


@dataclass(frozen=True)
class Arm:
    bundle: Path
    bundle_id: str
    cache: str
    compile_selection: bool = False
    chunk_size: int | None = None
    solver_only: bool = False
    backend: str = "mlx"

    def semantics(self):
        return {
            "bundle_id": self.bundle_id, "cache": self.cache,
            "compile_selection": self.compile_selection, "chunk_size": self.chunk_size,
            "solver_only": self.solver_only,
            "backend": self.backend,
        }

    @property
    def id(self):
        return identity({"domain": "benchmark-arm-v2", **self.semantics()})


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
    schema: int
    comparison: str
    input: Path
    input_sha256: str
    date: str
    task: str
    synthetic: bool
    seed: int
    warmups: tuple[str, ...]
    warm_blocks: tuple[tuple[str, ...], ...]
    cold_prompts: tuple[str, ...]
    arms: Mapping[str, Arm]
    limits: Limits
    memory_budget_bytes: int
    reserve_bytes: int
    style: str = "sequential_light"
    choice_prompt: str = "standard"
    claim: str = "speed"

    @property
    def bundle(self):
        return self.arms["baseline"].bundle

    @property
    def bundle_id(self):
        return self.arms["baseline"].bundle_id

    @property
    def policies(self):
        return MappingProxyType({name: arm.cache for name, arm in self.arms.items()})

    @property
    def exact(self):
        return self.comparison in ("compile", "chunk", "pytorch") or (
            self.comparison == "kv" and self.arms["candidate"].cache not in _PACKED_CACHE
        )

    def schedule(self, cold_trial=None):
        if cold_trial is not None:
            index, separator, arm = cold_trial.partition(":")
            if (not separator or not index.isdecimal() or arm not in self.arms
                    or (self.schema == 2 and not index.isascii())):
                raise ValueError("cold-trial must be a planned index:arm")
            number = int(index)
            if not 0 <= number < len(self.cold_prompts):
                raise ValueError("cold trial index is outside the frozen protocol")
            if self.schema == 2 and index != str(number):
                raise ValueError("cold trial index must use its canonical decimal form")
            return [Trial(f"cold:{number}:{arm}", self.cold_prompts[number], -2, arm, self.arms[arm].cache)]
        rng = Random(self.seed)
        schedule = []
        for block, prompts in enumerate((self.warmups, *self.warm_blocks), start=-1):
            for pos, sample_id in enumerate(prompts):
                arms = list(self.arms)
                rng.shuffle(arms)
                schedule.extend(Trial(f"warm:{block}:{pos}:{arm}", sample_id, block, arm,
                                      self.arms[arm].cache) for arm in arms)
        return schedule


def _json(path, maximum=8 * 1024**2, *, object_pairs_hook=None):
    if not path.is_file() or path.stat().st_size > maximum:
        raise ValueError("benchmark inputs must be bounded regular JSON files")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=object_pairs_hook)


def _unique(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate field in frozen benchmark protocol")
    return row


def _path(parent, value):
    if type(value) is not str or not value:
        raise ValueError("benchmark requires explicit local paths")
    return (parent / value).resolve()


def _digest(value):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("benchmark requires a lowercase SHA-256 digest")


def _arms(raw, parent, limits):
    names = raw["arms"]
    if type(names) is not dict or set(names) != set(_ARMS):
        raise ValueError("benchmark requires baseline and candidate arms")
    arms = {}
    for name in _ARMS:
        row = names[name]
        fields = {"bundle", "bundle_id", "cache", "compile_selection", "chunk_size", "solver_only"}
        if type(row) is not dict or not fields <= row.keys() <= fields | {"backend"}:
            raise ValueError("invalid frozen benchmark arm fields")
        if any(type(row[k]) is not bool for k in ("compile_selection", "solver_only")):
            raise ValueError("compile_selection and solver_only require explicit boolean values")
        if row.get("backend", "mlx") not in ("mlx", "torch-cpu", "torch-mps"):
            raise ValueError("unsupported benchmark backend")
        cache, chunk = row["cache"], row["chunk_size"]
        if cache not in (*CACHE_POLICIES, *_PACKED_CACHE):
            raise ValueError("unsupported benchmark cache policy")
        if chunk is not None and (type(chunk) is not int or not 1 <= chunk <= limits.max_context
                                  or cache == "uncached"):
            raise ValueError("prefill chunk size requires a cached policy within the context bound")
        _digest(row["bundle_id"])
        arms[name] = Arm(**{**row, "bundle": _path(parent, row["bundle"])})

    axis = raw["comparison"]
    if type(axis) is not str or axis not in _AXES:
        raise ValueError("unsupported benchmark comparison")
    baseline, candidate = arms.values()
    before, after = baseline.semantics(), candidate.semantics()
    if axis == "pytorch":
        if (baseline.backend not in ("torch-cpu", "torch-mps") or candidate.backend != "mlx"
                or baseline.cache != "uncached" or baseline.compile_selection or baseline.solver_only
                or raw.get("style", "sequential_light") != "sequential_light"):
            raise ValueError("matched PyTorch requires a local uncached sequential-light Torch baseline and MLX candidate")
    elif baseline.backend != "mlx" or candidate.backend != "mlx":
        raise ValueError("reference backends are only valid for the matched PyTorch axis")
    if ({k for k in before if before[k] != after[k]} != {_AXES[axis]}
            or (baseline.bundle == candidate.bundle) != (baseline.bundle_id == candidate.bundle_id)):
        raise ValueError("arms must differ on exactly one comparison axis")
    if any(a.solver_only for a in arms.values()) and (
        axis != "single_solver" or baseline.solver_only
        or raw.get("style", "sequential_light") not in ("sequential_light", "sequential_scaled")
    ):
        raise ValueError("single-solver control requires recursive baseline and solver-only candidate")
    if (any(a.cache in _PACKED_CACHE for a in arms.values()) and
            axis == "kv" and (baseline.cache != "ordinary" or candidate.cache not in _PACKED_CACHE)):
        raise ValueError("lossy KV comparison requires ordinary baseline and kv4 or kv8 candidate")
    if axis == "kv" and candidate.cache in _PACKED_CACHE and candidate.chunk_size is None:
        raise ValueError("lossy KV comparison requires a shared explicit prefill chunk size")
    if axis == "compile" and baseline.compile_selection:
        raise ValueError("compile comparison requires eager baseline and compiled candidate")
    if axis == "chunk" and (baseline.chunk_size is not None or baseline.cache in _PACKED_CACHE):
        raise ValueError("chunk comparison requires a non-chunked, non-packed baseline and chunked candidate")
    return arms


def load_protocol(path):
    path = Path(path).resolve()
    raw = _json(path, 1024**2, object_pairs_hook=_unique)
    if type(raw) is not dict or type(raw.get("schema")) is not int or raw["schema"] not in (1, 2):
        raise ValueError("invalid frozen benchmark protocol fields")
    schema = raw["schema"]
    extra = {"bundle", "bundle_id", "policies"} if schema == 1 else {"comparison", "arms"}
    if not _COMMON_FIELDS | extra <= raw.keys() <= _COMMON_FIELDS | extra | (
            {"style", "choice_prompt", "claim"} if schema == 2 else set()):
        raise ValueError("invalid frozen benchmark protocol fields")
    claim = raw.get("claim", "speed")
    if claim not in ("speed", "capacity"):
        raise ValueError("protocol claim must be speed or capacity")
    style = raw.get("style", "sequential_light")
    choice_prompt = raw.get("choice_prompt", "standard")
    if choice_prompt not in ("standard", "gpqa") or (choice_prompt != "standard" and (
            raw.get("task") != "choice" or style not in ("sequential_light", "sequential_scaled"))):
        raise ValueError("the GPQA choice prompt applies only to the sequential choice task")
    style_topology(style)
    if type(raw["synthetic"]) is not bool or type(raw["seed"]) is not int:
        raise ValueError("benchmark requires an explicit synthetic flag and integer seed")
    if any(type(raw[key]) is not int or raw[key] <= 0 for key in ("memory_budget_bytes", "reserve_bytes")):
        raise ValueError("benchmark requires explicit positive memory budget and reserve")
    if schema == 2 and (
        type(raw["limits"]) is not dict or raw["limits"].keys() != asdict(Limits()).keys()
        or max(raw["memory_budget_bytes"], raw["reserve_bytes"]) >= 2**63
    ):
        raise ValueError("benchmark requires an explicit, bounded execution envelope")
    limits = Limits(**raw["limits"])
    if raw["task"] not in ("math", "choice"):
        raise ValueError("unsupported benchmark task")
    if schema == 1:
        policies = raw["policies"]
        if (type(policies) is not dict or set(policies) != set(_ARMS)
                or any(policy not in CACHE_POLICIES for policy in policies.values())
                or policies["baseline"] == policies["candidate"]):
            raise ValueError("benchmark requires two distinct supported cache policies")
        bundle = (path.parent / raw["bundle"]).resolve()
        arms = {name: Arm(bundle, raw["bundle_id"], policies[name]) for name in _ARMS}
    else:
        arms = _arms(raw, path.parent, limits)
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
    if schema == 2 and (len(set(warmups)) != len(warmups) or set(warmups).intersection(seen)
                        or len(set(cold)) != len(cold)):
        raise ValueError("benchmark requires disjoint unique warmups and unique cold prompt IDs")
    source = _path(path.parent, raw["input"]) if schema == 2 else (path.parent / raw["input"]).resolve()
    if not source.is_file() or source.stat().st_size > 8 * 1024**2 or sha256(source) != raw["input_sha256"]:
        raise ValueError("benchmark input hash mismatch")
    return Protocol(
        identity(raw), schema, raw.get("comparison", "kv"), source, raw["input_sha256"], chat_date(raw["chat_date"]),
        raw["task"], raw["synthetic"], raw["seed"], tuple(warmups), tuple(map(tuple, blocks)), tuple(cold),
        MappingProxyType(arms),
        limits, raw["memory_budget_bytes"], raw["reserve_bytes"], style, choice_prompt, claim,
    )


def planned_ids(protocol):
    return set(protocol.warmups).union(protocol.cold_prompts, *protocol.warm_blocks)


def load_bundles(protocol, names, *, check=lambda: None):
    bundles = {}
    for name in names:
        arm = protocol.arms[name]
        if arm.bundle_id in bundles:
            continue
        data, root, actual_id = validate_bundle(arm.bundle, schema=2)
        check()
        if actual_id != arm.bundle_id:
            raise ValueError("benchmark bundle differs from the frozen protocol")
        if data["link_origin"] == "training_seed":
            raise ValueError("training-seed bundles are not inference candidates")
        if data["style"] != protocol.style:
            raise ValueError("benchmark bundle is not the frozen collaboration style")
        bundles[actual_id] = (data, root)
    return bundles


def _model_files(data, role):
    prefix = Path(role["model"]).as_posix() + "/"
    if prefix == "./":
        raise ValueError("benchmark role model requires a dedicated artifact directory")
    return {name[len(prefix):]: sha for name, sha in data["files"].items() if name.startswith(prefix)}


def _role_identity(row, files, root, inventory):
    adapter = row.get("adapter")
    adapter_metadata = _json(root / adapter / "adapter_manifest.json", 1024**2) if adapter else None
    return {
        "revision": row["revision"], "logical_width": row["hidden_size"],
        "base_files_sha256": identity(files),
        "effective_model": row["effective_model"], "weight_policy": row["weight_policy"],
        "config_sha256": files["config.json"],
        "conversion_sha256": files.get("conversion.json"),
        "fusion_sha256": files.get("fusion.json"),
        "adapter_sha256": adapter_metadata["adapter_sha256"] if adapter_metadata else None,
        "adapter_manifest_sha256": inventory[(Path(adapter) / "adapter_manifest.json").as_posix()]
        if adapter else None,
        "adapter_base_sha256": row.get("adapter_base_sha256"),
    }


def _check_conversion(files, before, after, roots):
    source = _json(roots[0] / before["model"] / "config.json", 1024**2)
    converted = _json(roots[1] / after["model"] / "config.json", 1024**2)
    left, right = files
    proof = _json(roots[1] / after["model"] / "conversion.json")
    if (proof.get("source_files") != left or proof.get("source_sha256") != identity(left)
            or before["revision"] != after["revision"]
            or before["hidden_size"] != after["hidden_size"]):
        raise ValueError("affine conversion source differs from the frozen baseline role")
    for key in ("quantization", "quantization_config"):
        converted.pop(key, None)
    rope = source.get("rope_parameters")
    if rope is not None:
        if not isinstance(rope, dict) or "rope_theta" not in rope:
            raise ValueError("invalid affine conversion RoPE configuration")
        scaling = {k: v for k, v in rope.items() if k != "rope_theta"}
        source.update(rope_theta=rope["rope_theta"],
                      rope_scaling=None if scaling.get("rope_type") == "default" else scaling)
    # The converter may add an index or repack shards, not a distinct tokenizer/template.
    def unchanged(files):
        return {n: k for n, k in files.items() if not n.endswith(".safetensors")
                and n not in ("config.json", "model.safetensors.index.json", "conversion.json")}

    if (source != converted or unchanged(left) != unchanged(right)
            or not {sha for n, sha in right.items() if n.endswith(".safetensors")}.difference(
                sha for n, sha in left.items() if n.endswith(".safetensors")
            )):
        raise ValueError("affine conversion changed effective config/tokenizer or did not change weights")


def describe_comparison(protocol, bundles):
    """Resolve per-role and per-link changes from hash-verified files, not report claims."""
    baseline, candidate = protocol.arms.values()
    (a, aroot), (b, broot) = bundles[baseline.bundle_id], bundles[candidate.bundle_id]
    axis = protocol.comparison
    if a["roles"].keys() != b["roles"].keys() or a["link_lineage"].keys() != b["link_lineage"].keys():
        raise ValueError("compared bundles must contain the same roles and links")
    roles = {}
    for name, old in a["roles"].items():
        new = b["roles"][name]
        left = _model_files(a, old)
        right = left if a is b else _model_files(b, new)
        before = _role_identity(old, left, aroot, a["files"])
        after = before if a is b else _role_identity(new, right, broot, b["files"])
        delta = "unchanged"
        if before != after:
            if (axis == "affine" and before["weight_policy"] == "float"
                    and after["weight_policy"] in ("affine4-g64", "affine8-g64")
                    and not (before["adapter_sha256"] or after["adapter_sha256"])):
                _check_conversion((left, right), old, new, (aroot, broot))
                after["conversion_source_sha256"] = before["base_files_sha256"]
                delta = "affine"
            elif (axis == "lora" and left == right and old["revision"] == new["revision"]
                  and before["adapter_sha256"] is None and after["adapter_sha256"] is not None):
                delta = "lora_enabled"
            elif (axis == "fused" and before["adapter_sha256"] is not None and after["fusion_sha256"] is not None
                  and after["adapter_sha256"] is None and old["revision"] == new["revision"]):
                proof = _json(broot / new["model"] / "fusion.json", 8 * 1024**2)
                if (proof["source_files"] != left or proof["base_sha256"] != before["adapter_base_sha256"]
                        or proof["adapter_sha256"] != before["adapter_sha256"]
                        or proof["adapter_manifest_sha256"] != before["adapter_manifest_sha256"]
                        or proof["role"] != name):
                    raise ValueError("fusion lineage must bind the frozen unfused baseline role")
                delta = "requantized" if proof["quantization"] is not None else "fused_float"
            else:
                raise ValueError(f"unattributable {axis} model change for role {name}")
        roles[name] = {"baseline": before, "candidate": after, "delta": delta}
    if axis in ("affine", "lora", "fused") and all(row["delta"] == "unchanged" for row in roles.values()):
        raise ValueError("distinct bundles do not contain the frozen model change")
    if axis in ("lora", "fused") and b["link_origin"] != "trained":
        raise ValueError("adaptation/fusion comparison requires verified retrained links")

    def link_identity(data, name):
        marker = data.get("training_provenance", {}).get(name)
        return {**data["link_lineage"][name],
                "training_marker_sha256": data["files"][marker] if marker else None}

    links = {}
    for name in a["link_lineage"]:
        before, after = link_identity(a, name), link_identity(b, name)
        weights_changed = before["sha256"] != after["sha256"]
        if axis == "affine" and weights_changed:
            raise ValueError("affine comparison must keep all link weights unchanged")
        links[name] = {
            "baseline": before, "candidate": after, "weights_changed": weights_changed,
            "endpoints_changed": any(before[k] != after[k] for k in ("source", "target")),
        }
    return {
        "axis": axis,
        "gate": ("held_out_and_downstream_links" if axis in ("lora", "fused")
                 else "exact_tokens_and_work" if protocol.exact else "task_quality"),
        "attribution": {"lora": "lora_and_retrained_links", "fused": "fusion_and_retrained_links",
                        "pytorch": "same_host_backend_and_device"}.get(axis, axis),
        "equal_work": protocol.exact,
        "arms": {name: {"arm_id": arm.id, **arm.semantics()} for name, arm in protocol.arms.items()},
        "roles": roles, "links": links,
    }
