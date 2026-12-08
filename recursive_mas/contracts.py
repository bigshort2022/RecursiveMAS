"""Dependency-free bounded execution contracts."""

import hashlib
import json
import math
import re
import time

from dataclasses import asdict, dataclass, field

from recursive_mas.catalog import style_topology


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identity(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("expected lowercase SHA-256 digest")


_CHAT_DATE = re.compile(
    r"(0[1-9]|[12][0-9]|3[01]) (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) [0-9]{4}"
)


def chat_date(text):
    """A chat-template date_string in the Llama-3.x form "DD Mon YYYY", e.g. "26 Jul 2024"."""
    if not isinstance(text, str) or not _CHAT_DATE.fullmatch(text):
        raise ValueError('chat date must look like "26 Jul 2024"')
    return text


class Cancelled(RuntimeError):
    """Cooperative cancellation; process exit remains the owner’s responsibility."""


@dataclass(frozen=True)
class Limits:
    rounds: int = 1
    latent_steps: int = 4
    max_tokens: int = 32
    max_context: int = 2048
    max_samples: int = 1
    timeout_s: float = 120.0

    def __post_init__(self):
        for name, maximum in (
            ("rounds", 16),
            ("latent_steps", 256),
            ("max_tokens", 4096),
            ("max_context", 32768),
            ("max_samples", 10000),
        ):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"{name} must be an integer in 1..{maximum}")
        if (
            type(self.timeout_s) not in (int, float)
            or not math.isfinite(self.timeout_s)
            or self.timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive")


class Budget:
    def __init__(self, limits, clock=time.monotonic, cancelled=lambda: False, *, deadline=None):
        self.limits, self.clock, self.cancelled = limits, clock, cancelled
        self.deadline = clock() + limits.timeout_s if deadline is None else deadline

    def check(self, context=0):
        if self.cancelled():
            raise Cancelled("cancellation requested")
        if self.clock() >= self.deadline:
            raise TimeoutError("execution deadline exceeded")
        if context > self.limits.max_context:
            raise ValueError("context budget exceeded; input was not truncated")


AFFINE_KV = {"kv4": 4, "kv8": 8}
CACHE_POLICIES = ("uncached", "latent", "decode", "ordinary", *AFFINE_KV)


@dataclass(frozen=True)
class ResolvedProfile:
    artifact_hash: str
    runtime_hash: str
    prompt_policy: str
    style: str = "sequential_light"
    task: str = "math"
    cache: str = "uncached"
    precision: str = "artifact"
    decoder_policy: str = "greedy-eos-answer-retry-v1"
    prefill_chunk_size: int | None = None
    batch_size: int = 1
    prefix_bytes: int = 0

    def __post_init__(self):
        _digest(self.artifact_hash)
        _digest(self.runtime_hash)
        style_topology(self.style)
        if self.task not in ("math", "choice"):
            raise ValueError("unsupported native style/task")
        if self.cache not in CACHE_POLICIES:
            raise ValueError("unsupported native cache policy")
        if self.prefill_chunk_size is not None and (
            self.cache == "uncached" or type(self.prefill_chunk_size) is not int
            or not 1 <= self.prefill_chunk_size <= 32768
        ):
            raise ValueError("prefill chunk size requires a cached policy and 1..32768 positions")

    @property
    def id(self):
        return identity({"domain": "generation-profile-v2", **asdict(self)})


@dataclass(frozen=True)
class GenerationRun:
    profile: ResolvedProfile
    input_hash: str
    limits: Limits
    seed: int = 0
    replicate: str = "default"
    memory_budget_bytes: int = 0
    reserve_bytes: int = 0

    def __post_init__(self):
        _digest(self.input_hash)

    @property
    def id(self):
        return identity({
            "domain": "generation-run-v2",
            "profile": self.profile.id,
            "input": self.input_hash,
            "limits": asdict(self.limits),
            "seed": self.seed,
            "replicate": self.replicate,
            "memory_budget_bytes": self.memory_budget_bytes,
            "reserve_bytes": self.reserve_bytes,
        })


@dataclass(frozen=True)
class EvaluationReference:
    result_hash: str
    gold_hash: str
    evaluator_hash: str

    def __post_init__(self):
        for value in (self.result_hash, self.gold_hash, self.evaluator_hash):
            _digest(value)

    @property
    def id(self):
        return identity({"domain": "evaluation-v2", **asdict(self)})


@dataclass(frozen=True)
class Qualification:
    profile: ResolvedProfile
    hardware: str
    evaluator_hash: str
    policy_hash: str
    limits: Limits

    def __post_init__(self):
        _digest(self.evaluator_hash)
        _digest(self.policy_hash)

    @property
    def key(self):
        return identity({
            "domain": "qualification-v2",
            "profile": self.profile.id,
            "hardware": self.hardware,
            "evaluator": self.evaluator_hash,
            "policy": self.policy_hash,
            "limits": asdict(self.limits),
        })

    def covers(self, run, *, hardware):
        return (
            self.hardware == hardware
            and self.profile == run.profile
            and all(getattr(run.limits, name) <= bound for name, bound in asdict(self.limits).items())
        )


@dataclass(frozen=True)
class RunRequest:
    operation: str
    limits: Limits = field(default_factory=Limits)
    bundle: str | None = None
    input: str | None = None
    output: str | None = None
    config: str | None = None
    memory_budget_bytes: int = 0
    reserve_bytes: int = 4 * 1024**3
    cancel_grace_s: float = 5
    dry_run: bool = False
    allow_unqualified: bool = False
    chat_date: str | None = None
    task: str = "math"
    cache: str = "uncached"
    compile_selection: bool = False
    prefill_chunk_size: int | None = None
    stream_tokens: bool = False
    replicate: str = "default"
    choice_prompt: str = "standard"
    benchmark_trial: str | None = None
    evaluation_plan: str | None = None

    batch_size: int = 1
    prefix_bytes: int = 0
    adapter: str | None = None
    link_kind: str | None = None
    in_dim: int | None = None
    out_dim: int | None = None
    bits: int | None = None
    keep_float: tuple[str, ...] = ()
    soak_arm: str = "candidate"
    soak_duration_s: float = 1800.0
    soak_trial_limit: int = 10000

    def __post_init__(self):
        if self.operation not in {
            "infer", "smoke", "benchmark", "soak", "migrate", "seal", "convert", "quantize", "fuse",
            "role_train", "inner_train", "outer_train",
        }:
            raise ValueError("unsupported operation")
        for name in ("memory_budget_bytes", "reserve_bytes"):
            value = getattr(self, name)
            minimum = int(name == "reserve_bytes")
            if type(value) is not int or not minimum <= value < 2**63:
                raise ValueError(f"invalid {name}")
        if type(self.cancel_grace_s) not in (float, int) or not 0 <= self.cancel_grace_s <= 60:
            raise ValueError("cancel_grace_s must be within 0..60")
        if self.chat_date is not None:
            chat_date(self.chat_date)
        if self.task not in ("math", "choice"):
            raise ValueError("unsupported native inference task")
        if self.choice_prompt not in ("standard", "gpqa") or (
            self.choice_prompt != "standard" and (self.operation != "infer" or self.task != "choice")
        ):
            raise ValueError("the GPQA choice prompt requires choice-task inference")
        if self.cache not in CACHE_POLICIES:
            raise ValueError("unsupported native cache policy")
        if self.prefill_chunk_size is not None and (
            self.operation not in ("infer", "smoke") or self.cache == "uncached"
            or type(self.prefill_chunk_size) is not int
            or not 1 <= self.prefill_chunk_size <= min(self.limits.max_context, 32768)
        ):
            raise ValueError("prefill chunk size requires cached inference within the context bound")
        if type(self.batch_size) is not int or not 1 <= self.batch_size <= 8:
            raise ValueError("batch size must be an integer within 1..8")
        if type(self.prefix_bytes) is not int or not 0 <= self.prefix_bytes <= 512 * 1024**2:
            raise ValueError("prefix pool cap must be within 0..512 MiB")
        if (self.batch_size != 1 or self.prefix_bytes) and (self.operation != "infer" or self.cache != "ordinary"):
            raise ValueError("batch and prefix candidates require ordinary cached inference")
        if self.batch_size != 1 and (self.prefix_bytes or self.compile_selection or self.stream_tokens):
            raise ValueError("batched candidates do not combine with prefix reuse, compile or token streaming")
        if type(self.stream_tokens) is not bool or (
            self.stream_tokens and self.operation not in ("infer", "smoke")
        ):
            raise ValueError("token streaming is only available for inference and smoke")
        if not isinstance(self.replicate, str) or not 1 <= len(self.replicate) <= 128:
            raise ValueError("invalid replicate")
        if self.operation == "infer" and not all((self.bundle, self.input, self.output)):
            raise ValueError("infer requires bundle, input and output paths")
        if self.operation == "migrate" and not all((self.bundle, self.output)):
            raise ValueError("migration requires source and destination")
        if self.operation == "seal" and not all((self.config, self.output)):
            raise ValueError("seal requires a local layout and prepared asset root")
        if self.operation in ("benchmark", "soak", "role_train", "inner_train", "outer_train") and not all((self.config, self.output)):
            raise ValueError("operation requires a local config and a private output root")
        if self.operation == "quantize" and (
            self.bits not in (4, 8) or not all((self.input, self.output))
        ):
            raise ValueError("quantization requires a local source, new output and 4 or 8 bits")
        if self.operation == "fuse" and (
            self.bits not in (None, 4, 8) or not all((self.input, self.adapter, self.output))
        ):
            raise ValueError("fusion requires a local base, adapter and new output directory")
        if (not isinstance(self.keep_float, (tuple, list)) or len(self.keep_float) > 512
                or any(type(x) is not str or not 1 <= len(x) <= 256 for x in self.keep_float)
                or (self.keep_float and self.operation != "quantize")):
            raise ValueError("bounded float exceptions are only accepted for affine conversion")
        if self.operation == "soak" and (
            self.soak_arm not in ("baseline", "candidate")
            or type(self.soak_duration_s) not in (int, float) or not 0 < self.soak_duration_s <= 12 * 3600
            or type(self.soak_trial_limit) is not int or not 1 <= self.soak_trial_limit <= 100000
        ):
            raise ValueError("soak requires a bounded arm, duration and trial cap")
        if self.evaluation_plan is not None and (
            self.operation != "benchmark" or not isinstance(self.evaluation_plan, str) or not self.evaluation_plan
        ):
            raise ValueError("an evaluation plan binds only benchmark generation")
        if self.dry_run and self.operation != "infer":
            raise ValueError("dry-run is only supported for inference preflight")
        if self.operation == "convert" and not self.config:
            if self.link_kind not in ("inner", "outer") or not all((self.input, self.output)):
                raise ValueError("link conversion requires a kind, source and destination")
            if any(type(n) is not int or n <= 0 for n in (self.in_dim, self.out_dim)):
                raise ValueError("link conversion requires positive dimensions")


@dataclass(frozen=True)
class RunOutcome:
    status: str
    elapsed_s: float
    worker_exit: int | None
    result: dict | None = None
    error: dict | None = None
