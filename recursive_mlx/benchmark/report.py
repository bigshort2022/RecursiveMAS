"""Paired statistical gates for frozen benchmark evidence; no execution or I/O."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import ceil, comb, expm1, floor, fsum, isfinite, log, log1p
from random import Random
from sys import float_info
from typing import Literal


GateStatus = Literal["pass", "fail", "inconclusive", "synthetic-only"]
QUALITY_MARGIN = 0.01
_ALPHA = 0.05
_MIN_WARM_PROMPTS = 100
_MIN_WARM_BLOCKS = 5
_MIN_COLD_PAIRS = 10
_MIN_WARMUPS = 2
_MIN_BOOTSTRAP_DRAWS = 500
_MEDIAN_SPEEDUP = 1.20
_LOWER_SPEEDUP = 1.10
_MAX_TAIL_RATIO = 1.05


@dataclass(frozen=True, slots=True)
class QualityReport:
    status: GateStatus
    distinct_prompts: int
    both_correct: int
    both_wrong: int
    wins: int
    losses: int
    baseline_missing: int
    candidate_missing: int
    loss_upper95: float | None


def exact_upper_loss_bound(losses: int, distinct_prompts: int) -> float:
    """One-sided 95% Clopper–Pearson upper limit on the loss probability."""
    if (type(losses) is not int or type(distinct_prompts) is not int
            or distinct_prompts <= 0 or not 0 <= losses <= distinct_prompts):
        raise ValueError("need 0 <= losses <= distinct_prompts and distinct_prompts > 0")
    if losses == 0:
        return -expm1(log(_ALPHA) / distinct_prompts)
    if losses == distinct_prompts:
        return 1.0

    # Solve BinomialCDF(losses; n, p) = alpha. At p >= losses/n, the
    # probabilities decrease as we walk down from losses, so summing them
    # relative to the probability at losses is numerically stable.
    n, k = distinct_prompts, losses
    low, high = k / n, 1.0
    log_alpha = log(_ALPHA)
    log_combinations = log(comb(n, k))
    while (mid := (low + high) / 2) != low and mid != high:
        log_cdf = (log_combinations + k * log(mid) + (n - k) * log1p(-mid)
                   + log(fsum(_relative_binomial_terms(n, k, (1.0 - mid) / mid))))
        if log_cdf > log_alpha:
            low = mid
        else:
            high = mid
    return high


def _relative_binomial_terms(n: int, k: int, odds: float) -> Iterable[float]:
    term = 1.0
    yield term
    for i in range(k, 0, -1):
        term *= i * odds / (n - i + 1)
        if not term:
            break
        yield term


# The fewest distinct prompts whose zero-loss bound can pass the quality gate (299 at alpha 0.05, margin 1%).
MIN_QUALITY_PROMPTS = next(n for n in range(1, 10_000) if exact_upper_loss_bound(0, n) <= QUALITY_MARGIN)
REAL_SOAK_SECONDS = 1800
# Model load, compilation, warmup and teardown that the soak's absolute deadline must also cover.
SOAK_TIMEOUT_ALLOWANCE_S = 600


def paired_quality(
    prompt_ids: Iterable[str],
    baseline: Mapping[str, bool | None],
    candidate: Mapping[str, bool | None],
    *,
    synthetic: bool,
) -> QualityReport:
    """Evaluate one primary task on one frozen set of distinct prompt IDs.

    Submit one verdict per arm and prompt, not deterministic replicates. A
    completed but incorrect/unparseable answer is False; a missing or failed
    generation is None or an absent key. For the conservative upper bound,
    charge unknown baseline verdicts as correct and unknown candidate verdicts
    as wrong. Wins do not cancel losses. 'Fail' requires the lower bound on
    fully observed losses to exceed the margin; otherwise an upper limit that
    cannot establish non-inferiority is inconclusive.
    """
    expected = set()
    for prompt in prompt_ids:
        if not isinstance(prompt, str) or not prompt.strip() or prompt in expected:
            raise ValueError("quality requires distinct nonempty prompt IDs")
        expected.add(prompt)
    if not expected.issuperset(baseline) or not expected.issuperset(candidate):
        raise ValueError("quality observation outside the frozen prompt set")

    both_correct = both_wrong = wins = losses = observed_losses = 0
    baseline_missing = candidate_missing = 0
    for prompt in expected:
        base, cand = baseline.get(prompt), candidate.get(prompt)
        if (base is not None and type(base) is not bool) or (cand is not None and type(cand) is not bool):
            raise ValueError("quality verdicts must be bool or None")
        baseline_missing += base is None
        candidate_missing += cand is None
        if base is not False:
            if cand is True:
                both_correct += 1
            else:
                losses += 1
                observed_losses += base is True and cand is False
        elif cand is True:
            wins += 1
        else:
            both_wrong += 1

    n = len(expected)
    upper = exact_upper_loss_bound(losses, n) if n else None
    status: GateStatus = "inconclusive"
    if synthetic:
        status = "synthetic-only"
    elif upper is not None and upper <= QUALITY_MARGIN:
        status = "pass"
    elif n and observed_losses / n > QUALITY_MARGIN:
        lower = 1 - exact_upper_loss_bound(n - observed_losses, n)
        if lower > QUALITY_MARGIN:
            status = "fail"
    return QualityReport(status, n, both_correct, both_wrong, wins, losses,
                         baseline_missing, candidate_missing, upper)


@dataclass(frozen=True, slots=True)
class TimingPair:
    """One scheduled pair; use None for a failed, reused, or absent arm."""

    prompt_id: str
    baseline_seconds: float | None
    candidate_seconds: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.prompt_id, str) or not self.prompt_id.strip():
            raise ValueError("a timing pair needs a nonempty prompt ID")
        for seconds in (self.baseline_seconds, self.candidate_seconds):
            if seconds is not None and (
                type(seconds) not in (int, float) or not 0 < seconds <= float_info.max
            ):
                raise ValueError("timing must be a positive finite duration or None")
        if self.baseline_seconds is not None and self.candidate_seconds is not None:
            if not isfinite(max(self.baseline_seconds, self.candidate_seconds)
                            / min(self.baseline_seconds, self.candidate_seconds)):
                raise ValueError("ratio of paired durations must be finite")


@dataclass(frozen=True, slots=True)
class TimingReport:
    status: GateStatus
    warmups: int
    warm_blocks: int
    distinct_warm_prompts: int
    warm_pairs: int
    cold_pairs: int
    incomplete_warm_pairs: int
    incomplete_cold_pairs: int
    median_speedup: float | None
    median_speedup_lower95: float | None
    p95_ratio: float | None
    p95_ratio_upper95: float | None
    cold_median_speedup: float | None
    cold_p95_ratio: float | None
    seed: int
    resamples: int


_Trial = tuple[float, float, float]


def _timing_trials(pairs: Sequence[TimingPair]) -> list[_Trial]:
    trials = []
    for pair in pairs:
        base, cand = pair.baseline_seconds, pair.candidate_seconds
        if base is not None and cand is not None:
            trials.append((base, cand, base / cand))
    return trials


def _estimates(trials: Sequence[_Trial]) -> tuple[float, float]:
    baseline, candidate, speedup = zip(*trials)
    n = len(trials)
    paired = sorted(speedup)
    lower, upper = paired[(n - 1) // 2], paired[n // 2]
    median = lower + (upper - lower) / 2
    p95 = (95 * n + 99) // 100 - 1  # nearest-rank quantile
    return median, sorted(candidate)[p95] / sorted(baseline)[p95]


def _bootstrap(blocks: Sequence[Sequence[_Trial]], seed: int, draws: int) -> tuple[float, float]:
    rng = Random(seed)
    count = len(blocks)
    sample: list[_Trial] = []
    medians = []
    tails = []
    for _ in range(draws):
        sample.clear()
        for _ in range(count):
            sample.extend(blocks[rng.randrange(count)])
        median, tail = _estimates(sample)
        medians.append(median)
        tails.append(tail)
    medians.sort()
    tails.sort()
    return medians[floor(_ALPHA * (draws - 1))], tails[ceil((1 - _ALPHA) * (draws - 1))]


def paired_timing(
    warm_blocks: Sequence[Sequence[TimingPair]],
    cold_pairs: Sequence[TimingPair],
    *,
    warmups: int,
    seed: int,
    synthetic: bool,
    resamples: int = 10_000,
) -> TimingReport:
    """Estimate the warm latency gate and describe cold timings separately.

    Pass the original randomized paired blocks, including a row for each
    scheduled pair whose arm failed, was reused, or was never run. Durations
    must represent matched completed wall work. ``warmups`` counts completed
    warmup pairs, not individual arms. The runner verifies randomization,
    trial freshness, comparable work and cold process isolation.

    Speedup is the median of baseline/candidate per-pair ratios; tail ratio is
    candidate/baseline p95. Percentile bounds resample whole warm blocks, with
    replacement, preserving every prompt and arm pairing within each draw.
    Missing pairs preclude claims rather than silently censoring slow trials.
    The result is only the latency gate; quality and operational gates apply
    separately. Synthetic evidence cannot pass even with qualifying numbers.
    """
    if type(resamples) is not int or resamples < 1 or type(warmups) is not int or warmups < 0:
        raise ValueError("need positive integer resamples and nonnegative integer warmups")
    if type(seed) is not int:
        raise ValueError("timing bootstrap seed must be an integer")

    warm_count = sum(map(len, warm_blocks))
    prompts = {pair.prompt_id for block in warm_blocks for pair in block}
    blocks = [_timing_trials(block) for block in warm_blocks if block]
    cold = _timing_trials(cold_pairs)
    incomplete_warm = warm_count - sum(map(len, blocks))
    incomplete_cold = len(cold_pairs) - len(cold)
    enough_warm = len(blocks) >= _MIN_WARM_BLOCKS and len(prompts) >= _MIN_WARM_PROMPTS
    median = p95 = lower = upper = cold_median = cold_p95 = None
    if warm_count and not incomplete_warm:
        median, p95 = _estimates([trial for block in blocks for trial in block])
        if enough_warm:
            lower, upper = _bootstrap(blocks, seed, resamples)
    if cold and not incomplete_cold:
        cold_median, cold_p95 = _estimates(cold)

    status: GateStatus = "inconclusive"
    if synthetic:
        status = "synthetic-only"
    elif (median is not None and p95 is not None and lower is not None and upper is not None
          and warmups >= _MIN_WARMUPS and len(cold) >= _MIN_COLD_PAIRS
          and not incomplete_cold and resamples >= _MIN_BOOTSTRAP_DRAWS):
        if median >= _MEDIAN_SPEEDUP and lower > _LOWER_SPEEDUP and upper <= _MAX_TAIL_RATIO:
            status = "pass"
        elif median < _MEDIAN_SPEEDUP or p95 > _MAX_TAIL_RATIO:
            status = "fail"
    return TimingReport(status, warmups, len(blocks), len(prompts), warm_count, len(cold_pairs),
                        incomplete_warm, incomplete_cold, median, lower, p95, upper,
                        cold_median, cold_p95, seed, resamples)
