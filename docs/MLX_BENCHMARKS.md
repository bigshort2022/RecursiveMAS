# Paired inference benchmarks

Freeze one comparison and held-out input before running. Schema 2 takes `input`, its `input_sha256`, `task` (`math` or `choice`), optional `style` (default `sequential_light`), optional `choice_prompt` (`standard`, or `gpqa` for the reference's GPQA sequential solver instruction; choice task only), optional `claim` (`speed` by default, or `capacity`; see the campaign gates below), `chat_date`, `seed`, `synthetic`, `warmups`, `warm_blocks`, `cold_prompts`, and exact `limits`, `memory_budget_bytes`, and `reserve_bytes`. `arms` has `baseline` and `candidate`; each specifies `bundle`, `bundle_id` from `inspect`, `cache`, `compile_selection`, `chunk_size` (integer or null), and `solver_only`. Every sample in a warm block is unique across blocks. Set `synthetic: true` for random-weight fixtures. Schema 1 remains the historical single-bundle cache comparison.

| `comparison` | Changed input |
| --- | --- |
| `kv` | Uncached, latent-only, decode-only, or ordinary; ordinary -> `kv4`/`kv8` holds an explicit shared chunk size. |
| `compile`, `chunk` | Pure token selection graph, or prefill chunk size. Exact work and token parity required. |
| `affine` | Float -> affine4/8 (including explicit float exceptions); conversion source must match the baseline. Dense link weights stay fixed. |
| `lora` | Base -> unfused LoRA with newly trained links. Report adaptation plus link training, not isolated adapter gain. |
| `fused` | Verified unfused adapter -> separately sealed fused/requantized role with retrained links. |
| `single_solver` | Recursive -> same solver without latent roles. Changed work, not a backend speedup. |
| `pytorch` | Same local float sequential-light bundle, uncached, eager greedy and same limits. Set `baseline.backend` to `torch-cpu` or `torch-mps`; candidate defaults to `mlx`. CPU vs Metal is a same-host backend/device comparison, not a language speedup. The Torch arm is pinned to intra-op=1 and inter-op=1 threads, so `torch-cpu` is a constrained single-thread diagnostic/reference baseline, not representative tuned PyTorch CPU performance; `qualify` records this as `pytorch_baseline` from the run's runtime identity. Its ratios describe only those exact configurations, and a C++ decision still needs an identical-work comparison against optimized Python MLX. |

Only identical-work comparisons (`compile`, `chunk`, `pytorch`, and `kv` between exact cache policies) can reach a timing `pass`.
Changed-work comparisons (`kv4`/`kv8`, `affine`, `lora`, `fused`, `single_solver`) report timing as descriptive only: `qualify` reports their timing `inconclusive` whether the ratios meet or miss the thresholds, and the measured ratios stay in the report.

```sh
recursive-mas-mlx benchmark --protocol /approved/protocol.json --output /private/campaign/warm \
  --memory-budget-bytes "$MLX_BUDGET" --host-reserve-bytes "$HOST_RESERVE" --allow-unqualified
recursive-mas-mlx qualify --protocol /approved/protocol.json --reports /private/campaign \
  --gold /approved/gold-by-id.json --output /private/qualification.json
```

Match the protocol by giving `--rounds`, `--latent-steps`, `--max-tokens`, `--max-context`, `--max-samples`, and `--timeout-s`. Both warm arms run under one finite lease; distinct bundles/backends are jointly admitted and loaded once. Each trial starts fresh stage state and commits a unique receipt. Warm `resident_seconds` is sample-ready to durable receipt, not CLI latency. The parent writes `operation.json` after the worker exits. Run each frozen cold arm in its own operation with `--cold-trial INDEX:ARM` and output `campaign/cold-INDEX-ARM`; predeclare its order. Reused output is rejected and uncontrolled filesystem caching is not called cold disk.

V2 records host graph/enqueue wall time and wall time spent in synchronization separately. These are not GPU event time. The compiler observations cover actual public token-selection signatures, first graph calls, first completed calls, and Python trace counts. No whole-model/cache export was attempted. Reported process RSS and MLX allocator counters overlap and are not summed.

Use `recursive-mas-mlx soak --protocol … --output … --arm candidate --duration-s 1800 --trial-limit … --allow-unqualified` with the same frozen limits and budget flags.
The protocol `timeout_s` is one absolute deadline set before model load, so it must cover the measured load, compilation, warmup, the full requested soak and teardown, not just the soak duration. A real soak runs at least 1800 s, and both the campaign preflight and the soak itself refuse a real protocol unless `timeout_s` exceeds the soak duration plus a 600 s load, compilation, warmup and teardown allowance (more than 2400 s for the standard soak), before any model is loaded. It rotates through frozen warm prompts with fresh stage state and durable receipts, samples pressure under the lease, and reports an inconclusive trial cap rather than reducing duration. Its repetitions never increase independent quality N. `python -m recursive_mlx.benchmark.campaign` runs the predeclared warm/cold/soak sequence and scores only afterward.
A real campaign prints its `gates` (quality, timing, parity and soak) and exits nonzero unless every one passes; `evaluation.json` and the soak record stay on disk either way. Passing them reports `requires_independent_gates`, never qualified: held-out, training and other release gates remain separate. Fixture campaigns stay report-only and exit 0. `qualify` itself only writes the report.
A schema 2 protocol declares its `claim`: `speed` (the default when the field is absent) or `capacity`.
The claim is part of the frozen protocol identity, so changing it after the evaluation plan is frozen or after trials are recorded is refused, and protocols without the field keep their identity and speed-claim meaning.
A `speed` campaign needs every gate above, including a passing paired latency gate; inconclusive timing never qualifies it.
A `capacity` (correctness or memory-fit, no speed claim) campaign needs the same quality, parity and soak gates unchanged.
Its timing is still measured: the `timing` gate reads `disclosed` only when the median speedup, its lower bound, the p95 ratio and its upper bound are all present, and `not_measured` fails the campaign.
The campaign prints those ratios under `latency` as the profile's disclosed latency tradeoff, and they must never be reported as faster, even when they exceed 1.
A `torch-mps` reference arm is capped by the MPS allocator's own per-process limit at the memory budget.
The reference-arm tests (`tests_mlx/test_reference_arm.py`) need the pinned parity environment from `requirements-mlx-parity.lock.txt` with Torch enabled, so they run locally, not in CI.
The Torch-free `tiny` qualification tier runs the benchmark and recovery tests but not the reference-arm tests; a run that skipped them is not reference-arm coverage.
MLX counters cannot see Torch allocations, and the Metal driver total counts both runtimes, so after each trial the Torch reservation is the driver total minus MLX's active and cached bytes.
That reservation (which includes Torch's pooled heaps) is added to the MLX peak before checking the budget, so MLX memory is counted once.
`trials.json` records `torch_mps_memory` with Torch's tensor bytes and reservation, both with scope `sampled_after_each_trial_not_peak`: they are samples, not measured peaks.

Gold is read only by evaluation preflight and scoring, never by the inference worker. Scoring records independent evaluator identity, parse coverage, missing/failed observations, exact paired quality bounds, and block-resampled timing intervals. A 50-prompt zero-loss canary cannot prove 1-point non-inferiority.
The timing gate alone needs 100 warm prompts, but a real campaign refuses to start with fewer than 299 distinct warm prompts, the fewest whose zero-loss upper bound can pass the 1-point quality gate.
A joint quality/speed claim therefore needs at least 299 distinct eligible paired quality observations even with zero losses, and more when losses occur; 299 does not guarantee qualification.
Repeated trials, warmups and soak repetitions never add quality observations.
Ineligible evidence (quality not a pass, changed or non-exact work, warm or cold parity failures, or a chunk comparison without split prefill) gives no formal latency verdict in either direction: timing that would pass or fail is reported `inconclusive`, and its speedup ratios and intervals remain in the report, so a slower candidate is still visible as slower. Release also needs approved numerics, recovery, training, resource and soak evidence. No profile is promoted by synthetic tests, a latency-only claim, or repeated deterministic answers. C++ was not compared: there is no real exposed residual-dispatch result to justify a native candidate.

## Prospective evaluation plan

Without an evaluation plan, `qualify` keeps the original `strict-exact-v1` scorer and identity. To elect the richer math grammar, freeze it alongside a schema 2 generation protocol, before generating:

```sh
recursive-mas-mlx freeze-evaluation --protocol /approved/protocol.json --gold /approved/gold.json \
  --policy strict-math-v2 --output /private/evaluation-plan.json
recursive-mas-mlx benchmark --protocol /approved/protocol.json --evaluation-plan /private/evaluation-plan.json … \
  --output /private/campaign/trials/warm
recursive-mas-mlx qualify --protocol /approved/protocol.json --reports /private/campaign/trials \
  --gold /approved/gold.json --evaluation-plan /private/evaluation-plan.json --output /private/score.json
```

A real (non-fixture) `python -m recursive_mlx.benchmark.campaign` requires the same `--evaluation-plan` and refuses to start without it; it binds every warm and cold benchmark phase.
The approved-campaign workflow reads it from the `MLX_APPROVED_EVALUATION_PLAN` repository variable.
The plan binds the exact protocol, gold mapping, selected policy, hashes of all scorer sources and the expected-answer kinds declared by the frozen questions.
Mismatches or unsupported scored gold fail before campaign inference.
Each benchmark phase validates the plan before loading models and records its content ID in the run identity, so the ID is part of every receipt's run hash.
`qualify --evaluation-plan` accepts only receipts bound to that same plan, and qualifying plan-bound receipts without their plan is refused.
Receipts generated without a plan, including the opened pilot receipts, stay historical diagnostics under the v1 scorer: freezing a plan later cannot promote them into prospective observations.
Copied or reused receipts keep their original run hash and observation ID, so they never count as new observations.
The plan does not change the numerical generation identity, and the legacy scorer and its identity are unchanged.

`strict-math-v2` treats a bare comma enumeration as an unordered solution set only when the gold is an explicit set (braces or `\pm`) or the frozen question says `Enter … solutions/roots/values/integers/zeros, separated by commas` or asks to `Find the [real/integer/complex/rational] roots/solutions/zeros of/to …`.
Otherwise it stays an ordered sequence; "Compute the sum of the roots" and requests for coordinates or named values are not solution-set requests.
An explicit order request (`in increasing order`, `in order`, `from least to greatest`) always keeps ordered semantics, even beside a solution-set request.
A parenthesized pair, or `x \in …`, is read as an interval only when the frozen question asks for interval notation; otherwise `(a, b)` stays an ordered pair against another tuple, and its comparison with an interval or membership is unsupported.
A question that states conflicting kinds declares none, so ordered semantics are kept.
Freezing, campaign preflight and `qualify` validate each gold under the same declared kind that scores it, so a gold that is not a valid interval for an interval-notation question, or a finite set given for one, is refused before inference or output.
Predictions never decide the answer kind.
A unit, currency, degree or percent marker binds only one signed product term, and `\cot` only one argument (a braced or parenthesized group or a single atom without a power), so `1 + 5\%`, `90 - 30^\circ`, `\cot 1 + 1`, `\cot(2)^2` and `\cot x^2` are refused rather than read as one quantity; the cotangent of a square is written `\cot(x^2)`.
The scorer never evaluates `\cot`, so it scores a cotangent only against the identical form; against a number or another argument it is unsupported, since `\cot(\frac{\pi}{4})` equals both `1` and `\cot(\frac{5\pi}{4})`.
An unbraced exponent is one digit, as in TeX: `x^23` and `2^10` are refused as ambiguous, while `x^{23}`, `2^{10}` and `2^(10)` are exact. An unbraced exponent that starts with a sign, such as `2^-1`, `2^+1` or `2^\pm1`, is unsupported because TeX raises only the sign while plain text reads the signed number; `2^{-1}` and `2^(-1)` are exact. A divisor never starts a mixed number, so `1/2\frac{1}{2}` is refused like `1/2\sqrt{2}`; `1/(2\frac{1}{2})` is 2/5.
Notation that stays unresolved is unsupported rather than confidently right or wrong: a numeral with an exponent part (`2e+1`, `3e-2`, read as scientific notation or as the symbol e), adjacent letters (`odd`, `xy`, a word or a product; write `\text{odd}` or `x*y`), an equation compared with an untyped scalar (`x = 5` against `5`), and, without an interval-notation request, an untyped open pair compared with an interval or membership (`(0,2)` against `(0,1]\cup[1,2)`, `[1,2)` against `(1,2)`) or an interval compared with a membership (`[-2,7]` against `x \in [-2,7]`).
An equation is divided exactly by the coefficient of its leading variable term only when that coefficient is a single invertible term (a rational times radicals, powers of pi or i), so `\sqrt2 x=2` equals `x=\sqrt2` and `\pi x=2\pi` equals `x=2`; a multi-term coefficient such as `(1+\sqrt2)x=1` is unsupported.
Unsupported predictions stay in the paired quality N as not correct, and an unsupported gold blocks freezing.
A text answer is compared literally: `\text{…}`, `\mbox{…}` or capitalized words match only the identical case-sensitive words after whitespace collapse, so `\text{Odd}` against `\text{odd}` is not correct; v2 has no case folding, synonyms or natural-language equivalence.
When the frozen question declares a solution set, commas separate solutions before any thousands reading (`-2,100` is {-2, 100}); `,\!` remains explicit thousands notation.
An explicit set gold alone does not grant that split: against `\{2, 500\}`, `2,500` is ambiguous, and an item with a leading zero after a comma, as in `1,000` or `1,050`, is ambiguous under any set reading.
A comma between a digit and exactly three digits is read as a thousands separator in a whole numeral; where it could instead separate list, tuple or set items, as in `2,500+1` or `(1,000, 2)`, the answer is refused as ambiguous.
Interval endpoints are not ambiguous this way, because an interval has exactly two: `(12,102)` is the interval from 12 to 102, and extra commas fail the two-endpoint rule.
