---
status: in-progress
depends: [mlx-production-contracts, mlx-production-worker]
specs:
  - docs/specs/mlx-production.md
---
# Plan: strict evaluation and paired qualification harness

## Scope

An offline, immutable benchmark/evaluation protocol that can distinguish numerical, quality, speed and resource gates. Implement before claiming cache/quantization/training improvements. No production evidence is created merely by implementing this harness.

## Implements

`docs/specs/mlx-production.md` sections 4 and 10.

## Files and ownership

Create `recursive_mas/metrics.py`, `recursive_mlx/benchmark/{__init__,protocol,measure,report}.py`, `tests_mlx/test_evaluation.py`, `tests_mlx/test_benchmark.py` and `docs/MLX_BENCHMARKS.md`. Extend shared `evaluation.py`, native events/results and structured reference execution. Qualification owner owns evaluator/statistical policy; numerical owners supply observations, not alternate scorers.

## Approach

- [ ] Define frozen protocol JSON: dataset/split/sample hashes, task/prompt/evaluator profile, model/LoRA/link/lock identities, margins, primary candidate/comparison sequence, timing blocks, host budgets and exclusions. Results record pass/fail/inconclusive/unsupported per gate.
- [ ] Pin the published guide baseline `407eb78ea24d96c1ef53da4cba3752f8b108d6bb` and its RoPE loader correction as the starting implementation. Freeze identical shared implementation digests and effective model/RoPE configuration across comparison arms, recording the intended candidate difference rather than importing unrelated guide changes.
- [ ] Retain named legacy metric behavior for compatibility. Add strict multiple-choice parsing (unparseable is wrong) and independently vetted math extraction/equivalence with bounded parser execution, explicit supported syntax, exact rational/numeric handling, no integer truncation/digit-stripping equivalence and deterministic failure semantics. Unsupported math must be reported, not accepted by fallback. Independently review evaluator error cases before using its scores for promotion.
- [ ] Implement separate generation-profile/run, evaluation and qualification identities from the spec. Evaluation receipts bind result hash plus gold/evaluator identity; qualification keys cover semantic/hardware/task/limits envelopes, not sample/replicate IDs. Rescoring cannot leak gold into inference or require rerunning models. Carry stop/error/parse status and every missing/failed item into aggregate denominators.
- [ ] Add a matched reference adapter with explicit greedy/sampling/retry/batch/round/latent/output/residency settings. Do not compare the stock reference CLI (forces sampling and answer retries) as though it matches native greedy. Record reference latent and final-generation cache behavior separately.
- [ ] Matrix: uncached float MLX; latent-cache-only; decode-cache-only; both; affine8/4; separately quantized KV; LoRA disabled/enabled by role; fused/requantized exports; single-solver no-latent control; matched same-host Torch. Label original-workflow and CUDA cross-hardware comparisons separately.
- [ ] Extend the existing matrix in order: exact ordinary stage KV, bounded/coalesced synchronization and immutable metadata cleanup, suitable compiled pure array subgraphs, then optional whole-stage C++ only if optimized Python exposes measured residual dispatch/graph-building headroom. Compare identical work against that optimized Python path, not the uncached preview. Match allocator, fusion/compile policy, cache algorithm and evaluated output work; attribute compilation and KV gains separately from language.
- [ ] Instrument startup/hash/load/tokenization/prefill/latent/link/decode/scoring/receipt/teardown phases with evaluated/synchronized boundaries. Use unique trial identities to prevent sample resume from substituting prior output for new measurements. Hold allocator and instrumentation policy constant across arms.
- [ ] Separate exposed CPU graph-build/trace/submission time and call/materialization counts from blocked GPU waits; record completed device time where available, otherwise label synchronized phase wall time. Complete output and updated-cache work at defined boundaries, without summing overlapping clocks or adding per-token synchronization solely for production timing.
- [ ] Use the [worker residency contract](mlx-production-worker.md): one finite operation loads roles once for bounded warmups/trials with explicit sample/trial caps, fresh stage KV every trial, operation-wide deadline and lease held through confirmed exit. Report resident sample-ready-to-durable-receipt latency separately from whole-operation startup/hash/load/compile/receipt/teardown totals and fresh-process cold pairs. Disclose amortization; warm trials are not warm CLI invocations, and reused receipts never count.
- [ ] Record compilation/export/import time, first trace and first completed execution for each shape/dtype/cache signature, specialization misses, warmup counts/time and graph/artifact bytes/memory peaks. Two warmups may not cover all signatures; retain later misses in production distributions. Verify actual MLX 0.32.2 model/cache export/import compatibility, primitive support, producer/consumer versions and imported-output parity rather than assuming mutable Python state is exportable or import is zero-warm-up.
- [ ] Record MLX counters and process-tree/host RSS, pressure, swap, disk, power/thermal context separately. Use allocated cache capacity and disclose sampling limitations. Do not add overlapping unified-memory counters or label energy-impact proxies as joules. Missing sensors are unavailable.
- [ ] Implement paired correctness contingency tables and conservative exact one-sided loss-probability bounds; zero-loss upper95% is `1-0.05**(1/N)`. Timing intervals must respect prompt/block pairing. Freeze one primary profile or multiplicity-controlled sequence; never reinterpret nonsignificance as non-inferiority.
- [ ] Use proposed policy from the spec: 1-point NI with exact upper95% loss <=1%; speed claim median >=1.20x and lower95% >1.10x; upper95% p95 latency ratio <=1.05; two warmups, >=100 prompts/5 warm blocks and >=10 process-cold pairs; separate 30-minute (1800 s) soak whose protocol `timeout_s` must exceed the soak duration plus a 600 s load, compilation, warmup and teardown allowance (more than 2400 s), checked by campaign preflight and by the soak itself before any model loads. Policy acceptance precedes scored campaigns.
  The 100-prompt floor is the timing workload, not a quality sample size; it sits under a stricter preflight floor, so a real campaign refuses to start with fewer than 299 distinct warm prompts.
  A joint quality/speed claim needs at least 299 distinct eligible paired quality observations even with zero losses, because `1-0.05**(1/N) <= 0.01` first holds at N=299.
  Observed losses raise the required N, so 299 is a floor, not a guarantee of qualification; repeated trials, warmups and soak repetitions never add quality observations.
- [ ] Apply those same paired parity/quality/resource/statistical latency gates to any native candidate against optimized Python: failure or inconclusive evidence retains Python and makes no speed claim. C++ is optional, not a prerequisite for inference/training release. Hypothetical Amdahl bounds and dispatch microbenchmarks are not measured full-model speed.
- [ ] Exercise actual tiny worker->receipt->independent scorer->report on an offline fixture, plus analytic paired outcomes with known confidence behavior. Document planned real qualification commands and install no heavyweight dashboard dependency.

## Validation

- [ ] Strict scorer rejects 1.2 versus 1.9, unequal signs/fractions, missing or ambiguous choice output, malformed boxed answers and parser timeouts; supported equivalent mathematical forms score correctly under an independently reviewed policy.
- [ ] Legacy metric remains explicitly labeled and unchanged. Evaluator changes invalidate scoring and dependent qualification only; prior generation receipts/caches and interrupted-generation resume remain valid. New samples/replicates within a qualified profile's domain/limits reuse its report; changed semantics or out-of-envelope requests cannot.
- [ ] A 50-example zero-loss canary fails the 1-point NI gate; N=500 zero-loss conservative bound is approximately 0.005974. Repeated deterministic runs never increase quality N.
- [ ] Failed/time-out samples cannot disappear from reports, reused receipts cannot count as fresh timing, and profile selection cannot bypass multiplicity policy.
- [ ] Phase timers include completed work; resume timing is separate from warm inference; no latency win is inferred from reduced output quality/length.
- [ ] Compiler/signature changes are recorded separately from fresh stage KV; changed model/LoRA/link/config/runtime/export signatures invalidate affected graph reuse, but evaluator-only changes leave generation valid. Memory reports include allocated KV capacity, growth transients and compile/export/load peaks.
- [ ] Native comparison reports (if pursued) preserve hidden/mapped states, logits, tokens, offsets, finite/error/EOS/retry/cancellation semantics and completed output work; failed or inconclusive gates cannot promote a native speed claim.
- [ ] Actual offline pipeline produces parseable protocol, inference/evaluation receipts and qualification report with evidence references and truthful synthetic-only status.

Run `python -m unittest discover -s tests_mlx -p test_evaluation.py -v` and the `test_benchmark.py` / `test_release_campaigns.py` suites in their isolated environments. See [operator commands and matrix](../MLX_BENCHMARKS.md) for benchmark, real soak and offline rescoring.

## Risks / unknowns

Strict math equivalence is not solved by a single regex or unsafe symbolic evaluation; unsupported cases and independent scorer audit are release gates. Dataset representativeness and finite N limit claims. Warm-resident timing needs an explicitly bounded worker lifetime, not an unplanned daemon. Energy comparison needs calibrated instruments, not inferred platform telemetry.

## Notes

The v2 paired matrix isolates stage KV, chunking, compilation, affine weights, adapted or fused models with retrained links, single-solver control and matched Torch references. Reports preserve exact arm and operation identities and distinguish logical work, warm resident, cold process and host synchronization phases. Real admission, quality, resource and soak evidence remains a release gate; no whole-stage C++ candidate is selected.

## Follow-ups

Additional Macs, cross-hardware comparisons and externally metered energy may support later claims but cannot be inferred from one trusted target host.
