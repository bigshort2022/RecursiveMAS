# RecursiveMAS MLX production design

Status: accepted design, implementation in progress. The [operator guide](../MLX_PRODUCTION.md) identifies runnable experimental paths. Production qualification, model acquisition, weight redistribution, deployment and latency claims require independent evidence or authorization.

This proposal extends `mlx-port.md`; it does not amend the in-progress preview plan or invalidate its historical evidence. For the features below, the narrower preview restrictions remain enforced until each replacement capability passes its gate. The companion plan set is indexed in `../plans/2026-11-01-mlx-production-readiness.md`.

## 1. Scope and production boundary

Deliver a maintained Python package and local CLI for native RecursiveMAS inference, role-model LoRA/QLoRA fine-tuning through pinned `mlx-lm`, and native inner/outer RecursiveLink training on Apple Silicon. Preserve the PyTorch numerical implementation as the independent reference. Refactor shared metadata, prompt policies and evaluation boundaries without rewriting the reference algorithms.

The first production-qualified profile is sequential-light, batch one, greedy, local immutable artifacts, a dedicated child process, and one active accelerator job per cooperating host admission domain. Baseline floating-point, cached, affine-8 and affine-4 profiles graduate independently. A successful float profile does not qualify a quantized profile or training. Full-model and training support is scoped to exact qualified model revisions, hardware, OS/runtime locks, context/round limits and task policies—not a blanket model-family claim.

Further collaboration styles and new families are an explicit later plan, not silently advertised by the first profile. Local CLI/library production readiness does not imply a network service, multi-tenant isolation, distributed scheduling, arbitrary model compatibility, or unrestricted tool execution.

## 2. Principles

- Preserve latent computation: never replace RecursiveLinks with textual agent messages or ordinary chat generation.
- Correctness before optimization: retain an explicit uncached oracle; no fallback that hides unsupported masks, cache types, quantization or training operations.
- Share semantic policy, not framework tensors: MLX and PyTorch depend on lightweight contracts; neither numerical backend imports the other.
- Immutable identity before reuse: changes to model, LoRA, links, tokenizer, prompt, quantizer or generation-relevant runtime sources invalidate numerical caches and generation resume. Evaluator changes invalidate scoring and dependent qualification only, never otherwise-valid generation receipts or numerical caches.
- Qualification is evidence, not feature detection: report unsupported, supported-but-unqualified, and qualified distinctly.
- One owner for accelerator admission and process termination. Cooperative MLX memory checks are not a hard OS memory limit.
- Keep external services and payload telemetry off by default. No model download/upload as an inference or training side effect.

## 3. Architecture decision and alternatives

Recommended: extract a small standard-library-only shared package for immutable schemas, task/style catalog, explicit prompt profiles and result/evaluation contracts. Keep `recursive_mlx` as the native backend and `train`/`inference` as the reference. Use a parent controller for subprocess ownership, with MLX imports and model allocations confined to the worker.

Optimize in order: exact ordinary stage-local KV; bounded/coalesced synchronization and immutable metadata cleanup; suitable compiled pure array subgraphs; only then conditional native execution. Preserve finite/error/EOS/cancellation semantics at explicit bounded boundaries. C++ is optional, not a prerequisite for inference or training release: consider a whole rollout/decode-stage candidate inside the same owned worker only after the optimized Python path exposes measured residual dispatch/graph-building headroom. Promote it only through the existing paired parity, quality, resource and statistical latency gates in section 10; failure or inconclusive evidence retains Python with no speed claim. Hypothetical Amdahl bounds are not measured speed. No full model/training rewrite or mandatory C++ release node is introduced.

This proposal is retained on published guide baseline `407eb78ea24d96c1ef53da4cba3752f8b108d6bb`, including its RoPE configuration loader correction. Future comparisons must pin identical shared implementations and effective model/RoPE configuration, recording only the intended candidate execution difference; unrelated local guide changes are not the baseline.

Alternatives considered:

| Approach | Advantage | Reason not selected |
|---|---|---|
| Harden only the existing MLX package | Small immediate diff | Leaves duplicated prompts, task policies and inconsistent evaluation; new training would create another convention |
| Shared contracts with isolated backend numerics | Targeted reuse, independent reference, staged cutover | Selected; needs deliberate identity/schema migration |
| Rewrite both backends behind a generic graph executor | Superficially uniform | Larger regression surface, premature abstraction, compromises independent reference |

Do not build a universal DAG executor or service framework. Keep explicit collaboration algorithms and expose backend capability checks at their actual seams. Migrate internal imports/callers in a single cutover per extraction; remove obsolete copies rather than accumulating aliases. Preserve documented reference CLI behavior through direct implementations, not duplicate compatibility modules.

## 4. Semantic and artifact contracts

A resolved generation profile binds task/prompt policy, style/role graph, immutable model/tokenizer/LoRA/inner/outer identities, precision/quantization/cache policy, generation algorithm/settings and generation-relevant implementation/dependency digests. It excludes sample/replicate IDs, gold labels and evaluator implementation.

Keep four distinct identity domains. `generation_run_id` binds that profile to exact input/sample hashes, seed/replicate and actual execution limits for receipt resume. `evaluation_id` binds an immutable generation-result hash to gold/dataset and evaluator-policy/source/dependency hashes. `qualification_key` binds generation semantics to an approved hardware/runtime class, task/prompt domain, policy/evaluator and a validated limits envelope; campaign sample IDs and timing replicates belong only to its evidence records. A qualification report references all campaign generation/evaluation identities but is reusable for new inputs within that declared domain/envelope.

Generation-source fingerprints include transitive prompt/decoder/link sources but not unrelated scoring code. Correcting an evaluator permits rescoring prior generation receipts and resuming the same incomplete generation run; it invalidates the old evaluation and dependent qualification until new evidence passes. It does not silently change generated inputs or mix two evaluator versions in a report.

The bundle schema records logical hidden dimensions independently of packed weight shapes; quantized embeddings cannot be inspected as ordinary float matrices. It inventories all model/tokenizer/adapter files and quantization mode, bits, group sizes, excluded modules and actual converted coverage. Semantic lineage binds each trained link to its base plus LoRA state and source/target role, not only tensor dimensions. A tuned role model cannot reuse old links as qualified merely because its hidden width is unchanged.

Builtin-only admission rejects `model_file` and other executable architecture overrides before invoking `mlx-lm`, including absolute/escaping paths. The pinned loader executes `config.model_file` independently of tokenizer `trust_remote_code`; hashes and safetensors do not authorize Python execution. Approved custom architectures require a separately reviewed capability, not an implicit relaxation of the local-artifact policy.

Schema v1 preview artifacts remain immutable. An explicit local migration command may create a new schema-v2 bundle after verification; execution accepts one declared schema rather than silently interpreting both. Historical receipts remain readable as historical evidence; new runs use the new identity and cannot resume into v1 output directories.

Shared prompt policies explicitly include chat template, thinking mode, special tokens, role/task variant, slot rendering, choice conventions and all transitive prompt helpers. Training and inference may have distinct supervised/inference renderings, but they derive from a versioned policy and their differences are explicit. Gold answers are absent from inference inputs.

Qualification reports are separate immutable artifacts selected by `qualification_key`, not by an individual run/sample identity. New samples/replicates within the qualified semantic/domain/limits envelope may use the report. Changed model/prompt/cache/runtime semantics, out-of-envelope limits or an unsupported hardware class require new qualification. Unsupported combinations fail before allocation; the production flag cannot remove an explicit unqualified acknowledgment unless a matching report passes the release policy.

## 5. Native decoder and cache behavior

A backend adapter exposes logical dimensions, token embedding lookup, post-normalization hidden-state execution on supplied embeddings, logits projection, and a model-native stage-cache factory. It handles tied and untied output weights, including quantized or LoRA-wrapped embeddings. The inference interface distinguishes full recomputation from prefill and append; cache offset is consumed input length, never the number of generated-but-unconsumed embeddings or emitted tokens.

For L latent steps and prompt length P:

1. Prefill the unchanged prompt, obtaining the first last-position hidden state.
2. Save that raw state; apply the inner link to form the next embedding.
3. Feed only that new embedding for each of the remaining L-1 latent iterations.
4. Export exactly L raw states in the same order as the reference. The cache has consumed P+L-1 positions; the final computed inner embedding need not be consumed.
5. Preserve the reference's subsequent inner-link application and outer mapping. Do not accidentally remove it as an apparent duplicate.

Final solver decoding independently prefills its prompt including incoming latent slots, projects the last hidden state to logits, selects a token, and feeds that token only if another decoding step is needed. EOS and max-token boundaries preserve reference output accounting. A final latent-training rollout is not inserted into final solver decoding unless the reference does so.

Each stage owns a fresh cache. Model/role/round/sample transitions, changed incoming latents, adapter state, masks, positions or precision invalidate it. Cross-request prefix reuse is disabled in the first qualified profile. A later bounded prefix pool may retain only identical causal prefixes, namespaced by the full semantic identity, with independent copies/ownership and byte-accounted eviction; hash equality is not permission to share mutable cache state.

Use pinned `mlx_lm.models.cache.make_prompt_cache(model)` and family-native cache types. A rotating cache is not an exact memory cap for full attention: dropping context changes semantics. Some models' `make_cache` overrides ignore a generic max-cache parameter. Sliding/hybrid/recurrent caches require dedicated family qualification. Prefill chunking must preserve positions, masks and offsets and has its own equivalence tests.

Compiled graph reuse is separate from fresh stage KV. Its signature binds model/LoRA/link/config/runtime identities, captured constants, precision/layout, masks, cache representation and export/compile producer/consumer signatures. Evaluator-only changes must not invalidate generation or compatible graphs. Bound specialization storage; retain exact offsets and valid lengths separately from allocated capacity, never looking through padded capacity. Verify actual MLX 0.32.2 model/cache export/import compatibility and imported-output parity, not arbitrary Python-state exportability. Export evaluated immutable weights or explicit parameters, never stale caches/offsets or unevaluated initialization.

If the conditional native gate passes, use one worker-owned whole-stage interface: prepared executor plus `run_stage(stage_plan, input_array_handles, cancellation)` returns mapped latent handles or final token IDs, consumed offset, status and aggregate observations. Prefill/append remain internal. Explicitly own/refcount MLX arrays, immutable weights and one fresh mutable stage cache through completed device work; define valid length/capacity, pending input, stream/completion ordering and failure disposal. Preserve P+L-1 and P+N-1 consumption. No per-token Python callbacks, tensor copies or NumPy round-trips. A worker-local cancellation flag/deadline and binding/GIL policy permit notification during execution; parent escalation/reaping remains authoritative. Python retains semantic role/round orchestration, tokenization/retry policy, receipts and evaluation.

Weight quantization and KV quantization are separate axes. Quantized KV is opt-in after ordinary caching passes; qualify its attention workspace and prefill peaks, not just resident KV bytes. No inference caches, `.item()` control flow on differentiable activations, or inference-only execution engine is reused as a training graph.

## 6. Quantization and conversion

Initial candidate weight profiles are MLX affine 8-bit/group-64 and affine 4-bit/group-64. These are candidates, not claimed production configurations. Float links and normalization remain unquantized initially. Record actual dtype and coverage; non-divisible or excluded tensors may remain float. A synthetic width-eight fixture cannot prove group-64 quantization: quantized fixtures must have compatible logical dimensions and assert real quantized module types and packed storage.

Quantize explicitly supplied local base-model directories using pinned `mlx-lm`, writing a new staging destination. Validate and atomically publish the artifact manifest only after reload, shape/logical-width checks, tokenizer parity and required smoke paths pass. Reject partial destinations and source/output overlap. Account for original, quantized, staging and peak load/conversion memory; file size is not an admission estimate.

Exercise quantized embedding lookup and tied `as_linear` logits. Mixed precision is an explicit per-role/per-module profile, not a universal recipe: preserving `lm_head` alone does not protect tied embedding logits. Quantization changes receive independent held-out quality measurements.

MLX QLoRA means low-rank adaptation of a frozen MLX-quantized base; it does not claim CUDA bitsandbytes, NF4, double quantization or paged optimizer semantics. Other pinned modes such as MXFP/NVFP, sensitivity-guided recipes, link quantization and aggressive bits are experimental candidates after initial profiles qualify.

## 7. Role-model LoRA/QLoRA

Provide a project-owned training entrypoint that prevalidates local artifacts and task policy, then uses pinned `mlx-lm` LoRA modules/training APIs. Do not shell out to an unmodified default CLI that permits remote tokenizer code or changes thinking mode. Use the same shared rendering identity as downstream inference with `enable_thinking=False` for matching non-thinking profiles.

Role SFT is distinct from existing inner-link training. Export disjoint local `train.jsonl`, `valid.jsonl` and `test.jsonl` with role-specific targets: plan, refinement, or final answer. Use completion/chat schemas with explicit prompt masking; validate that at least one target token survives truncation. Group/deduplicate by source question before splitting so roles or paraphrases do not leak across train/evaluation. Store provenance, split seed, hashes and tokenization/truncation counts.

Expose rank, direct MLX scale, dropout, exact module targets, layer selection, learning-rate schedule, optimizer, batch size, sequence limit, gradient accumulation, recomputation, finite steps and validation/checkpoint cadence. MLX scale is not silently interpreted as alpha/r. Reject no-op target selection and inspect all trainable leaves: only selected LoRA A/B tensors may update; the quantized base stays frozen. Train one role at a time under host admission. Base-model fine-tuning, link optimization and inference have separate memory estimates.

Unfused base-plus-LoRA is the canonical first export. Base+adapter hashes and config are mandatory. Optional fusion/requantization creates a new artifact with conversion lineage, has separate memory admission, and must pass held-out and downstream-link gates; it is not assumed bitwise equivalent.

The stock `resume_adapter_file` reloads adapter weights, then creates fresh RNG/optimizer/schedule/data iteration. Label this warm-start, never exact continuation. Production training checkpoints must atomically bind adapter/trainable state, optimizer and scheduler state, MLX and host RNG, step/update counters, accumulation boundary, sampler permutation/cursor, dataset/tokenizer/config identity and runtime versions. Save at optimizer-update boundaries; no partial-accumulation resume in the first profile. On the same supported deterministic runtime, interrupted versus uninterrupted training must match the specified continuation tolerance and next batches. If the pinned trainer cannot expose this safely, own the narrow loop using its LoRA/loss/batch utilities rather than claiming callbacks can recover missing state.

Any role tuning invalidates qualified downstream links. Workflow: role QLoRA -> freeze selected role artifact -> train/requalify inner links -> train/requalify outer links -> end-to-end held-out qualification.

## 8. Native RecursiveLink training

Port the reference objectives, not approximate names. Inner training uses frozen base hidden states and next-token embedding alignment under the exact latent/padding mask. Preserve cosine as 1-cosine, per-vector epsilon clamping, optional MSE, weights, valid-token normalization and shift semantics. The MLX similarity helper is not a drop-in loss equivalent near zero norms.

Outer training freezes base and inner-link parameters but retains input gradients through both across every recursion round. Preserve teacher-forced stage packing, role-specific slots, final-only or weighted non-final loss, latent trimming and solver-to-planner feedback. Mask ignored labels safely before cross entropy; do not gather label -100 and then mask afterward. Do not silently truncate backpropagation to fit memory.

Match optimizer behavior explicitly: reference AdamW betas (0.9,0.95), epsilon, bias correction, scheduler, accumulation and decay grouping; inner biases/one-dimensional parameters are excluded from decay while the outer reference decays its link parameter group. MLX defaults are not assumed equivalent. Tiny same-weight FP32 fixtures compare scalar losses, gradients, frozen-leaf invariants and parameter updates before quantized training qualification.

At a one-round horizon the feedback edge can be unused. Preserve the reference distinction between absent gradients and numerical zero: inactive edges must not receive weight decay or advance optimizer moments. Qualify edge activity and optimizer state, not just scalar loss.

Start with unpadded per-example execution and token-/sample-weighting matching the reference. Batched training requires a new explicit padding/mask/position seam; the current batch-one causal-only inference adapter must not silently receive padded sequences. Gradient recomputation must preserve input gradients through frozen layers and use per-instance wrappers, not class-global monkey patches affecting other roles. Training graphs remain intact until gradients are computed; evaluating lazy arrays is not a detach or proof of bounded memory.

Use the training checkpoint contract above for native links. QLoRA base training is not an implementation of this phase, and training links does not fine-tune a base LLM.

## 9. Worker, resources and durability

The public Python controller performs validation and launches an owned child; all Metal/model/training operations, signal changes, offline environment and allocator mutations stay in the child. Do not advertise the existing in-process runner as a safe embeddable API. Parent deadline covers artifact hashing, parsing, imports, loading, evaluation and persistence until confirmed child reaping.

Cooperating inference/training/conversion controllers share one host accelerator lease (not merely a result-directory lock). Retain result-directory exclusion as a separate invariant. No claim is made about stopping unrelated programs or OS-hard memory isolation. Admission accounts for all role weights, LoRA, links, float/quantized cache plus scales/metadata, context/latent/output maxima, transient activations, conversion peaks and optimizer/recomputation state. Require a declared host reserve and measured profile; reject unknown or over-budget profiles before model allocation.

Admission ownership must survive supervisor death while a child is still running: the child retains the exclusive lease or an equivalent reconciled ownership mechanism until exit. A replacement controller cannot admit another worker based only on a stale parent PID. The initial storage guarantee covers approved owner-controlled local filesystems; NFS/SMB semantics are not implied.

Cancellation states are requested -> stopping -> stopped only after reaping. Proposed default grace: five seconds before forced termination, configurable and recorded; a running Metal operation can delay cooperative response. Parent forcibly kills and reaps on deadline or unresponsive child, classifies OOM/crash/lost worker distinctly, and never reports success solely because cancellation was requested. Clean process exit, not cache clearing, is the teardown boundary.

A finite benchmark operation may load once and retain role models across explicitly capped warmup samples and trial samples, with fresh stage KV every trial. One operation-wide deadline includes startup/hash/load/compile, trials, receipts and teardown; hold the lease through confirmed exit. This is bounded reuse inside one owned worker, never a persistent daemon or warm reuse across ordinary CLI invocations.

Keep atomic temp/write/fsync/replace/directory-fsync receipts. Bind result identity to all relevant shared sources, prompt helpers and profile settings. Recover completed-sample receipts and recompute summaries without model load. Interrupted samples restart; no mid-latent resume claim. Test disk-full, short writes, failed file/directory fsync, failure around rename, corrupt metadata, competing writers and lost terminal events. A post-rename fsync failure is an uncertain durability outcome, not automatic success or blind overwrite.

Structured events include schema, run/sample/replicate, phase, role, round, elapsed time, cache consumption and stable failure code. Do not log raw questions, gold labels, outputs, tensors or secrets by default. Trust-reviewed local code only; offline execution is a functional guarantee, not an OS network sandbox. Fail closed on tool/code execution until an external isolation boundary is qualified.

## 10. Benchmark and release policy

One harness resolves both backends to the same dataset/order, prompts, tokenizer, links/base artifacts, dtype, greedy/sampling settings, answer retries, rounds, latent length, output cap and evaluator. The stock reference runner forces sampling and answer retries; it is not automatically a matched baseline. Report legacy workflow comparisons separately. The reference latent path is uncached while final Hugging Face generation may use caching; record phase-level behavior rather than calling the entire reference uncached.

Keep legacy-compatible metrics for reproducibility, but production quality uses an independently vetted strict evaluator. Math must not award equality merely from integer truncation/digit stripping; unparseable multiple-choice output is incorrect rather than defaulting to A. Keep evaluator versions and extraction coverage visible. Freeze held-out sets before tuning and do not use validation loss as proof of downstream task quality.

An explicit, separate prospective evaluation plan may elect `strict-math-v2` for schema 2 math only.
It binds the generation protocol, full gold mapping, scorer policy, scorer code identity and question-declared answer kinds before inference.
Each benchmark run records the plan's content ID in its run identity, and scoring under a plan accepts only receipts bound to that plan; the numerical generation identity excludes it.
The v1 scorer remains the default with its prior identity.
Receipts generated without a plan remain historical diagnostics, and a later plan or rescore never turns them into fresh evidence.

V2 compares exact rationals, finite formal polynomials in named single-letter variables, the imaginary unit, powers of pi, and bounded square roots of nonnegative rationals. It recognizes TeX's braced/single-digit fractions and reads an integer immediately followed by a proper integer fraction as a mixed number (`2\frac12` is 5/2, `-2\frac12` is -5/2), wherever it appears; explicit multiplication is never reinterpreted, and other numeral-fraction juxtapositions are ambiguous. It normalizes admitted exact algebra, and rejects free-variable or multi-term denominators rather than lose domains. A polynomial equation may be rearranged and is divided exactly by the coefficient of its leading variable term when that coefficient is a single invertible term (a nonzero rational times radicals, powers of pi or i), so `\sqrt2 x=2` equals `x=\sqrt2`; a multi-term coefficient such as `(1+\sqrt2)x=1`, or an equation with no variable, is unsupported, and general solving is out of scope. Standalone cotangent keeps its argument/domain and is not simplified as an arbitrary trigonometric identity. Its argument is one braced or parenthesized group or one unpowered atom, and nothing may follow it. An unbraced exponent is a single digit, a divisor never starts a mixed number, and any other juxtaposition after a division is ambiguous; ambiguous forms are refused rather than equated. Scientific-notation numerals, adjacent letters, equation-versus-scalar comparisons and, without a frozen interval-notation request, an untyped open pair compared with an interval or membership, or an interval compared with a membership, are likewise unsupported, never confidently equal or unequal.

Order matters for sequences and matrix axes/shape, not for explicitly delimited finite sets. A bare comma enumeration is a set only against an explicit set gold (including `\pm`) or when the frozen question explicitly asks to enter the solutions separated by commas or to find the roots/solutions of an equation; without that evidence, or when the question explicitly asks for an order, it stays ordered. Only a question-declared set splits a digit-comma-three-digit spelling, and a leading-zero item such as `1,000` is ambiguous under any set reading. Parentheses alone denote an ordered sequence when they contain top-level commas; interval syntax is explicit through bracket endpoints, membership, infinity or union, or through a frozen question that requests interval notation, which also lets `x \in S` equal `S` and reads `(a, b)` as an interval; without that request those cross-type comparisons are unsupported. Interval unions with rational or infinite endpoints respect open/closed boundaries and may merge exactly; exact symbolic endpoints are compared structurally. A radix tag, units with dimension exponent, currency, and text labels are preserved, not silently erased or converted; a text label matches only the identical case-sensitive words after whitespace collapse, so `\text{Odd}` does not equal `\text{odd}`, and v2 is not a semantic or case-folding text grader. Degree markers `^\circ`, `^{\circ}` and `°` denote the same degree quantity; a trailing percent (`\%` or `%`) is exactly x/100, so `12\%` equals 3/25 and never 12. Unsupported, conflicting, oversized and malformed expressions fail closed; never execute answer text or use approximate/string fallback to grant correctness.

Benchmark axes: float uncached MLX oracle; identical float cached MLX; affine-8 and affine-4 with ordinary KV; separately quantized KV; tuned unfused/fused profiles; single-solver control; same-host PyTorch at matched settings if supported. CUDA comparisons are cross-hardware system comparisons, never evidence of backend-only speed. Evaluate full system quality and role costs, not just final solver tokens/second.

Measure process startup/validation, load/tokenization, prompt prefill, latent steps, recurrent stages, first visible output token, decode, scoring and result commit separately, plus total request-to-durable-result wall time. Synchronize/materialize MLX at defined timing boundaries; do not count Python graph construction as completed GPU work. Distinguish decoder positions, latent iterations and output tokens. Measure MLX active/cache/peak and parent/child RSS/pressure/swap separately; overlapping counters must not be summed. Record hardware, memory, OS, power mode, thermal conditions, runtime locks, source/profile/dataset/evaluator hashes and failure count.

Extend those phase timings with exposed CPU graph-build/dispatch/submission time separately from blocked GPU waits and completed device/phase timing. If GPU timing is unavailable, label synchronized phase wall time honestly; do not sum overlapping clocks or add per-token synchronization only to the timed arm. For Python/native comparisons hold allocator, fusion/compilation, cache algorithm and evaluated output work constant; attribute KV and compilation gains separately from language effects.

Account for compilation/export/import warm-up, first trace and completed execution per signature, later specialization misses, graph/artifact bytes and loading/compilation memory peaks. Two warmups do not establish coverage of every specialization; retain later misses in production distributions. Report resident sample-ready-to-durable-receipt latency separately from whole-operation startup/load/compile/receipt/teardown totals and fresh-process cold pairs. Disclose shared startup amortization; reused receipts are never timing samples.

Resource/energy diagnostics report unavailable sensors explicitly. Platform energy-impact proxies are not joules; estimated `powermetrics` power is not suitable for cross-device efficiency claims. Cross-hardware energy claims require calibrated whole-system measurement with controlled charging/display conditions.

Proposed policy thresholds, frozen before a scored campaign (targets, not observations):

| Gate | Proposed acceptance |
|---|---|
| Tiny FP32 cache/link semantics | all required fixtures at atol=1e-5, rtol=1e-4; no offset/role/slot mismatch |
| Production-size numeric behavior | family/dtype-specific tolerance proposal frozen before comparison; every supported profile has recorded evidence |
| Held-out quality | preapproved absolute non-inferiority margin 1 percentage point per primary task; conservative gate: one-sided 95% exact upper bound on baseline-correct/candidate-wrong probability <=1%; report paired wins/losses; inconclusive means unqualified |
| Advertised latency speedup | >=1.20x paired median end-to-end speedup, 95% lower confidence bound >1.10x, with upper 95% bound on p95 latency ratio <=1.05x baseline at equal quality/bounds |
| Timing campaign | two warmups; >=100 distinct frozen prompts across >=5 randomized paired warm blocks and >=10 fresh-process cold pairs; report filesystem cache state rather than claiming cold disk. This is the timing floor only: a joint quality/speed claim also needs >=299 distinct eligible paired quality observations with zero losses (more if losses occur), otherwise the result is inconclusive |
| Reliability | all recovery/isolation/cancellation scenarios pass; >=30-minute real-model soak under admitted limits with no unexplained failure or sustained resource-budget breach |
| Training | finite losses/gradients, frozen-base invariants, exact declared checkpoint continuation, held-out metrics and trained-link downstream qualification |

Math500 alone may be too small for some tight bounds; report inconclusive rather than relax the margin after seeing results. With zero observed losses, the conservative upper bound is `1 - 0.05**(1/N)`: about 5.82% at N=50, 2.95% at N=100, 0.997% at N=299 and 0.597% at N=500. Thus a 50-item canary cannot establish the proposed 1-point margin, and N=500 cannot establish a 0.5-point margin by that rule. Repeated deterministic trials are not extra independent quality samples; all-zero bootstrap differences must not imply zero uncertainty. Predeclare the primary profile or a multiplicity-controlled comparison sequence. A nonsignificant difference test is not non-inferiority evidence.

A correct optimization without measured speedup may remain available as a qualified non-speed profile; documentation must not call it faster. A profile not fitting admitted hardware remains unavailable there, not silently swapped for a smaller model. Release artifacts bind exact qualification evidence and support rollback by immutable bundle/profile selection.

## 11. Feature prioritization

Release-critical: shared semantic identities; native float reference parity; exact stage-local KV; affine-8/4 artifacts and tied-embedding correctness; role QLoRA with honest checkpoint semantics; inner/outer link training; dedicated worker/admission; strict evaluation and reproducible evidence; packaging/locks/capability reporting.

After those gates: chunked prefill tuning; bounded immutable prefix reuse; separately qualified quantized KV; per-role mixed precision and sensitivity recipes; additional collaboration styles/families; batched execution with padding/stopping checks; optional streaming output events and operator diagnostics. Each has a named owner in the companion plan and its own acceptance gate.

Not justified as defaults: speculative decoding, generic paged-attention rewrite, cross-role cache sharing, distributed training/serving, automatic uploads or autonomous tool execution. These require separate workload evidence and security/design approval, not inclusion merely because upstream exposes an API.

## 12. Evidence and limitations of this planning pass

Inspected local pins: MLX 0.32.2, MLX-LM 0.31.3, Transformers 5.16.1. Existing preview verification is recorded in `../MLX_VERIFICATION.md`; historical suite counts are not fresh results.

Executed throwaway probes, no permanent implementation:

- Four incremental latent steps on random one-layer, width-eight Qwen3/Llama/Qwen2, prompt length three: maximum hidden-state absolute differences versus full recomputation 1.19e-7, 3.58e-7, 2.38e-7 respectively. All used atol=1e-5/rtol=1e-4; consumed offset six. This is feasibility only, not generation/recurrence/full-model parity or speed.
- One LoRA optimizer update on random one-layer width-64 Qwen2, affine-4/group-64 base, rank-two q/v adapters: finite loss 4.05898, finite gradients, frozen packed base unchanged, LoRA B changed. This is not complete project training integration, useful quality, checkpoint continuation or link qualification.
- Installed LoRA help executes. Direct `python -m mlx_lm.lora` emits a deprecation warning; use `mlx_lm.lora` or `python -m mlx_lm lora`.

Upstream versioned references:

- [MLX-LM v0.31.3 LoRA/QLoRA guide](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/LORA.md)
- [Pinned cache implementation](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/models/cache.py)
- [Pinned conversion implementation](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/convert.py)
- [Pinned LoRA training entrypoint](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/lora.py)
- [Pinned trainer](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/tuner/trainer.py)

No pretrained weights were downloaded, no production benchmark or full fine-tuning was run, and no measured speedup or production-readiness claim is made. Execution requires design acceptance and approved local artifacts/hardware budgets; the plan must not substitute smaller random fixtures for those release gates.
