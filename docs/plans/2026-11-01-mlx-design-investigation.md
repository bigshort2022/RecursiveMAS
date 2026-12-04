# MLX production design investigation — 2026-11-01

## Problem statement

RecursiveMAS has an experimental native MLX sequential-light path, but no qualified production-size quality/speed evidence, quantized artifact admission, incremental cache integration or native training. The requested deliverable is a refactoring/production plan with role QLoRA, cache/quantization features and defensible qualification—not an implementation or release claim.

## Investigation method

Seven independent read-only specialists examined distinct subsystems and cross-examined at least three other design hypotheses. They exchanged source-backed cross-slice constraints. The integration owner resolved recommendations against the repository, pinned installed MLX/MLX-LM source and two throwaway numerical probes. No pretrained artifacts were acquired or modified; no production training/benchmark was run.

Primary API evidence is installed MLX 0.32.2 / MLX-LM 0.31.3, supplemented by version-tagged upstream documentation. Mutable online documentation does not expand the pinned capability set. The plan's targets are not measured results.

## Hypotheses and findings

| Hypothesis / specialist | Outcome | Evidence-weighted conclusion |
|---|---|---|
| H1 RefactorDesign: share contracts, not numerics | Supported with limits | Catalog/prompts/structured results are duplicated; numerical objectives and trust policies intentionally differ |
| H2 CacheDesign: stage-local incremental cache | Supported narrowly | All three required decoder families expose supplied embeddings, normalized hidden output and cache offsets; unrestricted reuse is unsafe |
| H3 QuantizationDesign: quantized bases/dense links | Recommended candidate | Upstream supports affine4/8 and quantized embeddings, but native admission/width/lineage must change and quality remains unproved |
| H4 QloraDesign: role QLoRA is distinct | Confirmed by objectives/APIs | mlx-lm causal CE/LoRA is not reference next-token-embedding alignment; stock resume is weights-only |
| H5 LinkTrainingDesign: separate differentiable trainer | Confirmed by reference graph | Teacher-forced cross-round gradient graph differs from autoregressive inference rollout |
| H6 PerformanceDesign: paired end-to-end qualification | Required | Current reference CLI forces sampling/retries; legacy scoring is permissive; tiny execution provides no production speed/quality evidence |
| H7 ProductionDesign: bounded single-host first | Recommended scope | Current runner mutates process globals, admission is only per output, and deadline omits preflight; service requirements would be additive |

## Consensus findings, ranked by impact

### 1. Preserve semantic identity before extracting shared policy

High-confidence source findings: `inference/run.py:180-269`, `inference/system_loader.py:56-99`, `inference/prompts.py`, `train/mas_prompt.py`, and `recursive_mlx/runner.py:16-32` duplicate or incompletely fingerprint related policies. Runtime `critic` maps to training `refiner`; GPQA prompt variants and chat-template fallback behavior differ. Extract exact builders, catalog and result contracts, preserve named render profiles, and hash transitive prompt dependencies. Avoid a generic graph/tensor abstraction.

The legacy reference bridge constructs another CLI, mutates `sys.argv`, captures stdout and regex-parses metrics. Replace that boundary with explicit configuration and structured results across all families without changing model computation.

### 2. Quantization requires admission and trust fixes, not removing one guard

High-confidence source findings: `recursive_mlx/bundle.py:85-112` rejects quantized configs; `backend.py:14` discovers width from packed-incompatible embedding weights. Pinned `mlx_lm/utils.py:774-849` can skip non-divisible modules. Width-eight fixtures cannot establish affine/group64 conversion. Test actual QuantizedLinear/QuantizedEmbedding coverage, logical widths and tied logits with compatible dimensions.

Release-critical trust boundary: pinned `mlx_lm/utils.py:325-332` executes `config.model_file` before builtin model selection. Tokenizer `trust_remote_code=False` does not guard this path, and preview bundle admission does not reject that field. Production builtin-only admission must reject executable architecture overrides before loading. This is a source finding; no exploit was executed.

### 3. Stage-local cache must model unconsumed input

High-confidence API evidence: required `models/{qwen3,qwen2,llama}.py` expose `input_embeddings` and `cache`; `models/cache.py:15-40` selects model-native cache types. P latent-prompt positions and L latent steps consume P+L-1 positions. The final inner-generated embedding is pending, not yet in KV. Extra consumption changes computation.

Role/round/sample transitions and changed latent slots invalidate stage caches. Token-only prefix identity is insufficient. Model-native Llama cache selection can ignore a generic max-KV parameter; rotating full attention changes semantics. Quantized KV may materialize attention scores and increase prefill peak despite smaller resident tensors.

### 4. Role QLoRA and link training must compose, not substitute for each other

High-confidence objective evidence: `train/model.py:191-259` trains inner cosine/MSE alignment on frozen decoder states; `mlx_lm/tuner/trainer.py:86-99` trains shifted token CE. QLoRA is role SFT with frozen quantized bases and low-rank A/B updates. Adapted model identity invalidates implicit downstream link/cache qualification.

Pinned `lora.py:247-292` reloads adapter weights and constructs a new optimizer; RNG/data trajectory is not restored. It also loads with remote tokenizer code enabled in its stock run path. Native wrapper must prevalidate local loading, explicit thinking/masking and target leaves. Exact production continuation requires the project-owned checkpointable loop. This is deliberately more work than adapter warm-start, which remains honestly labeled.

### 5. Native link training has several non-obvious parity traps

High-confidence source findings: reference outer training keeps frozen-inner input gradients (`train/outer/common.py:392-398`) across teacher-forced recursion (`train/outer/sequential.py`). It is not inference `latent_rollout` training. MLX cosine helper/epsilon behavior, CE ignored-label handling and default AdamW bias correction/betas differ from reference requirements.

Plan explicit FP32 loss/gradient/update parity, safe masked labels, reference decay groups/betas and per-instance recomputation. Preserve inactive-edge semantics at one-round horizons: absent gradient and numerical zero are not equivalent optimizer inputs. This last optimizer behavior is a source-driven risk to prove with fixtures, not an already observed MLX defect.

### 6. Current workflow defaults and grading cannot support a backend-only speed claim

High-confidence findings: `inference/run.py:268-269` forces sampling/answer retries while native inference is greedy; the reference latent path disables cache, but final HF generation may cache. Reference residency/CPU latent transfers and native all-role residency also differ. Build matched and original-workflow comparisons separately.

`answer_utils.py:442-470` accepts matches under integer/digit normalization; choice parsing defaults failures to A. Preserve this as named legacy compatibility, not strict mathematical correctness. Use independently vetted strict scoring for production claims. Freeze held-out protocol/margins before running tuned candidates; deterministic timing repeats do not add independent quality samples.

### 7. The public API must supervise a process, not expose mutable worker globals

High-confidence findings: runner changes env/signals/MLX allocator policy (`runner.py:89-90,124-135`); pinned mlx-lm import changes file-descriptor limits. Budget starts after preflight/receipt work. `RunLock` covers one directory, not competing whole bundles. Host admission must cover inference and training and remain owned while a child survives parent death.

Retain existing atomic/fsync receipts and add truthful cancellation/escalation/reaping, uncertain storage outcomes, bounded events/privacy and rollback. A single-host lease does not control unrelated programs, and MLX memory limits are guidelines, not OS-hard isolation.

## Cross-reference evidence matrix

A = authored the finding; + = explicit corroboration or compatible source-backed cross-examination; — = not independently adjudicated. Agreement is not a substitute for the cited source/probe.

| Finding | Refactor | Cache | Quantization | QLoRA | Links | Performance | Operations |
|---|---|---|---|---|---|---|---|
| Shared semantic boundary, independent math | A | + | — | + | + | + | + |
| Stage-local cache / effective-model identity | + | A | + | + | + | + | + |
| Quantization requires logical width and independent evidence | — | + | A | + | + | + | + |
| QLoRA is role CE, not link training | + | — | + | A | + | + | + |
| Frozen parameters still need input gradients | — | + | — | + | A | + | — |
| Paired end-to-end scoring/timing | + | + | + | + | + | A | + |
| Dedicated process and shared host admission | + | — | + | + | + | + | A |

## Rejected stronger assumptions and tradeoffs

| Assumption | Why rejected | Selected response |
|---|---|---|
| Rewrite both numerical backends for uniformity | Loses independent oracle and expands regressions | Share edge semantics only |
| Same token IDs permit cross-round KV reuse | Incoming continuous latents/effective model can differ | Fresh stage caches; later exact-prefix qualification |
| Quantizing weights automatically gives lower peak or speed | Metadata, conversion and attention workspaces matter | Measure full admitted profiles |
| `resume_adapter_file` restores training trajectory | Only weights reload before fresh state | Explicit warm-start; project full-state checkpoint loop |
| Existing inner training already fine-tunes roles | Frozen base; different objective | Add role QLoRA, then link training |
| Tiny smoke establishes production readiness | No useful pretrained quality/resource evidence | Full-artifact release gate |
| A local subprocess or offline flags are a sandbox | No hostile code isolation; loader custom-code hook exists | Builtin-only admission and separate approved tool boundary |

All seven original hypotheses were supported conditionally or selected as design recommendations; none establishes measured production benefit. The rejected statements above are stronger variants, not claims that the original hypotheses were experimentally falsified.

## First-principle questions and decisive experiments

1. Does MAS improve strict held-out quality enough to justify its load/latent cost versus the same solver alone? Run paired no-latent single-solver and MAS protocols at declared budgets.
2. Which cached phase helps actual request-to-durable-result latency? Compare latent-only, decode-only and combined arms with identical artifacts and allocator policy.
3. Can the approved full three-role artifact plus training graph fit the allowed host reserve? Measure loading, optimizer and recurrence peaks; unavailable means blocked capability, not a changed objective.
4. Does role SFT improve link-mediated answers, not just perplexity? Freeze tuned roles, retrain/requalify inner/outer links, and score disjoint full-system outputs.
5. Can a cancelled or dead supervisor leave active Metal work without admission ownership? Exercise parent/child death, lease retention and reconciliation before qualification.

## Executed feasibility evidence

- Incremental cached-embedding probe: three random one-layer width8 families, P=3/L=4, offset6; max absolute hidden differences Qwen3 1.19e-7, Llama 3.58e-7, Qwen2 2.38e-7; allclose at atol1e-5/rtol1e-4. No generation/multi-round/full-model/speed claim.
- Quantized LoRA probe: random width64 Qwen2, affine4/group64, rank2 q/v, one Adam step. Finite loss4.05898 and gradients; packed base unchanged; LoRA B changed. No trainer/data/checkpoint/quality claim.
- LoRA help executed; direct `python -m mlx_lm.lora` is deprecated in favor of executable or `python -m mlx_lm lora`.

The tiny probes were throwaway in-memory scripts; no scaffolding was retained. Historical test counts in MLX_VERIFICATION.md were not rerun as part of this plan.

## Recommended execution order

Accept shared contracts/trust/prompt/schema cutover first. Then parallel worker, ordinary cache and quantized-artifact slices. Benchmark and link-training completion require the worker; pure scorer/statistical/loss-gradient prototyping can start earlier. QLoRA follows quantized-artifact and worker readiness. Integrate shared checkpoints/trained links and run full release gates. Only then graduate advanced cache/precision/batch profiles and new families/topologies.

## Independent draft review and corrections

Two read-only reviewers assessed separate training/artifact and runtime/cache/qualification slices. Five findings were verified against the proposed documents/reference sources and corrected by the integration owner:

- Preserve token-weighted inner reduction within a microbatch and actual Accelerator accumulation scaling, not a global token mean across unequal microsteps; add an accumulation>1 parity fixture.
- Add the worker dependency for runnable link-training acceptance and separate link-specific data packs from role-SFT data.
- Separate reusable qualification keys from individual generation sample/replicate identity, with explicit hardware/task/validated-limits envelopes.
- Separate generation/resume, evaluation and qualification identity domains so evaluator corrections rescore/requalify without invalidating generated receipts or numerical caches.
- Add the worker dependency for the benchmark's actual worker-to-report completion gate.

Reviewers acknowledged that the described changes address their findings; they did not independently re-review the edited documents. This is design review, not code review, production qualification or approval to execute.

## Primary references

Versioned source: [MLX-LM v0.31.3 LoRA guide](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/LORA.md), [cache](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/models/cache.py), [quantization/load utilities](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/utils.py), [LoRA entrypoint](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/lora.py), [trainer](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/tuner/trainer.py). Installed sources remain authoritative where guide text and actual parser behavior differ.
