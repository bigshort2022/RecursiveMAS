# RecursiveMAS MLX Production Readiness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: use `subagent-driven-development` or `executing-plans` to execute accepted plan nodes. Work from dependency frontmatter, not this dated overview. Planning is not permission to implement or acquire models.

**Goal:** refactor shared execution policy, production-qualify native MLX inference, and deliver `mlx-lm` role QLoRA plus native RecursiveLink training with reproducible evidence.

**Architecture:** small backend-neutral semantic contracts; independent PyTorch and MLX numerical paths; an owned native worker with host admission; immutable artifacts/results/qualification profiles. Harden the existing `recursive_mlx` package rather than create a second MLX backend.

**Tech stack:** Python; current research reference PyTorch/Transformers in its own environment; initially pinned MLX 0.32.2 / MLX-LM 0.31.3; safetensors; JSON/JSONL; stdlib unittest; optional separately locked `mlx-lm[train]` dependencies. No service, queue or CUDA quantization dependency is required.

**State:** proposed plan set, not an implementation or release claim. Review design and policy targets before execution. Existing `mlx-inference-preview.md` is in progress and unchanged. The accepted preview remains the working baseline until each cutover gate passes.

**Approved amendment boundary:** documentation only, retained on published guide baseline `407eb78ea24d96c1ef53da4cba3752f8b108d6bb` with its RoPE loader correction. Neither this approval nor source inspection proves a latency gain or authorizes runtime work. Future comparisons pin identical shared implementations and effective model/RoPE configuration; historical investigation evidence below stays historical.

## Design and evidence

- Proposed desired state: [`../specs/mlx-production.md`](../specs/mlx-production.md).
- Existing full-port context: [`../specs/mlx-port.md`](../specs/mlx-port.md).
- Specialist evidence and cross-examination: [`2026-11-01-mlx-design-investigation.md`](2026-11-01-mlx-design-investigation.md).
- Historical preview evidence: [`../MLX_VERIFICATION.md`](../MLX_VERIFICATION.md); not rerun in this planning pass.

## Delivery sequence

| Stage | Plan nodes | Deliverable and integration gate |
|---|---|---|
| Contract cutover | [contracts](mlx-production-contracts.md) | Canonical prompts/catalog/identities, structured reference execution, installable isolated packages and built-in-only artifact policy |
| Runtime and numerical foundations | [worker](mlx-production-worker.md), [KV](mlx-production-kv-cache.md), [quantization](mlx-production-quantization.md) | Pure KV mathematics and artifact/width work may start after contracts; controller-backed KV acceptance and quantization completion require worker integration; benchmark completion follows worker, with pure scorer/statistical work possible early |
| Qualification harness | [benchmarks](mlx-production-benchmarks.md) | Worker-backed generation -> durable receipt -> independent scoring/report, with separate generation/evaluation/qualification identities |
| Native training | [QLoRA](mlx-production-qlora.md), [link training](mlx-production-link-training.md) | QLoRA follows quantization+worker; link-training completion follows worker, with early pure-gradient prototyping possible after contracts |
| First production graduation | [release](mlx-production-release.md) | Full approved sequential-light profiles, quality/resource/recovery proof, training-to-inference integration and independent review |
| Additional profile graduation | [advanced profiles](mlx-production-advanced-profiles.md), [style coverage](mlx-production-style-coverage.md) | Quantized KV/prefix reuse/batching and additional family/topology support, separately qualified |

The completion dependencies live in each node's `depends:` field; KV additionally names its mandatory worker integration gate without delaying pure numerical work. The first inference release may qualify profiles independently, but the requested program is complete only when role QLoRA and inner/outer training are integrated and independently qualified. Additional patterns do not become supported simply because the common contracts describe them. C++ is optional and never a release prerequisite for inference or training.

## Team and ownership

Seven read-only design specialists investigated refactoring, cache semantics, quantized artifacts, role QLoRA, link training, qualification and production operations. The integration owner selected the shared-contract architecture and resolves cross-cutting changes. For implementation, use isolated worktrees only for genuinely ready nodes.

- Integration owner: shared schemas, catalog, packaging, CLI registration, prompt extraction and result identities.
- Runtime owner: `controller.py`, `worker.py`, `admission.py`, `resources.py`; existing runner/results integration.
- Cache owner: backend prefill/append/cache methods and engine rollout/decode changes.
- Artifact owner: quantization, bundle-v2 admission/migration, loader and conversion lineage.
- Training owner: role data/LoRA/checkpoint loop; link-training owner has separate losses/inner/outer files.
- Qualification owner: evaluator, benchmark protocols/reports, trusted hardware CI and profile promotion.

`backend.py`, `bundle.py`, `runner.py`, `cli.py`, `training/checkpoint.py` and package metadata are shared integration files: assign one owner at a time. Slice agents propose patches/interfaces to that owner rather than concurrently editing those files. Baseline contracts land before consumers. QLoRA and link-training owners share the checkpoint format; the QLoRA plan owns its implementation and link trainers integrate it later.

## Recommended interfaces to freeze

Proposed APIs, not existing symbols:

```python
# Pure metadata: no model/framework imports.
resolve_profile(request, catalog) -> ResolvedProfile
validate_artifact(manifest, policy) -> VerifiedArtifact
# Public lifecycle: parent process never initializes Metal.
run(request, *, on_event=None, cancellation=None) -> RunOutcome
# Native numerical adapter: stage owns the mutable cache.
backend.new_cache()
backend.prefill_embeddings(embeds, *, cache, chunk_size, budget)
backend.append_embeddings(embeds, *, cache, expected_offset, budget)
# Existing backend.hidden(embeds) remains the uncached oracle.
```

`RunRequest` includes an explicit operation (`infer`, `role_train`, `inner_train`, `outer_train`, `convert`, `benchmark`), profile/artifact/input/output references, finite limits, memory/reserve policy and replicate identity. `RunOutcome` distinguishes success, cancelled, deadline, capacity, storage uncertainty, invalid artifact and crashed worker. Returned receipts are authoritative; logs are not a protocol.

## Decisions and tradeoffs

1. **Refactor edge policy, not the math:** remove prompt/catalog/result duplication and `sys.argv`/stdout parsing; keep reference algorithms independent.
2. **Optimize Python first:** exact ordinary stage-local KV -> bounded/coalesced synchronization and immutable metadata cleanup -> suitable compiled pure array subgraphs -> conditional whole-stage C++ inside the same worker. Preserve finite/error/EOS/cancellation and consumed-position semantics; no reuse of stage KV across changed latent slots, roles, rounds or samples.
3. **Affine 4/8-bit base models, dense links:** fix logical hidden-width discovery and record actual quantization coverage before admitting bundles.
4. **Role QLoRA is a new objective:** it is not the reference cosine/MSE inner-link trainer. Adapted roles require retrained/requalified links.
5. **Exact training continuation is project-owned:** stock mlx-lm reloads adapter weights only. A checkpointable narrow loop must persist optimizer/RNG/data position; otherwise it may be exposed only as explicit warm-start and cannot pass the production-training gate.
6. **Local production first:** dedicated process, one cooperating host accelerator lease, full deadline, cancellation escalation and durable recovery. A multi-tenant network service is a separate project.
7. **Evidence gates, not speed promises:** proposed 1-point quality non-inferiority, >=1.20x median speedup with lower95% >1.10x for a speed claim, p95 ratio upper95% <=1.05, and bounded real-model soak. These are proposed policy targets, not observations.
8. **Native only if it earns the existing gates:** measure exposed residual dispatch/graph-building headroom against optimized Python before a whole rollout/decode-stage candidate; hold allocator/fusion/cache/output work constant and require paired parity/quality/resource/statistical latency acceptance. Failure or inconclusive evidence keeps Python with no speed claim. Amdahl examples are hypothetical, not measurements; no model/training rewrite, daemon, generic executor or mandatory native node.
9. **Bound residency and compiler state:** worker and benchmarks share one finite load-once operation with explicit warmup/sample/trial caps, fresh stage KV, operation-wide deadline and lease through confirmed exit. Report resident sample-to-durable-receipt latency separately from whole-operation totals and fresh-process cold pairs; warm trials are not warm CLI invocations. Qualify pinned export/cache compatibility and account for compilation misses/memory separately from numerical cache ownership.

## Validation strategy

Each node lists concrete behavior tests, real smoke scenarios and exact proposed command surfaces. New files/commands below are implementation targets, not runnable today. Keep uncertain-boundary regression tests; use throwaway corpus comparison for extraction rather than permanent source-text or wording assertions. Existing unittest conventions remain.

Baseline commands available today:

```sh
.venv/bin/python -m recursive_mlx smoke
.venv/bin/python -m recursive_mlx --help
.venv/bin/python -m mlx_lm lora --help
```

Separate environments are required for Torch parity/conversion, native inference and native training. Do not merge incompatible Transformers/tokenizer pins. Run checks once after a coherent slice, not repeatedly while shared edits are in flight. Every implementation node must exercise the actual changed CLI/API path and attach observations; tests alone do not establish production behavior.

## Inputs required before real qualification

Design acceptance; local approved model/tokenizer/link revisions and redistribution policy; disjoint training/held-out datasets; permitted target Macs; explicit host reserve/memory/deadline budgets; and frozen numerical/statistical protocols. Missing assets do not block contract and tiny-fixture implementation, but they do block profile graduation. Never substitute random fixtures or a smaller model for the advertised release gate.

The original planning pass performed no implementation, commits, dependency installation, model downloads, uploads or deployment. This documentation-only amendment is retained as a local proposal commit; all implementation/check commands above remain proposed, not results of the amendment.
