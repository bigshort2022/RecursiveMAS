---
status: in-progress
depends: [mlx-production-contracts]
specs:
  - docs/specs/mlx-production.md
---
# Plan: exact stage-local incremental KV execution

## Scope

Ordinary model-native KV for batch-one latent stages and final greedy decoding, with an explicit uncached oracle. Chunked prefill correctness and bounded cancellation are included. Persistent prefix reuse, lossy KV, rotation-as-truncation and batching belong to advanced profiles.

## Implements

`docs/specs/mlx-production.md` section 5 and cache identity/resource parts of sections 4/9.

## Files and ownership

Modify `recursive_mlx/{backend,engine,contracts}.py` and `tests_mlx/test_native.py`; create `tests_mlx/test_cache.py`. Integration owner handles bundle/profile/runner/CLI metadata after cache interface acceptance. No new competing family hierarchy or cache on a shared Backend instance.

Completion integration gate: pure cache mathematics may begin after contracts, but this node cannot complete until [worker](mlx-production-worker.md) supplies admitted controller-backed CLI/API execution and the acceptance item below passes. Do not add an in-process production path to bypass that gate.

## Approach

- [ ] Keep `Backend.hidden` as uncached oracle. Add `new_cache`, `prefill_embeddings(..., cache, chunk_size, budget)` and `append_embeddings(..., cache, expected_offset, budget)` returning normalized final-position hidden states. Use outer `model` for `make_prompt_cache` and inner `model.model` for hidden computation without vocabulary projection.
- [ ] Validate cache layer count/type/capability; pinned decoder `zip` loops must not silently omit layers on a malformed cache list. Model-native Llama sliding caches remain distinct; generic max-KV arguments are not universal caps.
- [ ] Represent stage state with semantic identity, consumed offset, last hidden and pending input. Latent rollout prefills P positions, then consumes L-1 inner-generated embeddings for L saved raw states. Assert final offset P+L-1. Do not consume the final pending embedding or remove the reference's later inner-link pass before outer mapping.
- [ ] Preserve original tokenized-prefix/continuous-latent/tokenized-suffix segmentation, dtype casts and FP32 solver feedback. Create and discard a fresh cache for each role/round/sample stage; release after evaluated outgoing mapping.
- [ ] Implement solver-prefill plus one-token decode. Select/emit token from current hidden state; append its embedding only if another step is needed. Preserve EOS inclusion and output cap; terminal consumed offset is P+N-1 for N emitted tokens.
- [ ] Chunk prefill with causal masks/positions preserved, including chunks spanning continuous latent slots. Check budgets between chunks/appends; include cache capacity growth/transients in resource observations. A rotating full-attention cache cannot silently replace exact history.
- [ ] Add independent latent-only, decode-only and combined profile selectors to enable attribution. Cache policy enters immutable identity; old receipts cannot masquerade as a new cached run.
- [ ] Run actual multi-round tiny inference cached versus uncached, capture hidden/mapped states/logits/tokens/offsets, and hand paired observations to the benchmark harness. No synthetic timing is promoted as a real-model speed claim.
- [ ] After exact ordinary KV, bound/coalesce synchronization and move immutable metadata discovery outside hot loops; then qualify suitable compiled pure array subgraphs. Preserve finite/error/EOS/cancellation decisions and bounded graph growth; do not trace Python `.item()` branches or budget checks as array computation.
- [ ] Separate reusable graph signatures from fresh role/round/sample KV. Bind model/LoRA/link/config/runtime and export/compile identities, dtype/layout/masks/cache representation and captured constants; evaluator-only changes do not invalidate generation. Bound specializations; verify MLX 0.32.2 actual model/cache export/import parity, explicit offsets/valid lengths/capacity and evaluated immutable weights. No stale captured cache or attention through padding.
- [ ] Only after the benchmark plan measures residual exposed dispatch headroom against optimized Python, consider the spec's worker-owned whole-stage C++ interface. No per-token Python callbacks or tensor copies; preserve array/cache lifetime, cancellation/completion ordering and consumed offsets. Python remains the default on failed/inconclusive parity, quality, resource or statistical latency gates; native execution is not required for this node or any release.

## Validation

- [ ] Qwen3/Llama/Qwen2 fixed same-weight fixtures, latent lengths 1/2/4, match every hidden/mapped/logit at existing FP32 tolerances; two/three rounds preserve recurrence and final tokens.
- [ ] P=3,L=4 ends at offset6, with final latent unconsumed. Deliberately consuming it yields the next state and cannot be mistaken for a returned step.
- [ ] Prefill chunk sizes 1/2/P-1/P/P+1, including latent-boundary splits, match full prefill. Cross positions255/256/257 to exercise allocated-cache growth without exposing padded capacity to attention.
- [ ] EOS-first, EOS-after-one and length-limit cases match uncached token arrays/offsets for tied and untied heads.
- [ ] Same-shape changed incoming latents, role/round/model/LoRA/template/dtype changes cannot reuse old stage state. Incorrect layer count/unsupported cache combination fails explicitly.
- [ ] Cancellation never consumes additional positions after its checked boundary; failures release cache ownership; next sample starts at zero.
- [ ] After worker integration, actual admitted controller-backed CLI profile selection and Python API execute the cached path and produce cache-aware receipts; benchmark reports distinguish latent versus decode contribution. This mandatory completion gate is owned jointly by the cache and runtime integration owners.
- [ ] Synchronization/compiled candidates preserve the same hidden/logit/token/offset fixtures, nonfinite error boundaries and cancellation semantics, including 255/256/257 growth, EOS-first/EOS-after-one/cap and changed incoming latents. Validate shape/adapter/export reload signatures independently of fresh stage cache resets.

Proposed check: `python -m unittest discover -s tests_mlx -p test_cache.py -v`. Proposed smoke: `recursive-mas-mlx smoke --cache ordinary --rounds 3`; expose that option during implementation, not as an existing command. Full-size timing/quality is a release-plan gate.

## Risks / unknowns

Hidden-state equivalence on tiny models is not full-size numeric qualification. Cache offsets count consumed embeddings, not output tokens. Allocator cache and attention KV are different objects. No prompt-token-only identity can describe changed continuous latent content.

## Notes

Ordinary KV and uncached oracle are selectable via `--cache ordinary` and `--cache uncached`; latent/decode ablations are also selectable. Tiny tests cover family cache parity, 255/256/257 growth, consumed offsets, cancellation and recurrence. Production-size, compiled-model export and residual dispatch evidence are not established.

## Follow-ups

Owned by `mlx-production-advanced-profiles`: immutable-prefix reuse, quantized KV and batching. Additional model-native cache families belong to `mlx-production-style-coverage`.
