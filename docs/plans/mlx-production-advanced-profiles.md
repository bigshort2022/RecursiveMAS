---
status: in-progress
depends: [mlx-production-release]
specs:
  - docs/specs/mlx-production.md
---
# Plan: separately qualified advanced memory and throughput profiles

## Scope

Feature experiments with explicit graduation gates: prefill tuning, immutable textual-prefix reuse, quantized KV, per-role/module mixed precision, batched execution and bounded streaming observations. They extend—not bypass—the first qualified profile. No automatic speculative decoding, universal paged-attention rewrite or distributed service.

## Implements

`docs/specs/mlx-production.md` sections 5–6 and 11, advanced profiles.

## Files and ownership

Extend `recursive_mlx/{backend,engine,resources,quantization}.py`; create `recursive_mlx/prefix_cache.py`, `tests_mlx/test_advanced_cache.py`, `tests_mlx/test_batching.py`; extend benchmark profiles and `docs/MLX_PRODUCTION.md`. Cache owner leads prefix/KV; quant owner leads precision; batching changes are serial within backend/engine or routed through their integration owner.

## Approach

- [ ] Tune existing correct prefill chunk sizes by context/latent/host profile; measure evaluated time and peak, including cancellation responsiveness. Freeze winning configuration before held-out qualification.
- [ ] Implement a bounded byte-accounted prefix snapshot pool only for proven identical causal prefixes under effective model/LoRA/prompt/position/dtype identity. Prefix before changed latent slots may be reusable; token-only keys never identify continuous inputs. Store last hidden or validated replay semantics and independent mutable branches; no cross-role sharing.
- [ ] Add explicit quantized-KV profiles using pinned supported cache classes and head/group constraints. Distinguish full-cache conversion threshold from a hypothetical recent-float-tail scheme; include scales/biases, backing-capacity conversion and transient attention scores in admission. Reject unsupported rotating/sliding quantization.
- [ ] Evaluate affine per-role/per-module profiles and sensitivity-guided float exceptions, protecting tied embedding logits explicitly. Broader quantization modes require pinned implementation support, lineage and independent quality/resource gates. Links remain dense until a distinct justified experiment.
- [ ] Add batched inference only with explicit masks/positions, per-row cache offsets, unequal prompt/latent lengths, per-row EOS and bounded queue/shape behavior. Preserve batch-one results for equivalent policies; do not claim drop-in cache compatibility for every family.
- [ ] Add optional bounded streaming token/event output without storing raw latent trajectories or changing durable final-result authority. Backpressure/disconnection cannot disable cancellation or cause unbounded memory.
- [ ] Run one-variable-at-a-time benchmark arms, then selected combinations. Keep profiles experimental unless strict quality, full resource and claimed performance gates pass; publish negative/inconclusive results.

## Validation

- [ ] Changed latent/LoRA/template/position identity misses reuse; snapshot branches never mutate each other; byte budget/eviction includes copied/transient state and cached last hidden.
- [ ] Exact prefix hit needs no erroneous extra token consume; chunk/window/group boundaries preserve the qualified contract or fail explicitly.
- [ ] Quantized KV has independently scored quality, measured prefill/decode/conversion peaks and correct metadata; lower resident cache size is not presented as lower total peak or faster execution without evidence.
- [ ] Batch1/unequal-length/left-padding/EOS permutations match the approved scalar behavior; one stopped row does not advance another row incorrectly.
- [ ] Stream disconnect/backpressure preserves bounded memory, final receipt correctness and deadline escalation.
- [ ] Every promoted combination has its own profile/report; no unsupported cache family or unmeasured precision recipe becomes default.

Proposed focused checks: `python -m unittest discover -s tests_mlx -p test_advanced_cache.py -v` and `... -p test_batching.py -v`; actual benchmark/profile commands from release plan exercise each candidate. A feature that fails its gate remains unsupported/experimental, not silently enabled.

## Risks / unknowns

Quantized attention may materialize a large score matrix and increase prefill peak. Prefix branch copies can erase latency/memory gains. Batch cache offset conventions differ from scalar caches. LoRA and model changes invalidate KV even with identical token IDs.

## Notes

Worker candidates now exercise bounded prefill chunks, byte-capped same-operation text prefix reuse, ordinary and affine4/8 group64 KV, independent batched decode and prefill, module float exceptions, and optional token observations. Hybrid/rotating batching and affine KV fail closed. Real per-profile sensitivity, context, precision, quality and residency sweeps are still required before promotion.

## Follow-ups

Speculative decoding, link quantization, distributed execution and a network service need separate evidence-driven design approval; they are deliberately not default promises of this program.
