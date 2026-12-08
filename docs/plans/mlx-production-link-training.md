---
status: in-progress
depends: [mlx-production-contracts, mlx-production-worker]
specs:
  - docs/specs/mlx-production.md
---
# Plan: reference-equivalent MLX inner and outer RecursiveLink training

## Scope

Native normalized-residual inner/outer training for sequential-light, preserving reference supervised objectives and full cross-round gradients. Reuse decoder/link primitives, not the inference engine. Float32 loss/gradient/update qualification comes before quantized-base or LoRA integration. Other adapter architectures/styles are explicit later capabilities.

## Implements

`docs/specs/mlx-production.md` section 8 and shared training identity/checkpoint requirements in sections 4/7.

## Files and ownership

Create `recursive_mlx/training/{link_data,losses,inner,outer,optim}.py` and `tests_mlx/test_link_training.py`; coordinate the `training/checkpoint.py` interface with the QLoRA owner, who implements persistence. `link_data.py` owns teacher-forced slot/mask packs, while QLoRA's `data.py` owns role-SFT examples. Modify `recursive_mlx/links.py` only to expose pure differentiable application separate from inference finite-value checks. Reference `train/model.py`, `train/train_inner.py`, `train/outer/common.py`, `train/outer/sequential.py` remain independent oracles.

## Approach

- [ ] Capture same-weight FP32 link/decoder training fixtures with reference masks, slots, source rows, losses and effective hyperparameters. Serialize resolved settings: model/CLI MSE defaults differ, so names alone do not identify behavior.
- [ ] Implement pure masked alignment: pair mask=`latent_mask[:,1:]*attention_mask[:,:-1]`, predictions from inner(hidden[:,:-1]), next-token embeddings as targets, FP32 reductions, denominator clamped to1. Match PyTorch 1-cosine with per-vector norm epsilon clamp and optional masked mean-dimension MSE; do not substitute MLX's differently defined similarity helper.
- [ ] Inner training freezes decoder/embedding targets; only inner parameters update. Start with unpadded per-example processing, reproduce token-weighted reduction within each reference microbatch, and preserve effective microbatch accumulation/scaling rather than replacing it with a global token mean. Qualify the reference's explicit loss division together with Accelerator's configured scaling before declaring update parity. Add explicit padding/mask/position support before batching; never silently feed padded data to current causal-only inference adapter.
- [ ] Build teacher-forced sequential stage packs matching gold plan/refinement/answer spans, slot injection, assistant selection, truncation and latent trimming. Round-zero planner can be constant; downstream frozen decoder/inner modules retain gradients with respect to incoming outer-link embeddings.
- [ ] Unroll complete recurrent feedback across rounds; compute final-only or weighted nonfinal solver CE exactly as configured. Replace ignored -100 labels with safe IDs before gather/CE, mask and normalize afterward. This is not autoregressive inference latent rollout, generated-latent BPTT, scheduled sampling or truncated backpropagation.
- [ ] Match reference AdamW explicitly: betas(.9,.95), epsilon, bias_correction=True, scheduling, clipping, accumulation and parameter-group decay. Inner excludes bias/1D decay; outer reference decays link group. Exclude graph-inactive edges from updates/moments (e.g. feedback edge at one round), rather than treating zero arrays as absent gradients.
- [ ] Add per-instance gradient recomputation preserving input gradients through frozen layers; avoid upstream class-global monkey patches across roles. Measure full-graph memory; `.eval()` does not sever differentiation or guarantee bounded graph storage.
- [ ] Expose native inner/outer operations through the already-landed supervised worker and add training admission estimates. Pure loss/gradient prototyping may start after contracts, but this node's completion requires its worker dependency. Integrate the shared QLoRA checkpoint at release integration after its owner lands; do not duplicate controller or persistence implementations.
- [ ] Exercise actual tiny inner update and two/three-round outer update, including upstream-edge gradient response to changed final targets. At release integration, consume approved base+LoRA roles and train/requalify new links before end-to-end inference.

## Validation

- [ ] Same-weight FP32 losses, gradients and single optimizer update match reference under frozen preapproved tolerances, including near-zero norms, mask shifts, empty valid regions and ignored labels.
- [ ] Frozen base and inner leaves stay unchanged during outer training while nonzero gradients reach early outer edges through frozen modules and feedback; no detached-round shortcut passes.
- [ ] Round1 feedback edge and optimizer state remain unchanged; round2/3 activates expected feedback gradients. A numerical zero gradient on an active edge is not misclassified as inactive.
- [ ] Final-only versus weighted-nonfinal losses and valid-sample/token normalization match reference. Inner fixtures include accumulation>1 with unequal valid-token counts per microbatch and the actual Accelerator scaling path; clipping, decay and update-boundary counters also match.
- [ ] Recomputation versus non-recomputation preserves loss/gradients and leaves other role classes untouched. Padded batching remains unsupported until separate masks/position checks pass.
- [ ] Tiny actual CLI inner/outer operations produce re-loadable links, and exported links execute the native recurrent inference path. Checkpoint continuation is exercised through the shared implementation at release integration.

Proposed check: `python -m unittest discover -s tests_mlx -p test_link_training.py -v` in separate native and Torch-reference qualification environments. Runtime: `recursive-mas-mlx train-inner --config /approved/inner.json --output /private/inner --memory-budget-bytes BYTES` and `recursive-mas-mlx train-outer --config /approved/outer.json --output /private/outer --memory-budget-bytes BYTES`; both commands exist and require the explicit recipe fields in `docs/MLX_TRAINING.md`.

## Risks / unknowns

Freezing parameters must not stop input gradients. Optimizer defaults and absent-versus-zero gradients can break parity even when scalar losses match. Full recurrent graphs may not fit a target Mac; lower approved bounds or declare unavailable rather than silently truncate the objective. Quantized-base input gradients require separate qualification, not an inference-success inference.

## Notes

Native differentiable inner and complete teacher-forced sequential outer objectives use separate worker training operations and update-boundary checkpoints. Trained artifacts bind exact effective role and inner-link identities. Real-data training and downstream production qualification remain outstanding.

## Follow-ups

Other collaboration trainers and adapter variants: `mlx-production-style-coverage`. Advanced recomputation/precision policies: `mlx-production-advanced-profiles`.
