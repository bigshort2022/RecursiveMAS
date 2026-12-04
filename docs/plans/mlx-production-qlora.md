---
status: in-progress
depends: [mlx-production-quantization, mlx-production-worker]
specs:
  - docs/specs/mlx-production.md
---
# Plan: production role LoRA/QLoRA through mlx-lm

## Scope

A complete local role-SFT workflow: source data -> split/render/mask -> train frozen-base LoRA -> durable state continuation -> post-training evaluation -> immutable unfused export -> native load. QLoRA uses a quantized base artifact, not a separate upstream `--qlora` flag. This does not replace inner/outer RecursiveLink training.

## Implements

`docs/specs/mlx-production.md` sections 4, 7 and training durability in section 9.

## Files and ownership

Create `recursive_mlx/training/{__init__,config,data,role,checkpoint,artifacts}.py`, `requirements-mlx-train.txt`, `requirements-mlx-train.lock.txt`, `tests_mlx/test_qlora.py`, `tests_mlx/test_training_checkpoint.py` and `docs/MLX_TRAINING.md`. Extend `backend.py` with explicit admitted `adapter_path`; integration owner coordinates bundle/CLI/controller updates. This plan owns shared training checkpoint implementation; link-training plan consumes it at integration.

## Approach

- [ ] Lock optional `mlx-lm[train]==0.31.3` plus compatible dependencies in a distinct environment; inference remains Torch-free and does not require training extras. Use approved local artifacts and a supervised single-role worker.
- [ ] Export grouped/disjoint local train/valid/test JSONL from canonical role examples. Planner target=`plan`, critic/refiner target=`refined_plan`, solver target=`answer`; preserve predecessor text, question-order policy, task metadata and provenance. Split by original problem identity before role expansion; detect duplicates/near-duplicate source leakage.
- [ ] Render pretokenized completion offsets under shared explicit template/thinking policy. Do not trust stock ChatDataset defaults to reproduce non-thinking Qwen3. Mask prompt tokens; reject empty or truncation-erased completions, unsupported templates, invalid IDs and zero supervised counts. Keep evaluation gold out of inference.
- [ ] Load the local base with built-in-only architecture policy and `trust_remote_code=False`; reject `model_file`. Avoid stock `lora.run`, which requests remote tokenizer code. Freeze base, use pinned `linear_to_lora_layers`, and assert only selected A/B leaves are trainable.
- [ ] Initial declared trial config: rank8, direct scale20, dropout0, q/v projections, last min(16,layer_count) blocks; reject0-layer selection rather than inherit upstream's surprising slicing. Broader targets/ranks remain explicit experiments. Record actual matched modules and effective config, not inferred defaults.
- [ ] Reuse pinned LoRA modules, masked CE and batch utilities. Add a narrow checkpointable training loop rather than copy upstream trainer wholesale: expose optimizer-update events and all required continuation state. Make microstep versus optimizer-step semantics explicit; require final/save boundaries divisible by accumulation, reject abandoned trailing gradients. Record token/microbatch weighting. Run explicit evaluation after the final update, not only upstream pre-step validation.
- [ ] Atomically publish checkpoints at update boundaries containing A/B weights, optimizer/scheduler state/counters, MLX/NumPy/Python RNG, sampler permutation/cursor, dataset/config/runtime identity and step history. No partial-accumulation continuation. Verify keys/shapes before permissive upstream adapter loading. Expose upstream adapter-only reload as `warm_start`, with fresh-state disclosure, never exact resume.
- [ ] Support bounded cancellation/recomputation in the worker. Avoid class-global checkpoint monkey patches in shared role graphs; qualify per-instance recomputation or disable it. Training admission includes optimizer, activations and graph peaks, not just packed base bytes.
- [ ] Export immutable base+adapter artifacts, training/evaluation receipt and hashes; native loader attaches only the explicitly admitted role adapter. Optional fuse/dequantize/requantize creates a separate artifact and quality gate; GGUF is not promised for the whole Qwen3/Llama/Qwen2 bundle.
- [ ] Run actual local train->checkpoint->restart->final-evaluate->load->generate on a deterministic tiny fixture and an approved real-role dataset. At release integration, freeze role artifact then train/requalify inner and outer links; do not promote based only on lower perplexity.

## Validation

- [ ] Role mapping, group splits and completion masks are correct; system/user tokens contribute no CE, source problems do not cross splits, and fully truncated targets are rejected.
- [ ] Tiny affine4 base has actual quantized modules; finite gradients/updates change expected LoRA B/A when mathematically active and leave every frozen packed base/link leaf unchanged.
- [ ] N microsteps with accumulation A performs exactly N/A updates; save/evaluation boundaries and schedule counters are correct. Zero matched modules or trailing unsaved accumulation fails preflight.
- [ ] Unfused save/reload reproduces declared evaluation outputs. Wrong base/hash/targets/rank/shape fail before any partial load.
- [ ] Deterministic interrupted versus uninterrupted same-runtime runs restore next batches, optimizer moments, RNG and declared continuation tolerance; warm-start is labeled differently and makes no equivalence claim.
- [ ] Kill/storage faults cannot promote a partial checkpoint or adapter; published inference bundles are never modified in place.
- [ ] Actual project CLI trains and exports; native loader consumes exported adapter; final post-update held-out and downstream MAS scores, not only training loss, govern promotion.

Proposed checks: `python -m unittest discover -s tests_mlx -p test_qlora.py -v` and `... -p test_training_checkpoint.py -v`. Runtime: `recursive-mas-mlx train-role --config /approved/role-config.json --output /private/role-run --memory-budget-bytes BYTES`, then seal the exported adapter into a schema 2 bundle and run `recursive-mas-mlx run --bundle /approved/adapted/bundle.json --input /approved/input.json --output /private/run --memory-budget-bytes BYTES --allow-unqualified`. See `recursive-mas-mlx <command> --help` for the full argument schema.

Source-verified upstream inspection: `mlx_lm.lora --help` or `python -m mlx_lm lora --help`. Rank/scale/dropout/keys are YAML configuration, not nonexistent dedicated flags. Adapter-only `--resume-adapter-file` is not project exact-state resume.

## Risks / unknowns

Pinned upstream trainer saves weights only; durable full-state continuation is real implementation work and cannot be claimed via a callback lacking data/RNG/optimizer state. Role SFT uses textual predecessor plans; compatibility with continuous inference latents requires subsequent link training and whole-system checks. Fusion/requantization alters numerics and peak memory. Training an LLM role is not training RecursiveLinks.

## Notes

The local role trainer exports unfused artifacts and distinguishes exact checkpoint continuation from adapter-only warm-start. Tiny fixture evidence uses a genuinely packed affine base; approved real role data and downstream link qualification remain outstanding.

## Follow-ups

Whole-system adapted-role promotion is owned by `mlx-production-release` with `mlx-production-link-training`. Broader ranks/targets, DoRA/full fine-tuning, distributed training and external tracking integrations require independent evidence and are not default scope.
