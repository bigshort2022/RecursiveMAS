# Native training candidates

Use a dedicated Apple Silicon Python 3.12 environment with `requirements-mlx-train.lock.txt`. Keep the independent Torch environment separate. No command downloads data, models, or tokenizer code. The worker checks host admission and owns MLX allocations, deadline, cancellation and checkpoint publication.

```sh
recursive-mas-mlx train-role --config /approved/role.json --output /private/role-run \
  --memory-budget-bytes "$MLX_BUDGET" --host-reserve-bytes "$HOST_RESERVE"
recursive-mas-mlx train-inner --config /approved/inner.json --output /private/inner-run \
  --memory-budget-bytes "$MLX_BUDGET" --host-reserve-bytes "$HOST_RESERVE"
recursive-mas-mlx train-outer --config /approved/outer.json --output /private/outer-run \
  --memory-budget-bytes "$MLX_BUDGET" --host-reserve-bytes "$HOST_RESERVE"
```

Role config requires `role` (`planner`, `critic`, `solver`), `model_dir`, `dataset` and `microsteps`. The local JSONL contains grouped role supervision with question, plan, refined plan, and answer targets. The selected role updates only exact LoRA A/B leaves; base weights stay frozen. `scale` is direct MLX scale, not alpha divided by rank. Set accumulation, evaluation and checkpoint cadence in microsteps; ending or saving mid-update is rejected. The final held-out evaluation and immutable unfused export are separate from a production decision. A checkpoint `resume` restores optimizer, sampler and RNG state; `warm_start` imports only adapter weights and starts a new trajectory.

Link config requires `bundle` (schema 2), local `dataset`, optimizer `updates` and the reference-sensitive recipe: `schedule`, `warmup_steps`, `batch_size` and `max_length`, plus `accumulation_steps` for inner and `rounds` for outer training.
Native defaults are not the reference recipe (the reference CLIs default to cosine, 10 warmup steps, batch 2 and longer contexts), so state each value; the receipt serializes the full effective config.
Links train and publish in float32 (`link_dtype` in the receipt), which is the same-weight FP32 qualification path; freeze matching dtypes when comparing with a bf16 reference run.
An invalid or non-finite sample aborts native training with an actionable error, whereas the reference skips it and rescales; the claim is numerical equivalence on valid data, not identical behavior on invalid training data.
Inner training requires one named `role`; it aligns hidden states to next-token embeddings at supervised positions. Outer training sets `rounds` and backpropagates through complete teacher-forced recursion with frozen models and inner links; a one-round run does not train the feedback edge. Link candidates publish declared endpoints, weight hashes, and training lineage, not just tensor shapes.
Like the reference `DataLoader(shuffle=True, drop_last=True)`, each epoch draws only full `batch_size` batches and drops the remainder, so a dataset smaller than one batch is refused.
Inner accumulation windows still end at the epoch boundary, as Accelerate does; outer training takes one update per batch.

Adapted role metadata alone does not authorize previous links. Seal a separate `training_seed` bundle to initialize training, train the inner links for the effective roles, assemble them into a new seed, and train the outer links against those exact inner identities. A final `trained` candidate requires the inner and outer training markers as `training_provenance` for every link. Neither a low perplexity nor synthetic continuation success qualifies an adapted model for inference.

For mixture, distillation, and deliberation, `train-outer` selects the style from the sealed bundle. Use the reference fields (`hie_math_expert`, `hie_code_expert`, `hie_science_expert`, `answer`; `distill_expert`, `distill_learner`; `deliberation_reflector`, `deliberation_toolcaller`). The final answer is teacher-forced, nonfinal supervision is explicit, and every used edge retains input gradients. Non-sequential `train-inner` accepts explicit unpadded `input_ids` and latent/loss masks for the selected role. Deliberation accepts pre-recorded content as text only.
Mixture, distillation and deliberation `train-outer` also accept `"task": "code"` for code-family rows (`task_family`, `type`, `fn_name`), rendered with the reference code prompts; the code is training text and is never executed.
Sequential and inner training refuse the code task family before loading models, because their native data path builds math and choice prompts only.
