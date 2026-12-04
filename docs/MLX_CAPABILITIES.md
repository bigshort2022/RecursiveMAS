# Native capability limits

`recursive-mas-mlx capabilities` distinguishes experimental CLI paths from unavailable capabilities and reports no production-qualified profiles. Production qualification is for exact model/link/dataset/runtime/hardware/limit identities, not a family name.

- Sequential-light: Qwen3 planner, Llama critic, Qwen2 solver. Ordinary KV is stage-local. Opt-in `--batch-size 2..8` uses independent row positions, padding masks, and EOS. Answer retries are fresh scalar stages.
- `--cache kv4` or `kv8` packs stage KV from the first position using affine group 64 on admitted full-history decoders. Compressed backing is not lower total peak: admission also includes scales/biases, growth and attention-score workspace. It does not replace rotating or recurrent state.
- `--prefix-bytes` retains exact leading text snapshots within one bounded owned inference operation. Each mutable branch is independent; latent tails and later text are recomputed. No cross-worker or cross-role reuse. It cannot be combined with batching, rotating/hybrid caches, or packed KV. Bounded chunks, pure selection compilation, and best-effort token events are separate experimental settings.
- Affine4/8 weight conversion, float module exceptions, QLoRA, verified LoRA fusion/requantization, and teacher-forced link objectives are separate local candidates with independent lineage and qualification.
- Experimental sealed bundles run sequential-scaled, mixture, distillation (both roles execute), and deliberation with explicit inert fixtures. Gemma's sliding caches and Qwen3.5 recurrent caches retain their native semantics; neither admits batch or packed-KV candidates. Local Mistral sliding windows are explicit. No released full-size profile was validated.
- Live tool calls, executing generated code, and tool fallback are refused. Deliberation needs an explicit `frozen_tools` array for every sample (`[]` is a no-call fixture). Entries are exact `name`, `request`, `result` matches; they are never executed. A live broker requires independent approval and isolation.
- C++ is not selected. The benchmark does not establish residual dispatch headroom on approved real workloads.
