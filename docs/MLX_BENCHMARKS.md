# Paired inference benchmarks (experimental)

The current harness measures cache-policy variants with one immutable schema 2 bundle. It does not confer production status on a profile. Freeze the protocol before inference: schema `1`; `bundle` and `bundle_id` from `inspect`; `input` and `input_sha256` for the plain question JSON; fixed `chat_date`; `task` (`math` or `choice`); a `synthetic` boolean; randomization `seed`; `warmups`, `warm_blocks`, and `cold_prompts` as sample IDs; `policies` with `baseline` and `candidate`; and exact `limits`, `memory_budget_bytes`, `reserve_bytes`. Each warm prompt occurs once in the scheduled quality evidence. Set `synthetic: true` for random-weight fixtures.

```sh
recursive-mas-mlx benchmark --protocol /approved/protocol.json --output /private/campaign/warm \
  --memory-budget-bytes "$MLX_BUDGET" --host-reserve-bytes "$HOST_RESERVE" --allow-unqualified
recursive-mas-mlx qualify --protocol /approved/protocol.json --reports /private/campaign \
  --gold /approved/gold-by-id.json --output /private/qualification.json
```

Pass `--rounds`, `--latent-steps`, `--max-tokens`, `--max-context`, `--max-samples`, and `--timeout-s` when the protocol differs from CLI defaults. Every setting must match before the worker loads a model. Warm trials run randomized arm order within frozen blocks in one finite, load-once worker; each trial starts fresh KV and commits a new receipt. `resident_seconds` is sample-ready to durable receipt, not CLI latency. `verify_seconds`, `load_seconds`, allocator counters, and process-level `operation_elapsed_s` are separate observations. Synchronized wall time is not GPU-only time. Filesystem cache state is uncontrolled unless established independently.

For each cold arm, run `benchmark --cold-trial INDEX:ARM` in its own operation, with output `campaign/cold-INDEX-ARM`. On success the CLI publishes `operation.json` after reaping; it binds the parent-observed elapsed time to the worker's run hash. Schedule arm ordering before running the campaign. Do not count cold success without its matching worker exit and durable trial receipt. Existing benchmark result directories never resume as fresh measurements.

Gold is read only by `qualify`. It records independent evaluator identity, parse coverage, missing/failed observations, paired exact quality bounds, and block-resampled timing intervals. A 50-prompt zero-loss canary cannot prove 1 percentage point non-inferiority. No profile qualifies through a tiny run, latency-only claim, or repeat prompts. At least 100 distinct warm prompts in five paired blocks, two warmups, ten fresh cold pairs, and separate approved recovery, resource and soak evidence are necessary for release. C++ is not compared: no real exposed residual dispatch result warrants a native candidate.
