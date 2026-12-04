# Native MLX release status

**Experimental; no production-qualified profiles.** The CLI runs local, offline, greedy native candidates on Apple Silicon. The PyTorch implementation remains an independent numerical reference. `recursive-mas-mlx capabilities` reports experimental and unavailable features; it does not infer qualification from the presence of weights or software.

## Install and smoke

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-mlx.lock.txt
uv pip install --python .venv/bin/python --no-deps .
.venv/bin/recursive-mas-mlx doctor
.venv/bin/recursive-mas-mlx status
.venv/bin/recursive-mas-mlx smoke --cache ordinary --rounds 3
```

The smoke command uses tiny randomly initialized models. A native operation holds one cooperative host lease, checks current macOS memory pressure against its budget and reserve, and runs in a separate interpreter. The parent uses bounded private events and keeps the lease through exit. These checks do not reserve physical memory or stop unrelated programs. The default CLI reserve is 4 GiB; choose an approved larger reserve when required. `operation_elapsed_s` includes child startup and exit; stage elapsed time does not.

Use a separate environment installed from `requirements-mlx-parity.lock.txt` only for matched Torch/MLX campaigns. Keep native inference and native training environments Torch-free. `recursive-mas-mlx inspect` does not import either runtime.

The standard-library API is `recursive_mlx.controller.run(RunRequest(...))` (`RunRequest` and `Limits` live in `recursive_mas.contracts`). To cancel, pass a `threading.Event` as `cancellation` and set it from another thread. Only a terminal outcome with confirmed worker exit establishes that an already-started operation stopped. Logs are asynchronous observations; durable sample receipts determine what is resumable. The result directory must be private and separate from input and model directories.

## Bundle migration and execution

`inspect` can read schema 1 as historical preview metadata. `run` and `benchmark` require schema 2. An explicit copy leaves the original bundle and its receipts untouched:

```sh
recursive-mas-mlx migrate-bundle /approved/preview/bundle.json /private/new-bundle
recursive-mas-mlx inspect /private/new-bundle/bundle.json
recursive-mas-mlx run --bundle /private/new-bundle/bundle.json \
  --input /approved/questions.json --output /private/new-run --memory-budget-bytes "$MLX_BUDGET" \
  --host-reserve-bytes "$HOST_RESERVE" --cache ordinary --chat-date '26 Jul 2024' --dry-run
```

Use a new run directory after changing profile, artifacts, prompt date, bounds or generation code. To execute the dry-run command, replace `--dry-run` with `--allow-unqualified`. Candidate cache settings: `uncached` (oracle), `latent`, `decode`, `ordinary` (both). A capacity denial is not permission to reduce the host reserve or fall back to a different model. Roll back by selecting a previously retained application/lock/bundle in a separate environment and a separate result directory.

`--compile-selection` compiles only the pure finite-logits and argmax selection graph. It is a separate experimental setting and is not compiled model/cache export or a latency claim.
`--prefill-chunk-size` bounds cached prefill chunks and changes the profile identity; no size is selected by a full-profile sweep. `--stream-tokens` sends best-effort token IDs and stage/index metadata to stderr (`on_event` in the library), not decoded text or latents. Events may be dropped under backpressure; durable final outputs remain authoritative.
See [candidate profiles and supported combinations](MLX_CAPABILITIES.md) for `--prefix-bytes`, `--batch-size`, packed KV, and schema 2 collaboration styles.

For new bundles, place approved assets in an owner-private directory and use `seal-bundle --layout layout.json --output /private/assembled-bundle`. The external layout names the `roles`, `outer` links, an `estimated_peak_bytes`, and optional link training provenance; it does not contain file hashes, which sealing derives. Verify the printed manifest before running. Adapted roles require exact base and adapter identity. A `training_seed` bundle cannot run inference; a `trained` candidate binds link markers to effective models and the exact set of inner links used by outer training. Candidate status is not qualification.

See [quantization](MLX_QUANTIZATION.md), [training](MLX_TRAINING.md), [paired campaigns](MLX_BENCHMARKS.md), and [capability limits](MLX_CAPABILITIES.md). Real-model qualification requires approved local revisions and disjoint data, a frozen protocol with adequate sample sizes, an applicable resource envelope, independent numerical/recovery review, and a successful 30-minute soak. No language-comparison evidence justifies a C++ executor yet.
