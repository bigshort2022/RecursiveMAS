# Guided workflow: Sequential-Light math

`mas_guide` tells you what to run, verifies each Step, and records a hash-linked Receipt. It guides this checkout's Sequential-Light math workflow only. It never rents a GPU, starts a training command, downloads checkpoints for you, or asks you to put credentials in guide state. You run the rendered commands on the named machines.

## Machines and setup

| Machine | What runs there | Setup |
|---|---|---|
| Workstation | Preflight, Quotes, Receipt storage, transfer, report | Python 3.12; non-interactive SSH and SFTP access to both remote hosts |
| Inference Host | Smoke, Bundle conversion, Baseline, Evaluation | Apple Silicon; target M4 Pro Mac mini with 64 GB unified memory; separate inference and conversion environments |
| GPU Host | Three Inner Loops, the Outer Loop, PyTorch parity reference and Compute Profiles | CUDA/BF16 GPU, training dependencies in `requirements.txt`, and working `nvidia-smi` |

Check out the same commit on each host. On the Inference Host, from the repo root:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-mlx.lock.txt
uv venv --python 3.12 .venv-convert
uv pip install --python .venv-convert/bin/python -r requirements-mlx.txt 'torch==2.14.0'
```

Use `.venv/bin/python` for inference and `.venv-convert/bin/python` only for conversion. Install the Hugging Face `hf` CLI on hosts that fetch model files. Authenticate before Preflight, even in Mac-only mode: the remote probes require valid credentials in non-interactive SSH sessions. Do not put tokens into guide state or logged commands. On the GPU Host, create a Python 3.12 environment, install `requirements.txt` with a CUDA-enabled PyTorch build compatible with the driver, and run the training commands from the repo root. Preflight checks package imports, CUDA, disk space, and Hub access; it does not certify model quality.

## Run the Steps

### 1. Initialize, preflight, smoke

On the Workstation, edit the example values to match your SSH aliases and **absolute** checkout and interpreter paths. Run commands from each machine's checkout unless the `cwd` in `next` says otherwise.

```bash
python -m mas_guide init \
  --inference-ssh mini --inference-repo /path/to/inference/RecursiveMAS \
  --inference-python /path/to/inference/RecursiveMAS/.venv/bin/python \
  --conversion-python /path/to/inference/RecursiveMAS/.venv-convert/bin/python \
  --gpu-ssh cuda-box --gpu-repo /path/to/gpu/RecursiveMAS \
  --gpu-python /path/to/gpu/RecursiveMAS/.venv/bin/python
python -m mas_guide preflight
python -m mas_guide next
```

Omit all three GPU flags to initialize in Mac-only mode. Only Preflight and Smoke are offered in that mode. When adding a GPU Host later, create a new state with `--state PATH` rather than overwriting your original state; use that path for the subsequent Workstation commands.

Run the rendered Smoke action on the Inference Host, then run `python -m mas_guide check smoke` on the Workstation. `check smoke` reruns the synthetic test over SSH. It downloads nothing and is not evidence about released checkpoint accuracy.

### 2. Build the Reference Bundle and record the Baseline

On the Inference Host, print and then run the pinned `hf download` commands. Keep the metadata `hf` writes under each download directory. The Bundle destination must not already exist.

```bash
.venv/bin/python -m mas_guide bundle reference-downloads --sources reference-sources
# Run each emitted download command before proceeding.
.venv/bin/python -m mas_guide bundle reference --sources reference-sources \
  --out reference-bundle --conversion-python "$PWD/.venv-convert/bin/python"
hf download HuggingFaceH4/MATH-500 --repo-type dataset \
  --revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be --include test.jsonl --local-dir math500
```

Before the Baseline, complete the [MLX parity gate](#developer-gates) for this exact Reference Bundle. Then run:

```bash
.venv/bin/python -m mas_guide evaluate baseline \
  --bundle reference-bundle/bundle.json --math500 math500
```

Back on the Workstation, run `python -m mas_guide check baseline`. That verifies the saved results and records a Receipt; it does not repeat full inference. The Baseline scores pinned math500 and the frozen, 500-problem [Itô Set](../inference/dataset/ito_v1.json) separately. Each set runs up to 10 canary problems, then the full set with a timeout based on the canary.

### 3. Train, verify, and transfer

On the Workstation, use `python -m mas_guide next` for the GPU Steps. Each `setup` action downloads a pinned Backbone into the GPU checkout. Run those setup actions and the rendered training commands on the GPU Host. The rendered commands use 20,000 optimizer steps and batch size 2, not a single pass through the training dataset. The critic is called `refiner` by the underlying trainer. Verify each completed Step from the Workstation:

```bash
python -m mas_guide check inner_planner
python -m mas_guide check inner_critic
python -m mas_guide check inner_solver
# Run the Outer Loop action after all three Inner Loop Receipts exist.
python -m mas_guide check outer
python -m mas_guide transfer
```

`transfer` passes the ten expected files through the Workstation into `guide_runs/trained_links/` on the Inference Host, checking hashes against the GPU Receipts and recording its own Receipt. The critic Backbone identity is currently unresolved, so the critic Inner Loop, the Outer Loop, and the trained Bundle remain blocked. See [developer gates](#developer-gates).

Do not start paid training until the critic Backbone is verified as identical. If the comparison finds differences, the current trained Bundle builder cannot complete Evaluation; changing the training Backbone alone does not unlock it.

### 4. Build the trained Bundle, evaluate, and report

On the Inference Host:

```bash
.venv/bin/python -m mas_guide bundle trained --reference reference-bundle/bundle.json \
  --links guide_runs/trained_links --out trained-bundle \
  --conversion-python "$PWD/.venv-convert/bin/python"
.venv/bin/python -m mas_guide evaluate evaluation \
  --bundle trained-bundle/bundle.json --math500 math500
```

On the Workstation:

```bash
python -m mas_guide check evaluation
python -m mas_guide report
```

Evaluation requires the same Reference Bundle, pinned Evaluation Sets, and settings as the Baseline. The trained Bundle must match the verified transfer. `report` reads recorded Receipts. It gives each set's accuracy, `n`, Wilson 95% interval for each side, and the signed accuracy difference (trained minus Baseline). It gives **no verdict**; those intervals are for the separate accuracies, not for the paired difference. Both sides use greedy MLX with 3 Recursion Rounds, 32 latent steps, and a fixed chat-template date. They are not directly comparable to the paper's sampled PyTorch numbers ([ADR 0001](adr/0001-mlx-baseline-and-evaluation.md)).

Evaluation records the exact Baseline score hashes and checks that the trained Bundle uses the Baseline Backbones and conversions of the transferred links. If either dependency changes, `report` may still show old scores, but it withholds the difference. Archive the previous Evaluation run directory and run it against the new inputs.

## Quotes

On the Workstation, `python -m mas_guide quote` estimates the full training run; `python -m mas_guide quote inner_planner` estimates one GPU Step. The guide combines dated SkyPilot catalog Offers, measured Compute Profiles, and a dense-BF16 throughput table. It requires one GPU to fit: `1.10 × largest measured peak ≤ 0.94 × marketed VRAM`. Labels distinguish `measured` runtimes from `scaled` and `scaled_unverified` projections.

Spot prices do not account for restarts. The rendered Inner Loop commands save only on completion by default. If you opt into intermediate weights with `--save_steps`, `--load_dir` restarts from those weights, not optimizer state. The Outer Loop always restarts from zero.

Treat `total_on_demand` as a subtotal when `status` is `incomplete`: it excludes the Steps listed in `missing`. `spot_total` is null unless every GPU Step has a Spot Offer.

Quotes do not reserve capacity, guarantee availability or price, or cover every marketplace. Modal's serverless products and Mithril's auction listings are excluded. Without a Compute Profile, the affected Step returns `no_compute_profile` rather than an invented cost. The checked-in profile table is currently empty.

## Resume and staleness

- Keep `.guide/state.json` on the Workstation. Use `status` for Receipt status and `next` for runnable actions and their `check` hints. State updates are atomic; only one writer may run at a time.
- An upstream Receipt with different output hashes marks dependent Steps `stale`. Their old Receipts remain visible, including in reports. Re-run those Steps with the new inputs, then check them. `not_rerun` means the old outputs were returned for changed inputs; `inputs_mismatch` means the host's hashes differ from the Workstation's recorded dependencies.
- Resume MLX after interruption by reissuing the exact `evaluate` command. It reuses per-problem Receipts and the recorded full-run timeout. A different Bundle, runtime identity, or input cannot reuse that directory. To intentionally replace a run, archive `guide_runs/<step>/` first and rerun the matching Step. Do not edit score or canary files to force it through.

## Developer gates

- **Critic Backbone.** An account authorized for [Llama 3.2 1B Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) must download the pinned base snapshot and compare it with the critic in the Reference Checkpoint. On the Inference Host, use `python -m mas_guide.devtools.backbone_identity --role critic --reference /path/to/critic-reference --base /path/to/pinned-llama`. Record the source repo and revision for each side using the optional provenance flags, and update the [Backbone evidence](evidence/backbone-identity.json) and variant according to [Task 3](plans/2026-11-29-recursivemas-guide.md#task-3-backbone-identity-and-reference-checkpoint-mapping). Planner and solver identity were recorded; critic access was denied. Do not assume identity from matching dimensions.
- **MLX parity.** On the Inference Host, run `.venv/bin/python -m mas_guide.devtools.parity commands --math500 math500/test.jsonl --bundle reference-bundle/bundle.json --out guide_runs/parity`. (Unlike `evaluate`, `parity` takes the file, not its directory.) Execute its `reference` action on the GPU Host under training Python and its `mlx` action on the Inference Host on the same local date. Copy `guide_runs/parity/reference.json` from the GPU Host to the path printed in `copy`. Execute the emitted compare command (`next`). Commit the evidence file only for an actual run. The Baseline requires a valid `docs/evidence/mlx-parity-sequential-light-math500.json`, at least 18 of 20 agreeing answers, and the matching Bundle ID. This evidence has not been produced.

  The PyTorch reference action uses its own Hugging Face cache on the GPU Host. With a cold cache it downloads the four release snapshots and math500; provide Hub access and enough disk beyond the training files. Inspect the compare output's `pass` field. To retry, archive the old evidence and both hosts' parity outputs (including the reference log), then run both sides again on one local date.

- **Compute Profiles.** On a 48 GB-class GPU and an 80 GB-class GPU, run the GPU Steps' pinned setups, then `python -m mas_guide.devtools.profile run --step inner_planner --out guide_runs/profile/GPU-inner_planner.json` (replace `GPU` with a unique GPU label). Repeat for `inner_critic` and `inner_solver` before `outer`. Each measurement runs 60 training samples and discards the first 10 as warmup for timing. Collect the JSON files on the Workstation, run `python -m mas_guide.devtools.profile merge --inputs guide_runs/profile/*.json --evidence docs/evidence/compute-profiles-DATE.json` (replace `DATE`), and commit the profile table and evidence. Measurements require real CUDA hardware; see [Task 5](plans/2026-11-29-recursivemas-guide.md#task-5-compute-profile-measurement).

  If `nvidia-smi` index 0 is not Torch's CUDA device 0, pass the matching index with `--smi-index`.

## Troubleshooting

| Error | Action |
|---|---|
| `blocked_mac_only` | Set up the GPU Host and initialize a separate state with its SSH, checkout and Python flags. |
| `ssh_failed`, `version_skew` | Check non-interactive SSH and the remote interpreter. Match the Workstation's committed guide code on the remote checkout. |
| `role_blocked`, `parity_gate`, `no_compute_profile` | Satisfy the corresponding developer gate; the files are not interchangeable. |
| `source_mismatch`, `set_mismatch`, `backbone_mismatch` | Rerun the pinned download/setup and retain its metadata; restore a changed Itô Set from the checkout. |
| `bundle_mismatch` | Use the parity-qualified Reference Bundle and rebuild the trained Bundle from it and the current transfer. Choose an unused `--out` directory, then use the new manifest for Evaluation. |
| `incomplete_run`, `resume_mismatch` | Resume the same run if interrupted. Archive it before using different inputs or a different Bundle. |
| `state_locked` | Let the current writer finish before running another state-changing command. |
| `settings_changed` | Resume with the original checkout or use a new state and run directories for the new settings. |
