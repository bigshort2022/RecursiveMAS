---
status: planned
depends: []
specs:
  - CONTEXT.md
  - docs/adr/0001-mlx-baseline-and-evaluation.md
---
# Plan: guided workflow CLI for Sequential-Light RecursiveMAS

## Scope

A CLI wizard, `python -m mas_guide`, that takes an ML engineer through the full RecursiveMAS pipeline for one Style Variant:

1. Preflight.
2. Smoke.
3. Baseline.
4. Inner Loop for each Role.
5. Outer Loop.
6. Evaluation against the Baseline.

The user runs every heavy command themselves. The guide renders the command, checks the result on the host where it ran, records a Receipt, and unlocks the next Step. It also shows Quotes for GPU Steps, built from the SkyPilot catalog. It never rents, launches or downloads anything for the user.

Vocabulary follows `CONTEXT.md`. The decision to run Baseline and Evaluation on MLX is ADR-0001.

## Settled decisions

| Area | Decision |
|---|---|
| Purpose | Operate this repo's pipeline. Adapting it to the user's own models comes later. Users are ML engineers. |
| Verification | Hybrid. The user runs commands; the guide verifies artifacts and keeps Receipts. |
| Style Variants | v1 is Sequential-Light only. Steps are data, so other variants can be added without engine changes. |
| Role names | Critic is the user-facing name. The training scripts call it `--mas_role refiner`, and the guide translates. |
| Machines | Workstation: the M5, which runs the guide and holds state. Inference Host: `mini` (M4 Pro, 64 GB) for MLX Smoke, Baseline and Evaluation. GPU Host: any CUDA machine, used for the Inner and Outer Loop. |
| Remote checks | The Workstation runs `python -m mas_guide verify …` over SSH on the host. Only the JSON Receipt comes back. |
| Task domain | Math only: train on `RecursiveMAS/Sequential-Math` (1,904 rows). Evaluation Sets are math500 and the Itô Set, reported separately. |
| Evaluation | MLX with greedy decoding, 3 Recursion Rounds, latent length 32, seed 42, max 1000 new tokens (the same settings as `inference_mas.py:106` and `run.py:117-118`). Full sets, each preceded by a required 10-sample canary. Settings are identical for Baseline and Evaluation, and the guide enforces it. |
| Step completion | Defined by artifacts. Evaluation records its score next to the Baseline; it has no pass/fail threshold. |
| Quotes | Information only. Prices come from the SkyPilot catalog, cached for 24 h; Quotes older than 7 days carry a warning and every Quote shows its price date. Only single-GPU Offers are shown. Spot prices carry a restart-risk label. There is one whole-run Quote at Preflight and one per GPU Step. |
| Compute Profiles | Measured once on a 48 GB-class GPU and an 80 GB-class GPU. Runtimes for other GPUs are scaled by bf16 throughput and labelled `scaled`. |
| State | `.guide/state.json` on the Workstation, gitignored and written atomically. Re-running a Step marks every Step downstream of it as stale. |
| Link transfer | GPU Host → Workstation → Inference Host. Only an explicit list of link files is copied (about 150 MB), each checked by sha256 against the GPU Host Receipt. |
| Credentials | Read-only checks through the user's existing `hf auth` login. The guide never stores tokens. |

## Facts this plan relies on

- Before Task 1, `inference/run.py:268` always appended `--do_sample`, so the reference path could not decode greedily. It now takes `--do_sample {0,1}`.
- `inference/inference_utils/answer_utils.py:6` imports `torch`, but only `format_latent_info` (line 504) uses it. The math500 grading branch (line 442) uses string normalization only.
- `recursive_mlx run` takes `{id, question}` JSON rows. Its limits are rounds ≤ 16, latent steps ≤ 256 and max tokens ≤ 4096; each result includes `text`. It defaults to 1 round, 4 latent steps and 32 tokens, so the guide must always pass explicit values.
- `recursive_mlx convert-link` imports both `torch` and `mlx` (`conversion.py:13`). Conversion must therefore run on the Inference Host in an environment that has both.
- Reference Checkpoint repos ship both `adapter(math).pt` and `adapter(code).pt`, and outer links named like `Planner-Critic-Outerlink(math).pt`. Training writes `outer_12.pt`, `outer_23.pt` and `outer_31.pt`.
- The solver Backbone in the Reference Checkpoint is byte-identical to `Qwen/Qwen2.5-Math-1.5B-Instruct` (sha256 `08faf1e9…`). The planner is identical tensor by tensor (Task 3). The critic comparison is blocked until the Llama licence is accepted (`docs/evidence/backbone-identity.json`).
- Inner training writes `adapter.pt`, `adapter_config.json`, `train_args.json` and a full `save_pretrained` copy (`train_inner.py:195-208`). Outer training writes `outer_{12,23,31}.pt`, `outer_adapter_config.json` and an args JSON (`train/outer/sequential.py:188-218`).
- Outer training has no resume option. Inner `--load_dir` restores adapter weights only.

## Files and ownership

| Path | Responsibility |
|---|---|
| `mas_guide/__main__.py`, `mas_guide/cli.py` | Argument parsing and subcommand dispatch. JSON output on stdout, progress on stderr, following the `recursive_mlx/cli.py` conventions. |
| `mas_guide/state.py` | State schema, atomic write, staleness propagation |
| `mas_guide/steps.py` | Step model, dependency graph, command rendering |
| `mas_guide/variants/sequential_light.py` | Step data for Sequential-Light: Backbones, Roles, script role names, commands, expected artifacts |
| `mas_guide/verify.py` | Runs on the host where a Step ran. Checks artifacts and emits a Receipt. |
| `mas_guide/hosts.py` | SSH execution from the Workstation; Mac-only mode |
| `mas_guide/preflight.py` | Environment, Hugging Face login, gated-model access and disk checks for each host |
| `mas_guide/quotes/catalog.py` | SkyPilot catalog fetch, cache and Offer normalization |
| `mas_guide/quotes/quote.py` | Turns Compute Profiles and Offers into Quotes |
| `mas_guide/data/compute_profiles.json` | Measured Compute Profiles (output of Task 5) |
| `mas_guide/data/gpu_throughput.json` | Dense bf16 TFLOPS per GPU model, with a source URL for each entry |
| `mas_guide/bundles.py` | Assembles Reference and trained Bundles on the Inference Host |
| `mas_guide/evaluate.py` | Builds Evaluation Set input files, calls `recursive_mlx run`, scores results |
| `inference/inference_utils/answer_grading.py` | Torch-free grading: the math500 strategies plus the numeric grader |
| `inference/dataset/ito_v1.json`, `scripts/generate_ito_set.py` | Frozen Itô Set and its generator |
| `docs/evidence/*.json` | One-time developer records: Backbone identity, MLX parity, Compute Profile runs |
| `tests_guide/` | Tests for the guide, run with `python -m unittest discover -s tests_guide` |

## Phase A: one-time developer gates

These tasks produce evidence that ships in the repo. Users never re-run them.

### Task 1: optional greedy decoding in the reference runner
- [x] Add `--do_sample {0,1}` (default `1`) to `inference/run.py`. Append `--do_sample` at line 268 only when the value is 1, so default behavior is unchanged.
- [x] Test: with `--do_sample 0`, the rendered inner command contains no `--do_sample`; with the default, it does. Use the existing command builder; do not run inference.

### Task 2: torch-free grading module
- [x] Move every torch-free function from `answer_utils.py` into `answer_grading.py`: extraction, normalization and the dataset-key helpers. `answer_utils.py` re-imports them, and `format_latent_info` stays where it is.
- [x] Add `grade_numeric(pred_text, gold: float, rel_tol=1e-4, abs_tol=1e-9) -> bool`. It grades the last `\boxed{}`, found by brace matching. (`extract_boxed_answer` prefers boxes without nested braces, so it would grade an earlier box over a final `\boxed{\frac{1}{4}}`; it stays unchanged for math500.) It parses decimals, scientific notation, simple fractions (`a/b`) and `\frac`, never raises, and returns `False` when nothing can be parsed.
- [x] Tests:
  - Importing `answer_grading` succeeds in a subprocess where `sys.modules['torch'] = None`.
  - Math500 tests verify exact rational equivalence, reject unequal fractions and sign flips, and retain text matching for non-arithmetic answers. This replaces the original pre-move compatibility fixture, which enshrined first-number and digits-only false positives.
  - Numeric grader cases: `\boxed{0.25}` vs 0.25 passes; `\boxed{1/4}` passes; `\boxed{0.2501}` with gold 0.25 fails at 1e-4; missing box fails.

### Task 3: Backbone identity and Reference Checkpoint mapping
- [x] Write `mas_guide/devtools/backbone_identity.py`. For each Role it loads the Reference Checkpoint and base-model safetensors on CPU, then compares the tensor name sets and the sha256 of each tensor's bytes. It writes `docs/evidence/backbone-identity.json` with one result per Role: `identical`, or a list of differing tensors. (It parses safetensors with the standard library and streams the bytes, so it runs on the mini's bare `python3`.)
- [ ] Run it on the Inference Host. **Done for planner and solver; critic blocked.**
  - Planner: identical, 311 tensors.
  - Solver: identical (same whole-file LFS sha256).
  - Critic: `meta-llama/Llama-3.2-1B-Instruct` returns HTTP 403 for the configured HF account. Accept the licence at https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct, then re-run for the critic.
- [ ] If a Role is not identical, set that Role's training Backbone in `variants/sequential_light.py` to the Reference Checkpoint repo. Prove that `train/train_inner.py --model_name_or_path RecursiveMAS/<repo>` loads, using a run with `--max_steps 1` on the GPU Host, and record that in the evidence file. (Not needed for planner or solver; depends on the critic result.)
- [x] Encode the reference file mapping in the variant data: `adapter(math).pt` becomes the Role's inner link. `Planner-Critic-Outerlink(math).pt`, `Critic-Solver-Outerlink(math).pt` and `Solver-Planner-Outerlink(math).pt` become `outer_12`, `outer_23` and `outer_31`. Pin each repo to a commit sha.

### Task 4: MLX parity gate
- [x] Code audit of the two backends.
  - Already the same: latent steps (MLX `latent_steps` = reference `latent_length`), rounds, agent order, prompts and link application.
  - Two differences fixed in `recursive_mlx/engine.py`:
    - MLX now stops only on the HF tokenizer's single `eos_token_id`, as the reference does.
    - MLX now runs the reference answer-retry stage (`--ans`: `Final Answer: \boxed{` plus 16 greedy tokens).
- [ ] On the GPU Host, run the Sequential-Light Reference Checkpoint on the first 20 math500 problems with `--do_sample 0 --num_samples 20 --batch_size 1` and the settings above, and save `--result_jsonl`. `--batch_size 1` matches MLX: the release setting of 16 left-pads inputs, which can flip close bf16 argmax choices.
- [ ] On the Inference Host, run the same 20 problem strings through `recursive_mlx run` on the Reference Bundle (Task 13 builds it). Use `--rounds 3 --latent-steps 32 --max-tokens 1000 --max-context 4096 --max-samples 20` and a `--timeout-s` that covers all 20 samples; the timeout applies to the whole run. Run both backends on the same day, because the Llama-3.2 chat template inserts today's date.
- [ ] Record `docs/evidence/mlx-parity-sequential-light-math500.json` with per-problem extracted answers from both backends, the agreement count, both accuracies and the environment versions.
- [ ] **Pre-registered pass rule:** at least 18 of 20 extracted answers agree. If the rule fails, the guide refuses the Baseline Step and shows the evidence file. Investigating the cause is separate work. Remaining expected differences are near-tie token flips from KV-cached versus uncached decoding.

**How to run** (`mas_guide/devtools/parity.py`; its docstring holds the evidence schema). Note: `inference/run.py` forwards `--result_jsonl` only for the deliberation family, and the `result_jsonl` record holds the runner's extracted answer but not the raw solver text, so the reference side runs through the tool's `reference` wrapper instead of `run.py` directly. (1) On the Inference Host, from the repo root under the MLX Python, download the pinned set with `hf download HuggingFaceH4/MATH-500 --repo-type dataset --revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be --include test.jsonl --local-dir <data>`, then run `python -m mas_guide.devtools.parity commands --math500 <data>/test.jsonl --bundle <reference-bundle>/bundle.json --out guide_runs/parity --gpu-python <GPU Host python>`. It checks the file against its download metadata, writes `guide_runs/parity/parity_input.json` (the first 20 rows in file order, as the reference selects them), and prints the three commands below with real paths. (2) On the GPU Host, from the repo root under the torch Python: `python -m mas_guide.devtools.parity reference --out guide_runs/parity/reference.json`. This runs `inference/run.py --style sequential_light --dataset math500 --do_sample 0 --num_samples 20 --batch_size 1` in-process, adds `--result_jsonl`, and records each problem's raw solver output. (3) On the same local day, on the Inference Host: `python -m recursive_mlx run --bundle <bundle.json> --input guide_runs/parity/parity_input.json --output guide_runs/parity/mlx --memory-budget-bytes <bundle estimated_peak_bytes> --rounds 3 --latent-steps 32 --max-tokens 1000 --max-context 4096 --max-samples 20 --timeout-s 72000 --allow-unqualified`. The default timeout is 20 × 3600 s, because decoding is uncached; override it with `commands --timeout-s`. (4) Copy the GPU Host's `guide_runs/parity/reference.json` to the same path on the Inference Host. Then run `python -m mas_guide.devtools.parity compare --reference guide_runs/parity/reference.json --mlx guide_runs/parity/mlx --math500 <data>/test.jsonl --out docs/evidence/mlx-parity-sequential-light-math500.json` (optionally `--reference-env '{"driver": "..."}'`) and commit the evidence file. `compare` refuses in these cases: the questions or gold answers do not line up; the MLX run used other inputs or limits; the two runs fall on different local dates; or the evidence file already exists. The guide's Baseline gate reads the file with `parity.load_parity_evidence` and requires `pass: true`.

### Task 5: Compute Profile measurement
- [ ] On one 48 GB-class GPU (L40S or A6000) and one 80 GB-class GPU (A100 or H100), run each GPU Step (3 × Inner Loop, Outer Loop) for 60 training samples. Discard the first 10 as warmup.
- [ ] Record per Step:
  - Peak VRAM, as `torch.cuda.max_memory_allocated` and as the peak from 1 s `nvidia-smi` sampling.
  - Seconds per training sample.
  - The exact command, GPU model, driver, CUDA and torch versions.
- [ ] Fill `mas_guide/data/compute_profiles.json` (Task 11 commits it empty, with its schema) and write `docs/evidence/compute-profiles-<date>.json`. (`gpu_throughput.json` moved to Task 11 because it needs no GPU.)
- Note for this task and Task 14: `train/train_inner.py` defaults `--max_steps 20000`, and any positive value overrides `--num_train_epochs`. On Sequential-Math (1,904 rows, batch size 2) that is about 21 epochs. Quotes and rendered commands must state the step count explicitly.

**How to run** (`mas_guide/devtools/profile.py`). Run on each GPU Host, from the repo root under the training Python, one Step at a time; the inner Steps go first, because the outer profile loads their adapters: `python -m mas_guide.devtools.profile run --step inner_planner --out guide_runs/profile/<gpu>-inner_planner.json`, and then the same for `inner_critic`, `inner_solver` and `outer` (add `--smi-index N` if CUDA device 0 is not `nvidia-smi` index 0). Each run executes the guide's rendered training command in-process with `--max_steps 30 --log_every 1 --save_dir guide_runs/profile/<step>` (the outer run also sets `--agent{1,2,3}_inner_aligner_path guide_runs/profile/inner_<role>`). It times steps 6–30, which are samples 11–60. The critic Steps (`inner_critic`, and `outer`, which needs the critic Backbone) are refused with `role_blocked` until Task 3 resolves the critic Backbone. Then, on the Workstation with all measurement files: `python -m mas_guide.devtools.profile merge --inputs <files…> --evidence docs/evidence/compute-profiles-<date>.json`, which updates `mas_guide/data/compute_profiles.json` (validated with the loader's own `quote.parse_profiles`; `peak_vram_gib` is the larger of the two peaks, rounded up). Commit both files.

## Phase B: guide core

### Task 6: package, state and gitignore
- [x] Create `mas_guide/` and add `.guide/` to `.gitignore`.
- [x] Define the state schema (`schema: 1`), containing:
  - `variant` and `hosts` (`inference`, `gpu`, `mac_only`). A host record is `{ssh, repo, python}`; the Inference Host also has `conversion_python`.
  - `steps`: per Step id, a `status` of `pending | ready | done | stale | failed`, plus `receipt` and `quote`.
  - `settings_hash`: the evaluation settings. If it differs from the code's, loading is refused (`settings_changed`).
- [x] Write state atomically: write a temp file in the same directory, fsync, `os.replace`, then fsync the directory (`recursive_mlx.results.atomic_json`).
- [x] Tests: an interrupted write leaves the previous state readable; an unknown schema version is refused with a structured error.
- CLI: `init`, `status`, and a no-argument overview.

### Task 7: Step engine and staleness
- [x] A `Step` has `id`, `backend` (`none | mlx | cuda`), `host_role` (`workstation | inference | gpu`), `depends`, `render_command(state)` and `expected_artifacts`.
- [x] Sequential-Light Steps: `preflight`, `smoke`, `baseline`, `inner_planner`, `inner_critic`, `inner_solver`, `outer`, `transfer`, `evaluation`. `baseline` depends only on `smoke`.
- [x] Every Receipt stores `inputs: {name: sha256}`. When a Step completes with different output hashes than its previous Receipt, every Step downstream of it becomes `stale`, and `next` refuses stale Steps until they are re-verified.
- [x] Tests:
  - Re-verifying `inner_critic` with a new adapter hash marks `outer`, `transfer` and `evaluation` stale, but not `baseline`.
  - Identical hashes change nothing.
- `next` lists runnable Steps with their rendered commands: every `stale` or `failed` Step that is not downstream of another stale or failed Step, then every `ready` Step that is not downstream of any stale or failed Step (each group in Step order). Steps that can't run go under `blocked` with a reason: `role_blocked`, `blocked_mac_only` (with the `init --force` command that adds a GPU Host, Inference Host flags filled in), or `not_implemented` with the plan task. Inner and outer commands pass `--max_steps 20000` explicitly.
- Resolved in Task 14: training commands used to pass the Backbone repo id but not its pinned revision, because the training scripts take no revision argument. Training now reads a local snapshot of the pinned revision (`train/backbones/<role>`), downloaded first with `hf download --revision`.

### Task 8: hosts and `verify`
- [x] `verify <step> --root <path>` runs on the host where the Step ran. It checks the expected artifacts, sha256-hashes them and validates their configs, then prints one JSON Receipt.
- [x] Checks for the training Steps:
  - Inner: `adapter.pt`, `adapter_config.json`, `train_args.json`, with `model_name_or_path` naming the role's pinned Backbone snapshot `train/backbones/<role>` (since Task 14; the snapshot is checked too), `mas_role` equal to the script role name, `mas_task` equal to `math`, `mas_design` equal to `sequential`, `max_steps` equal to `20000` and `dataset_name` equal to `RecursiveMAS/Sequential-Math`.
  - Outer: `outer_{12,23,31}.pt` and `outer_adapter_config.json`, whose Backbones and inner paths match the inner Receipts and whose `mas_task` is `math`; its `train_args.json` has `max_steps` equal to `20000` and `dataset_name` equal to `RecursiveMAS/Sequential-Math`.
- [x] The Workstation command is `check <step>`. It runs `ssh <host> 'cd <repo> && <python> -m mas_guide verify …'` and stores the Receipt. In Mac-only mode, `smoke` is the only remote Step allowed.
- [x] Tests: build a fake inner checkpoint directory in a temp dir. A correct one yields a Receipt; a wrong `mas_role` or a missing `adapter.pt` yields a structured error with exit code 1.
- `check` refuses in three cases:
  - `version_skew`: the two checkouts have a different `guide_source_sha`.
  - `not_rerun`: the upstream inputs changed but the outputs are byte-identical to the previous Receipt.
  - `ssh_failed`: on SSH or protocol errors, without changing the state.

### Task 9: Preflight
- [x] For each host check:
  - The Python version.
  - The required packages: torch with CUDA on the GPU Host; on the Inference Host, both the MLX environment from `requirements-mlx.txt` and a separate conversion environment with torch.
  - Free disk space against the Bundle and checkpoint sizes.
  - `hf auth whoami`.
- [x] Check gated access for each Backbone repo. Report HTTP 401/403 as "accept the licence at <url>". Never read or store the token.
  - The host-side `probe` uses `huggingface_hub.auth_check`. It has no revision argument, so the pinned revision appears only in the message.
  - A blocked critic is reported under `blocked` and does not fail preflight.
- [ ] Show the whole-run Quote: moved to Task 11, which adds it to the preflight output.

## Phase C: Quotes

### Task 10: catalog and Offers
- [x] For each provider in a configured list, fetch `https://raw.githubusercontent.com/skypilot-org/skypilot-catalog/master/catalogs/v8/<provider>/vms.csv`. Cache each file under `.guide/catalog/` with its fetch time.
  - The configured list is 23 providers. Modal is excluded because it offers serverless containers, not an SSH host. Mithril is excluded because its catalog rows hold only an auction minimum bid, with no on-demand price.
  - A cache entry is used only if its sha256 and URL match its metadata.
  - After the first timeout or connection failure, no further providers are fetched in that call. This stops a silently-dropping network from costing one timeout per provider.
- [x] Freshness: use the cache if it is younger than 24 h, otherwise refetch. If a fetch fails, quote from the cache and show its age, with a warning once it is older than 7 days.
- [x] Normalize rows to Offers: `provider, instance_type, gpu, count, vram_gib, region, price_hr, spot_price_hr`.
  - Take `vram_gib` from a maintained per-GPU-model table (`mas_guide/quotes/gpus.py`), not from `GpuInfo`. RunPod's `SizeInMiB` actually holds GB. Provider names override ambiguous model names: an `sxm` or `nvl` instance name, AWS/GCP H100 as SXM, Azure H100 as NVL, and Nebius RTX6000 as RTX PRO 6000.
  - A blank `SpotPrice` means no spot Offer.
  - GCP lists GPUs without their host VM, so each GCP GPU row is priced as the GPU plus the smallest VM it must attach to, in the same zone.
  - Rows that differ only by availability zone collapse into one Offer with the lowest spot price.
- [x] Keep `AcceleratorCount == 1` only, and use Decimal for prices. Non-NVIDIA accelerators and TPUs are skipped and reported.
- [x] Tests: a fixture CSV containing the RunPod row format yields 80 GiB for A100-80GB; a blank spot price yields `None`; a fixture older than 7 days produces a warning.

### Task 11: Quote computation
- [x] An Offer is eligible when `measured_peak_gib × 1.1 ≤ vram × 0.94`, the GPU supports BF16, and its throughput is known. The 0.94 factor allows for ECC and driver reservations against the marketed memory size.
- [x] Runtime is `sec_per_sample × samples`:
  - Samples are 40,000 per GPU Step: 20,000 steps × batch size 2 × 1 gradient-accumulation step. The inner commands pass all three values; the outer script has no gradient accumulation, so its command passes only `--max_steps` and `--batch_size`. `verify` checks what each command passes.
  - Measured directly if the GPU model was measured.
  - Otherwise scaled by dense-BF16 throughput (`mas_guide/data/gpu_throughput.json`, with sources) from the measured GPU with the closest throughput. The runtime is labelled `scaled`, or `scaled_unverified` when either throughput figure is unverified.
- [x] Cost is runtime × price (Decimal, rounded half-up). Show the 5 cheapest on-demand Offers and the 5 cheapest spot Offers.
- [x] Spot restart-risk labels: Inner Loop Steps get "restart re-trains from weights"; the Outer Loop Step gets "restart begins from zero".
- [x] The whole-run Quote is the sum of the cheapest eligible Offer for each GPU Step. It also lists Steps with no eligible Offer.
- [x] Every Quote shows the price date and the text "information only; prices and availability are set by the provider at rental time".
- [x] Tests: an Offer below the VRAM threshold is excluded; a scaled runtime is labelled; the outer spot Offer carries its label.
- The CLI has `quote [<step>]`, which saves a per-Step Quote into the state.
  - `next` shows saved Quotes without touching the network.
  - `preflight` includes the whole-run Quote, priced outside the state lock; a quote failure never fails preflight.
- **Until Task 5 measures Compute Profiles**, `mas_guide/data/compute_profiles.json` is empty and every Quote reports `no_compute_profile`.

## Phase D: Steps on real hosts

### Task 12: Smoke
- [x] Render `python -m recursive_mlx smoke` for the Inference Host and verify its JSON output. The Receipt records the MLX version and that `MLX_ENABLE_TF32=0` was set.
  - `verify smoke` re-runs the smoke itself (seconds, no downloads) with `MLX_ENABLE_TF32=0` and `USE_TORCH=0`, and checks the result's shape.
  - The Receipt has no outputs, so re-checking smoke never marks the Baseline stale.
  - `check smoke` works in Mac-only mode.

### Task 13: Reference Bundle and Baseline
- [x] `bundles.py reference` runs on the Inference Host:
  1. Downloads the pinned repos the user approved, through `hf download --revision <sha>`, run by the user. `bundle reference-downloads --sources DIR` prints the commands; they use `--local-dir` and one `--include` per file, which needs `hf` ≥ 1.0.
  2. Converts the `(math)` adapters and outer links with `convert-link` in the conversion environment. Outer dimensions come from `outerlink_config.json`; inner links are square at the model's `hidden_size`, because `innerlink_config.json` holds no dimensions.
  3. Writes `bundle.json` with sha256 for every file, including `outer_revision`.
  4. Runs `recursive_mlx inspect`.
  - Sources are verified against the `hf` download metadata (pinned commit; sha256 for LFS files, git blob sha1 otherwise) before anything is built. Staged copies and converted link sources are re-checked against the same hashes.
  - The bundle is built in a staging directory and published by rename only after `inspect` passes.
  - A real conversion of all six reference links succeeded on the Workstation. The full build with Backbones has not run yet: it needs the mini set up and about 10 GB of downloads.
- [x] Baseline requires the Task 4 evidence file with a pass.
  - `evaluate baseline` and `verify baseline` refuse with `parity_gate` unless `docs/evidence/mlx-parity-sequential-light-math500.json` has `schema: 1` and `pass: true`. This is a minimal local check in `mas_guide/evaluate.py` (`check_parity`); switch it to `mas_guide/devtools/parity.py`'s validator once that lands.
- [x] For each Evaluation Set (math500, Itô Set), Baseline runs:
  1. A 10-sample canary.
  2. The full set: `recursive_mlx run --rounds 3 --latent-steps 32 --max-tokens 1000 --max-samples <n> --allow-unqualified`, with a timeout computed from the canary's per-sample time × n × 2.
  3. Scoring with `answer_grading`.
  - The Inference Host command is `python -m mas_guide evaluate baseline --bundle BUNDLE.json --math500 MATH500_DIR`; `next` renders it with those placeholders and a note. It also passes `--max-context 4096`, `--memory-budget-bytes` = the Bundle's `estimated_peak_bytes`, `--chat-date "26 Jul 2024"` and `MLX_ENABLE_TF32=0`. The canary gets a fixed 3600 s; the full run gets at least 600 s. MLX stage progress goes to the user's terminal on stderr.
  - `--chat-date`: the Llama-3.2 critic's chat template prints today's date unless it is given `date_string`. `recursive_mlx run --chat-date` passes the date to every role's template, and the date is part of the run identity. Qwen's templates ignore it. `EVAL.chat_date` is `"26 Jul 2024"`, the template's own fallback, and it counts towards `settings_hash`, so Baseline and Evaluation run on different days still see the same prompt. Parity runs (Task 4) leave the flag off so they match the reference.
  - Outputs go to `guide_runs/<step>/<set>/`: `input.json`, `canary-input.json`, `canary/` and `full/` (MLX receipt directories) and `score.json`. The canary and the full run need separate directories, because `recursive_mlx run` ties a directory to its input and its limits, including `--max-samples` and `--timeout-s`. The canary's samples are therefore computed twice.
  - Re-running the command resumes both runs, keeping completed samples. Once `full/run.json` exists, the full run reuses the `timeout_s` recorded there; otherwise the timeout is computed from the canary. A directory that holds a run with a different identity (Bundle, input, settings or MLX runtime) is refused with `resume_mismatch`, and the message names the directory to remove.
  - Failures: a crash, timeout or non-zero exit gives `run_failed`, with a hint to re-run. An exit 0 without the completed report goes ahead: the receipts are checked and a warning is recorded. Corrupt `run.json` or receipts (bad JSON or NaN) give `incomplete_run`.
  - Each Evaluation Set's source file must hash to the sha256 pinned in `EVAL_SETS` (`set_mismatch` otherwise), so a locally edited gold answer cannot be scored. math500: `35dc4108…` is `test.jsonl` at the pinned revision, checked against a read-only fetch (500 rows). Itô: `fa48f1b1…` is the committed `ito_v1.json`. math500 is also verified against its `hf download` metadata: the pinned commit, and an etag equal to the sha256 or the git blob sha1. The check uses the helper shared with `bundles.py`. The verified file and its metadata are copied to `guide_runs/<step>/math500/source/`, so `verify` can check the exact file that was scored.
  - Grading: math500 uses `compare_answers(gold, text, "math500")`. It compares complete rational expressions exactly (e.g. `2 + \frac{5}{3} + 1` equals `\frac{14}{3}`); unsupported symbolic answers use formatting-normalized text, not an integer or digit heuristic. The Itô Set uses `grade_numeric(text, float(answer))`, with `pred_extract` being the last brace-matched box.
  - The runner serves both scored Steps. Baseline binds each scored run to the Reference Bundle used for validated Task 4 evidence.
- [x] The Receipt holds accuracy, n, the settings hash, the Bundle hash and the Evaluation Set hash.
  - `verify baseline` works everything out again from the MLX receipts. It re-checks the set sources against their pins. It checks that the full run used exactly the set's input and the Evaluation settings (limits, greedy, `chat_date`, TF32 off). It checks that every problem has a receipt, then re-scores them with the grader the run recorded (`runtime_mismatch` if `answer_grading.py` changed since), and compares the result with `score.json`. It also checks that both sets used one Bundle. Before any `evaluate`, it says to run `evaluate baseline` first.
  - Its `outputs` are the two `score.json` files, the Step's `expected_artifacts`. `score.json` and `details.sets.<set>` both carry `n`, `correct`, `accuracy`, `set_hash`, `bundle_id`, `settings_hash`, `mlx_run_identity` and `mlx_runtime`. `mlx_runtime` is the MLX run's runtime identity: MLX and mlx-lm versions, plus source hashes including `answer_grading.py`.
  - Failure codes, which record the Step as failed: `incomplete_run`, `score_mismatch`, `set_mismatch`, `settings_mismatch`, `bundle_mismatch`, `runtime_mismatch`. `parity_gate` is a refusal, not a failure. `check baseline` is tested end to end through `hosts.check`, with a fake ssh that runs `verify` in-process.
  - Not yet run on the mini. The tests use a fake MLX runner that writes real `Receipts`.
- [x] `python -m mas_guide report` (Workstation; the report item of Task 16) reads the stored `baseline` Receipt, and the `evaluation` Receipt when there is one. For each set it prints accuracy, n and a Wilson 95% interval (z = 1.959963984540054) for each side, plus the difference. It gives no verdict. It refuses when the two Receipts' settings hashes, set hashes or grader hashes differ (`runtime_mismatch`). Differing MLX dependency versions are listed under `warnings`.

### Task 14: Inner Loop Steps
- [x] Render one command per Role, following the README form with `--mas_design sequential --mas_task math --dataset_name RecursiveMAS/Sequential-Math`. The critic gets `--mas_role refiner`. The Backbone is taken from the Task 3 outcome.
  - Pinned Backbones: each command passes `--model_name_or_path train/backbones/<role>`, a local snapshot the rendered command's `setup` downloads first: `hf download <training Backbone> --revision <pinned sha> --local-dir train/backbones/<role>` with one `--include` per file (hf ≥ 1.0). The file lists (`TRAINING_BACKBONE_FILES`) come from each base repo's tree at its pinned revision: config, generation config, the safetensors (Qwen3-1.7B is two shards plus `model.safetensors.index.json`), tokenizer files (`vocab.json`/`merges.txt` for Qwen, `special_tokens_map.json` for Llama). None ships `chat_template.jinja`; the chat template is in `tokenizer_config.json`. The gated Llama repo's tree is listable without accepting the licence, so its list is from the real tree too. `train/backbones/` is gitignored.
  - `verify inner_<role>` requires `model_name_or_path` to name `train/backbones/<role>` (relative to the repo, or its absolute path), and checks the snapshot: every listed file present, and every file present downloaded at the pinned commit with content matching its etag (`mas_guide/hfmeta.py`, shared with `bundle reference`). Otherwise `backbone_mismatch`, which `check` records as a failed Step. Hashing a snapshot takes seconds per GB, so `check` gives training Steps a 1800 s SSH timeout (300 s otherwise).
  - Link layout: the MLX runtime implements only `ln_res_adapter` inner and `outer_ln_res_adapter` outer links. The commands pass `--adapter_type ln_res_adapter` (inner) and `--outer_adapter_type outer_ln_res_adapter` (outer) explicitly (both are the scripts' defaults); `verify` requires them in `train_args.json`, in `adapter_config.json` and in `outer_adapter_config.json` `outer_{12,23,31}_type`. Each `setup` download carries a `note` saying to run it before the training command.
- [x] Show the Step Quote before the command and `verify` after it: `next` gives each GPU action its saved Quote (or the `quote` command) and, for every Step run on a host, the `check` command to run afterwards.
- [ ] Critic: still `role_blocked` until the Llama licence is accepted and Task 3 finishes for it.

### Task 15: Outer Loop Step
- [x] Render the `train_outer.py --style sequential_light` command, with `--agent{1,2,3}_inner_aligner_path` taken from the inner Receipts' paths. Show the Quote and run `verify`.
  - `--agent{1,2,3}_model_name_or_path` are the three `train/backbones/<role>` snapshots; the command's `setup` repeats the three downloads (no-ops once the Inner Loop Steps fetched them). `verify outer` checks those paths in `outer_adapter_config.json` and all three snapshots.

### Task 16: transfer, trained Bundle and Evaluation
- [x] `transfer` copies GPU Host → Workstation → Inference Host using `scp` with an explicit file list: the three inner `adapter.pt` + `adapter_config.json`, `outer_{12,23,31}.pt` and `outer_adapter_config.json`. Each file's sha256 is checked against the GPU Host Receipt.
  - `python -m mas_guide transfer` runs on the Workstation under the state lock once `outer` is done (refused in Mac-only mode). It copies each file with `scp -s -o BatchMode=yes` (SFTP, so remote paths with spaces are not re-split by a shell) into a temp dir and checks it against the inner or outer Receipt. It then uploads all ten into `<inference repo>/guide_runs/.trained_links.staging` (removed first), swaps that into `guide_runs/trained_links` with one remote `rm -rf -- final && mv -- staging final`, and runs `verify transfer` there, which hashes them again. Only when every hash matches does it record the transfer Receipt (inputs: outer's outputs; outputs: the ten `guide_runs/trained_links/...` files). A failure before the swap is `transfer_failed`, removes the staging dir and leaves the state and the previous links unchanged; a failure from the swap on (including a remote hash mismatch) records transfer `failed` so `next` offers it again.
- [x] `bundles.py trained` builds a Bundle that reuses the Reference Bundle's Backbone files when Task 3 found them identical, and the trained links otherwise.
  - `bundle trained --reference <bundle.json> --links <inference repo>/guide_runs/trained_links --out DIR --conversion-python PY` first does the cheap checks (every transferred file present; link configs parse; `ln_res_adapter`/`outer_ln_res_adapter` layouts; outer dims from `outer_adapter_config.json` `outer_XY_in_dim/out_dim` against the reference models' `hidden_size`), then validates the Reference Bundle (`validate_bundle`, `source: reference`, pinned revisions), hardlinks or copies its model dirs and re-hashes them, converts the six trained links (inner dims = `hidden_size`), and writes a manifest with `source: trained`, `reference_bundle_id` and the transferred files' sha256 (`trained_links`). It shares staging, `inspect` and atomic publish with `bundle reference`.
  - A role whose identity is not `identical` is refused (`role_blocked`): today the critic, so no trained Bundle can be built until its Task 3 comparison is done.
- [x] Evaluation runs the same canary + full flow as Baseline. It requires the current settings and pinned Evaluation Sets, binds the trained Bundle to both Baseline scores and the transferred links, and rechecks these relationships when verifying the two scores. The Workstation accepts the resulting Receipt only against its recorded transfer and Baseline output hashes.
  - Evaluation re-scores both Baseline outputs, binds their exact hashes in `guide_runs/evaluation/provenance.json`, and checks each selected link's conversion record against the transferred source and loaded target hashes. Reports omit differences when the stored Evaluation no longer matches the current dependency Receipts.
- [x] The report gives, per Evaluation Set: Baseline accuracy, trained accuracy, the difference, n, and a Wilson 95% interval for each. It contains no pass/fail verdict. Dependency, port-version and non-grader source drift are warnings, not verdicts.
- [ ] Verify this workflow with real trained artifacts after the critic Backbone and GPU/MLX parity gates are satisfied.

## Phase E: Itô Set

### Task 17: generator and frozen set
- [x] `scripts/generate_ito_set.py --seed 20261129 --n 500` creates 6 families. The sizes are 84, 84, 83, 83, 83, 83 (each family gets `n // 6`, and the first `n % 6` families get one more):
  1. The drift or diffusion coefficient of d f(W_t), evaluated at a point.
  2. Brownian moments. This widens E[W_tⁿ] to shifted moments E[(W_T ± c)ⁿ] and cross moments E[W_s^m W_T^n].
  3. Var(∫₀ᵗ f(s) dW_s) via the Itô isometry.
  4. GBM E[X_t] or Var[X_t].
  5. OU E[X_t] or Var[X_t].
  6. Quadratic variation and Itô product-rule expectations.
- [x] Parameters are drawn from fixed rational ranges. Each question asks for a decimal answer in `\boxed{}`, because `grade_numeric` does not evaluate `e^{…}` and similar expressions.
- [x] Each answer is computed exactly in sympy and checked by Monte Carlo with 10⁶ paths and a fixed seed. A problem is kept only if:
  - |exact − MC| ≤ 4 standard errors;
  - SE ≤ 0.5% of the answer, so the check can actually reject a wrong formula;
  - any discretisation or finite-difference bias is far below the SE.
- [x] Output `inference/dataset/ito_v1.json` with `id, family, question, answer` (a decimal string), plus `answer_exact`. Its header contains the seed, generator sha256, sympy/numpy versions and rejection counts. Regenerating the set means a new version (`ito_v2.json`), never an overwrite; a test fails if the generator changes without a new version.
- [x] Tests:
  - Generation is deterministic for a fixed seed.
  - One hand-checked problem per family matches its closed form (for example GBM E[X_t] = X₀e^{μt}).
  - A deliberately wrong closed form is rejected by the Monte Carlo check.
- Review: an independent solver re-derived all 500 frozen answers with 0 mismatches. Regeneration is byte-identical.
- What the set measures: about a quarter of the problems need no Itô correction (diffusion coefficients, GBM and OU means). Family 2 is mostly shifted and cross moments; only one problem is a plain E[W_Tⁿ].

## Phase F: documentation

### Task 18: user documentation
- [x] Add a [Guided workflow](../../README.md#guided-workflow) section to `README.md` and write [the runbook](../GUIDE.md), covering:
  - The three machines.
  - The Steps.
  - What Quotes do and do not promise.
  - The MLX-vs-paper comparability caveat (ADR-0001).
  - How to resume and how staleness works.

## Validation

- [x] `python -m unittest discover -s tests_guide` passes on the Workstation in a Python 3.12 environment with SymPy and NumPy but without PyTorch or MLX.
- [ ] End-to-end dry run in Mac-only mode: `preflight` → `smoke` on the mini, with state written and the Receipt stored.
- [ ] End-to-end real run on one rented GPU: all Steps reach `done`, the report shows the Baseline and Evaluation accuracies for both Evaluation Sets, and the whole-run Quote is recorded next to the actual rental cost entered by the user.

## Out of scope

- Other Style Variants.
- The code task domain.
- Launching or renting GPUs.
- Multi-GPU Offers.
- Real resume for outer training.
- Training on Itô problems.
- A web UI.
