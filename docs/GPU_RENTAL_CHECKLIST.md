# GPU rental-day checklist

Goal: qualify the M4 mini's Sequential-Light Reference Bundle against a CUDA run on the same 20 pinned MATH-500 problems. The M5 is the Workstation; run MLX inference and compare on the mini. A clean dry run is not parity evidence.

## Before starting the rental

- Use the same RecursiveMAS commit on the Workstation, mini, and GPU Host. Keep the verified Bundle and MATH-500 file on the mini. Save the current Mac-only guide state; use a separate state for the GPU rental.
- Rent one on-demand, full 80 GB NVIDIA A100 or H100 (not a MIG slice), with x86-64 Linux, non-interactive SSH/SFTP, and persistent storage. Allow at least 60 GB free for GPU Preflight; 150 GB disk is a practical starting point if retaining the environment, snapshots, and training artifacts. Don't rent the 48 GB profiling host yet.
- On the mini, regenerate the commands from the staged inputs. Confirm the paths if your staging layout differs. Don't reuse receipts from smoke, the M4/M5 comparison, or an older attempt.

```bash
cd ~/RecursiveMAS
.venv/bin/python -m mas_guide.devtools.parity commands \
  --math500 guide_runs/parity/math500/test.jsonl \
  --bundle guide_runs/reference-bundle/bundle.json \
  --out guide_runs/parity --gpu-python .venv/bin/python
```

## Stage and verify the GPU Host

1. On the GPU Host, use x86-64 Linux with glibc 2.28 or newer (for example Ubuntu 22.04), [uv](https://docs.astral.sh/uv/getting-started/installation/), and a provider-installed NVIDIA driver. From the checkout root, check the host before installing anything:

   ```bash
   uname -sm
   getconf GNU_LIBC_VERSION
   nvidia-smi
   nvidia-smi -L
   nvidia-smi --query-gpu=index,name,memory.total,driver_version,mig.mode.current --format=csv
   ```

   Proceed only with one full 80 GB A100 or H100 visible to the job, no MIG slice, and `CUDA Version` **12.6 or newer** in `nvidia-smi`. Use the [PyTorch 2.9.0 CUDA 12.6 wheel](https://download.pytorch.org/whl/cu126/torch/) on newer drivers too; a newer driver does not require a newer wheel. If the driver reports less than 12.6, switch to a newer provider driver rather than relying on [NVIDIA's minor-version compatibility mode](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html). The wheel installs the CUDA runtime libraries; no separate toolkit or system Python install is needed.

   Create a fresh `.venv` from the GPU checkout root. If it already exists, use a fresh checkout or a new environment and point the rendered commands and Preflight to its interpreter rather than overwriting it. The explicit `+cu126` pin rules out a CPU-only or different CUDA build; install the rest of the repo pins in the same command.

   ```bash
   (
     set -euo pipefail
     test "$(uname -sm)" = "Linux x86_64"
     test ! -e .venv && test ! -L .venv || { echo '.venv already exists' >&2; exit 1; }
     uv venv --python 3.12 .venv
     uv pip install --python .venv/bin/python --only-binary :all: \
       --torch-backend cu126 -r requirements.txt 'torch==2.9.0+cu126'
     uv pip check --python .venv/bin/python
   )
   ```

   Run this tensor smoke before spending time staging inputs. It checks the local wheel, visible device count, and real BF16 CUDA work, not just whether PyTorch imports.

   ```bash
   .venv/bin/python - <<'PY'
   from importlib.metadata import version
   import torch

   build = version("torch")
   if build != "2.9.0+cu126" or torch.version.cuda != "12.6":
       raise SystemExit(f"Wrong build: torch={build}, CUDA runtime={torch.version.cuda}")
   if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
       raise SystemExit("Expected exactly one visible CUDA GPU")
   gpu = torch.cuda.get_device_properties(0)
   vram_gib = gpu.total_memory / 2**30
   if not ("A100" in gpu.name or "H100" in gpu.name) or vram_gib < 75:
       raise SystemExit(f"Expected a full 80 GB A100/H100, got {gpu.name} ({vram_gib:.1f} GiB)")
   x = torch.ones((64, 64), device="cuda:0", dtype=torch.bfloat16)
   y = x @ x
   torch.cuda.synchronize(0)
   torch.testing.assert_close(y.cpu(), torch.full((64, 64), 64, dtype=torch.bfloat16),
                              rtol=0, atol=0)
   print(f"CUDA BF16 smoke OK: {gpu.name}, {vram_gib:.1f} GiB, torch={build}, CUDA={torch.version.cuda}")
   PY
   ```

   Save the `nvidia-smi` outputs and the `CUDA BF16 smoke OK` line with the run artifacts. Stop if the smoke fails; a CPU fallback is not a CUDA parity run.

2. From the GPU checkout root, render the four pinned downloads. Run each `downloads[].command` with `hf >= 1.0` installed separately from the PyTorch environment; do **not** run the rendered Bundle-build step on CUDA. Download the exact MATH-500 file separately. Alternatively, copy the original sources and dataset from the mini, including each `.cache/huggingface/download/` directory. Do not copy HF credentials or substitute the converted MLX Bundle for the original snapshots.

   ```bash
   .venv/bin/python -m mas_guide bundle reference-downloads \
     --sources guide_runs/parity/reference-sources
   hf download HuggingFaceH4/MATH-500 --repo-type dataset \
     --revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be \
     --include test.jsonl --local-dir guide_runs/parity/math500
   .venv/bin/python -m mas_guide.devtools.parity reference --dry-run \
     --sources guide_runs/parity/reference-sources \
     --math500 guide_runs/parity/math500/test.jsonl \
     --out guide_runs/parity/reference.json
   ```

   Require `status: planned` and `n: 20`. A mismatch means stop and restore the pinned downloads with their metadata, not delete the check. Gated Llama base-model access is not needed for parity with the released snapshots; it is still required to resolve the critic training gate.

3. From the Workstation, [initialize the separate GPU-enabled guide state and run Preflight](GUIDE.md#1-initialize-preflight-smoke). Keep the GPU name, VRAM, driver, PyTorch, and CUDA versions with the run record. Start a shell multiplexer on each remote host if the SSH connection won't stay open.

## Run, compare, archive

1. Set `TZ=UTC` in the shells that launch CUDA, MLX, and compare, and check `date +%F` on both hosts. Start both runs with enough time to finish before midnight UTC; the critic prompt embeds the date. Run the emitted `reference` action on CUDA (without `--dry-run`) and the emitted `mlx` action on the mini. `--allow-unqualified` is for this parity run only, not for the Baseline.
2. When CUDA finishes, copy `guide_runs/parity/reference.json` to the path printed under `copy` on the mini. Archive the GPU `reference.log` separately. Leave MLX receipts on the mini; compare uses their filesystem timestamps. Run the emitted `next` compare command on the mini.
3. Require `pass: true` (at least **18 of 20** extracted answers agree). Retain the raw reference JSON and log, MLX receipts, and generated evidence. Copy the evidence back to the Workstation for review and commit only evidence from the actual run. Do not run the Baseline until the parity evidence passes for that Bundle. If the run crosses midnight, archive the old outputs and rerun both sides on a shared date. If agreement fails, inspect the mismatches before retrying; don't change the threshold.
4. Release paid compute after saving the artifacts and verify the provider stopped billing for it. Run the [80 GB and 48 GB training profiles](plans/2026-11-29-recursivemas-guide.md#task-5-compute-profile-measurement) separately from parity; don't start full training or use the profile-based cost estimates until those measurements and the critic gate are in place.
