"""Sequential-Light variant: pinned repos, link files, evaluation settings and Steps.

Backbone identity outcomes are hard-coded from docs/evidence/backbone-identity.json
(produced by mas_guide/devtools/backbone_identity.py); that file is not read here.
"""

import shlex
import sys
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Optional

from ..errors import StateError
from ..steps import WORKSTATION_REPO, Step, command

ROLES = ("planner", "critic", "solver")

# The training scripts call the critic "refiner" (train/data.py SEQUENTIAL_ROLES).
SCRIPT_ROLE = MappingProxyType({"planner": "planner", "critic": "refiner", "solver": "solver"})

INNER_LINK_FILE = "adapter(math).pt"


@dataclass(frozen=True)
class PinnedRepo:
    repo: str
    revision: str


@dataclass(frozen=True)
class RoleSpec:
    role: str
    base: PinnedRepo
    reference: PinnedRepo
    inner_link_file: str
    # "identical" | "different" | "blocked", from docs/evidence/backbone-identity.json.
    backbone_identity: str
    # Backbone the training commands start from: base when identical, reference when
    # different, None when blocked (the guide must not render training commands).
    training_backbone: Optional[PinnedRepo]
    training_backbone_reason: str


@dataclass(frozen=True)
class OuterLinks:
    repo: PinnedRepo
    # Released file name -> outer-link slot used by the runtime.
    files: tuple


@dataclass(frozen=True)
class EvalSettings:
    rounds: int
    latent_steps: int
    seed: int
    max_new_tokens: int
    sampling: str
    # The Llama-3.2 critic's chat template prints today's date unless given date_string;
    # Baseline and Evaluation pin it (recursive_mlx run --chat-date) so they see one prompt.
    chat_date: str


QWEN3_17B = PinnedRepo("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
LLAMA32_1B = PinnedRepo(
    "meta-llama/Llama-3.2-1B-Instruct", "9213176726f574b556790deb65791e0c5aa438b6"
)
QWEN25_MATH_15B = PinnedRepo(
    "Qwen/Qwen2.5-Math-1.5B-Instruct", "aafeb0fc6f22cbf0eaeed126eff8be45b0360a35"
)

ROLE_SPECS = MappingProxyType({
    "planner": RoleSpec(
        role="planner",
        base=QWEN3_17B,
        reference=PinnedRepo(
            "RecursiveMAS/Sequential-Light-Planner-Qwen3-1.7B",
            "bbd3c3e5dc1f6691a95f2c9f97ac2d47170e6dbf",
        ),
        inner_link_file=INNER_LINK_FILE,
        backbone_identity="identical",
        training_backbone=QWEN3_17B,
        training_backbone_reason=(
            "all 311 tensors match by name, dtype, shape and sha256 of raw bytes"
        ),
    ),
    "critic": RoleSpec(
        role="critic",
        base=LLAMA32_1B,
        reference=PinnedRepo(
            "RecursiveMAS/Sequential-Light-Critic-Llama3.2-1B",
            "846c4e37bcefc539b906de26332b23c297500deb",
        ),
        inner_link_file=INNER_LINK_FILE,
        backbone_identity="blocked",
        training_backbone=None,
        training_backbone_reason=(
            "meta-llama/Llama-3.2-1B-Instruct is gated (HTTP 403 for the configured HF "
            "account); accept the licence at "
            "https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct and re-run"
        ),
    ),
    "solver": RoleSpec(
        role="solver",
        base=QWEN25_MATH_15B,
        reference=PinnedRepo(
            "RecursiveMAS/Sequential-Light-Solver-Qwen2.5-Math-1.5B",
            "015b9f732cbdd0c0872ea9c030432575c4c28afd",
        ),
        inner_link_file=INNER_LINK_FILE,
        backbone_identity="identical",
        training_backbone=QWEN25_MATH_15B,
        training_backbone_reason=(
            "model.safetensors is byte-identical (whole-file LFS sha256 "
            "08faf1e950173bb44c11d26df28c55da7237dc55c77dbc1cbae4a5d7584540d9)"
        ),
    ),
})

OUTER_LINKS = OuterLinks(
    repo=PinnedRepo(
        "RecursiveMAS/Sequential-Light-Outerlinks", "0520480c0ebf2ffb965b0194f8dc7d3e3c6cc01b"
    ),
    files=(
        ("Planner-Critic-Outerlink(math).pt", "outer_12"),
        ("Critic-Solver-Outerlink(math).pt", "outer_23"),
        ("Solver-Planner-Outerlink(math).pt", "outer_31"),
    ),
)

EVAL = EvalSettings(
    rounds=3, latent_steps=32, seed=42, max_new_tokens=1000, sampling="greedy",
    chat_date="26 Jul 2024",  # the template's own fallback when no clock is available
)

# Evaluation Sets scored by Baseline and Evaluation (mas_guide/evaluate.py), in run order.
# math500 is read from a user `hf download` of the pinned revision; the Itô Set is a repo file.
# sha256 pins each source file, so an edited gold answer cannot be scored.
EVAL_SETS = MappingProxyType({
    "math500": MappingProxyType({
        "repo": "HuggingFaceH4/MATH-500",
        "repo_type": "dataset",
        "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        "file": "test.jsonl",
        "id": "unique_id",
        "question": "problem",
        "answer": "answer",
        "grader": "math500",
        "sha256": "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
    }),
    "ito": MappingProxyType({
        "path": "inference/dataset/ito_v1.json",
        "grader": "numeric",
        "sha256": "fa48f1b1a6e54b6f211c52b71c87e88f383ac498b4e426d8f4556c229fbb9437",
    }),
})
# Baseline and Evaluation outputs: guide_runs/<step>/<set>/ under the Inference Host's repo.
EVAL_RUNS_DIR = "guide_runs"
EVALUATION_PROVENANCE = f"{EVAL_RUNS_DIR}/evaluation/provenance.json"
# `recursive_mlx run --max-context` for Baseline and Evaluation (the Task 4 parity setting).
EVAL_MAX_CONTEXT = 4096


# Training run settings shared by the Inner and Outer Loop commands.
TRAIN_TASK = "math"
TRAIN_DATASET = "RecursiveMAS/Sequential-Math"
TRAIN_MAX_STEPS = 20000
# Rendered explicitly (both scripts default to 2) so the Quote's sample count matches the command.
TRAIN_BATCH_SIZE = 2
# train_inner.py only; train_outer.py has no gradient accumulation (one batch per optimizer step).
INNER_GRAD_ACCUM_STEPS = 1
# The only link layouts the MLX runtime implements (recursive_mlx/links.py): rendered
# explicitly (they are also the scripts' defaults) and required by verify and bundle trained.
INNER_ADAPTER_TYPE = "ln_res_adapter"
OUTER_ADAPTER_TYPE = "outer_ln_res_adapter"
BACKBONE_SETUP_NOTE = (
    "Run this before the training command: it downloads the pinned Backbone snapshot the "
    "command reads (files already downloaded are skipped)."
)
# Training samples each GPU Step processes: the scripts loop over the dataset until max_steps
# optimizer steps are done. A Quote multiplies these by a Compute Profile's seconds per sample.
INNER_TRAIN_SAMPLES = TRAIN_MAX_STEPS * TRAIN_BATCH_SIZE * INNER_GRAD_ACCUM_STEPS
OUTER_TRAIN_SAMPLES = TRAIN_MAX_STEPS * TRAIN_BATCH_SIZE
CKPT_DIR = "train/ckpts/seq_light"
OUTER_SAVE_DIR = f"{CKPT_DIR}/outer_math"
# The rest of an Inner Loop save dir is a full Backbone copy, too large to hash.
INNER_ARTIFACTS = ("adapter.pt", "adapter_config.json", "train_args.json")
OUTER_ARTIFACTS = (
    "outer_12.pt",
    "outer_23.pt",
    "outer_31.pt",
    "outer_adapter_config.json",
    "train_args.json",
    "outerlink_config.json",
)

# Preflight free-disk thresholds, in GB (10**9 bytes).
# Inference Host: the Reference Bundle is ≈ 9.7 GB of Backbones, plus links and converted copies.
INFERENCE_DISK_GB = 30
# GPU Host: three Backbone snapshots (train/backbones), three inner save_pretrained copies, outer.
GPU_DISK_GB = 60
# Repos the Inference Host downloads for the Reference Bundle: label -> pinned repo.
REFERENCE_REPOS = MappingProxyType({
    **{role: ROLE_SPECS[role].reference for role in ROLES},
    "outer_links": OUTER_LINKS.repo,
})
# Reference Bundle sources (`bundle reference-downloads` / `bundle reference`).
INNERLINK_CONFIG = "innerlink_config.json"
OUTERLINK_CONFIG = "outerlink_config.json"
# Exactly the files of a Reference Bundle model directory (no adapters, README or configs
# of the release layout).
REFERENCE_MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)
# REFERENCE_REPOS label -> (subdirectory of --sources, files downloaded from that repo).
REFERENCE_SOURCES = MappingProxyType({
    **{
        role: (role, (*REFERENCE_MODEL_FILES, INNER_LINK_FILE, INNERLINK_CONFIG))
        for role in ROLES
    },
    "outer_links": ("outer", (OUTERLINK_CONFIG, *(name for name, _ in OUTER_LINKS.files))),
})
# Subpaths inside a bundle: each role's model directory is named after the role; each
# converted link is a convert-link destination holding LINK_WEIGHTS and conversion.json.
BUNDLE_MANIFEST = "bundle.json"
LINK_WEIGHTS = "weights.safetensors"
BUNDLE_INNER_LINKS = MappingProxyType({role: f"links/{role}-inner" for role in ROLES})
BUNDLE_OUTER_LINKS = MappingProxyType({edge: f"links/{edge}" for _, edge in OUTER_LINKS.files})
# The GPU Host also needs each role's training_backbone (ROLE_SPECS) and this dataset.
TRAIN_DATASET_REPOS = (TRAIN_DATASET,)
# Training reads each Backbone from a local snapshot of its pinned revision (the training
# scripts take no revision argument): `hf download <repo> --revision <sha> --local-dir
# train/backbones/<role>`, fetching exactly these base-model files. Listed from each repo's
# tree at its pinned revision (https://huggingface.co/api/models/<repo>/tree/<sha>); the
# Llama tree is listable although its downloads are gated. None of the three ships a
# chat_template.jinja: the chat template is in tokenizer_config.json.
BACKBONE_DIR = "train/backbones"
TRAINING_BACKBONE_FILES = MappingProxyType({
    QWEN3_17B.repo: (
        "config.json",
        "generation_config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
    ),
    LLAMA32_1B.repo: (
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ),
    QWEN25_MATH_15B.repo: (
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
    ),
})


def inner_save_dir(role):
    return f"{CKPT_DIR}/{role}_math"


def backbone_dir(role):
    """The role's local Backbone snapshot on the GPU Host, relative to its repo."""
    return f"{BACKBONE_DIR}/{role}"


# Trained links the transfer Step copies GPU Host -> Workstation -> Inference Host:
# (GPU Step whose Receipt holds the file's sha256, repo-relative path on the GPU Host).
TRANSFER_FILES = (
    *(
        (f"inner_{role}", f"{inner_save_dir(role)}/{name}")
        for role in ROLES
        for name in ("adapter.pt", "adapter_config.json")
    ),
    *(
        ("outer", f"{OUTER_SAVE_DIR}/{name}")
        for name in ("outer_12.pt", "outer_23.pt", "outer_31.pt", "outer_adapter_config.json")
    ),
)
# Where transfer puts them on the Inference Host: TRAINED_LINKS_DIR/<path on the GPU Host>.
TRAINED_LINKS_DIR = "guide_runs/trained_links"


def _gpu_host(state):
    gpu = state["hosts"]["gpu"]
    if gpu is None:
        raise StateError(
            "no_gpu_host", "this Step runs on the GPU Host, but none is configured (Mac-only mode)"
        )
    return gpu


def _training_backbone(role):
    """The role's pinned training Backbone; role_blocked when it has none yet."""
    spec = ROLE_SPECS[role]
    if spec.training_backbone is None:
        raise StateError("role_blocked", spec.training_backbone_reason)
    return spec.training_backbone


def backbone_download(role):
    """`hf download` argv fetching the role's pinned training Backbone files into its
    backbone_dir (hf >= 1.0: one --include pattern per flag)."""
    pinned = _training_backbone(role)
    argv = ["hf", "download", pinned.repo, "--revision", pinned.revision,
            "--local-dir", backbone_dir(role)]
    for name in TRAINING_BACKBONE_FILES[pinned.repo]:
        argv += ["--include", name]
    return argv


def _training_args(save_dir):
    return [
        "--mas_task", TRAIN_TASK,
        "--dataset_name", TRAIN_DATASET,
        "--max_steps", str(TRAIN_MAX_STEPS),
        "--batch_size", str(TRAIN_BATCH_SIZE),
        "--save_dir", save_dir,
    ]


def _render_preflight(state):
    return command(
        "workstation",
        str(WORKSTATION_REPO),
        [sys.executable, "-m", "mas_guide", "preflight"],
    )


def _render_smoke(state):
    inference = state["hosts"]["inference"]
    return command(
        "inference", inference["repo"], [inference["python"], "-m", "recursive_mlx", "smoke"]
    )


def _download_setup(gpu, role):
    """The rendered Backbone download for the role, with a note on when to run it."""
    return {**command("gpu", gpu["repo"], backbone_download(role)), "note": BACKBONE_SETUP_NOTE}


def eval_score_path(step_id, set_name):
    """Repo-relative score.json of one Evaluation Set's Baseline or Evaluation run."""
    return f"{EVAL_RUNS_DIR}/{step_id}/{set_name}/score.json"


def math500_download(local_dir):
    """The `hf download` command that fetches the pinned math500 file into `local_dir`."""
    spec = EVAL_SETS["math500"]
    return shlex.join([
        "hf", "download", spec["repo"], "--repo-type", spec["repo_type"],
        "--revision", spec["revision"], "--include", spec["file"], "--local-dir", local_dir,
    ])


def _render_baseline(state):
    inference = state["hosts"]["inference"]
    argv = [
        inference["python"], "-m", "mas_guide", "evaluate", "baseline",
        "--bundle", "BUNDLE.json", "--math500", "MATH500_DIR",
    ]
    return {
        **command("inference", inference["repo"], argv),
        "note": (
            "replace BUNDLE.json with the Reference Bundle's bundle.json (built by "
            "`python -m mas_guide bundle reference`) and MATH500_DIR with the directory of "
            f"`{math500_download('MATH500_DIR')}`; needs the passing MLX parity evidence "
            "(plan Task 4)"
        ),
    }


def _render_evaluation(state):
    inference = state["hosts"]["inference"]
    return {
        **command("inference", inference["repo"], [
            inference["python"], "-m", "mas_guide", "evaluate", "evaluation",
            "--bundle", "BUNDLE.json", "--math500", "MATH500_DIR",
        ]),
        "note": (
            "replace BUNDLE.json with the manifest built by `python -m mas_guide bundle trained` "
            "from the Baseline's Reference Bundle and guide_runs/trained_links; use the same "
            f"MATH500_DIR as Baseline (`{math500_download('MATH500_DIR')}`)"
        ),
    }


def _render_inner(role, state):
    gpu = _gpu_host(state)
    setup = [_download_setup(gpu, role)]  # role_blocked first
    argv = [
        gpu["python"], "train/train_inner.py",
        "--model_name_or_path", backbone_dir(role),
        "--mas_design", "sequential",
        "--mas_role", SCRIPT_ROLE[role],
        "--grad_accum_steps", str(INNER_GRAD_ACCUM_STEPS),
        "--adapter_type", INNER_ADAPTER_TYPE,
        *_training_args(inner_save_dir(role)),
    ]
    return command("gpu", gpu["repo"], argv, setup=setup)


def _render_outer(state):
    gpu = _gpu_host(state)
    # Each download is a no-op when the Inner Loop Step already fetched the snapshot.
    setup = [_download_setup(gpu, role) for role in ROLES]
    argv = [gpu["python"], "train/train_outer.py", "--style", "sequential_light"]
    for agent, role in enumerate(ROLES, start=1):
        argv += [f"--agent{agent}_model_name_or_path", backbone_dir(role)]
    for agent, role in enumerate(ROLES, start=1):
        argv += [f"--agent{agent}_inner_aligner_path", inner_save_dir(role)]
    argv += ["--outer_adapter_type", OUTER_ADAPTER_TYPE]
    argv += _training_args(OUTER_SAVE_DIR)
    return command("gpu", gpu["repo"], argv, setup=setup)


def _render_transfer(state):
    return command(
        "workstation", str(WORKSTATION_REPO), [sys.executable, "-m", "mas_guide", "transfer"]
    )


# Steps in DAG order (each Step appears after all of its dependencies).
STEPS = MappingProxyType({step.id: step for step in (
    Step(
        id="preflight", backend="none", host_role="workstation", depends=(),
        render_command=_render_preflight,
    ),
    Step(
        id="smoke", backend="mlx", host_role="inference", depends=("preflight",),
        render_command=_render_smoke,
    ),
    Step(
        id="baseline", backend="mlx", host_role="inference", depends=("smoke",),
        render_command=_render_baseline,
        expected_artifacts=tuple(eval_score_path("baseline", name) for name in EVAL_SETS),
    ),
    *(
        Step(
            id=f"inner_{role}", backend="cuda", host_role="gpu", depends=("preflight",),
            render_command=partial(_render_inner, role),
            expected_artifacts=tuple(f"{inner_save_dir(role)}/{name}" for name in INNER_ARTIFACTS),
        )
        for role in ROLES
    ),
    Step(
        id="outer", backend="cuda", host_role="gpu",
        depends=tuple(f"inner_{role}" for role in ROLES),
        render_command=_render_outer,
        expected_artifacts=tuple(f"{OUTER_SAVE_DIR}/{name}" for name in OUTER_ARTIFACTS),
    ),
    Step(
        id="transfer", backend="none", host_role="workstation", depends=("outer",),
        render_command=_render_transfer,
        expected_artifacts=tuple(f"{TRAINED_LINKS_DIR}/{path}" for _, path in TRANSFER_FILES),
    ),
    Step(
        id="evaluation", backend="mlx", host_role="inference", depends=("transfer", "baseline"),
        render_command=_render_evaluation,
        expected_artifacts=(
            *(eval_score_path("evaluation", name) for name in EVAL_SETS),
            EVALUATION_PROVENANCE,
        ),
    ),
)})

STEP_IDS = tuple(STEPS)

# Without a GPU Host only these Steps may be offered.
MAC_ONLY_STEPS = ("preflight", "smoke")

# Training samples per GPU Step, for Quotes (see INNER_TRAIN_SAMPLES).
GPU_STEP_SAMPLES = MappingProxyType({
    **{f"inner_{role}": INNER_TRAIN_SAMPLES for role in ROLES},
    "outer": OUTER_TRAIN_SAMPLES,
})
