#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
from functools import partial
from importlib import import_module
import os
import sys
from pathlib import Path
from typing import Callable, Sequence

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "inference"

from recursive_mas.catalog import DATASET_DEFAULT_SPLIT, STYLE_SPECS, get_release_recommended_settings

from .hf_resolver import resolve_medqa_dataset_arg
from .inference_utils.inference_mas_results import ReferenceResult, discard_log
from .load_from_repo import ResolvedMASPaths, resolve_mas_paths

GPQA_DEFAULT_CHOICE_OLD_PROMPT = 2
MBPPPLUS_TEMPERATURE = 0.2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Release inference runner for RecursiveMAS HF checkpoints.")
    p.add_argument("--style", required=True, choices=list(STYLE_SPECS.keys()))
    p.add_argument("--dataset", required=True, default="math500", choices=["math500", "medqa", "gpqa", "mbppplus", "aime25", "aime26", "livecodebench", "bamboogle", "hotpotqa"])
    p.add_argument("--dataset_split", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample_seed", type=int, default=-1)
    p.add_argument("--num_recursive_rounds", type=int, default=3)
    p.add_argument("--num_samples", type=int, default=-1, help="Limit number of eval questions (-1 = all). Useful for quick canaries.")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--latent_length", type=int, default=32)
    p.add_argument("--max_new_tokens", type=int, default=None, help="Override the release output token cap.")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--top_k", type=int, default=-1)
    p.add_argument("--num_rollouts", type=int, default=1, help="Stochastic rollouts for pass@k. AIME defaults to 10 (pass@10) if not set.")
    p.add_argument("--lcb_use_private_tests", type=int, default=1, choices=[0, 1], help="LCB: 1 = public + private (hidden) tests, 0 = public only.")
    # search-QA (deliberation + Tavily): keys file + per-sample output for later LLM-judge
    p.add_argument("--tavily_keys_file", default="", help="File of Tavily keys (deliberation search datasets).")
    p.add_argument("--tavily_sentinel_file", default="", help="Sentinel path written when all Tavily keys exhausted.")
    p.add_argument("--result_jsonl", default="", help="Per-sample output (question/gold/pred/raw_output) for LLM-judge.")
    p.add_argument("--trust_remote_code", type=int, default=1, choices=[0, 1])
    p.add_argument("--do_sample", type=int, default=1, choices=[0, 1], help="1 = sample (default), 0 = greedy decoding.")
    p.add_argument("--ans", type=int, default=1, choices=[0, 1], help="1 = retry missing answers (default), 0 = no retry.")
    p.add_argument("--ans_max_new_tokens", type=_retry_budget, default=-1,
                   help="Positive retry token cap; -1 uses the family default.")
    p.add_argument("--device", default=None)
    p.add_argument(
        "--ckpt_override",
        action="append",
        default=[],
        metavar="KEY=PATH",
        help="Override a role/outer repo with a locally-trained checkpoint dir (no HF download), "
             "e.g. --ckpt_override solver=/path/trained_solver --ckpt_override outer=/path/trained_outer. "
             "Repeatable. Keys are the style's repo keys: sequential {planner,critic,solver,outer}; "
             "mixture {math,code,science,summarizer,outer}; distillation {expert,learner,outer}; "
             "deliberation {reflector,toolcaller,outer}.",
    )
    return p


def is_search_dataset(dataset: str) -> bool:
    return dataset.strip().lower() in {"bamboogle", "hotpotqa"}


def validate_style_dataset(args: argparse.Namespace) -> None:
    """Fail fast on (style, dataset) pairs that would silently produce a meaningless metric.

    The search-QA datasets (``bamboogle``/``hotpotqa``) are answered with the Deliberation
    pipeline only: the Tool-Caller issues real web searches and the open-ended answers are
    graded by an LLM judge. Running them under any other style would fall through to
    string-match scoring and report a number that does not reflect the task, so we reject
    the combination up front instead of returning a wrong result.
    """
    if is_search_dataset(args.dataset):
        if args.style != "deliberation":
            raise SystemExit(
                f"[error] dataset '{args.dataset}' is a search-QA task supported only by "
                f"--style deliberation (got --style {args.style}). "
                f"Re-run with --style deliberation, or choose a non-search dataset."
            )
        if not args.tavily_keys_file:
            raise SystemExit(
                f"[error] dataset '{args.dataset}' needs web search: pass "
                f"--tavily_keys_file <path> (a file of Tavily keys) and set the "
                f"API_KEY / API_BASE_URL / API_MODEL judge env vars. See inference/README.md."
            )


def infer_dataset_split(dataset: str, explicit: str) -> str:
    if explicit:
        return explicit
    return DATASET_DEFAULT_SPLIT.get(dataset.lower(), "test")


def infer_max_new_tokens(style: str, dataset: str) -> int:
    ds = dataset.lower()
    if ds == "math500":
        if style == "sequential_light":
            return 1000
        return 2000
    if ds in {"aime25", "aime26"}:
        # AIME pass@10: light family uses 8k, all larger families use 16k.
        return 8192 if style == "sequential_light" else 16000
    if ds == "lcb":
        # LiveCodeBench: 4096 generation tokens.
        return 4096
    if ds in {"bamboogle", "hotpotqa"}:
        # Search-QA (deliberation + Tavily): 4000 generation tokens.
        return 4000
    return 4000


def infer_temperature(dataset: str, explicit: float) -> float:
    if dataset.lower() == "mbppplus":
        return MBPPPLUS_TEMPERATURE
    # lcb uses the recommended temperature, or --temperature if explicitly provided.
    return explicit


def _retry_budget(value: str) -> int:
    number = int(value)
    if number != -1 and number <= 0:
        raise argparse.ArgumentTypeError("must be a positive token count, or -1 for the family default")
    return number


def parse_args(argv: Sequence[str] | None = None, *, report: Callable = discard_log) -> argparse.Namespace:
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv)
    if args.dataset == "livecodebench":
        args.dataset = "lcb"
    validate_style_dataset(args)

    def explicit(field: str) -> bool:
        flag = f"--{field}"
        return any(arg == flag or arg.startswith(f"{flag}=") for arg in argv)

    recommended = get_release_recommended_settings(args.style, args.dataset)
    mismatches = []
    for name, value in recommended.items():
        if not explicit(name):
            setattr(args, name, value)
        elif getattr(args, name) != value:
            mismatches.append(f"{name}={value}")
    if mismatches:
        report(
            f"[note] We recommend to use provided settings to run "
            f"{args.style} on {args.dataset}: {', '.join(mismatches)}"
        )

    if args.dataset in {"aime25", "aime26"} and not explicit("num_rollouts"):
        args.num_rollouts = 10
    if args.dataset == "lcb" and not explicit("temperature") and "temperature" not in recommended:
        args.temperature = 0.2
    if args.max_new_tokens is None:
        args.max_new_tokens = infer_max_new_tokens(args.style, args.dataset)
    args.dataset_split = infer_dataset_split(args.dataset, args.dataset_split)
    return args


def _checkpoint_overrides(items: Sequence[str]) -> dict[str, str]:
    overrides = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--ckpt_override must be KEY=PATH, got: {item!r}")
        key, path = item.split("=", 1)
        overrides[key.strip()] = path.strip()
    return overrides


def _family_module(family: str):
    suffix = {"sequential": "", "mixture": "_mixture",
              "distillation": "_distill", "deliberation": "_deliberation"}[family]
    return import_module(f".inference_utils.inference_mas{suffix}", __package__)


def execute(
    config: argparse.Namespace,
    *,
    resolved_paths: ResolvedMASPaths | None = None,
    dataset_loader: Callable | None = None,
    report: Callable = discard_log,
    allow_download: bool = True,
) -> ReferenceResult:
    """Run parsed settings and return post-retry results.

    ``allow_download`` controls checkpoint acquisition; pass a dataset loader to
    supply preverified evaluation rows rather than using the standard dataset source.
    """
    dataset_arg = resolve_medqa_dataset_arg(config.dataset, Path(__file__).resolve().parent)
    family = STYLE_SPECS[config.style]["family"]
    if resolved_paths is None:
        resolved_paths = resolve_mas_paths(
            config.style, config.dataset, repo_overrides=_checkpoint_overrides(config.ckpt_override),
            allow_download=allow_download,
        )
    elif (resolved_paths.style, resolved_paths.family, resolved_paths.dataset) != (
        config.style, family, config.dataset,
    ):
        raise ValueError("resolved paths do not match the requested style and dataset")

    module = _family_module(family)
    args = module.build_parser(require_paths=False).parse_args([])
    for name in (
        "dataset_split", "num_samples", "seed", "sample_seed", "num_rollouts",
        "num_recursive_rounds", "batch_size", "max_new_tokens", "top_p", "top_k",
        "ans_max_new_tokens", "trust_remote_code",
    ):
        setattr(args, name, getattr(config, name))
    args.dataset = dataset_arg
    args.latent_steps = config.latent_length
    args.temperature = infer_temperature(config.dataset, config.temperature)
    args.do_sample = bool(config.do_sample)
    args.ans = bool(config.ans)
    args.device = config.device
    if config.dataset == "lcb":
        args.lcb_use_private_tests = config.lcb_use_private_tests
    if family == "sequential" and config.dataset == "gpqa":
        args.choice_old_prompt = GPQA_DEFAULT_CHOICE_OLD_PROMPT
    if family == "deliberation":
        args.quiet_tools = True
        args.result_jsonl = config.result_jsonl
        if is_search_dataset(config.dataset) and config.tavily_keys_file:
            args.search_provider = "tavily"
            args.tavily_keys_file = config.tavily_keys_file
            args.tavily_exhausted_file = "/tmp/tavily_exhausted.txt"
            args.tavily_sentinel_file = config.tavily_sentinel_file
    return module.execute(args, resolved_paths, dataset_loader=dataset_loader, report=report)


def main(argv: Sequence[str] | None = None) -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("MAS_FORCE_DISABLE_TORCHVISION", "1")
    args = parse_args(argv, report=print)
    print(f"[run] style={args.style} dataset={args.dataset} rounds={args.num_recursive_rounds} batch_size={args.batch_size} latent_length={args.latent_length} max_new_tokens={args.max_new_tokens}")
    transcript = io.StringIO()
    try:
        result = execute(args, report=partial(print, file=transcript))
    except BaseException:
        sys.stderr.write(transcript.getvalue())
        raise
    print(f"[result] {result.metric_name}={result.metric_percent:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
