from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from recursive_mas.catalog import FAMILY_EDGES, FAMILY_ROLES, STYLE_SPECS

from .hf_resolver import resolve_inner_adapter, resolve_outer_paths, snapshot_repo, task_for_inner_repo


@dataclass
class ResolvedMASPaths:
    style: str
    family: str
    dataset: str
    repo_ids: dict[str, str]
    repo_paths: dict[str, Path]
    inner_adapter_paths: dict[str, Path]
    outer_adapter_paths: dict[str, Path]


def resolve_mas_paths(
    style: str,
    dataset: str = "math500",
    *,
    repo_overrides: Mapping[str, str] | None = None,
    allow_download: bool = True,
) -> ResolvedMASPaths:
    if style not in STYLE_SPECS:
        raise ValueError(f"Unsupported style: {style}")
    spec = STYLE_SPECS[style]
    family = spec["family"]
    repo_ids = dict(spec["repos"])
    if repo_overrides:
        for key in repo_ids:
            if key in repo_overrides:
                repo_ids[key] = repo_overrides[key]

    repo_paths = {}
    for key, repo_id in repo_ids.items():
        if allow_download:
            repo_paths[key] = snapshot_repo(repo_id)
        else:
            path = Path(repo_id).expanduser()
            if not path.is_dir():
                raise FileNotFoundError(f"{key}: local checkpoint directory required: {path}")
            repo_paths[key] = path.resolve()

    task = task_for_inner_repo(dataset) if family in {"sequential", "distillation"} else None
    inner = {role: resolve_inner_adapter(repo_paths[role], task) for role in FAMILY_ROLES[family]}
    outer = resolve_outer_paths(repo_paths["outer"], task=task)
    return ResolvedMASPaths(style, family, dataset, repo_ids, repo_paths, inner, outer)


def with_checkpoint_paths(
    config: argparse.Namespace, paths: ResolvedMASPaths | None, family: str,
) -> argparse.Namespace:
    # Never modify caller-owned options, including standalone family invocations.
    args = argparse.Namespace(**vars(config))
    if paths is None:
        return args
    if paths.family != family:
        raise ValueError(f"{family} execution cannot use {paths.family} checkpoint paths")
    for index, role in enumerate(FAMILY_ROLES[family], 1):
        prefix = f"agent{index}" if family in {"sequential", "mixture"} else role
        setattr(args, f"{prefix}_model_name_or_path", str(paths.repo_paths[role]))
        setattr(args, f"{prefix}_inner_aligner_path", str(paths.inner_adapter_paths[role]))
    for edge in FAMILY_EDGES[family]:
        setattr(args, f"{edge}_path", str(paths.outer_adapter_paths[edge]))
    return args

