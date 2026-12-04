from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Dict

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "inference"

import torch

from recursive_mas.catalog import FAMILY_EDGES, FAMILY_ROLES

from .inference_utils import inference_mas as base
from .load_from_repo import ResolvedMASPaths, resolve_mas_paths


INNER_ADAPTER_TYPE_FALLBACK = "ln_res_adapter"
OUTER_ADAPTER_TYPE_FALLBACK = "outer_ln_res_adapter"


@dataclass
class LoadedAgent:
    role: str
    repo_id: str
    repo_path: Path
    model: Any
    tokenizer: Any
    inner_adapter_path: Path
    inner_adapter: Any
    hidden_size: int


@dataclass
class LoadedMASSystem:
    style: str
    family: str
    dataset: str
    agents: Dict[str, LoadedAgent]
    outer_adapters: Dict[str, Any]
    paths: ResolvedMASPaths


def _normalize_dtype(value: str | torch.dtype):
    if isinstance(value, str):
        resolved = base.resolve_dtype(value)
        if resolved is None:
            raise ValueError(f"Unsupported dtype value: {value}")
        return resolved
    return value



def load_mas_system(
    style: str,
    dataset: str = "math500",
    *,
    device: str | torch.device = "cuda",
    dtype: str | torch.dtype = "auto",
    outer_dtype: str | torch.dtype = "auto",
    trust_remote_code: bool = True,
    repo_overrides: Dict[str, str] | None = None,
    allow_download: bool = True,
) -> LoadedMASSystem:
    paths = resolve_mas_paths(style, dataset, repo_overrides=repo_overrides, allow_download=allow_download)
    family = paths.family
    device_obj = torch.device(device)
    model_dtype = _normalize_dtype(dtype)
    outer_module_dtype = _normalize_dtype(outer_dtype)

    agents: Dict[str, LoadedAgent] = {}
    for role in FAMILY_ROLES[family]:
        repo_id = paths.repo_ids[role]
        repo_path = paths.repo_paths[role]
        inner_adapter_path = paths.inner_adapter_paths[role]
        model, tokenizer = base.load_agent_model_and_tokenizer(
            model_name_or_path=str(repo_path),
            device=device_obj,
            dtype=model_dtype,
            trust_remote_code=trust_remote_code,
            agent_name=role,
        )
        hidden_size = int(model.get_input_embeddings().weight.size(-1))
        inner_adapter = base.load_inner_adapter_module(
            adapter_path=str(inner_adapter_path),
            hidden_size=hidden_size,
            device=device_obj,
            dtype=model_dtype,
            fallback_adapter_type=INNER_ADAPTER_TYPE_FALLBACK,
        )
        agents[role] = LoadedAgent(
            role=role,
            repo_id=repo_id,
            repo_path=repo_path,
            model=model,
            tokenizer=tokenizer,
            inner_adapter_path=inner_adapter_path,
            inner_adapter=inner_adapter,
            hidden_size=hidden_size,
        )

    outer_adapters: Dict[str, Any] = {}
    for outer_key, (src_role, dst_role) in FAMILY_EDGES[family].items():
        outer_path = paths.outer_adapter_paths[outer_key]
        out_dim = base.infer_outer_adapter_out_dim_from_file(str(outer_path))
        expected_target_dim = agents[dst_role].hidden_size
        if out_dim != expected_target_dim:
            raise RuntimeError(
                f"{outer_key} output dim mismatch: file={out_dim}, "
                f"target_role={dst_role}, target_hidden={expected_target_dim}"
            )
        outer_adapters[outer_key] = base.load_outer_adapter_module(
            adapter_path=str(outer_path),
            in_dim=agents[src_role].hidden_size,
            out_dim=out_dim,
            adapter_type=OUTER_ADAPTER_TYPE_FALLBACK,
            device=device_obj,
            dtype=outer_module_dtype,
        )

    return LoadedMASSystem(
        style=style,
        family=family,
        dataset=dataset,
        agents=agents,
        outer_adapters=outer_adapters,
        paths=paths,
    )


def unload_mas_system(system: LoadedMASSystem) -> None:
    modules = []
    for agent in system.agents.values():
        modules.extend([agent.model, agent.tokenizer, agent.inner_adapter])
    modules.extend(system.outer_adapters.values())
    base.release_resources(*modules)


def summarize_mas_paths(paths: ResolvedMASPaths) -> Dict[str, Dict[str, str]]:
    return {
        "repo_paths": {k: str(v) for k, v in paths.repo_paths.items()},
        "inner_adapter_paths": {k: str(v) for k, v in paths.inner_adapter_paths.items()},
        "outer_adapter_paths": {k: str(v) for k, v in paths.outer_adapter_paths.items()},
    }

