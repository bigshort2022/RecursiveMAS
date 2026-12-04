"""Conservative macOS admission observations, not a hard memory limit."""

import json
import platform
import re
import subprocess

from .admission import CapacityError


def host_memory():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise CapacityError("native accelerator work requires Apple Silicon macOS")
    try:
        physical = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], timeout=2))
        pressure = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], timeout=2)
        match = re.search(rb"System-wide memory free percentage:\s+(\d+)%", pressure)
        if not match or physical <= 0 or not 0 <= int(match[1]) <= 100:
            raise ValueError("missing or invalid host measurement")
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise CapacityError("host memory availability is unknown") from exc
    return {"physical_bytes": physical, "reported_free_percent": int(match[1])}


def admit(memory_budget_bytes, reserve_bytes):
    if memory_budget_bytes <= 0:
        raise CapacityError("accelerator work requires an explicit positive memory budget")
    observation = host_memory()
    if memory_budget_bytes + reserve_bytes > (
        observation["physical_bytes"] * observation["reported_free_percent"] // 100
    ):
        raise CapacityError("host memory pressure cannot accommodate the budget and reserve")
    return observation


def inference_floor(root, data, limits, cache_policy):
    """Account for stored weights and a stage's transient arrays before allocation.

    This is a lower admission floor, not a substitute for a measured envelope.
    Exact KV uses pinned MLX-LM's 256-position capacity granularity.
    """
    weights = sum(
        (root / name).stat().st_size
        for name in data["files"]
        if name.endswith(".safetensors")
    )
    context = limits.max_context
    rounded = ((context + 255) // 256) * 256
    peak_stage = 0
    for row in data["roles"].values():
        cfg = json.loads((root / row["model"] / "config.json").read_text(encoding="utf-8"))
        width = row["hidden_size"]
        heads = cfg.get("num_attention_heads")
        layers = cfg.get("num_hidden_layers")
        ff = cfg.get("intermediate_size")
        vocab = cfg.get("vocab_size")
        if any(type(n) is not int or n <= 0 for n in (heads, layers, ff, vocab)):
            raise CapacityError("complete model dimensions are required for memory admission")
        kv_heads = cfg.get("num_key_value_heads", heads)
        dimension = cfg.get("head_dim") or width // heads
        if any(type(n) is not int or n <= 0 for n in (kv_heads, dimension)):
            raise CapacityError("complete head dimensions are required for memory admission")
        activation = 4 * (context * (4 * width + 2 * ff) + vocab)
        kv = 0 if cache_policy == "uncached" else 2 * 4 * layers * kv_heads * dimension * (rounded * 2)
        peak_stage = max(peak_stage, activation + kv)
    return max(data["estimated_peak_bytes"], 2 * weights + peak_stage)
