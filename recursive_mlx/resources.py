"""Conservative macOS admission observations, not a hard memory limit."""

import platform
import re
import subprocess

from recursive_mas.artifacts import FULL_HISTORY_FAMILIES, builtin_model_config, text_model_config
from recursive_mas.contracts import AFFINE_KV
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


def inference_floor(root, data, limits, cache_policy, *, chunk_size=None, batch_size=1, prefix_bytes=0):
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
        metadata = builtin_model_config(root / row["model"])
        cfg = text_model_config(metadata)
        family = metadata["model_type"]
        if (batch_size > 1 or prefix_bytes or cache_policy in AFFINE_KV) and family not in FULL_HISTORY_FAMILIES:
            raise CapacityError("advanced cache, batching and prefix profiles require supported full-history decoders")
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
        if batch_size > 1:
            activation += 4 * context * min(context, chunk_size or context)
        bits = AFFINE_KV.get(cache_policy)
        if bits is not None and dimension % 64:
            raise CapacityError("affine KV admission requires head dimension divisible by 64")
        # Charge allocated backing plus old backing during growth. Packed keys
        # and values each also store two float scale/bias arrays per group.
        width_bytes = 4 * dimension if bits is None else (dimension * bits // 8 + 8 * (dimension // 64))
        kv = 0 if cache_policy == "uncached" else 2 * layers * kv_heads * width_bytes * (rounded * 2)
        if family == "qwen3_5" and cache_policy != "uncached":
            dims = (cfg.get("linear_num_key_heads", 16), cfg.get("linear_num_value_heads", 64),
                    cfg.get("linear_key_head_dim", 192), cfg.get("linear_value_head_dim", 128),
                    cfg.get("linear_conv_kernel_dim", 4))
            if any(type(size) is not int or size <= 0 for size in dims):
                raise CapacityError("complete recurrent dimensions are required for memory admission")
            kh, vh, kd, vd, kernel = dims
            kv += 4 * layers * (vh * kd * vd + (kernel - 1) * (2 * kh * kd + vh * vd))
        if bits is not None:
            query = min(context, chunk_size or 128)
            activation += 12 * heads * context * query
        peak_stage = max(peak_stage, batch_size * (activation + kv))
    return max(data["estimated_peak_bytes"], 2 * weights + peak_stage + prefix_bytes)
