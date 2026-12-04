"""Framework-free checks for local built-in model metadata."""

import json
from pathlib import Path


BUILTIN_FAMILIES = frozenset({"qwen3", "llama", "qwen2"})
_EXECUTABLE_OVERRIDES = ("model_file", "auto_map", "custom_pipelines", "trust_remote_code")


def builtin_model_config(directory, *, expected_family=None):
    """Read a pre-acquired configuration without authorizing any custom code."""
    path = Path(directory) / "config.json"
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("model config exceeds 1 MiB")
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("model config must be an object")
    for name in _EXECUTABLE_OVERRIDES:
        if name in config:
            raise ValueError(f"built-in model config cannot declare {name}")
    family = config.get("model_type")
    if not isinstance(family, str) or family not in BUILTIN_FAMILIES:
        raise ValueError("unsupported built-in model family")
    if expected_family is not None and family != expected_family:
        raise ValueError(f"expected built-in model family {expected_family}")
    tokenizer_config = Path(directory) / "tokenizer_config.json"
    if tokenizer_config.exists():
        if not tokenizer_config.is_file() or tokenizer_config.stat().st_size > 1024 * 1024:
            raise ValueError("tokenizer config must be a regular JSON file within 1 MiB")
        tokenizer = json.loads(tokenizer_config.read_text(encoding="utf-8"))
        if not isinstance(tokenizer, dict):
            raise ValueError("tokenizer config must be an object")
        for key in (*_EXECUTABLE_OVERRIDES, "chat_template_type", "tool_parser_type", "init_inputs"):
            if key in tokenizer:
                raise ValueError(f"built-in tokenizer config cannot declare {key}")
    return config
