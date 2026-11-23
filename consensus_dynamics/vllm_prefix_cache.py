"""Explicit prefix-cache policy for local vLLM experiment campaigns."""

from __future__ import annotations

from typing import Any

from .open_weight_sampling import OPEN_WEIGHT_MODEL_ID_BY_KEY


PREFIX_CACHE_MODE_AUTO = "auto"
PREFIX_CACHE_MODE_ENABLED = "enabled"
PREFIX_CACHE_MODE_DISABLED = "disabled"
PREFIX_CACHE_MODES = (
    PREFIX_CACHE_MODE_AUTO,
    PREFIX_CACHE_MODE_ENABLED,
    PREFIX_CACHE_MODE_DISABLED,
)
DEFAULT_PREFIX_CACHE_MODE = PREFIX_CACHE_MODE_ENABLED
PREFIX_CACHE_CAMPAIGN_MARKER = "prefix-cache"

QWEN_PREFIX_CACHE_MODEL_KEYS = frozenset(
    {
        "qwen3.5-4b",
        "qwen3.6-27b",
        "qwen3.6-35b-a3b",
        "qwen3.8-27b",
    }
)


def prefix_cache_metadata(model_key: str, mode: str) -> dict[str, Any]:
    """Return the exact server-side cache condition recorded by a campaign."""

    if model_key not in OPEN_WEIGHT_MODEL_ID_BY_KEY:
        raise ValueError(f"unknown open-weight model key: {model_key!r}")
    if mode not in PREFIX_CACHE_MODES:
        raise ValueError(f"unsupported prefix-cache mode: {mode!r}")
    if mode == PREFIX_CACHE_MODE_AUTO:
        return {
            "mode": mode,
            "enabled": None,
            "server_argument": None,
            "resolution": "vllm_model_default",
        }
    enabled = mode == PREFIX_CACHE_MODE_ENABLED
    value: dict[str, Any] = {
        "mode": mode,
        "enabled": enabled,
        "server_argument": (
            "--enable-prefix-caching"
            if enabled
            else "--no-enable-prefix-caching"
        ),
        "resolution": "explicit_cli",
    }
    if enabled and model_key in QWEN_PREFIX_CACHE_MODEL_KEYS:
        value["qwen_mamba_cache_mode"] = "align"
        value["qwen_mamba_support"] = "experimental_in_vllm_0.26.0"
    return value
