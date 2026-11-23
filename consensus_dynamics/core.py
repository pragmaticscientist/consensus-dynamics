"""Shared infrastructure for the active stay/switch protocol.

This module contains no agent-visible game text.  The constants and accounting
types are extracted from the original absolute-label experiment so that the
legacy protocol can be archived without remaining a runtime dependency.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Any

from .open_weight_sampling import OPEN_WEIGHT_MODEL_ID_BY_KEY


MODEL = "gpt-5.6-luna"
NUM_AGENTS = 10

# Frozen protocol settings used by all completed experiments.
MAX_OUTPUT_TOKENS = 2_048
REASONING_EFFORT = "medium"


@dataclasses.dataclass(frozen=True)
class TokenPricing:
    """USD prices per million tokens for one model."""

    input: float
    cached_input: float
    output: float
    cache_write_multiplier: float = 1.25


# Frozen prices used by historical game artifacts.
LUNA_PRICING = TokenPricing(input=1.00, cached_input=0.10, output=6.00)
GPT6_LUNA_PRICING = TokenPricing(input=0.10, cached_input=0.01, output=0.50)
TERRA_PRICING = TokenPricing(input=2.00, cached_input=0.20, output=12.00)
# Official GPT-5.6 Sol promotional pricing checked on 2026-08-24.
SOL_PRICING = TokenPricing(input=4.00, cached_input=0.40, output=20.00)
LOCAL_INFERENCE_PRICING = TokenPricing(
    input=0.0,
    cached_input=0.0,
    output=0.0,
)
OPEN_WEIGHT_MODELS = tuple(OPEN_WEIGHT_MODEL_ID_BY_KEY.values())
OPENAI_RESPONSES_MODELS = (
    "gpt-5.6-luna",
    "gpt-6-luna",
    "gpt-5.6-terra",
    "gpt-5.6-sol",
)
MODEL_PRICING = {
    "gpt-5.6-luna": LUNA_PRICING,
    "gpt-6-luna": GPT6_LUNA_PRICING,
    "gpt-5.6-terra": TERRA_PRICING,
    "gpt-5.6-sol": SOL_PRICING,
    **{model: LOCAL_INFERENCE_PRICING for model in OPEN_WEIGHT_MODELS},
}

# New Luna extension runs use the current API prices without rewriting the
# frozen cost accounting of completed GPT-5.6 Luna games.
LUNA_EXTENSION_CURRENT_PRICING_PROFILE = "luna_extension_current_prices_v1"
LUNA_EXTENSION_PRICING_AS_OF = "2026-09-25"
LUNA_EXTENSION_MODEL_PRICING = {
    "gpt-5.6-luna": TokenPricing(input=0.20, cached_input=0.02, output=1.20),
    "gpt-6-luna": GPT6_LUNA_PRICING,
}


def pricing_for_model(model: str, pricing_profile: str | None = None) -> TokenPricing:
    """Return a model's frozen default or an explicitly versioned price profile."""
    if pricing_profile is None:
        try:
            return MODEL_PRICING[model]
        except KeyError as exc:
            raise ValueError(f"unsupported model: {model!r}") from exc
    if pricing_profile != LUNA_EXTENSION_CURRENT_PRICING_PROFILE:
        raise ValueError(f"unsupported pricing profile: {pricing_profile!r}")
    if model in OPEN_WEIGHT_MODELS:
        return LOCAL_INFERENCE_PRICING
    try:
        return LUNA_EXTENSION_MODEL_PRICING[model]
    except KeyError as exc:
        raise ValueError(
            f"model {model!r} is not supported by pricing profile {pricing_profile!r}"
        ) from exc

DEFAULT_MAX_COST_USD = 5.00


class ExperimentError(RuntimeError):
    """Raised when an experiment cannot continue without changing semantics."""


@dataclasses.dataclass(frozen=True)
class Usage:
    input_tokens: int
    cached_input_tokens: int
    cache_write_tokens: int
    output_tokens: int

    @property
    def cost_usd(self) -> float:
        """Estimate cost using the default model's frozen pricing snapshot."""
        return self.cost_usd_for(MODEL_PRICING[MODEL])

    def cost_usd_for(self, pricing: TokenPricing) -> float:
        cached = min(self.cached_input_tokens, self.input_tokens)
        uncached = self.input_tokens - cached
        return (
            uncached * pricing.input
            + cached * pricing.cached_input
            + self.cache_write_tokens
            * pricing.input
            * (pricing.cache_write_multiplier - 1.0)
            + self.output_tokens * pricing.output
        ) / 1_000_000


@dataclasses.dataclass
class AgentState:
    index: int
    is_source: bool
    previous_response_id: str | None = None
    last_input_tokens: int = 0
    last_output_tokens: int = 0


def load_env_file(path: Path) -> None:
    """Load simple KEY=VALUE entries without overwriting process variables."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def extract_output_text(response: dict[str, Any]) -> str:
    """Extract structured output text from a Responses API payload."""
    parts: list[str] = []
    for item in response.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") == "output_text":
                parts.append(content.get("text", ""))
            elif content.get("type") == "refusal":
                raise ExperimentError(f"model refused: {content.get('refusal', '')}")
    if not parts:
        raise ExperimentError(
            f"response contained no output text (status={response.get('status')!r})"
        )
    return "".join(parts)
