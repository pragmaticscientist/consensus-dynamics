"""Frozen live Gemma4-31B / GPT-6 Luna mixture campaign."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import random
from typing import Any

from .core import (
    LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
    LUNA_EXTENSION_MODEL_PRICING,
    LUNA_EXTENSION_PRICING_AS_OF,
    MAX_OUTPUT_TOKENS,
    REASONING_EFFORT,
)
from .gemma_online_mixture import serving_config, serving_metadata
from .open_weight_campaign import OPEN_WEIGHT_COMPARISON_SEEDS
from .vllm_model_registry import VLLM_MODEL_SPECS

CAMPAIGN_DESIGN = "gemma4_gpt6_luna_online_mixture_v1"
MODEL_KEY = "gemma4-31b"
LUNA_MODEL = "gpt-6-luna"
SERVING_PROFILE = serving_config().profile_id
DEFAULT_TAG = "v1-h100-r1"
SUPPORTS = (1, 2, 3, 4, 5)
SEEDS = OPEN_WEIGHT_COMPARISON_SEEDS[:5]
LUNA_COUNTS = tuple(range(1, 9))
NUM_ROUNDS = 15
MODEL_ASSIGNMENT_SCHEME = "gemma4-gpt6-luna-model-order-v1"
OBJECTIVES = ("individual", "collective")


@dataclass(frozen=True)
class Task:
    objective: str
    n_luna: int
    initial_correct_support: int
    replicate: int
    seed: int

    @property
    def n_gemma(self) -> int:
        return 9 - self.n_luna

    @property
    def task_id(self) -> str:
        return (f"{self.objective}/luna-{self.n_luna:02d}/"
                f"support-{self.initial_correct_support:02d}/rep-{self.replicate:02d}")


def tasks(objectives: tuple[str, ...]) -> tuple[Task, ...]:
    if (not objectives or len(set(objectives)) != len(objectives)
            or any(value not in OBJECTIVES for value in objectives)):
        raise ValueError("select individual and/or collective without duplicates")
    return tuple(
        Task(objective, count, support, replicate, seed)
        for objective in OBJECTIVES if objective in objectives
        for count in LUNA_COUNTS
        for support in SUPPORTS
        for replicate, seed in enumerate(SEEDS, 1)
    )


def agent_groups(task: Task) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    from .experiment import build_design

    if task.n_luna not in LUNA_COUNTS or task.seed not in SEEDS:
        raise ValueError("model assignment requires a registered mixture count and seed")
    source = build_design(task.seed).source_index
    indices = [index for index in range(10) if index != source]
    random.Random(f"{MODEL_ASSIGNMENT_SCHEME}:{task.seed}").shuffle(indices)
    return source, tuple(sorted(indices[task.n_luna:])), tuple(sorted(indices[:task.n_luna]))


def agent_settings(task: Task) -> tuple[dict[int, str], dict[int, int], dict[int, str | None]]:
    _, _, luna = agent_groups(task)
    spec = VLLM_MODEL_SPECS[MODEL_KEY]
    return (
        {i: LUNA_MODEL if i in luna else spec.served_model for i in range(10)},
        {i: MAX_OUTPUT_TOKENS if i in luna else spec.max_output_tokens for i in range(10)},
        {i: "auto" if i in luna else None for i in range(10)},
    )


def protocol_id(objective: str) -> str:
    from .experiment import protocol_for_variants

    if objective not in OBJECTIVES:
        raise ValueError("invalid objective")
    return protocol_for_variants(
        "baseline", "individual_goal" if objective == "individual" else "baseline",
        prompt_version="v2",
    )


def luna_serving_metadata() -> dict[str, Any]:
    return {
        "model": LUNA_MODEL,
        "inference_backend": "openai_responses",
        "reasoning_effort": REASONING_EFFORT,
        "reasoning_summary": "auto",
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "timeout_seconds": 600.0,
        "automatic_retries_per_call": 0,
        "sampling": "api-default; temperature, top_p, and seed omitted",
        "history": "private per-agent previous_response_id chain",
        "pricing_profile": LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
        "pricing_as_of": LUNA_EXTENSION_PRICING_AS_OF,
        "prices_usd_per_million_tokens": asdict(LUNA_EXTENSION_MODEL_PRICING[LUNA_MODEL]),
        "pricing_source": f"https://developers.openai.com/api/docs/models/{LUNA_MODEL}",
    }


def descriptor() -> dict[str, Any]:
    return {
        "campaign_design": CAMPAIGN_DESIGN,
        "model_key": MODEL_KEY,
        "luna_model": LUNA_MODEL,
        "protocol_ids": {objective: protocol_id(objective) for objective in OBJECTIVES},
        "prompt_version": "v2",
        "composition_disclosed": False,
        "population_size": 10,
        "luna_counts": list(LUNA_COUNTS),
        "support_levels": list(SUPPORTS),
        "replicate_seeds": list(SEEDS),
        "seed_source": "OPEN_WEIGHT_COMPARISON_SEEDS[:5]",
        "model_assignment_scheme": MODEL_ASSIGNMENT_SCHEME,
        "num_rounds": NUM_ROUNDS,
        "post_consensus_rounds": None,
        "serving_profile": serving_metadata(),
        "luna_serving_profile": luna_serving_metadata(),
        "parallel_games": 1,
        "shard_count": 1,
    }
