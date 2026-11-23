"""Frozen first-wave schedule for the eleven-agent tie-observation study."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .open_weight_campaign import OPEN_WEIGHT_COMPARISON_SEEDS


CAMPAIGN_DESIGN = "eleven_agent_tie_observation_v1"
PROTOCOL_VARIANT = CAMPAIGN_DESIGN
CAMPAIGN_TAG = "eleven-agent-tie-observation-first-wave-v1"
NUM_AGENTS = 11
SUPPORT_LEVELS = (5, 6)
SEEDS = OPEN_WEIGHT_COMPARISON_SEEDS
NUM_ROUNDS = 15
POST_CONSENSUS_ROUNDS = None
PROMPT_VERSION = "v2"
SERVING_PROFILE = "open_weight_comparison_h100_compiled_v1"
OPEN_WEIGHT_MODEL_KEYS = (
    "gemma4-31b",
    "llama3.1-70b",
    "qwen3.6-27b",
    "qwen3.8-27b",
)
LUNA_MODEL_KEYS = ("gpt-6-luna",)
FIRST_WAVE_MODEL_KEYS = OPEN_WEIGHT_MODEL_KEYS + LUNA_MODEL_KEYS

PROTOCOL_IDS = {
    "collective": "relative_feedback_stay_switch_collective_objective_v2_n11_tie_observation_v1",
    "individual": "relative_feedback_stay_switch_individual_objective_v2_n11_tie_observation_v1",
}


@dataclass(frozen=True)
class FirstWavePlan:
    model_key: str
    game_cells: int
    probe_source_games: int
    probe_requests_max: int
    serving_profile: str | None
    tensor_parallel_size: int | None
    host_memory_gb: int | None
    local_storage_gb: int | None
    gpu_memory_utilization: float | None


def plan_for(model_key: str) -> FirstWavePlan:
    if model_key not in FIRST_WAVE_MODEL_KEYS:
        raise ValueError(f"model is outside the registered first wave: {model_key!r}")
    if model_key in LUNA_MODEL_KEYS:
        return FirstWavePlan(model_key, 40, 80, 880, None, None, None, None, None)
    from .open_weight_campaign import (
        OPEN_WEIGHT_COMPARISON_HOST_MEMORY_GB_BY_MODEL_KEY,
        serving_config_for_model,
    )
    from .vllm_model_registry import VLLM_MODEL_SPECS

    serving = serving_config_for_model(model_key)
    return FirstWavePlan(
        model_key=model_key,
        game_cells=40,
        probe_source_games=80,
        probe_requests_max=880,
        serving_profile=SERVING_PROFILE,
        tensor_parallel_size=serving.tensor_parallel_size,
        host_memory_gb=OPEN_WEIGHT_COMPARISON_HOST_MEMORY_GB_BY_MODEL_KEY[model_key],
        # Azzurra's existing baseline launcher uses its default node-local
        # SLURM_TMPDIR and does not request a separate scratch quota.
        local_storage_gb=None,
        gpu_memory_utilization=VLLM_MODEL_SPECS[model_key].gpu_memory_utilization,
    )


def campaign_descriptor() -> dict[str, Any]:
    return {
        "campaign_design": CAMPAIGN_DESIGN,
        "protocol_variant": PROTOCOL_VARIANT,
        "protocol_ids": dict(PROTOCOL_IDS),
        "num_agents": NUM_AGENTS,
        "initial_correct_support_levels": list(SUPPORT_LEVELS),
        "seeds": list(SEEDS),
        "num_rounds": NUM_ROUNDS,
        "post_consensus_rounds": POST_CONSENSUS_ROUNDS,
        "prompt_version": PROMPT_VERSION,
        "serving_profile": SERVING_PROFILE,
        "sampling_mode": "model_recommended",
        "model_keys": list(FIRST_WAVE_MODEL_KEYS),
        "game_cells_per_model": 40,
        "source_probe_games_per_model": 80,
        "maximum_probe_requests_per_model": 880,
    }
