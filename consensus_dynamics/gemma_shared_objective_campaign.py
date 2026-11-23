"""Frozen schedule for Gemma's shared-objective clue online experiment."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .experiment import (
    COLLECTIVE_OBJECTIVE_PROTOCOL_V6,
    INDIVIDUAL_OBJECTIVE_PROTOCOL_V6,
    PROMPT_VERSION_V6,
)
from .open_weight_campaign import (
    OPEN_WEIGHT_COMPARISON_NUM_ROUNDS,
    OPEN_WEIGHT_COMPARISON_POST_CONSENSUS_ROUNDS,
    OPEN_WEIGHT_COMPARISON_REPLICATES,
    OPEN_WEIGHT_COMPARISON_SAMPLING_MODE,
    OPEN_WEIGHT_COMPARISON_SEEDS,
    OPEN_WEIGHT_COMPARISON_SERVING_PROFILE,
    OPEN_WEIGHT_COMPARISON_SUPPORT_LEVELS,
    serving_config_for_model,
    serving_profile_metadata,
)


CAMPAIGN_DESIGN = "gemma4_shared_objective_clue_50_v1"
CAMPAIGN_TAG = "v6-shared-objective-h100-r1"
MODEL_KEY = "gemma4-31b"
MODEL_KEYS = (MODEL_KEY,)
PROMPT_VERSION = PROMPT_VERSION_V6
OBJECTIVES = ("individual", "collective")
PROTOCOL_IDS = {
    "individual": INDIVIDUAL_OBJECTIVE_PROTOCOL_V6,
    "collective": COLLECTIVE_OBJECTIVE_PROTOCOL_V6,
}
SUPPORT_LEVELS = OPEN_WEIGHT_COMPARISON_SUPPORT_LEVELS
SEEDS = OPEN_WEIGHT_COMPARISON_SEEDS
REPLICATES = OPEN_WEIGHT_COMPARISON_REPLICATES
NUM_ROUNDS = OPEN_WEIGHT_COMPARISON_NUM_ROUNDS
POST_CONSENSUS_ROUNDS = OPEN_WEIGHT_COMPARISON_POST_CONSENSUS_ROUNDS
SERVING_PROFILE = OPEN_WEIGHT_COMPARISON_SERVING_PROFILE
SAMPLING_MODE = OPEN_WEIGHT_COMPARISON_SAMPLING_MODE


def descriptor() -> dict[str, Any]:
    """Return the scientific schedule and inherited serving profile."""

    return {
        "campaign_design": CAMPAIGN_DESIGN,
        "model_key": MODEL_KEY,
        "protocol_ids": PROTOCOL_IDS,
        "prompt_version": PROMPT_VERSION,
        "objectives": list(OBJECTIVES),
        "population_size": 10,
        "informed_source": "fixed correct source; excluded from Gemma-only score",
        "support_levels": list(SUPPORT_LEVELS),
        "replicate_seeds": list(SEEDS),
        "seed_source": "OPEN_WEIGHT_COMPARISON_SEEDS",
        "num_rounds": NUM_ROUNDS,
        "post_consensus_rounds": POST_CONSENSUS_ROUNDS,
        "serving_profile": serving_profile_metadata(MODEL_KEY),
        "serving_config": asdict(serving_config_for_model(MODEL_KEY)),
        "sampling_mode": SAMPLING_MODE,
        "baseline_analysis": (
            "results/open-weight-v2-comparison-50-luna-nvidia-extension-analysis-v2"
        ),
    }
