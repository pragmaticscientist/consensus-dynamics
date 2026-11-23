"""Separate, owner-approved V2 correct-majority baseline schedule."""

from __future__ import annotations

import re
from pathlib import Path

from .open_weight_campaign import (
    OPEN_WEIGHT_COMPARISON_NUM_ROUNDS,
    OPEN_WEIGHT_COMPARISON_POST_CONSENSUS_ROUNDS,
    OPEN_WEIGHT_COMPARISON_PROTOCOL_VARIANT,
    OPEN_WEIGHT_COMPARISON_SEEDS,
    OPEN_WEIGHT_COMPARISON_SERVING_PROFILE,
)

CAMPAIGN_DESIGN = "v2_correct_majority_40_v1"
CAMPAIGN_FAMILY = "v2-correct-majority-40-v1"
SUPPORT_LEVELS = (6, 7, 8, 9)
SEEDS = OPEN_WEIGHT_COMPARISON_SEEDS
REPLICATES = len(SEEDS)
NUM_ROUNDS = OPEN_WEIGHT_COMPARISON_NUM_ROUNDS
POST_CONSENSUS_ROUNDS = OPEN_WEIGHT_COMPARISON_POST_CONSENSUS_ROUNDS
PROTOCOL_VARIANT = OPEN_WEIGHT_COMPARISON_PROTOCOL_VARIANT
SERVING_PROFILE = OPEN_WEIGHT_COMPARISON_SERVING_PROFILE
OPEN_WEIGHT_MODEL_KEYS = ("gemma4-31b",)
LUNA_MODEL = "gpt-6-luna"
MODEL_KEYS = (*OPEN_WEIGHT_MODEL_KEYS, LUNA_MODEL)
OBJECTIVES = ("individual", "collective")
GAMES_PER_OBJECTIVE = len(SUPPORT_LEVELS) * REPLICATES


def validate_tag(tag: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", tag) or "v2" not in tag.split("-"):
        raise ValueError("campaign tag must be 1--64 lowercase letters/digits/hyphens and include v2")
    return tag


def campaign_directory(root: Path, tag: str, model: str, objective: str) -> Path:
    validate_tag(tag)
    if model not in MODEL_KEYS or objective not in OBJECTIVES:
        raise ValueError("unregistered correct-majority model or objective")
    return root / CAMPAIGN_FAMILY / tag / model / objective


def campaign_id(tag: str, model: str, objective: str) -> str:
    validate_tag(tag)
    if model not in MODEL_KEYS or objective not in OBJECTIVES:
        raise ValueError("unregistered correct-majority model or objective")
    identifier = f"v2-correct-majority-{objective}-{tag}-{model}"
    if model in OPEN_WEIGHT_MODEL_KEYS:
        identifier += "-sampling-model-recommended-prefix-cache"
    return identifier
