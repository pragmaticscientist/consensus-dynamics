"""Owner-approved, separately versioned N=20/N=30 individual V2 campaign."""

from __future__ import annotations

import re
from pathlib import Path

from .open_weight_campaign import OPEN_WEIGHT_COMPARISON_SEEDS, OPEN_WEIGHT_COMPARISON_SERVING_PROFILE

CAMPAIGN_FAMILY = "v2_population_scaling_v1"
POPULATIONS = (20, 30)
DESIGNS = {n: f"v2_population_n{n}_90_v1" for n in POPULATIONS}
POPULATION_BY_DESIGN = {design: n for n, design in DESIGNS.items()}
PROTOCOL_IDS = {
    n: f"relative_feedback_stay_switch_individual_objective_v2_n{n}_population_scaling_v1"
    for n in POPULATIONS
}
MODEL_KEYS = ("gemma4-31b", "gpt-6-luna")
SEEDS = OPEN_WEIGHT_COMPARISON_SEEDS
NUM_ROUNDS = 15
SERVING_PROFILE = OPEN_WEIGHT_COMPARISON_SERVING_PROFILE


def support_levels(population: int) -> tuple[int, ...]:
    if population not in POPULATIONS:
        raise ValueError("population scaling supports only the registered N=20 and N=30 designs")
    return tuple(population * fraction // 10 for fraction in range(1, 10))


def validate_tag(tag: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", tag) or "v2" not in tag.split("-"):
        raise ValueError("campaign tag must be 1--64 lowercase letters/digits/hyphens and contain v2")
    return tag


def directory(root: Path, tag: str, model: str, population: int) -> Path:
    validate_tag(tag)
    support_levels(population)
    if model not in MODEL_KEYS:
        raise ValueError("unregistered population-scaling model")
    return root / CAMPAIGN_FAMILY / tag / model / f"n-{population}" / "individual"


def campaign_id(tag: str, model: str, population: int) -> str:
    validate_tag(tag)
    support_levels(population)
    if model not in MODEL_KEYS:
        raise ValueError("unregistered population-scaling model")
    identifier = f"v2-population-n{population}-individual-{tag}-{model}"
    if model == "gemma4-31b":
        identifier += "-sampling-model-recommended-prefix-cache"
    return identifier


def linkage(population: int) -> dict:
    support_levels(population)
    return {"mode": "per-agent response_id", "calls": 14 * (population - 1),
            "initial_calls": population - 1, "linked_calls": 13 * (population - 1)}


def check_prompt_contract(population: int) -> None:
    import hashlib
    from . import experiment

    text = {
        "rules": experiment.rules_for_instruction_variant("individual_goal", prompt_version="v2", population_size=population),
        "initial": experiment.assigned_initial_prompt(0, population - 1, population_size=population),
        "later": experiment.observation_prompt(0, population - 1, population_size=population),
    }
    actual = {key: hashlib.sha256(value.encode()).hexdigest() for key, value in text.items()}
    if actual != PROMPT_SHA256[population]:
        raise ValueError("population-size prompt changed; register a new protocol before launching")


# Frozen owner-approved prompt identities; a text change requires a new protocol.
PROMPT_SHA256 = {20: {'initial': 'e69e147433d1cb9b0d01070d097c191a08315a0bf48d35eb93eee395502b71f7',
      'later': 'fd317476d2d1aedd9e43656eca969b5180227afdcd17587bb444256499301902',
      'rules': '3f4dce2ec9f0e54e43f7c63cb1b008ccc0e7c88e22170ab6668479cf12b3bd14'},
 30: {'initial': '8dc720bd94f84356c2bf0ed00718e4c805f7a30f07a6bb4f70935ca00f41da79',
      'later': '573a4057bcf6b97742cc28456e0111e5592dac2a32fbfa1e2432c729ddb92bda',
      'rules': '313f73b1c26e1b4e6e6902d230553c69c28160e902c2106b37c2a6db9e652f31'}}
