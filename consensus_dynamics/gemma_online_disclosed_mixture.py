"""Frozen schedule for Gemma agents informed about scripted roles."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from .open_weight_campaign import (
    OPEN_WEIGHT_COMPARISON_SEEDS,
    serving_config_for_model,
    serving_profile_metadata,
)

CAMPAIGN_DESIGN = "gemma4_online_policy_mixture_disclosed_v1"
PROTOCOL_VARIANT = CAMPAIGN_DESIGN
MODEL_KEY = "gemma4-31b"
SERVING_PROFILE = "gemma_online_mixture_h100_serial_v1"
DEFAULT_TAG = "v1-informed-h100-r1"
SUPPORTS = (1, 2, 3, 4, 5)
SEEDS = OPEN_WEIGHT_COMPARISON_SEEDS[:5]
NUM_ROUNDS = 15
SHARD_COUNT = 2
CONDITIONS = ("random", "majority")
OBJECTIVES = ("individual", "collective")
PROTOCOL_IDS = {
    condition: {
        objective: (
            f"relative_feedback_stay_switch_{objective}_objective_v2_"
            f"gemma_policy_mixture_disclosed_{condition}_v1"
        )
        for objective in OBJECTIVES
    }
    for condition in CONDITIONS
}


@dataclass(frozen=True, order=True)
class RoleCondition:
    role: str
    k: int

    @property
    def n_gemma(self) -> int:
        return 9 - self.k

    @property
    def k_r(self) -> int:
        return self.k if self.role == "random" else 0

    @property
    def k_m(self) -> int:
        return self.k if self.role == "majority" else 0


def role_conditions() -> tuple[RoleCondition, ...]:
    return tuple(
        RoleCondition(role, k)
        for role in CONDITIONS
        for k in range(1, 9)
    )


def condition_shards() -> tuple[tuple[RoleCondition, ...], ...]:
    """Balance registered cells by expected Gemma decisions; keep cells intact."""
    shards: list[list[RoleCondition]] = [[], []]
    loads = [0, 0]
    for cell in sorted(role_conditions(), key=lambda c: (-c.n_gemma, c.role, c.k)):
        shard = min(range(SHARD_COUNT), key=lambda i: (loads[i], len(shards[i]), i))
        shards[shard].append(cell)
        loads[shard] += cell.n_gemma
    return tuple(tuple(sorted(shard)) for shard in shards)


@dataclass(frozen=True)
class Task:
    objective: str
    role: str
    k: int
    initial_correct_support: int
    replicate: int
    seed: int

    @property
    def task_id(self) -> str:
        return (
            f"{self.objective}/{self.role}/k-{self.k:02d}/"
            f"support-{self.initial_correct_support:02d}/rep-{self.replicate:02d}"
        )

    @property
    def n_gemma(self) -> int:
        return 9 - self.k

    @property
    def k_r(self) -> int:
        return self.k if self.role == "random" else 0

    @property
    def k_m(self) -> int:
        return self.k if self.role == "majority" else 0


def tasks(objectives: tuple[str, ...], shard_index: int) -> tuple[Task, ...]:
    if shard_index not in range(SHARD_COUNT):
        raise ValueError("shard index must be 0 or 1")
    if not objectives or len(set(objectives)) != len(objectives) or any(
        objective not in OBJECTIVES for objective in objectives
    ):
        raise ValueError("objectives must select individual and/or collective without duplicates")
    return tuple(
        Task(objective, cell.role, cell.k, support, replicate, seed)
        for objective in objectives
        for cell in condition_shards()[shard_index]
        for support in SUPPORTS
        for replicate, seed in enumerate(SEEDS, 1)
    )


def serving_config():
    return replace(
        serving_config_for_model(MODEL_KEY),
        profile_id=SERVING_PROFILE,
        parallel_games=1,
    )


def serving_metadata() -> dict[str, Any]:
    metadata = serving_profile_metadata(MODEL_KEY)
    metadata.update(asdict(serving_config()))
    return metadata


def descriptor() -> dict[str, Any]:
    return {
        "campaign_design": CAMPAIGN_DESIGN,
        "model_key": MODEL_KEY,
        "protocol_ids": PROTOCOL_IDS,
        "prompt_version": "v2",
        "prompt_information_treatment": "exact_scripted_role_count_and_rule_v1",
        "population_size": 10,
        "support_levels": list(SUPPORTS),
        "replicate_seeds": list(SEEDS),
        "seed_source": "OPEN_WEIGHT_COMPARISON_SEEDS[:5]",
        "num_rounds": NUM_ROUNDS,
        "post_consensus_rounds": None,
        "serving_profile": serving_metadata(),
        "shard_count": SHARD_COUNT,
        "role_conditions": [asdict(cell) for cell in role_conditions()],
        "shards": [[asdict(cell) for cell in shard] for shard in condition_shards()],
    }
