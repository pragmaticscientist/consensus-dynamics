"""Scientific schedule and serial serving profile for live Gemma mixtures."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from .open_weight_campaign import (
    OPEN_WEIGHT_COMPARISON_SEEDS,
    serving_config_for_model,
    serving_profile_metadata,
)

CAMPAIGN_DESIGN = "gemma4_online_policy_mixture_v1"
PROTOCOL_VARIANT = CAMPAIGN_DESIGN
MODEL_KEY = "gemma4-31b"
SERVING_PROFILE = "gemma_online_mixture_h100_serial_v1"
DEFAULT_TAG = "v1-h100-r1"
SUPPORTS = (1, 2, 3, 4, 5)
SEEDS = OPEN_WEIGHT_COMPARISON_SEEDS[:5]
NUM_ROUNDS = 15
SHARD_COUNT = 2
PROTOCOL_IDS = {
    objective: f"relative_feedback_stay_switch_{objective}_objective_v2_gemma_policy_mixture_v1"
    for objective in ("individual", "collective")
}


@dataclass(frozen=True, order=True)
class Composition:
    k_r: int
    k_m: int

    @property
    def n_gemma(self) -> int:
        return 9 - self.k_r - self.k_m


def compositions() -> tuple[Composition, ...]:
    return tuple(Composition(k_r, k_m) for k_r in range(9) for k_m in range(9 - k_r))


def composition_shards() -> tuple[tuple[Composition, ...], ...]:
    """Balance model requests while keeping a composition's games together."""
    shards: list[list[Composition]] = [[], []]
    loads = [0, 0]
    for cell in sorted(compositions(), key=lambda c: (-c.n_gemma, c.k_r, c.k_m)):
        index = min(range(SHARD_COUNT), key=lambda i: (loads[i], len(shards[i]), i))
        shards[index].append(cell)
        loads[index] += cell.n_gemma
    return tuple(tuple(sorted(shard)) for shard in shards)


@dataclass(frozen=True)
class Task:
    objective: str
    k_r: int
    k_m: int
    initial_correct_support: int
    replicate: int
    seed: int

    @property
    def task_id(self) -> str:
        return (
            f"{self.objective}/kr-{self.k_r:02d}-km-{self.k_m:02d}/"
            f"support-{self.initial_correct_support:02d}/rep-{self.replicate:02d}"
        )

    @property
    def n_gemma(self) -> int:
        return 9 - self.k_r - self.k_m


def tasks(objectives: tuple[str, ...], shard_index: int) -> tuple[Task, ...]:
    if shard_index not in range(SHARD_COUNT):
        raise ValueError("shard index must be 0 or 1")
    if not objectives or len(set(objectives)) != len(objectives) or any(
        objective not in PROTOCOL_IDS for objective in objectives
    ):
        raise ValueError("objectives must select individual and/or collective without duplicates")
    return tuple(
        Task(objective, cell.k_r, cell.k_m, support, replicate, seed)
        for objective in objectives
        for cell in composition_shards()[shard_index]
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
        "population_size": 10,
        "support_levels": list(SUPPORTS),
        "replicate_seeds": list(SEEDS),
        "seed_source": "OPEN_WEIGHT_COMPARISON_SEEDS[:5]",
        "num_rounds": NUM_ROUNDS,
        "post_consensus_rounds": None,
        "serving_profile": serving_metadata(),
        "shard_count": SHARD_COUNT,
        "compositions": [asdict(cell) for cell in compositions()],
        "shards": [[asdict(cell) for cell in shard] for shard in composition_shards()],
    }
