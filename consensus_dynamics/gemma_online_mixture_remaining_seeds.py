"""Disjoint baseline-seed 6--10 extension of the frozen live Gemma mixture."""

from __future__ import annotations

from typing import Any, Mapping

from . import gemma_online_mixture as original
from .open_weight_campaign import OPEN_WEIGHT_COMPARISON_SEEDS

CAMPAIGN_DESIGN = "gemma4_online_policy_mixture_seeds6to10_v1"
DEFAULT_TAG = "seeds6to10-h100-r1"
SEEDS = OPEN_WEIGHT_COMPARISON_SEEDS[5:10]
REPLICATE_INDICES = (6, 7, 8, 9, 10)
MODEL_KEY = original.MODEL_KEY
PROTOCOL_VARIANT = original.PROTOCOL_VARIANT
PROTOCOL_IDS = original.PROTOCOL_IDS
SERVING_PROFILE = original.SERVING_PROFILE
SUPPORTS = original.SUPPORTS
NUM_ROUNDS = original.NUM_ROUNDS
SHARD_COUNT = original.SHARD_COUNT
Task = original.Task
compositions = original.compositions
composition_shards = original.composition_shards
serving_config = original.serving_config
serving_metadata = original.serving_metadata


def tasks(objectives: tuple[str, ...], shard_index: int) -> tuple[Task, ...]:
    # Reuse the original argument validation and composition/support ordering.
    return tuple(
        Task(task.objective, task.k_r, task.k_m, task.initial_correct_support,
             task.replicate + 5, SEEDS[task.replicate - 1])
        for task in original.tasks(objectives, shard_index)
    )


def descriptor() -> dict[str, Any]:
    return {
        **original.descriptor(),
        "campaign_design": CAMPAIGN_DESIGN,
        "parent_campaign_design": original.CAMPAIGN_DESIGN,
        "replicate_seeds": list(SEEDS),
        "replicate_indices": list(REPLICATE_INDICES),
        "seed_source": "OPEN_WEIGHT_COMPARISON_SEEDS[5:10]",
    }


def seed_is_registered(seed: int, execution_metadata: Mapping[str, Any] | None) -> bool:
    """Keep the original seed whitelist; admit the extension only with its identity."""
    metadata = execution_metadata or {}
    if not isinstance(metadata, Mapping):
        return False
    spec = metadata.get("experiment_spec", {})
    if not isinstance(spec, Mapping) or spec.get("treatment") != CAMPAIGN_DESIGN:
        return seed in original.SEEDS
    task = metadata.get("mixture_task", {})
    if not isinstance(task, Mapping) or seed not in SEEDS:
        return False
    objective = task.get("objective")
    return (
        task.get("seed") == seed
        and task.get("replicate") == REPLICATE_INDICES[SEEDS.index(seed)]
        and spec.get("objective") == objective
        and isinstance(objective, str)
        and objective in PROTOCOL_IDS
        and spec.get("protocol") == PROTOCOL_IDS[objective]
        and spec.get("prompt_version") == "v2"
        and spec.get("sampling_mode") == "model_recommended"
        and spec.get("seeds") in (SEEDS, list(SEEDS))
        and spec.get("initial_conditions") in (SUPPORTS, list(SUPPORTS))
        and isinstance(spec.get("campaign_id"), str)
        and spec["campaign_id"].startswith(f"{CAMPAIGN_DESIGN}-")
        and metadata.get("campaign_id") == spec["campaign_id"]
    )
