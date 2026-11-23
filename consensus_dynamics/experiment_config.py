"""Small immutable descriptions of scientific and operational settings.

These containers intentionally have no execution behavior.  In particular,
changing :class:`ServingConfig` cannot alter an experiment's protocol, prompt,
schedule, sampling, or interpretation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ExperimentSpec:
    """Scientific identity and schedule of one registered campaign."""

    model: str
    objective: str
    protocol: str
    prompt_version: str
    initialization: str
    initial_conditions: tuple[int, ...]
    seeds: tuple[int, ...]
    treatment: str | None
    sampling_mode: str
    campaign_id: str
    provenance: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class ServingConfig:
    """Operational inference choices, independent of scientific identity."""

    mode: str
    parallel_games: int
    capture_activations: bool
    capture_profile: str | None = None
    profile_id: str | None = None
    dtype: str | None = None
    max_num_seqs: int | None = None
    prefix_cache_mode: str | None = None
    gpu_type: str | None = None
    gpu_count: int | None = None
    tensor_parallel_size: int | None = None
    sampling_mode: str | None = None
    thinking_token_budget: int | None = None
    reasoning_history_mode: str | None = None
    execution_profile: str | None = None
    cuda_module: str | None = None
    vllm_version: str | None = None
