#!/usr/bin/env python3
"""Run the active assigned-state support grid against one local vLLM model."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence, TypeVar
from urllib.error import URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import urlopen


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from consensus_dynamics.core import ExperimentError, NUM_AGENTS  # noqa: E402
from consensus_dynamics.activation_artifacts import (  # noqa: E402
    DEFAULT_CAPTURE_PROFILE,
    LEGACY_CAPTURE_PROFILE,
    ActivationArtifactError,
    ActivationManifestWriter,
    ActivationValidationError,
    build_capture_profile,
    make_activation_reference,
    sha256_file,
    validate_activation_bundle,
)
from consensus_dynamics.experiment import (  # noqa: E402
    DEFAULT_PROMPT_VERSION,
    INFORMATION_VARIANT_BASELINE,
    INITIALIZATION_EXACT_CORRECT_SUPPORT,
    INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
    INSTRUCTION_VARIANTS,
    LEGACY_PROMPT_VERSION,
    PROMPT_VERSION_V2,
    PROMPT_VERSION_V2_SUBSAMPLE,
    PROMPT_VERSION_V3,
    PROMPT_VERSION_V4,
    PROMPT_VERSION_V5,
    PROMPT_VERSIONS as PROTOCOL_PROMPT_VERSIONS,
    protocol_for_variants,
    run_stay_switch_experiment,
)
from consensus_dynamics import pnas_individual_v7 as pnas_v7  # noqa: E402
from consensus_dynamics import pnas_individual_v10 as pnas_v10  # noqa: E402
from consensus_dynamics.prompt_ablations import (  # noqa: E402
    SUPPORTED_ROBUSTNESS_CONDITIONS,
)
from consensus_dynamics.storage import (  # noqa: E402
    FILESYSTEM_COMPONENT_MAX_BYTES,
    bounded_filesystem_label,
    component_fits,
    temporary_sibling,
)
from consensus_dynamics.experiment_config import (  # noqa: E402
    ExperimentSpec,
    ServingConfig,
)
from consensus_dynamics.open_weight_campaign import (  # noqa: E402
    OPEN_WEIGHT_COMPARISON_ACTIVATION_CAPTURE_PROFILE,
    OPEN_WEIGHT_COMPARISON_CAMPAIGN_DESIGN,
    OPEN_WEIGHT_COMPARISON_CAMPAIGN_TAG,
    OPEN_WEIGHT_COMPARISON_EXECUTION_MODE,
    OPEN_WEIGHT_COMPARISON_MAX_MODEL_LEN_BY_MODEL_KEY,
    OPEN_WEIGHT_COMPARISON_MAX_NUM_SEQS,
    OPEN_WEIGHT_COMPARISON_MAX_PARALLEL_GAMES,
    OPEN_WEIGHT_COMPARISON_NUM_ROUNDS,
    OPEN_WEIGHT_COMPARISON_POST_CONSENSUS_ROUNDS,
    OPEN_WEIGHT_COMPARISON_REPLICATES,
    OPEN_WEIGHT_COMPARISON_SAMPLING_MODE,
    OPEN_WEIGHT_COMPARISON_SEEDS,
    OPEN_WEIGHT_COMPARISON_SERVING_PROFILE,
    OPEN_WEIGHT_COMPARISON_SUPPORT_LEVELS,
    OPEN_WEIGHT_COMPARISON_PROTOCOL_VARIANT,
    OPEN_WEIGHT_COMPARISON_PREFIX_CACHE_MODE,
    OPEN_WEIGHT_V3_COMPARISON_CAMPAIGN_DESIGN,
    OPEN_WEIGHT_V3_COMPARISON_MODEL_KEYS,
    OPEN_WEIGHT_V4_COMPARISON_CAMPAIGN_DESIGN,
    OPEN_WEIGHT_V4_COMPARISON_MODEL_KEYS,
    OPEN_WEIGHT_V5_COMPARISON_CAMPAIGN_DESIGN,
    OPEN_WEIGHT_V5_COMPARISON_MODEL_KEYS,
    OPEN_WEIGHT_V2_ABLATION_CAMPAIGN_DESIGN,
    OPEN_WEIGHT_V2_ABLATION_MODEL_KEYS,
    NEMOTRON_FORCE_NONEMPTY_CONTENT_EXECUTION_PROFILE,
    NEMOTRON_SUPER_STRUCTURED_OUTPUT_EXECUTION_PROFILE,
    NEMOTRON_SUPER_STRUCTURED_OUTPUT_MODEL_KEYS,
    NEMOTRON_TEXT_BOUNDARY_COMPAT_EXECUTION_PROFILE,
    NEMOTRON_TEXT_BOUNDARY_COMPAT_MODEL_KEYS,
    NEMOTRON_THINKING_COMPAT_EXECUTION_PROFILE,
    NEMOTRON_THINKING_COMPAT_MODEL_KEYS,
    NEMOTRON_THINKING_EOS_GUARD_EXECUTION_PROFILE,
    NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE,
    NVIDIA_EXTENSION_MODEL_KEYS,
    serving_config_for_model,
    serving_profile_metadata,
)
from consensus_dynamics.gemma_shared_objective_campaign import (  # noqa: E402
    CAMPAIGN_DESIGN as CAMPAIGN_DESIGN_GEMMA_SHARED_OBJECTIVE_V6,
    MODEL_KEYS as GEMMA_SHARED_OBJECTIVE_V6_MODEL_KEYS,
    PROMPT_VERSION as GEMMA_SHARED_OBJECTIVE_V6_PROMPT_VERSION,
)
from consensus_dynamics.v2_correct_majority_campaign import (  # noqa: E402
    CAMPAIGN_DESIGN as CAMPAIGN_DESIGN_V2_CORRECT_MAJORITY,
    OPEN_WEIGHT_MODEL_KEYS as V2_CORRECT_MAJORITY_MODEL_KEYS,
    SUPPORT_LEVELS as V2_CORRECT_MAJORITY_SUPPORT_LEVELS,
)
from consensus_dynamics.open_weight_sampling import (  # noqa: E402
    DEFAULT_SAMPLING_MODE,
    SAMPLING_MODE_MODEL_RECOMMENDED,
    SAMPLING_MODE_UNIFORM,
    SAMPLING_MODES,
    metadata_matches_sampling,
    resolve_sampling,
    sampling_metadata,
)
from consensus_dynamics.validation import (  # noqa: E402
    ValidationError,
    load_artifact,
    validate_artifact,
)
from consensus_dynamics.vllm import (  # noqa: E402
    VLLMStaySwitchClient,
    request_seed_for_round,
)
from consensus_dynamics.memory_treatments import (
    MEMORY_TREATMENTS,
    MEMORY_TREATMENT_CAMPAIGN_FAMILY,
)
from consensus_dynamics import v2_population_scaling as population_scaling
from consensus_dynamics.eleven_agent_campaign import (
    CAMPAIGN_DESIGN as CAMPAIGN_DESIGN_ELEVEN_AGENT_TIE_OBSERVATION,
    NUM_AGENTS as ELEVEN_AGENT_NUM_AGENTS,
    OPEN_WEIGHT_MODEL_KEYS as ELEVEN_AGENT_OPEN_WEIGHT_MODEL_KEYS,
    POST_CONSENSUS_ROUNDS as ELEVEN_AGENT_POST_CONSENSUS_ROUNDS,
    PROTOCOL_VARIANT as ELEVEN_AGENT_PROTOCOL_VARIANT,
    SEEDS as ELEVEN_AGENT_SEEDS,
    SUPPORT_LEVELS as ELEVEN_AGENT_SUPPORT_LEVELS,
    NUM_ROUNDS as ELEVEN_AGENT_NUM_ROUNDS,
)
from consensus_dynamics.vllm_model_registry import (  # noqa: E402
    ACTIVATION_LAYER_PATH_BY_KEY,
    ACTIVATION_MODEL_ARCHITECTURE_BY_KEY,
    ACTIVATION_MODEL_RUNNER_BY_KEY,
    ACTIVATION_MODEL_SHAPE_BY_KEY,
    ACTIVATION_TENSOR_PARALLEL_SIZE_BY_KEY,
    DYNAMIC_REASONING_HISTORY_TEMPLATE_HASH_MODEL_KEYS,
    INSTRUCTION_TRANSPORT_BY_MODEL_KEY as REGISTRY_INSTRUCTION_TRANSPORT_BY_MODEL_KEY,
    INSTRUCTION_TRANSPORT_SYSTEM_MESSAGE,
    MAX_OUTPUT_TOKENS_BY_MODEL_KEY,
    MODEL_BY_KEY as REGISTRY_MODEL_BY_KEY,
    MODEL_KEYS as REGISTRY_MODEL_KEYS,
    REASONING_HISTORY_MODE_BY_MODEL_KEY as REGISTRY_REASONING_HISTORY_MODE_BY_MODEL_KEY,
    REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256_BY_MODEL_KEY,
    VLLM_MODEL_SPECS,
)
from consensus_dynamics.vllm_activation import (  # noqa: E402
    ACTIVATION_CAPTURE_FORMAT,
    ACTIVATION_DECISION_POINT,
    ACTIVATION_TOKEN_ALIGNMENT,
    PROMPT_END_DECISION_POINT,
    PROMPT_END_TOKEN_ALIGNMENT,
    activation_capture_reference,
    build_activation_request_id,
    validate_activation_capture,
    worker_protocol_for_profile,
)
from consensus_dynamics.vllm_prefix_cache import (  # noqa: E402
    DEFAULT_PREFIX_CACHE_MODE,
    PREFIX_CACHE_CAMPAIGN_MARKER,
    PREFIX_CACHE_MODE_ENABLED,
    PREFIX_CACHE_MODES,
    prefix_cache_metadata,
)
from consensus_dynamics.vllm_retry import (  # noqa: E402
    DEFAULT_REQUEST_RETRY_PROFILE,
    REQUEST_RETRY_CAMPAIGN_MARKER,
    REQUEST_RETRY_PROFILE_FAILURE_AWARE_6,
    REQUEST_RETRY_PROFILE_NONE,
    REQUEST_RETRY_PROFILES,
    request_retry_metadata,
    request_retry_policy,
)
from scripts.experiments.main.run_stay_switch_initial_support_grid import (  # noqa: E402
    REPLICATE_SEEDS,
)
from scripts.experiments.other.run_stay_switch_instruction_variant_support_grid import (  # noqa: E402
    WRONG_MAJORITY_HELDOUT_SEEDS,
    WRONG_MAJORITY_8_2_SEEDS,
    WRONG_MAJORITY_8_2_INITIAL_CORRECT_SUPPORT,
    WRONG_MAJORITY_INITIAL_CORRECT_SUPPORT,
)


PROMPT_VERSIONS = tuple(
    version
    for version in PROTOCOL_PROMPT_VERSIONS
    if version != PROMPT_VERSION_V2_SUBSAMPLE
)
NUM_ROUNDS = 15
POST_CONSENSUS_ROUNDS = 0
DEFAULT_MAX_PARALLEL_GAMES = 1
DEFAULT_VLLM_MAX_NUM_SEQS = 10
INSTRUCTION_TRANSPORT = INSTRUCTION_TRANSPORT_SYSTEM_MESSAGE
INSTRUCTION_TRANSPORT_BY_MODEL_KEY = REGISTRY_INSTRUCTION_TRANSPORT_BY_MODEL_KEY
MODEL_BY_KEY = REGISTRY_MODEL_BY_KEY
MODEL_KEYS = REGISTRY_MODEL_KEYS
REASONING_HISTORY_MODE_BY_MODEL_KEY = REGISTRY_REASONING_HISTORY_MODE_BY_MODEL_KEY
EXECUTION_PROFILE_STANDARD = "standard"
EXECUTION_PROFILE_GPT_OSS_THINKING_BUDGET_2048_V1 = (
    "gpt_oss_thinking_budget_2048_v1"
)
EXECUTION_PROFILE_QWEN_THINKING_HISTORY_2048_V1 = (
    "qwen_thinking_history_2048_v1"
)
EXECUTION_PROFILE_QWEN_THINKING_HISTORY_EOS_GUARD_2048_V1 = (
    "qwen_thinking_history_eos_guard_2048_v1"
)
EXECUTION_PROFILE_QWEN38_THINKING_HISTORY_EOS_GUARD_2048_V1 = (
    "qwen38_thinking_history_eos_guard_2048_v1"
)
EXECUTION_PROFILE_QWEN36_27B_COMPAT_2048_V1 = (
    "qwen36_27b_thinking_history_compat_2048_v1"
)
EXECUTION_PROFILE_NEMOTRON_FORCE_NONEMPTY_CONTENT_2048_V1 = (
    NEMOTRON_FORCE_NONEMPTY_CONTENT_EXECUTION_PROFILE
)
EXECUTION_PROFILE_NEMOTRON_TEXT_BOUNDARY_COMPAT_2048_V1 = (
    NEMOTRON_TEXT_BOUNDARY_COMPAT_EXECUTION_PROFILE
)
EXECUTION_PROFILE_NEMOTRON_SUPER_STRUCTURED_OUTPUT_2048_V1 = (
    NEMOTRON_SUPER_STRUCTURED_OUTPUT_EXECUTION_PROFILE
)
EXECUTION_PROFILE_NEMOTRON_FORCE_CONTENT_PROFILES = frozenset(
    {
        EXECUTION_PROFILE_NEMOTRON_FORCE_NONEMPTY_CONTENT_2048_V1,
        EXECUTION_PROFILE_NEMOTRON_TEXT_BOUNDARY_COMPAT_2048_V1,
        EXECUTION_PROFILE_NEMOTRON_SUPER_STRUCTURED_OUTPUT_2048_V1,
    NEMOTRON_THINKING_COMPAT_EXECUTION_PROFILE,
    NEMOTRON_THINKING_EOS_GUARD_EXECUTION_PROFILE,
    NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE,
    }
)
EXECUTION_PROFILES = (
    EXECUTION_PROFILE_STANDARD,
    EXECUTION_PROFILE_GPT_OSS_THINKING_BUDGET_2048_V1,
    EXECUTION_PROFILE_QWEN_THINKING_HISTORY_2048_V1,
    EXECUTION_PROFILE_QWEN_THINKING_HISTORY_EOS_GUARD_2048_V1,
    EXECUTION_PROFILE_QWEN38_THINKING_HISTORY_EOS_GUARD_2048_V1,
    EXECUTION_PROFILE_QWEN36_27B_COMPAT_2048_V1,
    EXECUTION_PROFILE_NEMOTRON_FORCE_NONEMPTY_CONTENT_2048_V1,
    EXECUTION_PROFILE_NEMOTRON_TEXT_BOUNDARY_COMPAT_2048_V1,
    EXECUTION_PROFILE_NEMOTRON_SUPER_STRUCTURED_OUTPUT_2048_V1,
    NEMOTRON_THINKING_COMPAT_EXECUTION_PROFILE,
    NEMOTRON_THINKING_EOS_GUARD_EXECUTION_PROFILE,
    NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE,
)
QWEN_EOS_GUARD_MODEL_KEYS = frozenset(
    {"qwen3.5-4b", "qwen3.6-27b", "qwen3.6-35b-a3b"}
)
ACTIVATION_CAPTURE_PROFILE_NONE = "none"
ACTIVATION_CAPTURE_PROFILES = (
    ACTIVATION_CAPTURE_PROFILE_NONE,
    LEGACY_CAPTURE_PROFILE,
    DEFAULT_CAPTURE_PROFILE,
)
ACTIVATION_MANIFEST_FILENAME_MAX_BYTES = FILESYSTEM_COMPONENT_MAX_BYTES
ACTIVATION_WORKER_CLASS = (
    "consensus_dynamics.vllm_activation_worker.ActivationCaptureWorker"
)
GPT_OSS_REASONING_CONFIG = {
    "reasoning_start_str": "<|channel|>analysis<|message|>",
    "reasoning_end_str": (
        "<|end|><|start|>assistant<|channel|>final<|message|>"
    ),
}
QWEN_REASONING_CONFIG = {
    "reasoning_start_str": "<think>",
    "reasoning_end_str": "</think>",
}
CAMPAIGN_DESIGN_SUPPORT_GRID = "support_grid"
CAMPAIGN_DESIGN_WRONG_MAJORITY_6_4 = "wrong_majority_6_4"
CAMPAIGN_DESIGN_WRONG_MAJORITY_7_3 = "wrong_majority_7_3"
CAMPAIGN_DESIGN_WRONG_MAJORITY_8_2 = "wrong_majority_8_2"
CAMPAIGN_DESIGN_WRONG_MAJORITY_9_1 = "wrong_majority_9_1"
CAMPAIGN_DESIGN_WRONG_MAJORITY_SWEEP = "wrong_majority_sweep"
CAMPAIGN_DESIGN_OPEN_WEIGHT_COMPARISON_50_V1 = OPEN_WEIGHT_COMPARISON_CAMPAIGN_DESIGN
CAMPAIGN_DESIGN_OPEN_WEIGHT_V3_COMPARISON_50_V1 = OPEN_WEIGHT_V3_COMPARISON_CAMPAIGN_DESIGN
CAMPAIGN_DESIGN_OPEN_WEIGHT_V4_COMPARISON_50_V1 = OPEN_WEIGHT_V4_COMPARISON_CAMPAIGN_DESIGN
CAMPAIGN_DESIGN_OPEN_WEIGHT_V5_COMPARISON_50_V1 = OPEN_WEIGHT_V5_COMPARISON_CAMPAIGN_DESIGN
CAMPAIGN_DESIGN_OPEN_WEIGHT_V2_ABLATION_50_V1 = OPEN_WEIGHT_V2_ABLATION_CAMPAIGN_DESIGN
CAMPAIGN_DESIGN_PNAS_V7_BASELINE_WRONG_MAJORITY = pnas_v7.BASELINE_DESIGN
CAMPAIGN_DESIGN_PNAS_V7_BASELINE_REMAINING = pnas_v7.REMAINING_BASELINE_DESIGN
PNAS_V7_BASELINE_DESIGN_ORDER = (
    CAMPAIGN_DESIGN_PNAS_V7_BASELINE_WRONG_MAJORITY,
    CAMPAIGN_DESIGN_PNAS_V7_BASELINE_REMAINING,
)
PNAS_V7_BASELINE_DESIGNS = frozenset(PNAS_V7_BASELINE_DESIGN_ORDER)
PNAS_V10_BASELINE_DESIGN_ORDER = (*pnas_v10.DESIGNS, pnas_v10.CLUE_DESIGN, pnas_v10.RISK_MAJORITY_DESIGN)
PNAS_V10_BASELINE_DESIGNS = frozenset(PNAS_V10_BASELINE_DESIGN_ORDER)
LEGACY_MISSING_PROMPT_VERSION_FALLBACK = LEGACY_PROMPT_VERSION
FROZEN_OPEN_WEIGHT_COMPARISON_DESIGNS = frozenset(
    {
        CAMPAIGN_DESIGN_OPEN_WEIGHT_COMPARISON_50_V1,
        CAMPAIGN_DESIGN_OPEN_WEIGHT_V3_COMPARISON_50_V1,
        CAMPAIGN_DESIGN_OPEN_WEIGHT_V4_COMPARISON_50_V1,
        CAMPAIGN_DESIGN_OPEN_WEIGHT_V5_COMPARISON_50_V1,
    }
)
FIXED_HORIZON_50_GAME_DESIGNS = FROZEN_OPEN_WEIGHT_COMPARISON_DESIGNS | {
    CAMPAIGN_DESIGN_OPEN_WEIGHT_V2_ABLATION_50_V1,
    CAMPAIGN_DESIGN_GEMMA_SHARED_OBJECTIVE_V6,
    CAMPAIGN_DESIGN_ELEVEN_AGENT_TIE_OBSERVATION,
    CAMPAIGN_DESIGN_PNAS_V7_BASELINE_REMAINING,
    pnas_v10.REMAINING_BASELINE_DESIGN,
}
FIXED_HORIZON_DESIGNS = FIXED_HORIZON_50_GAME_DESIGNS | set(population_scaling.POPULATION_BY_DESIGN) | {
    CAMPAIGN_DESIGN_V2_CORRECT_MAJORITY,
} | PNAS_V7_BASELINE_DESIGNS | PNAS_V10_BASELINE_DESIGNS
SERVING_PROFILE_OPEN_WEIGHT_COMPARISON_V1 = OPEN_WEIGHT_COMPARISON_SERVING_PROFILE
FOUR_CONDITION_SCHEDULE_FULL_V1 = "full-v1"
FOUR_CONDITION_SCHEDULE_WRONG_MAJORITY_3_V1 = "wrong-majority-3-v1"
FOUR_CONDITION_SCHEDULES = (
    FOUR_CONDITION_SCHEDULE_FULL_V1,
    FOUR_CONDITION_SCHEDULE_WRONG_MAJORITY_3_V1,
)
CAMPAIGN_DESIGNS = (
    CAMPAIGN_DESIGN_SUPPORT_GRID,
    CAMPAIGN_DESIGN_WRONG_MAJORITY_6_4,
    CAMPAIGN_DESIGN_WRONG_MAJORITY_7_3,
    CAMPAIGN_DESIGN_WRONG_MAJORITY_8_2,
    CAMPAIGN_DESIGN_WRONG_MAJORITY_9_1,
    CAMPAIGN_DESIGN_WRONG_MAJORITY_SWEEP,
    CAMPAIGN_DESIGN_OPEN_WEIGHT_COMPARISON_50_V1,
    CAMPAIGN_DESIGN_OPEN_WEIGHT_V3_COMPARISON_50_V1,
    CAMPAIGN_DESIGN_OPEN_WEIGHT_V4_COMPARISON_50_V1,
    CAMPAIGN_DESIGN_OPEN_WEIGHT_V5_COMPARISON_50_V1,
    CAMPAIGN_DESIGN_OPEN_WEIGHT_V2_ABLATION_50_V1,
    CAMPAIGN_DESIGN_GEMMA_SHARED_OBJECTIVE_V6,
    CAMPAIGN_DESIGN_ELEVEN_AGENT_TIE_OBSERVATION,
    CAMPAIGN_DESIGN_V2_CORRECT_MAJORITY,
    *PNAS_V7_BASELINE_DESIGN_ORDER,
    *PNAS_V10_BASELINE_DESIGN_ORDER,
    *population_scaling.POPULATION_BY_DESIGN,
)
TEN_RUN_WRONG_MAJORITY_DESIGNS = frozenset(
    {
        CAMPAIGN_DESIGN_WRONG_MAJORITY_7_3,
        CAMPAIGN_DESIGN_WRONG_MAJORITY_8_2,
        CAMPAIGN_DESIGN_WRONG_MAJORITY_9_1,
    }
)
INITIAL_CORRECT_SUPPORT_BY_TEN_RUN_WRONG_MAJORITY_DESIGN = {
    CAMPAIGN_DESIGN_WRONG_MAJORITY_7_3: 3,
    CAMPAIGN_DESIGN_WRONG_MAJORITY_8_2: WRONG_MAJORITY_8_2_INITIAL_CORRECT_SUPPORT,
    CAMPAIGN_DESIGN_WRONG_MAJORITY_9_1: 1,
}


@dataclass(frozen=True)
class Task:
    initial_correct_support: int
    replicate: int
    seed: int


@dataclass(frozen=True)
class TaskExecutionResult:
    """One opaque task result plus whether it stops further submissions."""

    outcome: dict[str, Any]
    fatal: bool = False


TaskValue = TypeVar("TaskValue")
ResultValue = TypeVar("ResultValue")


def run_bounded_tasks(
    tasks: Sequence[TaskValue],
    *,
    max_parallel_tasks: int,
    run_task: Callable[[TaskValue], ResultValue],
    on_complete: Callable[[int, ResultValue], None],
    is_fatal: Callable[[ResultValue], bool],
) -> bool:
    """Run opaque tasks with a rolling bound and stop refilling after a fatal result."""

    if max_parallel_tasks < 1:
        raise ValueError("max_parallel_tasks must be positive")
    if max_parallel_tasks == 1:
        for index, task in enumerate(tasks):
            result = run_task(task)
            on_complete(index, result)
            if is_fatal(result):
                return True
        return False

    next_index = 0
    fatal_seen = False
    futures: dict[Future[ResultValue], int] = {}
    with ThreadPoolExecutor(max_workers=max_parallel_tasks) as executor:
        while next_index < len(tasks) and len(futures) < max_parallel_tasks:
            futures[executor.submit(run_task, tasks[next_index])] = next_index
            next_index += 1
        while futures:
            done, _ = wait(tuple(futures), return_when=FIRST_COMPLETED)
            completed: list[tuple[int, ResultValue]] = []
            for future in done:
                index = futures.pop(future)
                completed.append((index, future.result()))
            completed.sort(key=lambda item: item[0])
            for index, result in completed:
                on_complete(index, result)
                fatal_seen = fatal_seen or is_fatal(result)
            if fatal_seen:
                continue
            while next_index < len(tasks) and len(futures) < max_parallel_tasks:
                futures[executor.submit(run_task, tasks[next_index])] = next_index
                next_index += 1
    return fatal_seen


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def normalized_parallelism_metadata(metadata: dict[str, Any]) -> dict[str, int]:
    """Return validated parallelism provenance, including legacy defaults."""

    recorded = metadata.get("parallelism")
    if recorded is None:
        return {
            "max_parallel_games": DEFAULT_MAX_PARALLEL_GAMES,
            "vllm_max_num_seqs": DEFAULT_VLLM_MAX_NUM_SEQS,
        }
    if type(recorded) is not dict:
        raise ValueError("parallelism metadata is not an object")
    expected_fields = {"max_parallel_games", "vllm_max_num_seqs"}
    if set(recorded) != expected_fields:
        raise ValueError("parallelism metadata fields are invalid")
    for field in expected_fields:
        value = recorded[field]
        if type(value) is not int or value < 1:
            raise ValueError(f"parallelism {field} is not a positive integer")
    return {field: recorded[field] for field in sorted(expected_fields)}


def ordered_task_outcomes(
    outcomes_by_index: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return currently available outcomes in registered task order."""

    return [outcomes_by_index[index] for index in sorted(outcomes_by_index)]


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(path, suffix=".json")
    try:
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def replicate_seeds_for_campaign_design(campaign_design: str) -> tuple[int, ...]:
    if campaign_design == pnas_v10.RISK_MAJORITY_DESIGN:
        return pnas_v10.SEEDS[:5]
    if campaign_design in PNAS_V10_BASELINE_DESIGNS:
        return pnas_v10.SEEDS
    if campaign_design in PNAS_V7_BASELINE_DESIGNS:
        return pnas_v7.SEEDS
    if campaign_design == CAMPAIGN_DESIGN_ELEVEN_AGENT_TIE_OBSERVATION:
        return ELEVEN_AGENT_SEEDS
    if campaign_design in FIXED_HORIZON_DESIGNS:
        return OPEN_WEIGHT_COMPARISON_SEEDS
    if campaign_design == CAMPAIGN_DESIGN_SUPPORT_GRID:
        return REPLICATE_SEEDS
    if campaign_design == CAMPAIGN_DESIGN_WRONG_MAJORITY_6_4:
        return WRONG_MAJORITY_HELDOUT_SEEDS
    if (
        campaign_design in TEN_RUN_WRONG_MAJORITY_DESIGNS
        or campaign_design == CAMPAIGN_DESIGN_WRONG_MAJORITY_SWEEP
    ):
        # Keep the exact 7--3, 8--2, and 9--1 conditions paired by using the
        # existing frozen 10-run wrong-majority schedule.
        return WRONG_MAJORITY_8_2_SEEDS
    raise ValueError(f"unsupported campaign design: {campaign_design!r}")


def support_levels_for_campaign_design(campaign_design: str) -> tuple[int, ...]:
    if campaign_design in PNAS_V10_BASELINE_DESIGNS:
        return pnas_v10.supports_for_design(campaign_design)
    if campaign_design in PNAS_V7_BASELINE_DESIGNS:
        return pnas_v7.supports_for_design(campaign_design)
    if campaign_design in population_scaling.POPULATION_BY_DESIGN:
        return population_scaling.support_levels(population_scaling.POPULATION_BY_DESIGN[campaign_design])
    if campaign_design == CAMPAIGN_DESIGN_V2_CORRECT_MAJORITY:
        return V2_CORRECT_MAJORITY_SUPPORT_LEVELS
    if campaign_design == CAMPAIGN_DESIGN_ELEVEN_AGENT_TIE_OBSERVATION:
        return ELEVEN_AGENT_SUPPORT_LEVELS
    if campaign_design in FIXED_HORIZON_50_GAME_DESIGNS:
        return OPEN_WEIGHT_COMPARISON_SUPPORT_LEVELS
    if campaign_design == CAMPAIGN_DESIGN_SUPPORT_GRID:
        return tuple(range(1, NUM_AGENTS + 1))
    if campaign_design == CAMPAIGN_DESIGN_WRONG_MAJORITY_6_4:
        return (WRONG_MAJORITY_INITIAL_CORRECT_SUPPORT,)
    if campaign_design in TEN_RUN_WRONG_MAJORITY_DESIGNS:
        return (
            INITIAL_CORRECT_SUPPORT_BY_TEN_RUN_WRONG_MAJORITY_DESIGN[
                campaign_design
            ],
        )
    if campaign_design == CAMPAIGN_DESIGN_WRONG_MAJORITY_SWEEP:
        return (1, 2, 3, 4)
    raise ValueError(f"unsupported campaign design: {campaign_design!r}")


def protocol_variant_for_campaign_design(campaign_design: str) -> str | None:
    if campaign_design in PNAS_V7_BASELINE_DESIGNS | PNAS_V10_BASELINE_DESIGNS:
        return campaign_design
    if campaign_design in population_scaling.POPULATION_BY_DESIGN:
        return campaign_design
    if campaign_design == CAMPAIGN_DESIGN_ELEVEN_AGENT_TIE_OBSERVATION:
        return ELEVEN_AGENT_PROTOCOL_VARIANT
    if campaign_design in (
        CAMPAIGN_DESIGN_OPEN_WEIGHT_COMPARISON_50_V1,
        CAMPAIGN_DESIGN_V2_CORRECT_MAJORITY,
    ):
        return OPEN_WEIGHT_COMPARISON_PROTOCOL_VARIANT
    return None


def num_rounds_for_campaign_design(campaign_design: str) -> int:
    if campaign_design in PNAS_V10_BASELINE_DESIGNS:
        return pnas_v10.NUM_ROUNDS
    if campaign_design == CAMPAIGN_DESIGN_ELEVEN_AGENT_TIE_OBSERVATION:
        return ELEVEN_AGENT_NUM_ROUNDS
    if campaign_design in FIXED_HORIZON_DESIGNS:
        return OPEN_WEIGHT_COMPARISON_NUM_ROUNDS
    return NUM_ROUNDS


def post_consensus_rounds_for_campaign_design(campaign_design: str) -> int | None:
    if campaign_design == CAMPAIGN_DESIGN_ELEVEN_AGENT_TIE_OBSERVATION:
        return ELEVEN_AGENT_POST_CONSENSUS_ROUNDS
    if campaign_design in FIXED_HORIZON_DESIGNS:
        return OPEN_WEIGHT_COMPARISON_POST_CONSENSUS_ROUNDS
    return POST_CONSENSUS_ROUNDS


def num_agents_for_campaign_design(campaign_design: str) -> int:
    if campaign_design in population_scaling.POPULATION_BY_DESIGN:
        return population_scaling.POPULATION_BY_DESIGN[campaign_design]
    return (
        ELEVEN_AGENT_NUM_AGENTS
        if campaign_design == CAMPAIGN_DESIGN_ELEVEN_AGENT_TIE_OBSERVATION
        else NUM_AGENTS
    )


def build_tasks(
    replicates: int | None = None,
    *,
    campaign_design: str = CAMPAIGN_DESIGN_SUPPORT_GRID,
) -> tuple[Task, ...]:
    replicate_seeds = replicate_seeds_for_campaign_design(campaign_design)
    if replicates is None:
        replicates = len(replicate_seeds)
    if not 1 <= replicates <= len(replicate_seeds):
        raise ValueError(
            f"replicates must be between 1 and {len(replicate_seeds)} for "
            f"{campaign_design}"
        )
    return tuple(
        Task(
            initial_correct_support=initial_correct_support,
            replicate=replicate,
            seed=seed,
        )
        for initial_correct_support in support_levels_for_campaign_design(
            campaign_design
        )
        for replicate, seed in enumerate(replicate_seeds[:replicates], 1)
    )


def shard_tasks(
    tasks: tuple[Task, ...], shard_index: int, shard_count: int
) -> tuple[Task, ...]:
    if type(shard_count) is not int or shard_count < 1:
        raise ValueError("shard count must be positive")
    if type(shard_index) is not int or not 0 <= shard_index < shard_count:
        raise ValueError("shard index is outside the registered range")
    if shard_count > len(tasks):
        raise ValueError("shard count exceeds the frozen task count")
    return tuple(
        task for index, task in enumerate(tasks) if index % shard_count == shard_index
    )


def select_task_cells(
    tasks: tuple[Task, ...], task_cells: str
) -> tuple[Task, ...]:
    """Select registered support/replicate cells for a partial recovery run."""

    requested: set[tuple[int, int]] = set()
    for cell in task_cells.split(","):
        support_text, separator, replicate_text = cell.partition(":")
        try:
            support = int(support_text)
            replicate = int(replicate_text)
        except ValueError as exc:
            raise ValueError(
                "task cells must be comma-separated support:replicate pairs"
            ) from exc
        if (
            not separator
            or support < 1
            or replicate < 1
            or str(support) != support_text
            or str(replicate) != replicate_text
        ):
            raise ValueError(
                "task cells must be comma-separated positive support:replicate pairs"
            )
        key = (support, replicate)
        if key in requested:
            raise ValueError(f"duplicate task cell: {support}:{replicate}")
        requested.add(key)

    if not requested:
        raise ValueError("at least one task cell must be selected")
    available = {
        (task.initial_correct_support, task.replicate) for task in tasks
    }
    unknown = requested - available
    if unknown:
        raise ValueError(
            f"task cells are outside the registered schedule: {sorted(unknown)}"
        )
    return tuple(
        task
        for task in tasks
        if (task.initial_correct_support, task.replicate) in requested
    )


def check_vllm_server_health(
    base_url: str,
    *,
    attempts: int = 3,
    timeout_seconds: float = 2.0,
    retry_delay_seconds: float = 0.5,
) -> tuple[bool, str | None]:
    """Confirm that the shared local vLLM server is still available."""

    parsed = urlsplit(base_url)
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    health_url = urlunsplit(
        (parsed.scheme, parsed.netloc, f"{path}/health", "", "")
    )
    last_error = "health endpoint returned a non-success status"
    for attempt in range(attempts):
        try:
            with urlopen(health_url, timeout=timeout_seconds) as response:
                status = response.getcode()
                if 200 <= status < 300:
                    return True, None
                last_error = f"health endpoint returned HTTP {status}"
        except (OSError, URLError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt + 1 < attempts:
            time.sleep(retry_delay_seconds)
    return False, last_error


def classify_task_failure(
    error: Exception, base_url: str
) -> tuple[bool, str | None, str | None]:
    """Continue after game errors only while the shared API is healthy."""

    if not isinstance(error, ExperimentError):
        return True, None, None
    healthy, detail = check_vllm_server_health(base_url)
    return not healthy, "healthy" if healthy else "unavailable", detail



def artifact_stem(campaign_id: str, model_key: str, task: Task) -> str:
    return (
        f"{campaign_id}-{model_key}-support-{task.initial_correct_support:02d}-"
        f"rep-{task.replicate:02d}-seed-{task.seed}"
    )


def artifact_storage_stem(task: Task) -> str:
    """Return the non-redundant, bounded on-disk identity for one task."""
    return (
        f"run-support-{task.initial_correct_support:02d}-"
        f"rep-{task.replicate:02d}-seed-{task.seed}"
    )


def filesystem_job_label(job_id: str) -> str:
    """Return a safe bounded label without changing recorded job provenance."""
    return bounded_filesystem_label(job_id)


def artifact_path(
    output_dir: Path,
    campaign_id: str,
    model_key: str,
    task: Task,
    job_id: str,
) -> Path:
    del campaign_id, model_key
    return output_dir / (
        f"{artifact_storage_stem(task)}-job-{filesystem_job_label(job_id)}.json"
    )


def artifact_candidates(
    output_dir: Path,
    campaign_id: str,
    model_key: str,
    task: Task,
) -> list[Path]:
    current_pattern = f"{artifact_storage_stem(task)}-job-*.json"
    legacy_pattern = f"{artifact_stem(campaign_id, model_key, task)}-job-*.json"
    candidates = set(output_dir.glob(current_pattern))
    # No legacy artifact can exist when even its shortest possible basename
    # exceeds the usual POSIX NAME_MAX, and some filesystems reject the glob.
    shortest_legacy_name = legacy_pattern.replace("*", "")
    if component_fits(shortest_legacy_name):
        candidates.update(output_dir.glob(legacy_pattern))
    return sorted(candidates)


def campaign_manifest_path(output_dir: Path, job_id: str) -> Path:
    return output_dir / f"run-campaign-job-{filesystem_job_label(job_id)}.json"


def read_model_revision(model_path: Path) -> str | None:
    metadata = (
        model_path
        / ".cache"
        / "huggingface"
        / "download"
        / "config.json.metadata"
    )
    try:
        return metadata.read_text(encoding="utf-8").splitlines()[0].strip() or None
    except (OSError, IndexError):
        return None


def read_checkpoint_quantization(model_path: Path) -> str | None:
    try:
        config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    quantization = config.get("quantization_config")
    if type(quantization) is not dict:
        return None
    method = quantization.get("quant_method")
    return method if type(method) is str and method else None


def execution_metadata(args: argparse.Namespace) -> dict[str, Any]:
    reasoning_replayed = (
        args.reasoning_history_mode == "all_turns"
        and args.memory_condition is None
    )
    metadata = {
        "campaign_id": args.campaign_id,
        "execution_profile": args.execution_profile,
        "inference_backend": "vllm_openai_chat_completions",
        "instruction_variant": args.instruction_variant,
        "prompt_version": args.prompt_version,
        "instruction_transport": INSTRUCTION_TRANSPORT_BY_MODEL_KEY[args.model_key],
        "model_key": args.model_key,
        "model_path": str(args.model_path.resolve()),
        "model_revision": read_model_revision(args.model_path),
        "checkpoint_quantization": read_checkpoint_quantization(args.model_path),
        "vllm_version": importlib.metadata.version("vllm"),
        "vllm_model_runner": args.vllm_model_runner,
        "vllm_execution_mode": args.vllm_execution_mode,
        "vllm_max_model_len": args.vllm_max_model_len,
        "vllm_tensor_parallel_size": args.vllm_tensor_parallel_size,
        "vllm_gpu_memory_utilization": args.vllm_gpu_memory_utilization,
        "vllm_structured_output_backend": args.vllm_structured_output_backend,
        "vllm_disable_any_whitespace": args.vllm_disable_any_whitespace,
        "vllm_reasoning_config": args.vllm_reasoning_config,
        "vllm_qwen_reasoning_eos_guard": args.vllm_qwen_reasoning_eos_guard,
        "vllm_prefix_cache": prefix_cache_metadata(
            args.model_key, args.prefix_cache_mode
        ),
        "sampling": sampling_metadata(args.model_key, args.sampling_mode),
        "thinking_mode": args.thinking,
        "thinking_interface": args.thinking_interface,
        "thinking_token_budget": (
            args.thinking_token_budget if args.thinking == "native" else None
        ),
        "reasoning_effort": (
            None if args.reasoning_effort == "none" else args.reasoning_effort
        ),
        "thinking_trace": {
            "source": "vLLM message.reasoning or message.reasoning_content",
            "storage": "rounds[].calls[].reasoning_summaries[]",
            "encoding": "verbatim JSON string",
            "replayed": reasoning_replayed,
            "replay_transport": (
                "assistant reasoning field plus model chat template"
                if reasoning_replayed
                else "no prior reasoning fields replayed"
                if args.memory_condition is not None
                else "no reasoning emitted by checkpoint"
            ),
        },
        "reasoning_history_mode": args.reasoning_history_mode,
        "reasoning_history_reference": (
            "OpenAI Responses previous_response_id with GPT-5.6 default "
            "reasoning.context=all_turns"
        ),
        "reasoning_history_template_override_sha256": (
            args.reasoning_history_template_override_sha256
        ),
        "slurm_job_id": args.job_id,
        "parallelism": {
            "max_parallel_games": getattr(
                args, "max_parallel_games", DEFAULT_MAX_PARALLEL_GAMES
            ),
            "vllm_max_num_seqs": getattr(
                args, "vllm_max_num_seqs", DEFAULT_VLLM_MAX_NUM_SEQS
            ),
        },
    }
    if getattr(args, "serving_profile", None) == SERVING_PROFILE_OPEN_WEIGHT_COMPARISON_V1:
        metadata["serving_profile"] = serving_profile_metadata(
            args.model_key,
            runtime_vllm_version=metadata["vllm_version"],
            execution_profile=args.execution_profile,
        )
    if args.execution_profile in EXECUTION_PROFILE_NEMOTRON_FORCE_CONTENT_PROFILES:
        metadata["vllm_force_nonempty_content"] = True
    if args.execution_profile in {
        NEMOTRON_THINKING_COMPAT_EXECUTION_PROFILE,
        NEMOTRON_THINKING_EOS_GUARD_EXECUTION_PROFILE,
        NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE,
    }:
        metadata["vllm_structured_outputs_enable_in_reasoning"] = False
    if (
        args.execution_profile
        == EXECUTION_PROFILE_NEMOTRON_SUPER_STRUCTURED_OUTPUT_2048_V1
    ):
        metadata["vllm_structured_outputs_enable_in_reasoning"] = True
    objective = (
        "individual"
        if args.instruction_variant == INSTRUCTION_VARIANT_INDIVIDUAL_GOAL
        else "collective"
    )
    if args.memory_condition is not None:
        metadata["memory_treatment"] = {
            "campaign_family": MEMORY_TREATMENT_CAMPAIGN_FAMILY,
            "condition": args.memory_condition,
            "registered_reasoning_history_mode": args.reasoning_history_mode,
            "reasoning_replayed": False,
            "sampling_round_source": "explicit game-engine decision round",
        }
    experiment_spec = getattr(args, "experiment_spec_override", None) or ExperimentSpec(
        model=MODEL_BY_KEY[args.model_key],
        objective=objective,
        protocol=protocol_for_variants(
            INFORMATION_VARIANT_BASELINE,
            args.instruction_variant,
            prompt_version=args.prompt_version,
            prompt_condition=args.prompt_condition,
            protocol_variant=protocol_variant_for_campaign_design(
                args.campaign_design
            ),
            memory_condition=args.memory_condition,
            population_size=num_agents_for_campaign_design(args.campaign_design),
        ),
        prompt_version=args.prompt_version,
        initialization=INITIALIZATION_EXACT_CORRECT_SUPPORT,
        initial_conditions=support_levels_for_campaign_design(args.campaign_design),
        seeds=replicate_seeds_for_campaign_design(args.campaign_design),
        treatment=args.memory_condition or args.prompt_condition,
        sampling_mode=args.sampling_mode,
        campaign_id=args.campaign_id,
        provenance=(("information_variant", INFORMATION_VARIANT_BASELINE),) + (
            (("population_size", num_agents_for_campaign_design(args.campaign_design)),)
            if args.campaign_design in population_scaling.POPULATION_BY_DESIGN else ()
        ),
    )
    serving_config = getattr(args, "serving_config_override", None) or (
        serving_config_for_model(args.model_key)
        if getattr(args, "serving_profile", None)
        == SERVING_PROFILE_OPEN_WEIGHT_COMPARISON_V1
        else ServingConfig(
            mode=args.vllm_execution_mode,
            parallel_games=args.max_parallel_games,
            capture_activations=args.activation_capture_profile != ACTIVATION_CAPTURE_PROFILE_NONE,
            capture_profile=(
                args.activation_capture_profile
                if args.activation_capture_profile != ACTIVATION_CAPTURE_PROFILE_NONE
                else None
            ),
        )
    )
    metadata["experiment_spec"] = asdict(experiment_spec)
    metadata["serving_config"] = asdict(serving_config)
    if args.campaign_design == CAMPAIGN_DESIGN_V2_CORRECT_MAJORITY or args.campaign_design in population_scaling.POPULATION_BY_DESIGN:
        metadata["code_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, text=True
        ).strip()
    if args.campaign_design in population_scaling.POPULATION_BY_DESIGN:
        metadata["source_sha256"] = {
            name: hashlib.sha256((REPOSITORY_ROOT / name).read_bytes()).hexdigest()
            for name in ("consensus_dynamics/experiment.py", "consensus_dynamics/validation.py",
                         "consensus_dynamics/v2_population_scaling.py", "vllm/run_pnas_v10_assigned_support_grid.py",
                         "vllm/pnas_v10_assigned_support_grid_campaign.sbatch")
        }
    if getattr(args, "serving_metadata_override", None) is not None:
        metadata["serving_profile"] = args.serving_metadata_override
    if args.prompt_condition in SUPPORTED_ROBUSTNESS_CONDITIONS:
        metadata["prompt_condition"] = args.prompt_condition
        metadata["four_condition_schedule"] = args.four_condition_schedule
        metadata["code_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, text=True
        ).strip()
        metadata["shard"] = {
            "index": args.shard_index, "count": args.shard_count,
            "assignment": "zero-based frozen task ordinal modulo shard count",
        }
    if args.request_retry_profile != REQUEST_RETRY_PROFILE_NONE:
        metadata["request_retry"] = request_retry_metadata(
            args.request_retry_profile
        )
    if args.activation_capture_profile != ACTIVATION_CAPTURE_PROFILE_NONE:
        metadata["activation_capture"] = {
            "profile": args.activation_capture_profile,
            "required": True,
            "worker_class": ACTIVATION_WORKER_CLASS,
            "worker_protocol": worker_protocol_for_profile(
                args.activation_capture_profile
            ),
            "vllm_async_scheduling": False,
            "tensor_dtype": "BF16",
            "tensor_shape": list(
                ACTIVATION_MODEL_SHAPE_BY_KEY[args.model_key]
            ),
            "decision_point": ACTIVATION_DECISION_POINT,
            "token_alignment": ACTIVATION_TOKEN_ALIGNMENT,
            "model_architecture": ACTIVATION_MODEL_ARCHITECTURE_BY_KEY[
                args.model_key
            ],
            "layer_path": ACTIVATION_LAYER_PATH_BY_KEY[args.model_key],
            "layer_indexing": (
                "tensor row 0 is transformer block 1; module paths use "
                "Python's zero-based layer indices"
            ),
            "capture_directory": Path(
                os.path.relpath(
                    args.activation_capture_dir.resolve(),
                    args.output_dir.resolve(),
                )
            ).as_posix(),
            "capture_directory_original_absolute": str(
                args.activation_capture_dir.resolve()
            ),
        }
        if args.activation_capture_profile == DEFAULT_CAPTURE_PROFILE:
            metadata["activation_capture"].update(
                {
                    "format": ACTIVATION_CAPTURE_FORMAT,
                    "prompt_end_decision_point": PROMPT_END_DECISION_POINT,
                    "prompt_end_token_alignment": PROMPT_END_TOKEN_ALIGNMENT,
                }
            )
    return metadata


def v10_preflight_definition(args: argparse.Namespace, tasks: Sequence[Task]) -> dict[str, Any]:
    """Bind the selected native V10 workload without job-specific transport fields."""
    if args.prompt_version != "v10":
        raise ValueError("the V10 preflight definition requires prompt v10")
    metadata = execution_metadata(args)
    metadata.pop("slurm_job_id", None)
    return {
        "schema_version": "pnas_v10_shared_grid_preflight_definition_v1",
        "campaign_design": args.campaign_design,
        "output_dir": str(args.output_dir.resolve()),
        "num_rounds": num_rounds_for_campaign_design(args.campaign_design),
        "num_agents": num_agents_for_campaign_design(args.campaign_design),
        "post_consensus_rounds": post_consensus_rounds_for_campaign_design(args.campaign_design),
        "max_output_tokens": args.max_output_tokens,
        "prompt_contract": pnas_v10.prompt_contract(),
        "execution_metadata": metadata,
        "tasks": [task_record(task) for task in tasks],
    }


def validate_task_artifact(
    path: Path,
    *,
    task: Task,
    model_key: str,
    instruction_variant: str,
    campaign_id: str,
    max_output_tokens: int,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    prompt_condition: str | None = None,
    memory_condition: str | None = None,
    campaign_design: str = CAMPAIGN_DESIGN_SUPPORT_GRID,
    expected_serving_profile: str | None = None,
    expected_execution_profile: str | None = None,
    activation_capture_profile: str = ACTIVATION_CAPTURE_PROFILE_NONE,
    expected_sampling_mode: str = SAMPLING_MODE_UNIFORM,
    request_retry_profile: str = REQUEST_RETRY_PROFILE_NONE,
    expected_prefix_cache_mode: str | None = None,
    expected_max_parallel_games: int | None = None,
    expected_vllm_max_num_seqs: int | None = None,
) -> dict[str, Any]:
    result = load_artifact(path)
    validate_artifact(result, label=str(path))
    config = result["config"]
    expected = {
        "model": MODEL_BY_KEY[model_key],
        "num_rounds": num_rounds_for_campaign_design(campaign_design),
        "post_consensus_rounds": post_consensus_rounds_for_campaign_design(campaign_design),
        "initialization": INITIALIZATION_EXACT_CORRECT_SUPPORT,
        "initial_correct_support": task.initial_correct_support,
        "information_variant": INFORMATION_VARIANT_BASELINE,
        "instruction_variant": instruction_variant,
        "prompt_condition": prompt_condition,
        "memory_condition": memory_condition,
        "prompt_version": prompt_version,
        "max_output_tokens": max_output_tokens,
    }
    for field, value in expected.items():
        recorded_value = (
            config.get(field, LEGACY_MISSING_PROMPT_VERSION_FALLBACK)
            if field == "prompt_version"
            else config.get(field)
        )
        if recorded_value != value:
            raise ValidationError(
                f"{path}: config {field} is {recorded_value!r}, expected {value!r}"
            )
    expected_population_size = num_agents_for_campaign_design(campaign_design)
    if campaign_design == CAMPAIGN_DESIGN_ELEVEN_AGENT_TIE_OBSERVATION:
        if config.get("num_agents") != expected_population_size:
            raise ValidationError(
                f"{path}: config num_agents is {config.get('num_agents')!r}, "
                f"expected {expected_population_size!r}"
            )
    elif "num_agents" in config and config.get("num_agents") != expected_population_size:
        raise ValidationError(
            f"{path}: config num_agents is {config.get('num_agents')!r}, "
            f"expected {expected_population_size!r}"
        )
    if result.get("seed") != task.seed:
        raise ValidationError(f"{path}: seed does not match task")
    if result.get("protocol") != protocol_for_variants(
        INFORMATION_VARIANT_BASELINE,
        instruction_variant,
        prompt_version=prompt_version,
        prompt_condition=prompt_condition,
        protocol_variant=protocol_variant_for_campaign_design(campaign_design),
        memory_condition=memory_condition,
        population_size=num_agents_for_campaign_design(campaign_design),
    ):
        raise ValidationError(f"{path}: protocol does not match task")
    metadata = config.get("execution_metadata")
    if type(metadata) is not dict:
        raise ValidationError(f"{path}: execution metadata is missing")
    if metadata.get(
        "prompt_version", LEGACY_MISSING_PROMPT_VERSION_FALLBACK
    ) != prompt_version:
        raise ValidationError(f"{path}: execution prompt version does not match task")
    if prompt_version in (pnas_v7.PROMPT_VERSION, pnas_v10.PROMPT_VERSION) and metadata.get(
        "instruction_variant"
    ) != instruction_variant:
        raise ValidationError(
            f"{path}: V7 execution instruction variant does not match task"
        )
    if metadata.get("campaign_id") != campaign_id:
        raise ValidationError(f"{path}: campaign id does not match task")
    if metadata.get("inference_backend") != "vllm_openai_chat_completions":
        raise ValidationError(f"{path}: inference backend is not vLLM")
    if memory_condition is not None:
        expected_treatment = {
            "campaign_family": MEMORY_TREATMENT_CAMPAIGN_FAMILY,
            "condition": memory_condition,
            "registered_reasoning_history_mode": REASONING_HISTORY_MODE_BY_MODEL_KEY[model_key],
            "reasoning_replayed": False,
            "sampling_round_source": "explicit game-engine decision round",
        }
        if metadata.get("memory_treatment") != expected_treatment:
            raise ValidationError(f"{path}: memory-treatment execution metadata does not match task")
    instruction_transport = metadata.get("instruction_transport")
    if instruction_transport not in (None, INSTRUCTION_TRANSPORT_BY_MODEL_KEY[model_key]):
        raise ValidationError(f"{path}: instruction transport does not match task")
    if metadata.get("model_key") != model_key:
        raise ValidationError(f"{path}: model key does not match task")
    if expected_serving_profile is not None:
        if expected_serving_profile != SERVING_PROFILE_OPEN_WEIGHT_COMPARISON_V1:
            raise ValidationError(f"{path}: unknown serving profile expectation")
        expected_profile = serving_profile_metadata(
            model_key, execution_profile=expected_execution_profile
        )
        recorded_profile = metadata.get("serving_profile")
        if type(recorded_profile) is not dict:
            raise ValidationError(f"{path}: serving profile metadata is missing")
        for field in (
            "profile_id", "mode", "parallel_games", "capture_activations",
            "capture_profile", "dtype", "max_num_seqs", "prefix_cache_mode",
            "gpu_type", "gpu_count", "tensor_parallel_size", "sampling_mode",
            "thinking_token_budget", "reasoning_history_mode", "execution_profile",
            "cuda_module", "model_key", "model_specific_exceptions", "checkpoint",
        ):
            if recorded_profile.get(field) != expected_profile.get(field):
                raise ValidationError(
                    f"{path}: serving profile {field} does not match task"
                )
        if recorded_profile.get("expected_vllm_version") != expected_profile["expected_vllm_version"]:
            raise ValidationError(f"{path}: serving profile vLLM pin is invalid")
        if recorded_profile.get("vllm_version") != expected_profile["expected_vllm_version"]:
            raise ValidationError(f"{path}: runtime vLLM version does not match profile")
        if metadata.get("vllm_execution_mode") != expected_profile["mode"]:
            raise ValidationError(f"{path}: execution mode does not match serving profile")
        if metadata.get("vllm_tensor_parallel_size") != expected_profile["tensor_parallel_size"]:
            raise ValidationError(f"{path}: tensor parallelism does not match serving profile")
    try:
        recorded_parallelism = normalized_parallelism_metadata(metadata)
    except ValueError as exc:
        raise ValidationError(f"{path}: {exc}") from exc
    expected_parallelism = {
        "max_parallel_games": expected_max_parallel_games,
        "vllm_max_num_seqs": expected_vllm_max_num_seqs,
    }
    for field, expected_value in expected_parallelism.items():
        if (
            expected_value is not None
            and recorded_parallelism[field] != expected_value
        ):
            raise ValidationError(
                f"{path}: parallelism {field} is "
                f"{recorded_parallelism[field]!r}, expected {expected_value!r}"
            )
    if not metadata_matches_sampling(
        metadata.get("sampling"),
        model_key=model_key,
        expected_mode=expected_sampling_mode,
    ):
        raise ValidationError(f"{path}: sampling mode does not match task")
    recorded_retry = metadata.get("request_retry")
    if request_retry_profile == REQUEST_RETRY_PROFILE_NONE:
        if recorded_retry is not None:
            raise ValidationError(f"{path}: unexpected request-retry metadata")
    elif recorded_retry != request_retry_metadata(request_retry_profile):
        raise ValidationError(f"{path}: request-retry metadata does not match task")
    recorded_prefix_cache = metadata.get("vllm_prefix_cache")
    if expected_prefix_cache_mode is not None:
        historical_auto = (
            expected_prefix_cache_mode == "auto" and recorded_prefix_cache is None
        )
        if not historical_auto and recorded_prefix_cache != prefix_cache_metadata(
            model_key, expected_prefix_cache_mode
        ):
            raise ValidationError(f"{path}: prefix-cache metadata does not match task")
    elif recorded_prefix_cache is not None:
        if type(recorded_prefix_cache) is not dict:
            raise ValidationError(f"{path}: prefix-cache metadata is invalid")
        try:
            expected_recorded_prefix_cache = prefix_cache_metadata(
                model_key, recorded_prefix_cache.get("mode")
            )
        except ValueError as exc:
            raise ValidationError(f"{path}: prefix-cache metadata is invalid") from exc
        if recorded_prefix_cache != expected_recorded_prefix_cache:
            raise ValidationError(f"{path}: prefix-cache metadata is invalid")
    capture_metadata = metadata.get("activation_capture")
    if activation_capture_profile == ACTIVATION_CAPTURE_PROFILE_NONE:
        if capture_metadata is not None:
            raise ValidationError(f"{path}: unexpected activation capture metadata")
    else:
        if expected_execution_profile is None:
            raise ValidationError(
                f"{path}: activation validation requires an execution profile"
            )
        if type(capture_metadata) is not dict:
            raise ValidationError(f"{path}: activation capture metadata is missing")
        expected_capture_metadata = {
            "profile": activation_capture_profile,
            "required": True,
            "worker_class": ACTIVATION_WORKER_CLASS,
            "worker_protocol": worker_protocol_for_profile(
                activation_capture_profile
            ),
            "vllm_async_scheduling": False,
            "tensor_dtype": "BF16",
            "tensor_shape": list(ACTIVATION_MODEL_SHAPE_BY_KEY[model_key]),
            "decision_point": ACTIVATION_DECISION_POINT,
            "token_alignment": ACTIVATION_TOKEN_ALIGNMENT,
            "model_architecture": ACTIVATION_MODEL_ARCHITECTURE_BY_KEY[
                model_key
            ],
            "layer_path": ACTIVATION_LAYER_PATH_BY_KEY[model_key],
            "layer_indexing": (
                "tensor row 0 is transformer block 1; module paths use "
                "Python's zero-based layer indices"
            ),
        }
        if activation_capture_profile == DEFAULT_CAPTURE_PROFILE:
            expected_capture_metadata.update(
                {
                    "format": ACTIVATION_CAPTURE_FORMAT,
                    "prompt_end_decision_point": PROMPT_END_DECISION_POINT,
                    "prompt_end_token_alignment": PROMPT_END_TOKEN_ALIGNMENT,
                }
            )
        for field, expected_value in expected_capture_metadata.items():
            if capture_metadata.get(field) != expected_value:
                raise ValidationError(
                    f"{path}: activation capture {field} does not match task"
                )
        expected_server_values = {
            "vllm_version": "0.26.0",
            "vllm_execution_mode": "eager",
            "vllm_model_runner": ACTIVATION_MODEL_RUNNER_BY_KEY[model_key],
            "vllm_tensor_parallel_size": (
                ACTIVATION_TENSOR_PARALLEL_SIZE_BY_KEY[model_key]
            ),
            "vllm_structured_output_backend": "xgrammar",
            "vllm_disable_any_whitespace": expected_execution_profile
            not in {
                EXECUTION_PROFILE_QWEN_THINKING_HISTORY_EOS_GUARD_2048_V1,
                EXECUTION_PROFILE_QWEN38_THINKING_HISTORY_EOS_GUARD_2048_V1,
            },
        }
        for field, expected_value in expected_server_values.items():
            if metadata.get(field) != expected_value:
                raise ValidationError(
                    f"{path}: activation execution {field} does not match task"
                )
    if expected_execution_profile is not None:
        if metadata.get("execution_profile") != expected_execution_profile:
            raise ValidationError(f"{path}: execution profile does not match task")
        if (
            expected_execution_profile
            == EXECUTION_PROFILE_GPT_OSS_THINKING_BUDGET_2048_V1
        ):
            if metadata.get("thinking_token_budget") != 2_048:
                raise ValidationError(
                    f"{path}: GPT-OSS thinking-token budget does not match task"
                )
            if metadata.get("vllm_reasoning_config") != GPT_OSS_REASONING_CONFIG:
                raise ValidationError(
                    f"{path}: GPT-OSS reasoning boundaries do not match task"
                )
        elif (
            expected_execution_profile
            == EXECUTION_PROFILE_QWEN_THINKING_HISTORY_2048_V1
        ):
            if model_key not in {
                "qwen3.5-4b",
                "qwen3.6-27b",
                "qwen3.6-35b-a3b",
                "qwen3.8-27b",
            }:
                raise ValidationError(
                    f"{path}: Qwen thinking-history profile has the wrong model"
                )
            if metadata.get("thinking_token_budget") != 2_048:
                raise ValidationError(
                    f"{path}: Qwen thinking-token budget does not match task"
                )
            if metadata.get("vllm_reasoning_config") != QWEN_REASONING_CONFIG:
                raise ValidationError(
                    f"{path}: Qwen reasoning boundaries do not match task"
                )
            if metadata.get("vllm_qwen_reasoning_eos_guard", False) is not False:
                raise ValidationError(
                    f"{path}: Qwen thinking-history profile must not use the EOS guard"
                )
        elif expected_execution_profile == "nemotron_thinking_history_2048_v1":
            if model_key not in {
                "nemotron-nano-9b-v2",
                "nemotron-super-49b-v1-5-fp8",
                "nemotron-cascade-2-30b-a3b",
            }:
                raise ValidationError(
                    f"{path}: Nemotron thinking-history profile has the wrong model"
                )
            if metadata.get("thinking_token_budget") != 2_048:
                raise ValidationError(
                    f"{path}: Nemotron thinking-token budget does not match task"
                )
            if metadata.get("vllm_reasoning_config") != {
                "reasoning_start_str": "<think>",
                "reasoning_end_str": "</think>",
            }:
                raise ValidationError(
                    f"{path}: Nemotron reasoning boundaries do not match task"
                )
            expected_checkpoint = serving_profile_metadata(model_key)["checkpoint"]
            if metadata.get("model_revision") != expected_checkpoint["revision"]:
                raise ValidationError(
                    f"{path}: Nemotron checkpoint revision does not match task"
                )
        elif expected_execution_profile in EXECUTION_PROFILE_NEMOTRON_FORCE_CONTENT_PROFILES:
            if expected_execution_profile in {
                NEMOTRON_THINKING_COMPAT_EXECUTION_PROFILE,
                NEMOTRON_THINKING_EOS_GUARD_EXECUTION_PROFILE,
                NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE,
            }:
                if (
                    expected_execution_profile == NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE
                    and model_key != "nemotron-super-49b-v1-5-fp8"
                ) or (
                    expected_execution_profile != NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE
                    and model_key not in NEMOTRON_THINKING_COMPAT_MODEL_KEYS
                ):
                    raise ValidationError(f"{path}: thinking compatibility has the wrong model")
                if metadata.get("vllm_structured_outputs_enable_in_reasoning") is not False:
                    raise ValidationError(f"{path}: thinking must precede the structured-output grammar")
                expected_compat = serving_profile_metadata(
                    model_key, execution_profile=expected_execution_profile
                )["model_specific_exceptions"]["model_compatibility"]
                recorded_profile = metadata.get("serving_profile")
                recorded_exceptions = (recorded_profile.get("model_specific_exceptions")
                                       if type(recorded_profile) is dict else None)
                recorded_compat = (recorded_exceptions.get("model_compatibility")
                                   if type(recorded_exceptions) is dict else None)
                if recorded_compat != expected_compat:
                    raise ValidationError(f"{path}: thinking compatibility fingerprints do not match")
            if model_key not in NVIDIA_EXTENSION_MODEL_KEYS:
                raise ValidationError(
                    f"{path}: Nemotron content compatibility profile has the wrong model"
                )
            if (
                expected_execution_profile
                == EXECUTION_PROFILE_NEMOTRON_TEXT_BOUNDARY_COMPAT_2048_V1
                and model_key not in NEMOTRON_TEXT_BOUNDARY_COMPAT_MODEL_KEYS
            ):
                raise ValidationError(
                    f"{path}: Nemotron text-boundary compatibility profile has the wrong model"
                )
            if (
                expected_execution_profile == NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE
                and model_key != "nemotron-super-49b-v1-5-fp8"
            ):
                raise ValidationError(
                    f"{path}: Nemotron JSON handoff profile has the wrong model"
                )
            if metadata.get("vllm_force_nonempty_content") is not True:
                raise ValidationError(
                    f"{path}: Nemotron force_nonempty_content setting is missing"
                )
            if metadata.get("thinking_token_budget") != 2_048:
                raise ValidationError(
                    f"{path}: Nemotron thinking-token budget does not match task"
                )
            if metadata.get("vllm_reasoning_config") != QWEN_REASONING_CONFIG:
                raise ValidationError(
                    f"{path}: Nemotron reasoning boundaries do not match task"
                )
            expected_checkpoint = serving_profile_metadata(model_key)["checkpoint"]
            if metadata.get("model_revision") != expected_checkpoint["revision"]:
                raise ValidationError(
                    f"{path}: Nemotron checkpoint revision does not match task"
                )
            if (
                expected_execution_profile
                == EXECUTION_PROFILE_NEMOTRON_TEXT_BOUNDARY_COMPAT_2048_V1
            ):
                profile_metadata = metadata.get("serving_profile")
                model_exceptions = (
                    profile_metadata.get("model_specific_exceptions")
                    if type(profile_metadata) is dict else None
                )
                model_compatibility = (
                    model_exceptions.get("model_compatibility")
                    if type(model_exceptions) is dict else None
                )
                expected_compatibility = serving_profile_metadata(
                    model_key, execution_profile=expected_execution_profile
                )[
                    "model_specific_exceptions"
                ]["model_compatibility"]["reasoning_end_compatibility"]
                if (
                    type(model_compatibility) is not dict
                    or model_compatibility.get("reasoning_end_compatibility")
                    != expected_compatibility
                ):
                    raise ValidationError(
                        f"{path}: Nemotron parser compatibility fingerprints do not match"
                    )
            elif (
                expected_execution_profile
                == EXECUTION_PROFILE_NEMOTRON_SUPER_STRUCTURED_OUTPUT_2048_V1
            ):
                if model_key not in NEMOTRON_SUPER_STRUCTURED_OUTPUT_MODEL_KEYS:
                    raise ValidationError(
                        f"{path}: structured-output-in-reasoning profile has the wrong model"
                    )
                if metadata.get("vllm_structured_outputs_enable_in_reasoning") is not True:
                    raise ValidationError(
                        f"{path}: structured outputs in reasoning were not enabled"
                    )
                profile_metadata = metadata.get("serving_profile")
                model_exceptions = (
                    profile_metadata.get("model_specific_exceptions")
                    if type(profile_metadata) is dict else None
                )
                model_compatibility = (
                    model_exceptions.get("model_compatibility")
                    if type(model_exceptions) is dict else None
                )
                if (
                    type(model_compatibility) is not dict
                    or model_compatibility.get(
                        "structured_outputs_enable_in_reasoning"
                    ) is not True
                ):
                    raise ValidationError(
                        f"{path}: Super serving-profile metadata is missing the reasoning constraint"
                    )
        elif (
            expected_execution_profile
            == EXECUTION_PROFILE_QWEN36_27B_COMPAT_2048_V1
        ):
            if model_key != "qwen3.6-27b":
                raise ValidationError(
                    f"{path}: Qwen3.6-27B compatibility profile has the wrong model"
                )
            if metadata.get("thinking_token_budget") != 2_048:
                raise ValidationError(
                    f"{path}: Qwen thinking-token budget does not match task"
                )
            if metadata.get("vllm_reasoning_config") != QWEN_REASONING_CONFIG:
                raise ValidationError(
                    f"{path}: Qwen reasoning boundaries do not match task"
                )
            if metadata.get("vllm_qwen_reasoning_eos_guard", False) is not False:
                raise ValidationError(
                    f"{path}: Qwen3.6-27B compatibility profile must not use the EOS guard"
                )
        elif expected_execution_profile in {
            EXECUTION_PROFILE_QWEN_THINKING_HISTORY_EOS_GUARD_2048_V1,
            EXECUTION_PROFILE_QWEN38_THINKING_HISTORY_EOS_GUARD_2048_V1,
        }:
            allowed_models = (
                QWEN_EOS_GUARD_MODEL_KEYS
                if expected_execution_profile
                == EXECUTION_PROFILE_QWEN_THINKING_HISTORY_EOS_GUARD_2048_V1
                else {"qwen3.8-27b"}
            )
            if model_key not in allowed_models:
                raise ValidationError(
                    f"{path}: Qwen EOS-guard profile has the wrong model"
                )
            if metadata.get("thinking_token_budget") != 2_048:
                raise ValidationError(
                    f"{path}: Qwen thinking-token budget does not match task"
                )
            if metadata.get("vllm_reasoning_config") != QWEN_REASONING_CONFIG:
                raise ValidationError(
                    f"{path}: Qwen reasoning boundaries do not match task"
                )
            if metadata.get("vllm_qwen_reasoning_eos_guard") is not True:
                raise ValidationError(
                    f"{path}: Qwen EOS-guard profile must use the EOS guard"
                )
            if metadata.get("vllm_disable_any_whitespace") is not False:
                raise ValidationError(
                    f"{path}: Qwen EOS-guard profile must allow JSON whitespace"
                )
    if metadata.get("model_revision") is None:
        raise ValidationError(f"{path}: model revision was not recorded")
    expected_reasoning_history_mode = REASONING_HISTORY_MODE_BY_MODEL_KEY[model_key]
    if metadata.get("reasoning_history_mode") != expected_reasoning_history_mode:
        raise ValidationError(f"{path}: reasoning-history mode does not match task")
    expected_template_sha256 = (
        REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256_BY_MODEL_KEY.get(model_key)
    )
    recorded_template_sha256 = metadata.get("reasoning_history_template_override_sha256")
    if model_key in DYNAMIC_REASONING_HISTORY_TEMPLATE_HASH_MODEL_KEYS:
        if not isinstance(recorded_template_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", recorded_template_sha256
        ):
            raise ValidationError(f"{path}: reasoning-history template hash is invalid")
    elif recorded_template_sha256 != expected_template_sha256:
        raise ValidationError(f"{path}: reasoning-history template does not match task")
    thinking_trace = metadata.get("thinking_trace")
    expected_replayed = (
        expected_reasoning_history_mode == "all_turns" and memory_condition is None
    )
    if type(thinking_trace) is not dict or thinking_trace.get("replayed") != expected_replayed:
        raise ValidationError(f"{path}: reasoning replay provenance is invalid")
    total_calls = result["summary"]["total_calls"]
    traced_calls = result["summary"]["calls_with_reasoning_summary"]
    if expected_reasoning_history_mode != "all_turns" and traced_calls != 0:
        raise ValidationError(f"{path}: unexpected reasoning trace")
    if activation_capture_profile != ACTIVATION_CAPTURE_PROFILE_NONE:
        try:
            capture_directory_reference = Path(
                capture_metadata.get("capture_directory")
            )
        except TypeError as exc:
            raise ValidationError(
                f"{path}: activation capture directory is invalid"
            ) from exc
        if (
            capture_directory_reference.is_absolute()
            or ".." in capture_directory_reference.parts
        ):
            raise ValidationError(
                f"{path}: activation capture directory reference is unsafe"
            )
        capture_directory = (
            path.parent / capture_directory_reference
        ).resolve()
        if not capture_directory.is_relative_to(path.parent.resolve()):
            raise ValidationError(
                f"{path}: activation capture directory escapes output directory"
            )
        original_capture_directory = capture_metadata.get(
            "capture_directory_original_absolute"
        )
        if (
            type(original_capture_directory) is not str
            or not Path(original_capture_directory).is_absolute()
        ):
            raise ValidationError(
                f"{path}: original activation capture directory is invalid"
            )
        manifest_path = activation_manifest_for_run(
            capture_directory,
            path,
        ).resolve()
        manifest_paths = {
            call["activation_capture"]["manifest_path"]
            for round_result in result["rounds"]
            for call in round_result["calls"]
            if call.get("decision_type", "llm") == "llm"
            and type(call.get("activation_capture")) is dict
            and type(call["activation_capture"].get("manifest_path")) is str
        }
        if total_calls == 0:
            if manifest_paths:
                raise ValidationError(
                    f"{path}: zero-call run has activation call references"
                )
        elif len(manifest_paths) != 1:
            raise ValidationError(
                f"{path}: activation calls do not reference one manifest"
            )
        for recorded_manifest in manifest_paths:
            relative_manifest = Path(recorded_manifest)
            if relative_manifest.is_absolute() or ".." in relative_manifest.parts:
                raise ValidationError(f"{path}: activation manifest path is unsafe")
            resolved_manifest = (path.parent / relative_manifest).resolve()
            if resolved_manifest != manifest_path:
                raise ValidationError(
                    f"{path}: activation call references the wrong manifest"
                )
        try:
            bundle = validate_activation_bundle(path, manifest_path=manifest_path)
        except ActivationValidationError as exc:
            raise ValidationError(f"{path}: invalid activation bundle: {exc}") from exc
        expected_profile = build_capture_profile(
            num_layers=ACTIVATION_MODEL_SHAPE_BY_KEY[model_key][0],
            hidden_size=ACTIVATION_MODEL_SHAPE_BY_KEY[model_key][1],
            layer_names=[
                f"{ACTIVATION_LAYER_PATH_BY_KEY[model_key]}.{index}"
                for index in range(ACTIVATION_MODEL_SHAPE_BY_KEY[model_key][0])
            ],
            profile_id=activation_capture_profile,
        )
        if bundle["manifest"].get("capture_profile") != expected_profile:
            raise ValidationError(
                f"{path}: activation manifest capture profile does not match task"
            )
    return result


def find_valid_artifact(
    output_dir: Path,
    *,
    task: Task,
    model_key: str,
    instruction_variant: str,
    campaign_id: str,
    max_output_tokens: int,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    expected_execution_profile: str | None = None,
    prompt_condition: str | None = None,
    memory_condition: str | None = None,
    campaign_design: str = CAMPAIGN_DESIGN_SUPPORT_GRID,
    expected_serving_profile: str | None = None,
    activation_capture_profile: str = ACTIVATION_CAPTURE_PROFILE_NONE,
    expected_sampling_mode: str = SAMPLING_MODE_UNIFORM,
    request_retry_profile: str = REQUEST_RETRY_PROFILE_NONE,
    expected_prefix_cache_mode: str | None = None,
    expected_max_parallel_games: int | None = None,
    expected_vllm_max_num_seqs: int | None = None,
) -> tuple[Path, dict[str, Any]] | None:
    valid: list[tuple[Path, dict[str, Any]]] = []
    for candidate in artifact_candidates(output_dir, campaign_id, model_key, task):
        try:
            result = validate_task_artifact(
                candidate,
                task=task,
                model_key=model_key,
                instruction_variant=instruction_variant,
                campaign_id=campaign_id,
                max_output_tokens=max_output_tokens,
                prompt_version=prompt_version,
                prompt_condition=prompt_condition,
                memory_condition=memory_condition,
                expected_execution_profile=expected_execution_profile,
                activation_capture_profile=activation_capture_profile,
                expected_sampling_mode=expected_sampling_mode,
                request_retry_profile=request_retry_profile,
                expected_prefix_cache_mode=expected_prefix_cache_mode,
                expected_max_parallel_games=expected_max_parallel_games,
                expected_vllm_max_num_seqs=expected_vllm_max_num_seqs,
                campaign_design=campaign_design,
                expected_serving_profile=expected_serving_profile,
            )
        except ValidationError:
            continue
        valid.append((candidate, result))
    if len(valid) > 1:
        candidates = ", ".join(str(path) for path, _ in valid)
        raise ValidationError(f"duplicate valid artifacts for task: {candidates}")
    return valid[0] if valid else None


def find_valid_artifact_for_args(
    args: argparse.Namespace, task: Task
) -> tuple[Path, dict[str, Any]] | None:
    """Apply the runner's complete artifact identity when looking up a task."""
    return find_valid_artifact(
        args.output_dir,
        task=task,
        model_key=args.model_key,
        instruction_variant=args.instruction_variant,
        campaign_id=args.campaign_id,
        max_output_tokens=args.max_output_tokens,
        prompt_version=args.prompt_version,
        prompt_condition=args.prompt_condition,
        memory_condition=args.memory_condition,
        campaign_design=args.campaign_design,
        expected_serving_profile=args.serving_profile,
        activation_capture_profile=args.activation_capture_profile,
        expected_execution_profile=args.execution_profile,
        expected_sampling_mode=args.sampling_mode,
        request_retry_profile=args.request_retry_profile,
        expected_prefix_cache_mode=args.prefix_cache_mode,
        expected_max_parallel_games=args.max_parallel_games,
        expected_vllm_max_num_seqs=args.vllm_max_num_seqs,
    )


def task_record(task: Task) -> dict[str, int]:
    return {
        "initial_correct_support": task.initial_correct_support,
        "replicate": task.replicate,
        "seed": task.seed,
    }


def campaign_retry_summary(outcomes: list[dict[str, Any]]) -> dict[str, int]:
    summary = {
        "total_request_attempts": 0,
        "accepted_attempts": 0,
        "rejected_attempts": 0,
        "seed_changes": 0,
        "exhausted_runs": 0,
        "rejected_prompt_tokens": 0,
        "rejected_completion_tokens": 0,
    }
    for outcome in outcomes:
        if outcome.get("status") in {"complete", "already_complete"}:
            retry = outcome.get("summary", {}).get("request_retry", {})
            for field in (
                "total_request_attempts",
                "accepted_attempts",
                "rejected_attempts",
                "seed_changes",
            ):
                value = retry.get(field, 0)
                if type(value) is int:
                    summary[field] += value
            usage = retry.get("rejected_attempt_usage", {})
            if type(usage) is dict:
                summary["rejected_prompt_tokens"] += usage.get(
                    "prompt_tokens", 0
                )
                summary["rejected_completion_tokens"] += usage.get(
                    "completion_tokens", 0
                )
            continue
        ledger = outcome.get("request_attempts", [])
        if type(ledger) is not list:
            continue
        summary["total_request_attempts"] += len(ledger)
        summary["accepted_attempts"] += sum(
            attempt.get("status") == "accepted" for attempt in ledger
        )
        summary["rejected_attempts"] += sum(
            attempt.get("status") == "rejected" for attempt in ledger
        )
        grouped: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
        for attempt in ledger:
            grouped.setdefault(
                (attempt.get("round"), attempt.get("agent")), []
            ).append(attempt)
            if attempt.get("status") == "rejected":
                usage = attempt.get("usage")
                if type(usage) is dict:
                    summary["rejected_prompt_tokens"] += usage.get(
                        "prompt_tokens", 0
                    )
                    summary["rejected_completion_tokens"] += usage.get(
                        "completion_tokens", 0
                    )
        summary["seed_changes"] += sum(
            attempts[index].get("request_seed")
            != attempts[index - 1].get("request_seed")
            for attempts in grouped.values()
            for index in range(1, len(attempts))
        )
        summary["exhausted_runs"] += int(outcome.get("retry_exhausted") is True)
    return summary


def activation_manifest_for_run(capture_dir: Path, run_path: Path) -> Path:
    legacy_name = f"{run_path.stem}-activation-manifest.json"
    if component_fits(
        legacy_name,
        max_bytes=ACTIVATION_MANIFEST_FILENAME_MAX_BYTES,
    ):
        return capture_dir / legacy_name
    run_digest = hashlib.sha256(os.fsencode(run_path.name)).hexdigest()
    return capture_dir / f"activation-manifest-{run_digest}.json"


def activation_manifest_tensor_bytes(manifest: dict[str, Any]) -> int:
    """Return the total tensor bytes recorded by either capture format."""
    total = 0
    for record in manifest["records"]:
        if "files" in record:
            total += sum(
                descriptor["size_bytes"]
                for descriptor in record["files"].values()
            )
        else:
            total += record["file"]["size_bytes"]
    return total


def _is_lowercase_sha256(value: Any) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _all_call_records(result: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    calls: list[tuple[int, dict[str, Any]]] = []
    for round_result in result.get("rounds", []):
        if type(round_result) is not dict:
            continue
        round_index = round_result.get("round")
        if type(round_index) is not int or round_index <= 0:
            continue
        for call in round_result.get("calls", []):
            if type(call) is dict:
                calls.append((round_index, call))
    pending = result.get("pending_round")
    if type(pending) is dict and type(pending.get("round")) is int:
        for call in pending.get("calls", []):
            if type(call) is dict:
                calls.append((pending["round"], call))
    return calls


def _all_request_attempts(
    result: dict[str, Any],
) -> list[tuple[int, int, dict[str, Any]]]:
    attempts: list[tuple[int, int, dict[str, Any]]] = []
    for round_index, call in _all_call_records(result):
        agent_index = call.get("agent")
        if type(agent_index) is not int:
            continue
        for attempt in call.get("request_attempts", []):
            if type(attempt) is dict:
                attempts.append((round_index, agent_index, attempt))
    pending = result.get("pending_round")
    if type(pending) is dict and type(pending.get("round")) is int:
        for error in pending.get("errors", []):
            if type(error) is not dict or type(error.get("agent")) is not int:
                continue
            for attempt in error.get("request_attempts", []):
                if type(attempt) is dict:
                    attempts.append((pending["round"], error["agent"], attempt))
    return attempts


def _attempt_ledger_from_partial_run(run_path: Path) -> list[dict[str, Any]]:
    try:
        result = json.loads(run_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if type(result) is not dict:
        return []
    return [
        {"round": round_index, "agent": agent_index, **attempt}
        for round_index, agent_index, attempt in _all_request_attempts(result)
    ]


def finalize_activation_artifacts(
    *,
    run_path: Path,
    result: dict[str, Any],
    task: Task,
    model_key: str,
    capture_dir: Path,
    capture_profile_id: str,
    status: str,
) -> dict[str, Any]:
    """Convert worker spools into the formal per-run activation bundle."""
    if status not in {"complete", "failed"}:
        raise ValueError("activation manifest status must be complete or failed")
    capture_dir = capture_dir.resolve()
    run_parent = run_path.parent.resolve()
    if not capture_dir.is_relative_to(run_parent):
        raise ActivationArtifactError(
            "activation capture directory must be inside the run output directory"
        )
    manifest_path = activation_manifest_for_run(capture_dir, run_path)
    num_layers, hidden_size = ACTIVATION_MODEL_SHAPE_BY_KEY[model_key]
    layer_prefix = ACTIVATION_LAYER_PATH_BY_KEY[model_key]
    profile = build_capture_profile(
        num_layers=num_layers,
        hidden_size=hidden_size,
        layer_names=[f"{layer_prefix}.{index}" for index in range(num_layers)],
        profile_id=capture_profile_id,
    )
    try:
        writer = ActivationManifestWriter.create(
            run_path=run_path,
            run=result,
            capture_profile=profile,
            manifest_path=manifest_path,
        )
    except Exception as exc:
        # If publication reached disk before a durability or caller error,
        # never leave the visible manifest claiming to be in progress.
        try:
            existing_manifest = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
            if (
                type(existing_manifest) is dict
                and existing_manifest.get("status") == "in_progress"
            ):
                existing_manifest["status"] = "failed"
                existing_manifest["finished_at"] = utc_now()
                existing_manifest["finalization_error"] = {
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
                existing_manifest.setdefault("run", {})["sha256"] = sha256_file(
                    run_path
                )
                atomic_write_json(manifest_path, existing_manifest)
        except Exception:
            pass
        raise

    known_response_ids: set[str] = set()
    try:
        execution = result.get("config", {}).get("execution_metadata")
        if type(execution) is not dict:
            raise ActivationArtifactError(
                "run execution metadata is missing during activation finalization"
            )
        retry_metadata = execution.get("request_retry")
        retry_profile = (
            retry_metadata.get("profile")
            if type(retry_metadata) is dict
            else REQUEST_RETRY_PROFILE_NONE
        )
        retry_policy = request_retry_policy(retry_profile)
        for round_index, agent_index, attempt in _all_request_attempts(result):
            if attempt.get("status") != "rejected":
                continue
            attempt_number = attempt.get("attempt")
            request_id = attempt.get("request_id")
            if type(attempt_number) is not int or type(request_id) is not str:
                raise ActivationArtifactError("rejected request identity is invalid")
            response_id = f"chatcmpl-{request_id}"
            candidate = activation_capture_reference(
                capture_dir,
                response_id,
                capture_profile=capture_profile_id,
            )
            capture_exists = (
                candidate.tensor_path.exists()
                or candidate.metadata_path.exists()
                or (
                    candidate.prompt_end_tensor_path is not None
                    and candidate.prompt_end_tensor_path.exists()
                )
            )
            capture_record = None
            if capture_exists:
                capture_files = {}
                if candidate.tensor_path.exists():
                    capture_files["pre_action_tensor"] = {
                        "path": candidate.tensor_path.name,
                        "size_bytes": candidate.tensor_path.stat().st_size,
                        "sha256": sha256_file(candidate.tensor_path),
                    }
                if candidate.metadata_path.exists():
                    capture_files["metadata"] = {
                        "path": candidate.metadata_path.name,
                        "size_bytes": candidate.metadata_path.stat().st_size,
                        "sha256": sha256_file(candidate.metadata_path),
                    }
                if (
                    candidate.prompt_end_tensor_path is not None
                    and candidate.prompt_end_tensor_path.exists()
                ):
                    capture_files["prompt_end_tensor"] = {
                        "path": candidate.prompt_end_tensor_path.name,
                        "size_bytes": candidate.prompt_end_tensor_path.stat().st_size,
                        "sha256": sha256_file(candidate.prompt_end_tensor_path),
                    }
                capture_record = {
                    "request_id": candidate.request_id,
                    "files": capture_files,
                }
            writer.add_rejected_request_attempt(
                {
                    "round": round_index,
                    "agent": agent_index,
                    "attempt": attempt_number,
                    "request_id": request_id,
                    "request_seed": attempt.get("request_seed"),
                    "error_classification": attempt.get(
                        "error_classification"
                    ),
                    "capture": capture_record,
                }
            )
            known_response_ids.add(response_id)
        for round_index, call in _all_call_records(result):
            if call.get("decision_type", "llm") != "llm":
                if call.get("activation_capture") is not None:
                    raise ActivationArtifactError(
                        f"round {round_index}, agent {call.get('agent')}: "
                        "policy call has activation metadata"
                    )
                continue
            preliminary = call.get("activation_capture")
            if type(preliminary) is not dict:
                if status == "complete":
                    raise ActivationArtifactError(
                        f"round {round_index}, agent {call.get('agent')}: "
                        "activation capture is missing"
                    )
                continue
            response_id = call.get("response_id")
            agent_index = call.get("agent")
            if type(response_id) is not str or type(agent_index) is not int:
                raise ActivationArtifactError("captured call identity is invalid")
            call_attempts = call.get("request_attempts")
            if retry_profile == REQUEST_RETRY_PROFILE_NONE:
                accepted_attempt_number = 1
                expected_request_seed = request_seed_for_round(
                    sampling_seed=task.seed,
                    agent_index=agent_index,
                    round_number=round_index,
                )
            else:
                if type(call_attempts) is not list or not call_attempts:
                    raise ActivationArtifactError("captured call retry ledger is missing")
                accepted_attempt = call_attempts[-1]
                if (
                    type(accepted_attempt) is not dict
                    or accepted_attempt.get("status") != "accepted"
                ):
                    raise ActivationArtifactError(
                        "captured call has no accepted final attempt"
                    )
                accepted_attempt_number = accepted_attempt.get("attempt")
                expected_request_seed = accepted_attempt.get("request_seed")
            expected_response_id = "chatcmpl-" + build_activation_request_id(
                namespace=run_path.stem,
                sampling_seed=task.seed,
                agent_index=agent_index,
                round_number=round_index,
                request_attempt=accepted_attempt_number,
                capture_profile=capture_profile_id,
            )
            if response_id != expected_response_id:
                raise ActivationArtifactError(
                    f"round {round_index}, agent {agent_index}: "
                    "activation response id mismatch"
                )
            worker_reference = activation_capture_reference(
                capture_dir,
                response_id,
                capture_profile=capture_profile_id,
            )
            expected_paths = worker_reference.as_dict()
            for field, expected in expected_paths.items():
                if preliminary.get(field) != expected:
                    raise ActivationArtifactError(
                        f"round {round_index}, agent {agent_index}: "
                        f"worker reference {field} mismatch"
                    )
            try:
                worker_metadata = validate_activation_capture(
                    worker_reference,
                    expected_action=call.get("action"),
                )
            except ValueError as exc:
                raise ActivationArtifactError(
                    f"round {round_index}, agent {agent_index}: {exc}"
                ) from exc
            expected_worker_values = {
                "agent_index": agent_index,
                "round_number": round_index,
                "model_key": model_key,
                "served_model": MODEL_BY_KEY[model_key],
                "checkpoint": execution.get("model_path"),
                "model_architecture": ACTIVATION_MODEL_ARCHITECTURE_BY_KEY[
                    model_key
                ],
                "vllm_version": execution.get("vllm_version"),
                "tensor_parallel_size": ACTIVATION_TENSOR_PARALLEL_SIZE_BY_KEY[
                    model_key
                ],
                "worker_rank": 0,
                "decision_point": ACTIVATION_DECISION_POINT,
                "token_alignment": ACTIVATION_TOKEN_ALIGNMENT,
                "shape": [num_layers, hidden_size],
                "layer_indices": list(range(1, num_layers + 1)),
            }
            if capture_profile_id == DEFAULT_CAPTURE_PROFILE:
                expected_worker_values.update(
                    {
                        "capture_profile": DEFAULT_CAPTURE_PROFILE,
                        "prompt_end_decision_point": PROMPT_END_DECISION_POINT,
                        "prompt_end_token_alignment": PROMPT_END_TOKEN_ALIGNMENT,
                        "prompt_end_predicts_completion_token_index": 0,
                        "prompt_end_shape": [num_layers, hidden_size],
                        "prompt_end_tensor_key": "residual_stream",
                        "prompt_end_dtype": "bfloat16",
                    }
                )
            for field, expected in expected_worker_values.items():
                if worker_metadata.get(field) != expected:
                    raise ActivationArtifactError(
                        f"round {round_index}, agent {agent_index}: "
                        f"worker metadata {field} mismatch"
                    )
            if preliminary.get("request_seed") != expected_request_seed:
                raise ActivationArtifactError(
                    f"round {round_index}, agent {agent_index}: "
                    "request seed mismatch"
                )
            for token_hash_field in (
                "prompt_token_ids_sha256",
                "completion_token_ids_sha256",
            ):
                if not _is_lowercase_sha256(preliminary.get(token_hash_field)):
                    raise ActivationArtifactError(
                        f"round {round_index}, agent {agent_index}: "
                        f"{token_hash_field} is invalid"
                    )
            preliminary_alignment_fields = (
                "target_token_id",
                "target_completion_token_index",
                "structured_output_start_completion_token_index",
                "structured_output_token_count",
                "target_structured_token_index",
            )
            for field in preliminary_alignment_fields:
                if preliminary.get(field) != worker_metadata.get(field):
                    raise ActivationArtifactError(
                        f"round {round_index}, agent {agent_index}: "
                        f"preliminary {field} does not match worker metadata"
                    )
            completion_token_index = worker_metadata[
                "target_completion_token_index"
            ]
            if (
                type(completion_token_index) is not int
                or completion_token_index < 0
            ):
                raise ActivationArtifactError(
                    f"round {round_index}, agent {agent_index}: "
                    "action token index is invalid"
                )
            output_tokens = call.get("usage", {}).get("output_tokens")
            if (
                type(output_tokens) is not int
                or completion_token_index >= output_tokens
                or worker_metadata[
                    "structured_output_start_completion_token_index"
                ]
                + worker_metadata["structured_output_token_count"]
                > output_tokens
            ):
                raise ActivationArtifactError(
                    f"round {round_index}, agent {agent_index}: "
                    "action token index is outside the completion"
                )
            descriptor = {
                "sha256": worker_metadata["tensor_sha256"],
                "size_bytes": worker_metadata["tensor_bytes"],
                "tensor_key": worker_metadata["tensor_key"],
                "dtype": "BF16",
                "shape": worker_metadata["shape"],
            }
            prompt_end_descriptor = None
            prompt_end_target = None
            if capture_profile_id == DEFAULT_CAPTURE_PROFILE:
                prompt_token_count = preliminary.get("prompt_token_count")
                prompt_token_index = preliminary.get(
                    "prompt_end_prompt_token_index"
                )
                prompt_token_id = preliminary.get("prompt_end_token_id")
                predicts_index = preliminary.get(
                    "prompt_end_predicts_completion_token_index"
                )
                if (
                    type(prompt_token_count) is not int
                    or prompt_token_count <= 0
                    or prompt_token_index != prompt_token_count - 1
                    or type(prompt_token_id) is not int
                    or prompt_token_id < 0
                    or predicts_index != 0
                ):
                    raise ActivationArtifactError(
                        f"round {round_index}, agent {agent_index}: "
                        "prompt-end token alignment is invalid"
                    )
                prompt_end_descriptor = {
                    "sha256": worker_metadata["prompt_end_tensor_sha256"],
                    "size_bytes": worker_metadata["prompt_end_tensor_bytes"],
                    "tensor_key": worker_metadata["prompt_end_tensor_key"],
                    "dtype": "BF16",
                    "shape": worker_metadata["prompt_end_shape"],
                }
                prompt_end_target = {
                    "prompt_token_count": prompt_token_count,
                    "prompt_token_index": prompt_token_index,
                    "token_id": prompt_token_id,
                    "predicts_completion_token_index": predicts_index,
                }
            canonical_reference = make_activation_reference(
                run_path=run_path,
                manifest_path=manifest_path,
                tensor_path=worker_reference.tensor_path,
                capture_id=response_id,
                tensor_descriptor=descriptor,
                capture_profile=capture_profile_id,
                prompt_end_tensor_path=worker_reference.prompt_end_tensor_path,
                prompt_end_tensor_descriptor=prompt_end_descriptor,
            )
            call["activation_capture"] = canonical_reference
            record = {
                    "capture_id": response_id,
                    "round": round_index,
                    "agent": agent_index,
                    "action": call["action"],
                    "response_id": response_id,
                    "request_seed": expected_request_seed,
                    "target": {
                        "completion_token_index": completion_token_index,
                        "token_id": worker_metadata["target_token_id"],
                        "decoded_fragment": worker_metadata[
                            "target_token_text"
                        ],
                        "structured_token_index": worker_metadata[
                            "target_structured_token_index"
                        ],
                        "token_character_span": worker_metadata[
                            "target_token_character_span"
                        ],
                        "action_value": call["action"],
                        "action_value_character_span": worker_metadata[
                            "action_value_character_span"
                        ],
                        "action_value_overlapping_completion_token_span": worker_metadata[
                            "action_value_overlapping_completion_token_span"
                        ],
                        "action_value_overlapping_token_ids": worker_metadata[
                            "action_value_overlapping_token_ids"
                        ],
                    },
                    "prompt_token_ids_sha256": preliminary.get(
                        "prompt_token_ids_sha256"
                    ),
                    "completion_token_ids_sha256": preliminary.get(
                        "completion_token_ids_sha256"
                    ),
                    "worker_metadata": worker_metadata,
                }
            if capture_profile_id == DEFAULT_CAPTURE_PROFILE:
                assert worker_reference.prompt_end_tensor_path is not None
                assert prompt_end_descriptor is not None
                assert prompt_end_target is not None
                record["prompt_end_target"] = prompt_end_target
                record["files"] = {
                    "pre_action": {
                        "path": worker_reference.tensor_path.name,
                        **descriptor,
                    },
                    "prompt_end": {
                        "path": worker_reference.prompt_end_tensor_path.name,
                        **prompt_end_descriptor,
                    },
                }
            else:
                record["file"] = {
                    "path": worker_reference.tensor_path.name,
                    **descriptor,
                }
            writer.add_record(record)
            known_response_ids.add(response_id)

        atomic_write_json(run_path, result)

        # Preserve worker outputs that reached disk but were not checkpointed
        # into the run (for example, after a hard interruption).  They can
        # never be silently counted as completed observations.
        source_index = result.get("source_index")
        if type(source_index) is int:
            namespace = run_path.stem
            for round_number in range(1, NUM_ROUNDS):
                for agent_index in range(num_agents_for_campaign_design(args.campaign_design)):
                    if agent_index == source_index:
                        continue
                    for attempt_number in range(1, retry_policy.max_attempts + 1):
                        request_id = "chatcmpl-" + build_activation_request_id(
                            namespace=namespace,
                            sampling_seed=task.seed,
                            agent_index=agent_index,
                            round_number=round_number,
                            request_attempt=attempt_number,
                            capture_profile=capture_profile_id,
                        )
                        if request_id in known_response_ids:
                            continue
                        candidate = activation_capture_reference(
                            capture_dir,
                            request_id,
                            capture_profile=capture_profile_id,
                        )
                        if (
                            candidate.tensor_path.exists()
                            or candidate.metadata_path.exists()
                            or (
                                candidate.prompt_end_tensor_path is not None
                                and candidate.prompt_end_tensor_path.exists()
                            )
                        ):
                            writer.add_unlinked_capture(candidate.as_dict())
        return writer.finalize(run_path=run_path, status=status)
    except Exception as exc:
        # A capture failure must leave an explicit, non-countable manifest even
        # if it happens before every worker spool can be canonicalized.
        try:
            writer.add_unlinked_capture(
                {
                    "kind": "activation_finalization_error",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            )
        except ActivationArtifactError:
            pass
        try:
            writer.finalize(run_path=run_path, status="failed")
        except ActivationArtifactError:
            pass
        raise


def parse_args(
    argv: list[str], *, additional_campaign_designs: tuple[str, ...] = (),
    additional_serving_profiles: tuple[str, ...] = (), parser_hook: Any = None,
) -> argparse.Namespace:
    """Parse shared serving flags, optionally extending a separate campaign CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    from consensus_dynamics.prompt_ablations import CONDITIONS
    parser.add_argument("--prompt-condition", choices=CONDITIONS)
    parser.add_argument("--memory-condition", choices=MEMORY_TREATMENTS)
    parser.add_argument(
        "--four-condition-schedule",
        choices=FOUR_CONDITION_SCHEDULES,
        default=FOUR_CONDITION_SCHEDULE_FULL_V1,
        help="registered schedule for prompt-condition robustness cells",
    )
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model-key", choices=MODEL_KEYS, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument(
        "--request-retry-profile",
        choices=REQUEST_RETRY_PROFILES,
        default=DEFAULT_REQUEST_RETRY_PROFILE,
    )
    parser.add_argument(
        "--prefix-cache-mode",
        choices=PREFIX_CACHE_MODES,
        default=None,
    )
    parser.add_argument(
        "--execution-profile",
        choices=EXECUTION_PROFILES,
        default=EXECUTION_PROFILE_STANDARD,
    )
    parser.add_argument(
        "--activation-capture-profile",
        choices=ACTIVATION_CAPTURE_PROFILES,
        default=ACTIVATION_CAPTURE_PROFILE_NONE,
    )
    parser.add_argument("--activation-capture-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "manual"))
    parser.add_argument(
        "--instruction-variant",
        choices=INSTRUCTION_VARIANTS,
        default=INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
    )
    parser.add_argument(
        "--prompt-version",
        choices=PROMPT_VERSIONS,
        default=DEFAULT_PROMPT_VERSION,
    )
    parser.add_argument(
        "--campaign-design",
        choices=(*CAMPAIGN_DESIGNS, *additional_campaign_designs),
        default=CAMPAIGN_DESIGN_SUPPORT_GRID,
    )
    parser.add_argument(
        "--serving-profile",
        choices=(SERVING_PROFILE_OPEN_WEIGHT_COMPARISON_V1, *additional_serving_profiles),
        default=None,
        help="registered serving profile for a versioned campaign",
    )
    parser.add_argument(
        "--replicates",
        type=int,
        help="number of the registered design's seed-coupled replicates to run",
    )
    parser.add_argument(
        "--task-cells",
        help="comma-separated support:replicate cells from a registered fixed-horizon design",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=SAMPLING_MODES,
        default=DEFAULT_SAMPLING_MODE,
    )
    parser.add_argument("--max-output-tokens", type=int, required=True)
    parser.add_argument("--thinking", choices=("native", "disabled"), required=True)
    parser.add_argument(
        "--thinking-interface",
        choices=("legacy", "qwen", "gpt-oss"),
        required=True,
    )
    parser.add_argument("--thinking-token-budget", type=int)
    parser.add_argument(
        "--reasoning-history-mode",
        choices=("all_turns", "actions_only"),
        required=True,
    )
    parser.add_argument("--reasoning-history-template-override-sha256")
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "xhigh"),
        default="none",
    )
    parser.add_argument("--vllm-model-runner", choices=("v1", "v2"), required=True)
    parser.add_argument(
        "--vllm-execution-mode",
        choices=("compiled", "eager"),
        required=True,
    )
    parser.add_argument("--vllm-max-model-len", type=int, required=True)
    parser.add_argument(
        "--vllm-max-num-seqs",
        type=positive_int,
        default=DEFAULT_VLLM_MAX_NUM_SEQS,
        help="maximum number of sequences scheduled concurrently by vLLM",
    )
    parser.add_argument("--vllm-tensor-parallel-size", type=int, required=True)
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--vllm-structured-output-backend", required=True)
    parser.add_argument("--vllm-disable-any-whitespace", action="store_true")
    parser.add_argument("--vllm-reasoning-config", type=json.loads)
    parser.add_argument("--vllm-qwen-reasoning-eos-guard", action="store_true")
    parser.add_argument(
        "--max-parallel-games",
        type=positive_int,
        default=DEFAULT_MAX_PARALLEL_GAMES,
        help="maximum number of independent games advanced concurrently",
    )
    parser.add_argument("--dry-run", action="store_true")
    if parser_hook is not None:
        parser_hook(parser)
    args = parser.parse_args(argv)
    if args.prefix_cache_mode is None:
        args.prefix_cache_mode = (
            "auto"
            if "v2-pipeline-20260905-dedicated-gpu-r4" in args.campaign_id
            else DEFAULT_PREFIX_CACHE_MODE
        )
    return args


def validate_prompt_campaign_id(
    campaign_id: str, instruction_variant: str, prompt_version: str
) -> None:
    """Keep versioned prompt campaigns distinct from legacy execution-profile IDs."""
    objective = (
        "individual"
        if instruction_variant == INSTRUCTION_VARIANT_INDIVIDUAL_GOAL
        else "collective"
    )
    markers_by_version = {
        PROMPT_VERSION_V3: (
            "-collective-objective-v3-",
            "-individual-objective-v3-",
        ),
        PROMPT_VERSION_V4: (
            "-collective-objective-v4-",
            "-individual-objective-v4-",
        ),
        PROMPT_VERSION_V5: (
            "-collective-objective-v5-",
            "-individual-objective-v5-",
        ),
        GEMMA_SHARED_OBJECTIVE_V6_PROMPT_VERSION: (
            "-collective-objective-v6-",
            "-individual-objective-v6-",
        ),
        pnas_v10.PROMPT_VERSION: ("-collective-objective-v10-", "-individual-objective-v10-"),
        pnas_v7.PROMPT_VERSION: (
            "-collective-objective-v7-",
            "-individual-objective-v7-",
        ),
    }
    all_markers = tuple(
        marker
        for version_markers in markers_by_version.values()
        for marker in version_markers
    )
    padded_id = f"-{campaign_id}-"
    if prompt_version in markers_by_version:
        expected = f"-{objective}-objective-{prompt_version}-"
        if expected not in padded_id or any(
            marker in padded_id
            for marker in all_markers
            if marker != expected
        ):
            raise ValueError(
                f"prompt {prompt_version} campaign id must contain {expected.strip('-')!r}"
            )
    elif any(
        marker in padded_id
        for marker in all_markers
    ):
        raise ValueError(
            "versioned prompt campaign id requires the matching --prompt-version"
        )


def main(argv: list[str] | None = None) -> int:
    argument_list = list(sys.argv[1:] if argv is None else argv)
    if not any(flag in argument_list for flag in ("-h", "--help")):
        identity = argparse.ArgumentParser(add_help=False)
        identity.add_argument("--prompt-version")
        identity.add_argument("--campaign-design")
        selected, _ = identity.parse_known_args(argument_list)
        if selected.prompt_version != "v10" or selected.campaign_design not in PNAS_V10_BASELINE_DESIGNS:
            raise ValueError("the dedicated V10 grid accepts only explicit V10 baseline designs and prompt v10")
    args = parse_args(argument_list)
    if args.campaign_design in PNAS_V7_BASELINE_DESIGNS:
        pnas_v7.check_prompt_contract()
    if args.campaign_design in PNAS_V7_BASELINE_DESIGNS and (
        args.prompt_version != pnas_v7.PROMPT_VERSION
        or args.instruction_variant != INSTRUCTION_VARIANT_INDIVIDUAL_GOAL
        or args.prompt_condition is not None
        or args.memory_condition is not None
        or args.activation_capture_profile != ACTIVATION_CAPTURE_PROFILE_NONE
        or args.activation_capture_dir is not None
        or args.replicates != len(pnas_v7.SEEDS)
    ):
        raise SystemExit(
            "PNAS V7 baseline designs require prompt v7, individual_goal, "
            "the complete registered ten-seed schedule, and no treatments or activations"
        )
    if args.campaign_design in PNAS_V10_BASELINE_DESIGNS:
        pnas_v10.check_prompt_contract()
    if args.campaign_design == pnas_v10.CLUE_DESIGN:
        pnas_v10.check_clue_contract()
    if args.campaign_design == pnas_v10.RISK_MAJORITY_DESIGN:
        pnas_v10.check_risk_majority_contract()
    if args.campaign_design in PNAS_V10_BASELINE_DESIGNS and (
        args.prompt_version != pnas_v10.PROMPT_VERSION
        or args.instruction_variant != INSTRUCTION_VARIANT_INDIVIDUAL_GOAL
        or (args.prompt_condition != pnas_v10.CAUTION_CONDITION if args.campaign_design == pnas_v10.RISK_MAJORITY_DESIGN
            else args.prompt_condition not in pnas_v10.CLUES if args.campaign_design == pnas_v10.CLUE_DESIGN
            else args.prompt_condition is not None)
        or args.memory_condition is not None
        or args.activation_capture_profile != ACTIVATION_CAPTURE_PROFILE_NONE
        or args.activation_capture_dir is not None
        or args.replicates != len(replicate_seeds_for_campaign_design(args.campaign_design))
    ):
        raise SystemExit(
            "PNAS V10 baseline designs require prompt v10, individual_goal, "
            "the complete registered ten-seed schedule, and no treatments or activations"
        )
    if args.campaign_design in population_scaling.POPULATION_BY_DESIGN and (
        args.instruction_variant != INSTRUCTION_VARIANT_INDIVIDUAL_GOAL or args.memory_condition is not None
        or args.prompt_condition is not None):
        raise SystemExit("population scaling supports only the registered individual V2 design")
    if args.memory_condition is not None and (
        args.prompt_version != PROMPT_VERSION_V2
        or args.campaign_design != CAMPAIGN_DESIGN_OPEN_WEIGHT_COMPARISON_50_V1
        or args.prompt_condition is not None
        or args.instruction_variant not in INSTRUCTION_VARIANTS
    ):
        raise SystemExit(
            "memory treatments require canonical v2 on the registered 50-game comparison schedule"
        )
    if args.execution_profile == NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE and (
        args.model_key != "nemotron-super-49b-v1-5-fp8"
        or args.memory_condition not in MEMORY_TREATMENTS
        or args.campaign_design != CAMPAIGN_DESIGN_OPEN_WEIGHT_COMPARISON_50_V1
    ):
        raise SystemExit(
            "Nemotron handoff v4 is restricted to Super canonical-v2 memory campaigns"
        )
    if args.execution_profile == EXECUTION_PROFILE_NEMOTRON_SUPER_STRUCTURED_OUTPUT_2048_V1:
        raise SystemExit("Retired diagnostic profile suppressed thinking; validation only")
    if args.execution_profile == NEMOTRON_THINKING_COMPAT_EXECUTION_PROFILE:
        raise SystemExit("Retired v2 smoke profile did not close unmarked thinking; validation only")
    try:
        validate_prompt_campaign_id(
            args.campaign_id, args.instruction_variant, args.prompt_version
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.campaign_design in FIXED_HORIZON_DESIGNS:
        spec = VLLM_MODEL_SPECS[args.model_key]
        expected_profile = serving_config_for_model(args.model_key)
        expected_execution_profile = expected_profile.execution_profile
        if args.execution_profile == NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE:
            expected_execution_profile = NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE
        expected_prompt_version = {
            CAMPAIGN_DESIGN_OPEN_WEIGHT_COMPARISON_50_V1: PROMPT_VERSION_V2,
            CAMPAIGN_DESIGN_OPEN_WEIGHT_V3_COMPARISON_50_V1: PROMPT_VERSION_V3,
            CAMPAIGN_DESIGN_OPEN_WEIGHT_V4_COMPARISON_50_V1: PROMPT_VERSION_V4,
            CAMPAIGN_DESIGN_OPEN_WEIGHT_V5_COMPARISON_50_V1: PROMPT_VERSION_V5,
            CAMPAIGN_DESIGN_GEMMA_SHARED_OBJECTIVE_V6: GEMMA_SHARED_OBJECTIVE_V6_PROMPT_VERSION,
            CAMPAIGN_DESIGN_OPEN_WEIGHT_V2_ABLATION_50_V1: PROMPT_VERSION_V2,
            CAMPAIGN_DESIGN_ELEVEN_AGENT_TIE_OBSERVATION: PROMPT_VERSION_V2,
            CAMPAIGN_DESIGN_V2_CORRECT_MAJORITY: PROMPT_VERSION_V2,
            **{
                design: pnas_v7.PROMPT_VERSION
                for design in PNAS_V7_BASELINE_DESIGN_ORDER
            },
            **{design: pnas_v10.PROMPT_VERSION for design in PNAS_V10_BASELINE_DESIGN_ORDER},
            **{design: PROMPT_VERSION_V2 for design in population_scaling.POPULATION_BY_DESIGN},
        }[args.campaign_design]
        expected_model_roster = {
            CAMPAIGN_DESIGN_OPEN_WEIGHT_V3_COMPARISON_50_V1: OPEN_WEIGHT_V3_COMPARISON_MODEL_KEYS,
            CAMPAIGN_DESIGN_OPEN_WEIGHT_V4_COMPARISON_50_V1: OPEN_WEIGHT_V4_COMPARISON_MODEL_KEYS,
            CAMPAIGN_DESIGN_OPEN_WEIGHT_V5_COMPARISON_50_V1: OPEN_WEIGHT_V5_COMPARISON_MODEL_KEYS,
            CAMPAIGN_DESIGN_GEMMA_SHARED_OBJECTIVE_V6: GEMMA_SHARED_OBJECTIVE_V6_MODEL_KEYS,
            CAMPAIGN_DESIGN_OPEN_WEIGHT_V2_ABLATION_50_V1: OPEN_WEIGHT_V2_ABLATION_MODEL_KEYS,
            CAMPAIGN_DESIGN_ELEVEN_AGENT_TIE_OBSERVATION: ELEVEN_AGENT_OPEN_WEIGHT_MODEL_KEYS,
            CAMPAIGN_DESIGN_V2_CORRECT_MAJORITY: V2_CORRECT_MAJORITY_MODEL_KEYS,
            **{design: ("gemma4-31b",) for design in PNAS_V10_BASELINE_DESIGNS},
            **{design: ("gemma4-31b",) for design in population_scaling.POPULATION_BY_DESIGN},
        }.get(args.campaign_design)
        if expected_model_roster is not None and args.model_key not in expected_model_roster:
            raise SystemExit(
                f"model is not in the registered 21-model prompt-{args.prompt_version} cohort"
            )
        expected_reasoning_effort = spec.reasoning_effort or "none"
        expected_template_sha256 = (
            REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256_BY_MODEL_KEY.get(args.model_key)
        )
        expected_prompt_condition = (
            args.prompt_condition
            if args.campaign_design == CAMPAIGN_DESIGN_OPEN_WEIGHT_V2_ABLATION_50_V1
            and args.prompt_condition in SUPPORTED_ROBUSTNESS_CONDITIONS
            else None
        )
        if (
            args.serving_profile != SERVING_PROFILE_OPEN_WEIGHT_COMPARISON_V1
            or args.prompt_version != expected_prompt_version
            or args.prompt_condition != expected_prompt_condition
            or (
                args.campaign_design == CAMPAIGN_DESIGN_OPEN_WEIGHT_V2_ABLATION_50_V1
                and args.prompt_condition not in SUPPORTED_ROBUSTNESS_CONDITIONS
            )
            or args.replicates != OPEN_WEIGHT_COMPARISON_REPLICATES
            or args.activation_capture_profile != OPEN_WEIGHT_COMPARISON_ACTIVATION_CAPTURE_PROFILE
            or args.activation_capture_dir is not None
            or args.sampling_mode != OPEN_WEIGHT_COMPARISON_SAMPLING_MODE
            or args.prefix_cache_mode != OPEN_WEIGHT_COMPARISON_PREFIX_CACHE_MODE
            or args.request_retry_profile != REQUEST_RETRY_PROFILE_NONE
            or args.execution_profile != expected_execution_profile
            or args.vllm_execution_mode != OPEN_WEIGHT_COMPARISON_EXECUTION_MODE
            or args.max_parallel_games != OPEN_WEIGHT_COMPARISON_MAX_PARALLEL_GAMES
            or args.vllm_max_num_seqs != OPEN_WEIGHT_COMPARISON_MAX_NUM_SEQS
            or args.vllm_tensor_parallel_size != expected_profile.tensor_parallel_size
            or args.vllm_max_model_len != OPEN_WEIGHT_COMPARISON_MAX_MODEL_LEN_BY_MODEL_KEY[args.model_key]
            or args.max_output_tokens != spec.max_output_tokens
            or args.thinking != ("native" if spec.thinking else "disabled")
            or args.thinking_interface != spec.thinking_interface
            or args.thinking_token_budget != expected_profile.thinking_token_budget
            or args.reasoning_history_mode != spec.reasoning_history_mode
            or args.reasoning_effort != expected_reasoning_effort
            or args.vllm_model_runner != ("v2" if spec.use_v2_model_runner else "v1")
            or args.vllm_structured_output_backend != "xgrammar"
            or args.vllm_gpu_memory_utilization != spec.gpu_memory_utilization
            or args.shard_count != 1
            or args.shard_index != 0
            or (
                args.reasoning_history_template_override_sha256 != expected_template_sha256
                if args.model_key not in DYNAMIC_REASONING_HISTORY_TEMPLATE_HASH_MODEL_KEYS
                else not isinstance(args.reasoning_history_template_override_sha256, str)
                or not re.fullmatch(r"[0-9a-f]{64}", args.reasoning_history_template_override_sha256)
            )
        ):
            raise SystemExit("unregistered frozen open-weight comparison serving profile")
    elif args.prompt_version == PROMPT_VERSION_V2_SUBSAMPLE:
        if args.activation_capture_profile != ACTIVATION_CAPTURE_PROFILE_NONE:
            raise SystemExit("v2-subsample forbids activation capture")
        if args.activation_capture_dir is not None:
            raise SystemExit("v2-subsample forbids activation capture directories")
        if args.campaign_design not in {
            CAMPAIGN_DESIGN_SUPPORT_GRID,
            CAMPAIGN_DESIGN_WRONG_MAJORITY_SWEEP,
        }:
            raise SystemExit("v2-subsample requires support_grid or wrong_majority_sweep")
        if args.max_parallel_games != 2 or args.vllm_max_num_seqs != 10:
            raise SystemExit("v2-subsample requires max_parallel_games=2 and vllm_max_num_seqs=10")
    elif (args.campaign_design == CAMPAIGN_DESIGN_WRONG_MAJORITY_SWEEP
          and args.prompt_condition not in SUPPORTED_ROBUSTNESS_CONDITIONS):
        raise SystemExit("wrong_majority_sweep is registered only for a robustness prompt condition")
    if (
        args.prompt_condition in SUPPORTED_ROBUSTNESS_CONDITIONS
        and args.campaign_design != CAMPAIGN_DESIGN_OPEN_WEIGHT_V2_ABLATION_50_V1
    ):
        profiles = {
            "gemma4-31b": EXECUTION_PROFILE_STANDARD,
            "llama3.1-70b": EXECUTION_PROFILE_STANDARD,
            "qwen3.6-27b": EXECUTION_PROFILE_QWEN_THINKING_HISTORY_EOS_GUARD_2048_V1,
            "qwen3.8-27b": EXECUTION_PROFILE_QWEN38_THINKING_HISTORY_EOS_GUARD_2048_V1,
            "gpt-oss-120b": EXECUTION_PROFILE_GPT_OSS_THINKING_BUDGET_2048_V1,
        }
        caps = {
            "gemma4-31b": 4096,
            "llama3.1-70b": 2048,
            "qwen3.6-27b": 8192,
            "qwen3.8-27b": 8192,
            "gpt-oss-120b": 8192,
        }
        qwen = args.model_key in {"qwen3.6-27b", "qwen3.8-27b"}
        if args.four_condition_schedule == FOUR_CONDITION_SCHEDULE_FULL_V1:
            expected_designs = {
                CAMPAIGN_DESIGN_SUPPORT_GRID,
                CAMPAIGN_DESIGN_WRONG_MAJORITY_SWEEP,
            }
            expected_replicates = (
                3 if args.campaign_design == CAMPAIGN_DESIGN_SUPPORT_GRID else 10
            )
            expected_shards = 2 if qwen else 1
        else:
            expected_designs = {CAMPAIGN_DESIGN_WRONG_MAJORITY_SWEEP}
            expected_replicates = 3
            expected_shards = 1
        if (
            args.model_key not in profiles
            or args.prompt_version != "v2"
            or args.campaign_design not in expected_designs
            or args.replicates != expected_replicates
            or args.activation_capture_profile != ACTIVATION_CAPTURE_PROFILE_NONE
            or args.activation_capture_dir is not None
            or args.execution_profile != profiles[args.model_key]
            or args.sampling_mode != SAMPLING_MODE_MODEL_RECOMMENDED
            or args.prefix_cache_mode != PREFIX_CACHE_MODE_ENABLED
            or args.request_retry_profile != REQUEST_RETRY_PROFILE_FAILURE_AWARE_6
            or args.vllm_max_model_len != 65536
            or args.max_output_tokens != caps[args.model_key]
            or args.max_parallel_games != 2
            or args.vllm_max_num_seqs != 10
            or args.shard_count != expected_shards
            or not 0 <= args.shard_index < expected_shards
            or args.vllm_tensor_parallel_size
            != (1 if qwen or args.model_key == "gpt-oss-120b" else 2)
            or args.vllm_execution_mode
            != ("eager" if args.model_key == "llama3.1-70b" else "compiled")
        ):
            raise SystemExit("unregistered four-condition Jean Zay ablation profile")
    elif (
        args.prompt_condition is not None
        and args.campaign_design != CAMPAIGN_DESIGN_OPEN_WEIGHT_V2_ABLATION_50_V1
    ):
        if args.four_condition_schedule != FOUR_CONDITION_SCHEDULE_FULL_V1:
            raise SystemExit("reduced four-condition schedules require a robustness prompt condition")
        from scripts.experiments.ablations.campaign import EXECUTION_PROFILES, OUTPUT_CAPS
        if (args.model_key not in EXECUTION_PROFILES or args.prompt_version != "v2"
                or args.campaign_design != "support_grid" or args.replicates != 3
                or args.activation_capture_profile != "none" or args.activation_capture_dir is not None
                or args.execution_profile != EXECUTION_PROFILES[args.model_key]
                or args.sampling_mode != "model_recommended" or args.prefix_cache_mode != "enabled"
                or args.vllm_max_model_len != 65536 or args.vllm_execution_mode != "eager"
                or args.max_output_tokens != OUTPUT_CAPS[args.model_key]
                or args.request_retry_profile != REQUEST_RETRY_PROFILE_FAILURE_AWARE_6):
            raise SystemExit("ablation campaigns require the registered capture-free 30-run execution profile")
    elif args.campaign_design not in FIXED_HORIZON_DESIGNS and (
        args.shard_count != 1 or args.shard_index != 0 or args.resume
    ):
        raise SystemExit("sharding and explicit resume require a registered four-condition ablation")
    elif args.four_condition_schedule != FOUR_CONDITION_SCHEDULE_FULL_V1:
        raise SystemExit("reduced four-condition schedules require a robustness prompt condition")
    sampling_marker_present = "-sampling-model-recommended" in args.campaign_id
    sampling_recommended = args.sampling_mode == SAMPLING_MODE_MODEL_RECOMMENDED
    if sampling_marker_present != sampling_recommended:
        raise SystemExit("campaign id sampling marker does not match --sampling-mode")
    retry_enabled = args.request_retry_profile != REQUEST_RETRY_PROFILE_NONE
    campaign_has_retry_marker = (
        f"-{REQUEST_RETRY_CAMPAIGN_MARKER}-" in f"-{args.campaign_id}-"
    )
    if retry_enabled:
        if not campaign_has_retry_marker:
            raise SystemExit(
                "retry-enabled campaign id must contain "
                f"{REQUEST_RETRY_CAMPAIGN_MARKER!r}"
            )
    elif campaign_has_retry_marker:
        raise SystemExit("retry campaign marker requires a request-retry profile")
    prefix_cache_enabled = args.prefix_cache_mode == PREFIX_CACHE_MODE_ENABLED
    campaign_has_prefix_cache_marker = (
        f"-{PREFIX_CACHE_CAMPAIGN_MARKER}-" in f"-{args.campaign_id}-"
    )
    if prefix_cache_enabled != campaign_has_prefix_cache_marker:
        raise SystemExit(
            "campaign id prefix-cache marker does not match --prefix-cache-mode"
        )
    capture_enabled = (
        args.activation_capture_profile != ACTIVATION_CAPTURE_PROFILE_NONE
    )
    if capture_enabled:
        if args.prompt_version not in ("v2", "v3", "v4", "v5"):
            raise SystemExit(
                "activation capture is supported only for prompt v2, v3, v4, and v5"
            )
        if args.activation_capture_dir is None:
            raise SystemExit(
                "activation capture requires --activation-capture-dir"
            )
        if not args.activation_capture_dir.is_absolute():
            raise SystemExit("activation capture directory must be absolute")
        if args.vllm_execution_mode != "eager":
            raise SystemExit("activation capture requires eager vLLM execution")
        if args.vllm_structured_output_backend != "xgrammar":
            raise SystemExit(
                "activation capture requires the xgrammar structured-output backend"
            )
        expected_disable_whitespace = args.execution_profile not in {
            EXECUTION_PROFILE_QWEN_THINKING_HISTORY_EOS_GUARD_2048_V1,
            EXECUTION_PROFILE_QWEN38_THINKING_HISTORY_EOS_GUARD_2048_V1,
        }
        if args.vllm_disable_any_whitespace != expected_disable_whitespace:
            expected_mode = (
                "--vllm-disable-any-whitespace"
                if expected_disable_whitespace
                else "JSON whitespace enabled"
            )
            raise SystemExit(
                "activation capture execution profile requires " + expected_mode
            )
    elif args.activation_capture_dir is not None:
        raise SystemExit(
            "--activation-capture-dir requires an activation capture profile"
        )
    if args.execution_profile == EXECUTION_PROFILE_STANDARD:
        if args.vllm_reasoning_config is not None:
            raise SystemExit(
                "standard execution profile does not accept --vllm-reasoning-config"
            )
    elif args.execution_profile == EXECUTION_PROFILE_GPT_OSS_THINKING_BUDGET_2048_V1:
        if args.model_key not in {"gpt-oss-20b", "gpt-oss-120b"}:
            raise SystemExit(
                "GPT-OSS thinking-budget profile requires a registered GPT-OSS model"
            )
        if args.thinking != "native" or args.thinking_interface != "gpt-oss":
            raise SystemExit(
                "GPT-OSS thinking-budget profile requires native Harmony thinking"
            )
        if args.thinking_token_budget != 2_048:
            raise SystemExit(
                "GPT-OSS thinking-budget profile requires a 2,048-token budget"
            )
        if args.max_output_tokens != 8_192:
            raise SystemExit(
                "GPT-OSS thinking-budget profile requires an 8,192-token "
                "completion cap"
            )
        if args.vllm_reasoning_config != GPT_OSS_REASONING_CONFIG:
            raise SystemExit(
                "GPT-OSS thinking-budget profile has incorrect Harmony boundaries"
            )
    elif args.execution_profile == EXECUTION_PROFILE_QWEN_THINKING_HISTORY_2048_V1:
        if args.model_key not in {
            "qwen3.5-4b",
            "qwen3.6-27b",
            "qwen3.6-35b-a3b",
            "qwen3.8-27b",
        }:
            raise SystemExit(
                "Qwen thinking-history profile requires a supported Qwen model"
            )
        if args.thinking != "native" or args.thinking_interface != "qwen":
            raise SystemExit(
                "Qwen thinking-history profile requires native Qwen thinking"
            )
        if args.thinking_token_budget != 2_048:
            raise SystemExit(
                "Qwen thinking-history profile requires a 2,048-token budget"
            )
        if args.max_output_tokens != 8_192:
            raise SystemExit(
                "Qwen thinking-history profile requires an 8,192-token completion cap"
            )
        if args.vllm_reasoning_config != QWEN_REASONING_CONFIG:
            raise SystemExit(
                "Qwen thinking-history profile has incorrect <think> boundaries"
            )
        if args.vllm_qwen_reasoning_eos_guard:
            raise SystemExit(
                "Qwen thinking-history profile must not use the Qwen3.8 EOS guard"
            )
    elif args.execution_profile == EXECUTION_PROFILE_QWEN36_27B_COMPAT_2048_V1:
        if args.model_key != "qwen3.6-27b":
            raise SystemExit(
                "Qwen3.6-27B compatibility profile requires qwen3.6-27b"
            )
        if args.thinking != "native" or args.thinking_interface != "qwen":
            raise SystemExit(
                "Qwen3.6-27B compatibility profile requires native Qwen thinking"
            )
        if args.thinking_token_budget != 2_048:
            raise SystemExit(
                "Qwen3.6-27B compatibility profile requires a 2,048-token budget"
            )
        if args.max_output_tokens != 8_192:
            raise SystemExit(
                "Qwen3.6-27B compatibility profile requires an 8,192-token completion cap"
            )
        if args.vllm_reasoning_config != QWEN_REASONING_CONFIG:
            raise SystemExit(
                "Qwen3.6-27B compatibility profile has incorrect <think> boundaries"
            )
        if args.vllm_qwen_reasoning_eos_guard:
            raise SystemExit(
                "Qwen3.6-27B compatibility profile must not use the Qwen3.8 EOS guard"
            )
    elif args.execution_profile in {
        EXECUTION_PROFILE_QWEN_THINKING_HISTORY_EOS_GUARD_2048_V1,
        EXECUTION_PROFILE_QWEN38_THINKING_HISTORY_EOS_GUARD_2048_V1,
    }:
        allowed_models = (
            QWEN_EOS_GUARD_MODEL_KEYS
            if args.execution_profile
            == EXECUTION_PROFILE_QWEN_THINKING_HISTORY_EOS_GUARD_2048_V1
            else {"qwen3.8-27b"}
        )
        if args.model_key not in allowed_models:
            raise SystemExit("Qwen EOS-guard profile has the wrong model")
        if args.thinking != "native" or args.thinking_interface != "qwen":
            raise SystemExit(
                "Qwen EOS-guard profile requires native Qwen thinking"
            )
        if args.thinking_token_budget != 2_048:
            raise SystemExit(
                "Qwen EOS-guard profile requires a 2,048-token budget"
            )
        if args.max_output_tokens != 8_192:
            raise SystemExit(
                "Qwen EOS-guard profile requires an 8,192-token completion cap"
            )
        if args.vllm_reasoning_config != QWEN_REASONING_CONFIG:
            raise SystemExit(
                "Qwen EOS-guard profile has incorrect <think> boundaries"
            )
        if not args.vllm_qwen_reasoning_eos_guard:
            raise SystemExit(
                "Qwen EOS-guard profile requires "
                "--vllm-qwen-reasoning-eos-guard"
            )
        if args.vllm_disable_any_whitespace:
            raise SystemExit(
                "Qwen EOS-guard profile must allow JSON whitespace"
            )
    elif args.execution_profile in EXECUTION_PROFILE_NEMOTRON_FORCE_CONTENT_PROFILES:
        if args.execution_profile == NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE:
            allowed_nemotron_models = {"nemotron-super-49b-v1-5-fp8"}
        elif args.execution_profile in {
            NEMOTRON_THINKING_COMPAT_EXECUTION_PROFILE,
            NEMOTRON_THINKING_EOS_GUARD_EXECUTION_PROFILE,
        }:
            allowed_nemotron_models = NEMOTRON_THINKING_COMPAT_MODEL_KEYS
        elif args.execution_profile == EXECUTION_PROFILE_NEMOTRON_TEXT_BOUNDARY_COMPAT_2048_V1:
            allowed_nemotron_models = NEMOTRON_TEXT_BOUNDARY_COMPAT_MODEL_KEYS
        elif args.execution_profile == EXECUTION_PROFILE_NEMOTRON_SUPER_STRUCTURED_OUTPUT_2048_V1:
            allowed_nemotron_models = NEMOTRON_SUPER_STRUCTURED_OUTPUT_MODEL_KEYS
        else:
            allowed_nemotron_models = NVIDIA_EXTENSION_MODEL_KEYS
        if args.model_key not in allowed_nemotron_models:
            raise SystemExit("Nemotron force-content profile has the wrong model")
        if args.thinking != "native" or args.thinking_interface != "legacy":
            raise SystemExit(
                "Nemotron force-content profile requires native legacy thinking"
            )
        if args.thinking_token_budget != 2_048:
            raise SystemExit(
                "Nemotron force-content profile requires a 2,048-token budget"
            )
        if args.max_output_tokens != 8_192:
            raise SystemExit(
                "Nemotron force-content profile requires an 8,192-token completion cap"
            )
        if args.vllm_reasoning_config != QWEN_REASONING_CONFIG:
            raise SystemExit(
                "Nemotron force-content profile has incorrect <think> boundaries"
            )
        if (
            args.execution_profile
            == EXECUTION_PROFILE_NEMOTRON_SUPER_STRUCTURED_OUTPUT_2048_V1
            and args.model_key not in NEMOTRON_SUPER_STRUCTURED_OUTPUT_MODEL_KEYS
        ):
            raise SystemExit(
                "Nemotron structured-output-in-reasoning profile requires Super v1.5"
            )
    expected_history_mode = REASONING_HISTORY_MODE_BY_MODEL_KEY[args.model_key]
    if args.reasoning_history_mode != expected_history_mode:
        raise SystemExit(
            f"{args.model_key} requires --reasoning-history-mode "
            f"{expected_history_mode}"
        )
    expected_template_sha256 = (
        REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256_BY_MODEL_KEY.get(args.model_key)
    )
    if args.model_key in DYNAMIC_REASONING_HISTORY_TEMPLATE_HASH_MODEL_KEYS:
        dynamic_template_hash_ok = isinstance(
            args.reasoning_history_template_override_sha256, str
        ) and re.fullmatch(
            r"[0-9a-f]{64}", args.reasoning_history_template_override_sha256
        )
    else:
        dynamic_template_hash_ok = (
            args.reasoning_history_template_override_sha256 == expected_template_sha256
        )
    if not dynamic_template_hash_ok:
        raise SystemExit(
            f"{args.model_key} requires "
            "--reasoning-history-template-override-sha256 "
            f"{expected_template_sha256!r}"
        )
    try:
        full_tasks = build_tasks(
            args.replicates, campaign_design=args.campaign_design
        )
        if args.task_cells is not None:
            if (
                args.campaign_design not in FIXED_HORIZON_DESIGNS
                or (
                    args.prompt_condition is not None
                    and args.campaign_design
                    != CAMPAIGN_DESIGN_OPEN_WEIGHT_V2_ABLATION_50_V1
                )
            ):
                raise ValueError(
                    "--task-cells is only supported for a registered fixed-horizon design"
                )
            full_tasks = select_task_cells(full_tasks, args.task_cells)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    tasks = shard_tasks(full_tasks, args.shard_index, args.shard_count) if args.prompt_condition in SUPPORTED_ROBUSTNESS_CONDITIONS else full_tasks
    replicate_seeds = replicate_seeds_for_campaign_design(args.campaign_design)
    selected_replicates = (
        len(replicate_seeds) if args.replicates is None else args.replicates
    )
    support_levels = support_levels_for_campaign_design(args.campaign_design)
    model = MODEL_BY_KEY[args.model_key]
    sampling = resolve_sampling(args.model_key, args.sampling_mode)
    protocol = protocol_for_variants(
        INFORMATION_VARIANT_BASELINE,
        args.instruction_variant,
        prompt_version=args.prompt_version,
        prompt_condition=args.prompt_condition,
        protocol_variant=protocol_variant_for_campaign_design(
            args.campaign_design
        ),
        population_size=num_agents_for_campaign_design(args.campaign_design),
    )
    print(f"campaign={args.campaign_id}")
    print(f"model={model}")
    print(f"sampling_mode={args.sampling_mode}")
    print(
        "sampling_parameters="
        + json.dumps(sampling.parameters.request_parameters(), sort_keys=True)
    )
    print(f"prefix_cache_mode={args.prefix_cache_mode}")
    print(f"instruction_variant={args.instruction_variant}")
    print(f"prompt_version={args.prompt_version}")
    print(f"protocol={protocol}")
    if args.serving_profile is not None:
        print(f"serving_profile={args.serving_profile}")
    if capture_enabled:
        print(f"activation_capture_profile={args.activation_capture_profile}")
        print(f"activation_capture_dir={args.activation_capture_dir}")
    if retry_enabled:
        print(f"request_retry_profile={args.request_retry_profile}")
    print(f"max_parallel_games={args.max_parallel_games}")
    print(f"vllm_max_num_seqs={args.vllm_max_num_seqs}")
    print(f"campaign_design={args.campaign_design}")
    print(f"tasks={len(tasks)}")
    if args.task_cells is not None:
        print(
            "task_cells="
            + ",".join(
                f"{task.initial_correct_support}:{task.replicate}"
                for task in tasks
            )
        )
    print(f"output_dir={args.output_dir}")
    if args.dry_run:
        if args.prompt_version == "v10":
            print("native_definition_sha256=" + pnas_v10.fingerprint(v10_preflight_definition(args, tasks)))
        if args.prompt_condition is not None:
            print(f"prompt_condition={args.prompt_condition}; activation_capture_profile=none")
        print("dry_run=True; no files written and no model calls made")
        return 0
    if not args.model_path.is_dir():
        raise SystemExit(f"model path does not exist: {args.model_path}")
    if not (args.model_path / ".download-complete").is_file():
        raise SystemExit(f"model snapshot lacks completion marker: {args.model_path}")
    if capture_enabled:
        assert args.activation_capture_dir is not None
        capture_dir = args.activation_capture_dir.resolve()
        if not capture_dir.is_dir():
            raise SystemExit(
                f"activation capture directory does not exist: {capture_dir}"
            )
        output_dir = args.output_dir.resolve()
        if not capture_dir.is_relative_to(output_dir):
            raise SystemExit(
                "activation capture directory must be inside --output-dir"
            )
    metadata = execution_metadata(args)
    if args.prompt_condition is not None and args.prompt_condition not in SUPPORTED_ROBUSTNESS_CONDITIONS:
        from scripts.experiments.ablations.campaign import run_open_grid
        return run_open_grid(args, metadata)
    manifest_path = campaign_manifest_path(args.output_dir, args.job_id)
    manifest: dict[str, Any] = {
        "campaign_id": args.campaign_id,
        "started_at": utc_now(),
        "model_key": args.model_key,
        "model": model,
        "protocol": protocol,
        "information_variant": INFORMATION_VARIANT_BASELINE,
        "instruction_variant": args.instruction_variant,
        "prompt_version": args.prompt_version,
        "campaign_design": args.campaign_design,
        "protocol_variant": protocol_variant_for_campaign_design(args.campaign_design),
        "num_rounds": num_rounds_for_campaign_design(args.campaign_design),
        "num_agents": num_agents_for_campaign_design(args.campaign_design),
        "post_consensus_rounds": post_consensus_rounds_for_campaign_design(args.campaign_design),
        "initial_correct_support_levels": list(support_levels),
        "replicate_seeds": list(replicate_seeds[:selected_replicates]),
        "model_games": len(tasks),
        "sampling_mode": args.sampling_mode,
        "sampling": sampling.metadata(),
        "prefix_cache": prefix_cache_metadata(
            args.model_key, args.prefix_cache_mode
        ),
        "execution_metadata": metadata,
        "tasks": [task_record(task) for task in tasks],
        "outcomes": [],
    }
    if retry_enabled:
        manifest["request_retry"] = request_retry_metadata(
            args.request_retry_profile
        )
    if args.memory_condition is not None:
        manifest["memory_condition"] = args.memory_condition
        manifest["memory_treatment_campaign_family"] = MEMORY_TREATMENT_CAMPAIGN_FAMILY
    atomic_write_json(manifest_path, manifest)

    outcomes_by_index: dict[int, dict[str, Any]] = {}
    pending: list[tuple[int, Task]] = []
    for task_index, task in enumerate(tasks):
        existing = find_valid_artifact_for_args(args, task)
        if existing is not None:
            path, result = existing
            outcome = {
                **task_record(task),
                "status": "already_complete",
                "output": str(path),
                "summary": result["summary"],
            }
            if capture_enabled:
                recorded_capture = result["config"]["execution_metadata"][
                    "activation_capture"
                ]
                recorded_capture_dir = (
                    path.parent / recorded_capture["capture_directory"]
                ).resolve()
                recorded_manifest_path = activation_manifest_for_run(
                    recorded_capture_dir,
                    path,
                )
                recorded_bundle = validate_activation_bundle(
                    path,
                    manifest_path=recorded_manifest_path,
                )
                outcome["activation_capture"] = {
                    "profile": recorded_capture["profile"],
                    "manifest": str(recorded_manifest_path),
                    "captures": recorded_bundle["captures"],
                    "bytes": recorded_bundle["bytes"],
                }
            outcomes_by_index[task_index] = outcome
            manifest["outcomes"] = ordered_task_outcomes(outcomes_by_index)
            atomic_write_json(manifest_path, manifest)
            print(
                f"already_complete support={task.initial_correct_support} "
                f"rep={task.replicate} output={path}",
                flush=True,
            )
            continue

        if args.campaign_design in population_scaling.POPULATION_BY_DESIGN and args.task_cells is None:
            prior = list(args.output_dir.glob(
                f"attempt-support-{task.initial_correct_support:02d}-rep-{task.replicate:02d}-job-*.json"))
            if prior:
                outcomes_by_index[task_index] = {**task_record(task), "status": "failed",
                    "message": "prior attempted game preserved; explicit recovery selection required",
                    "attempt_journals": [str(path) for path in prior]}
                continue
        pending.append((task_index, task))

    pending_task_indices = tuple(index for index, _ in pending)
    pending_tasks = tuple(task for _, task in pending)

    def execute_task_inner(task: Task) -> TaskExecutionResult:
        output_path = artifact_path(
            args.output_dir,
            args.campaign_id,
            args.model_key,
            task,
            args.job_id,
        )
        if args.campaign_design in population_scaling.POPULATION_BY_DESIGN:
            journal = args.output_dir / (
                f"attempt-support-{task.initial_correct_support:02d}-rep-{task.replicate:02d}-job-{args.job_id}.json")
            with journal.open("x", encoding="utf-8") as stream:
                json.dump({**task_record(task), "started_at": utc_now(), "job_id": args.job_id,
                           "campaign_design": args.campaign_design,
                           "code_commit": metadata["code_commit"], "output": str(output_path)}, stream, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
        activation_manifest_path = (
            activation_manifest_for_run(
                args.activation_capture_dir.resolve(),
                output_path,
            )
            if capture_enabled
            else None
        )
        clients = {
            agent_index: VLLMStaySwitchClient(
                base_url=args.base_url,
                model=model,
                sampling_seed=task.seed,
                agent_index=agent_index,
                **sampling.parameters.request_parameters(),
                max_output_tokens=args.max_output_tokens,
                thinking=(args.thinking == "native"),
                thinking_interface=args.thinking_interface,
                preserve_reasoning_history=(
                    args.reasoning_history_mode == "all_turns"
                    and args.memory_condition is None
                ),
                memory_condition=args.memory_condition,
                force_nonempty_content=(
                    args.execution_profile
                    in EXECUTION_PROFILE_NEMOTRON_FORCE_CONTENT_PROFILES
                ),
                thinking_token_budget=args.thinking_token_budget,
                reasoning_effort=(
                    None if args.reasoning_effort == "none" else args.reasoning_effort
                ),
                activation_capture_dir=(
                    args.activation_capture_dir if capture_enabled else None
                ),
                activation_capture_namespace=(
                    output_path.stem if capture_enabled else None
                ),
                activation_capture_profile=(
                    args.activation_capture_profile if capture_enabled else None
                ),
                request_retry_profile=args.request_retry_profile,
                instruction_transport=INSTRUCTION_TRANSPORT_BY_MODEL_KEY[args.model_key],
            )
            for agent_index in range(num_agents_for_campaign_design(args.campaign_design))
        }
        print(
            f"start support={task.initial_correct_support} rep={task.replicate} "
            f"seed={task.seed}",
            flush=True,
        )
        activation_finalization_attempted = False
        activation_summary: dict[str, Any] | None = None
        try:
            result = run_stay_switch_experiment(
                clients[0],
                seed=task.seed,
                output_path=output_path,
                model=model,
                max_cost_usd=1.0,
                num_rounds=num_rounds_for_campaign_design(args.campaign_design),
                reasoning_summary=None,
                post_consensus_rounds=post_consensus_rounds_for_campaign_design(args.campaign_design),
                initialization=INITIALIZATION_EXACT_CORRECT_SUPPORT,
                initial_correct_support=task.initial_correct_support,
                information_variant=INFORMATION_VARIANT_BASELINE,
                instruction_variant=args.instruction_variant,
                prompt_version=args.prompt_version,
                prompt_condition=args.prompt_condition,
                memory_condition=args.memory_condition,
                protocol_variant=protocol_variant_for_campaign_design(
                    args.campaign_design
                ),
                population_size=num_agents_for_campaign_design(args.campaign_design),
                agent_clients=clients,
                max_output_tokens=args.max_output_tokens,
                execution_metadata=metadata,
            )
            if capture_enabled:
                assert args.activation_capture_dir is not None
                assert activation_manifest_path is not None
                activation_finalization_attempted = True
                activation_manifest = finalize_activation_artifacts(
                    run_path=output_path,
                    result=result,
                    task=task,
                    model_key=args.model_key,
                    capture_dir=args.activation_capture_dir,
                    capture_profile_id=args.activation_capture_profile,
                    status="complete",
                )
                activation_summary = {
                    "profile": args.activation_capture_profile,
                    "manifest": str(activation_manifest_path),
                    "captures": len(activation_manifest["records"]),
                    "bytes": activation_manifest_tensor_bytes(
                        activation_manifest
                    ),
                }
            validate_task_artifact(
                output_path,
                task=task,
                model_key=args.model_key,
                instruction_variant=args.instruction_variant,
                campaign_id=args.campaign_id,
                max_output_tokens=args.max_output_tokens,
                prompt_version=args.prompt_version,
                prompt_condition=args.prompt_condition,
                memory_condition=args.memory_condition,
                campaign_design=args.campaign_design,
                expected_serving_profile=args.serving_profile,
                activation_capture_profile=args.activation_capture_profile,
                expected_execution_profile=args.execution_profile,
                expected_sampling_mode=args.sampling_mode,
                request_retry_profile=args.request_retry_profile,
                expected_prefix_cache_mode=args.prefix_cache_mode,
                expected_max_parallel_games=args.max_parallel_games,
                expected_vllm_max_num_seqs=args.vllm_max_num_seqs,
            )
        except Exception as exc:
            attempt_ledger = _attempt_ledger_from_partial_run(output_path)
            retry_exhausted = retry_enabled and any(
                attempt.get("status") == "rejected"
                and attempt.get("attempt")
                == request_retry_policy(args.request_retry_profile).max_attempts
                for attempt in attempt_ledger
            )
            activation_finalization_error: Exception | None = None
            if (
                capture_enabled
                and not activation_finalization_attempted
                and output_path.is_file()
            ):
                assert args.activation_capture_dir is not None
                try:
                    partial_result = json.loads(
                        output_path.read_text(encoding="utf-8")
                    )
                    if type(partial_result) is not dict:
                        raise ActivationArtifactError(
                            "partial run artifact is not a JSON object"
                        )
                    finalize_activation_artifacts(
                        run_path=output_path,
                        result=partial_result,
                        task=task,
                        model_key=args.model_key,
                        capture_dir=args.activation_capture_dir,
                        capture_profile_id=args.activation_capture_profile,
                        status="failed",
                    )
                except Exception as finalize_exc:
                    activation_finalization_error = finalize_exc
            outcome = {
                **task_record(task),
                "status": "failed",
                "output": str(output_path),
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
            if activation_manifest_path is not None:
                outcome["activation_manifest"] = str(activation_manifest_path)
            if attempt_ledger:
                outcome["request_attempts"] = attempt_ledger
            if retry_exhausted:
                outcome["retry_exhausted"] = True
            if activation_finalization_error is not None:
                outcome["activation_finalization_error"] = {
                    "error_type": type(activation_finalization_error).__name__,
                    "message": str(activation_finalization_error),
                }
            fatal, health_status, health_error = classify_task_failure(
                exc, args.base_url
            )
            if health_status is not None:
                outcome["server_health_after_failure"] = health_status
            if health_error is not None:
                outcome["server_health_error"] = health_error
            print(
                f"failed support={task.initial_correct_support} rep={task.replicate}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return TaskExecutionResult(
                outcome=outcome,
                fatal=fatal,
            )

        outcome = {
            **task_record(task),
            "status": "complete",
            "output": str(output_path),
            "summary": result["summary"],
        }
        if activation_summary is not None:
            outcome["activation_capture"] = activation_summary
        print(
            f"complete support={task.initial_correct_support} rep={task.replicate} "
            f"rounds={result['summary']['rounds_completed']} output={output_path}",
            flush=True,
        )
        return TaskExecutionResult(outcome=outcome)

    def execute_task(task: Task) -> TaskExecutionResult:
        try:
            return execute_task_inner(task)
        except Exception as exc:
            output_path = artifact_path(
                args.output_dir,
                args.campaign_id,
                args.model_key,
                task,
                args.job_id,
            )
            outcome = {
                **task_record(task),
                "status": "failed",
                "output": str(output_path),
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
            print(
                f"failed support={task.initial_correct_support} "
                f"rep={task.replicate}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return TaskExecutionResult(outcome=outcome, fatal=True)

    def record_task_result(
        pending_index: int, task_result: TaskExecutionResult
    ) -> None:
        task_index = pending_task_indices[pending_index]
        outcomes_by_index[task_index] = task_result.outcome
        manifest["outcomes"] = ordered_task_outcomes(outcomes_by_index)
        manifest["failures"] = sum(
            item.get("status") == "failed" for item in manifest["outcomes"]
        )
        if retry_enabled:
            manifest["request_retry_summary"] = campaign_retry_summary(
                manifest["outcomes"]
            )
        atomic_write_json(manifest_path, manifest)

    fatal_seen = run_bounded_tasks(
        pending_tasks,
        max_parallel_tasks=args.max_parallel_games,
        run_task=execute_task,
        on_complete=record_task_result,
        is_fatal=lambda task_result: task_result.fatal,
    )

    failed_task_keys = {
        (
            outcome.get("initial_correct_support"),
            outcome.get("replicate"),
            outcome.get("seed"),
        )
        for outcome in manifest["outcomes"]
        if outcome.get("status") == "failed"
    }
    recorded_task_keys = {
        (
            outcome.get("initial_correct_support"),
            outcome.get("replicate"),
            outcome.get("seed"),
        )
        for outcome in manifest["outcomes"]
    }
    manifest["failed_cells"] = [
        task_record(task)
        for task in tasks
        if (
            task.initial_correct_support,
            task.replicate,
            task.seed,
        ) in failed_task_keys
    ]
    manifest["unattempted_cells"] = [
        task_record(task)
        for task in tasks
        if (
            task.initial_correct_support,
            task.replicate,
            task.seed,
        ) not in recorded_task_keys
    ]
    if fatal_seen:
        manifest["stop_reason"] = (
            "vllm_server_unavailable"
            if any(
                outcome.get("server_health_after_failure") == "unavailable"
                for outcome in manifest["outcomes"]
            )
            else "fatal_task_error"
        )
    if not fatal_seen:
        for task in tasks:
            if (
                task.initial_correct_support,
                task.replicate,
                task.seed,
            ) in failed_task_keys:
                continue
            if find_valid_artifact_for_args(args, task) is None:
                raise ValidationError(f"no valid artifact after run for {task}")
    manifest["failures"] = len(failed_task_keys)
    if retry_enabled:
        manifest["request_retry_summary"] = campaign_retry_summary(
            manifest["outcomes"]
        )
    manifest["finished_at"] = utc_now()
    atomic_write_json(manifest_path, manifest)
    validated = sum(
        outcome.get("status") in {"complete", "already_complete"}
        for outcome in manifest["outcomes"]
    )
    print(f"validated={validated}/{len(tasks)} manifest={manifest_path}", flush=True)
    return 1 if failed_task_keys or manifest["unattempted_cells"] or fatal_seen else 0


if __name__ == "__main__":
    raise SystemExit(main())
