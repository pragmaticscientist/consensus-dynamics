#!/usr/bin/env python3
"""Run one objective of a frozen 50-game Luna prompt-version cohort."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from consensus_dynamics.core import (
    LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
    LUNA_EXTENSION_MODEL_PRICING,
    LUNA_EXTENSION_PRICING_AS_OF,
    MAX_OUTPUT_TOKENS,
    NUM_AGENTS,
    REASONING_EFFORT,
    load_env_file,
)
from consensus_dynamics.credentials import secure_ignored_env_file
from consensus_dynamics.experiment import (
    DEFAULT_INFORMATION_VARIANT,
    DEFAULT_REASONING_SUMMARY,
    INFORMATION_VARIANT_BASELINE,
    INITIALIZATION_EXACT_CORRECT_SUPPORT,
    INSTRUCTION_VARIANT_BASELINE,
    INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
    PROMPT_VERSION_V2,
    PROMPT_VERSION_V3,
    PROMPT_VERSION_V4,
    PROMPT_VERSION_V5,
    ReasoningContextContractError,
    StaySwitchResponsesClient,
    protocol_for_variants,
    run_stay_switch_experiment,
)
from consensus_dynamics.memory_treatments import (
    LAST_STATE_ONLY,
    MEMORY_TREATMENT_CAMPAIGN_FAMILY,
    MEMORY_TREATMENTS,
    NO_THINKING_HISTORY,
    treatment_fingerprint,
)
from consensus_dynamics.open_weight_campaign import (
    OPEN_WEIGHT_COMPARISON_NUM_ROUNDS,
    OPEN_WEIGHT_COMPARISON_POST_CONSENSUS_ROUNDS,
    OPEN_WEIGHT_COMPARISON_PROTOCOL_VARIANT,
    OPEN_WEIGHT_COMPARISON_SEEDS,
    OPEN_WEIGHT_COMPARISON_SUPPORT_LEVELS,
)
from consensus_dynamics.prompt_ablations import ROBUSTNESS_CONDITIONS
from consensus_dynamics.paths import REPOSITORY_ROOT, RESULTS_ROOT
from consensus_dynamics.storage import temporary_sibling
from consensus_dynamics.validation import ValidationError, load_artifact, validate_artifact
from scripts.experiments.main import run_stay_switch_initial_support_grid as base


MODEL_SLUG = "luna"
MODEL_ID = "gpt-5.6-luna"
MODEL_SLUG_BY_ID = {
    "gpt-5.6-luna": "luna",
    "gpt-6-luna": "gpt-6-luna",
}
PROMPT_VERSIONS = (PROMPT_VERSION_V2, PROMPT_VERSION_V3, PROMPT_VERSION_V4, PROMPT_VERSION_V5)
OBJECTIVE_INSTRUCTION = {
    "collective": INSTRUCTION_VARIANT_BASELINE,
    "individual": INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
}
MAX_PARALLEL_GAMES = 2
CAMPAIGN_ROOT = RESULTS_ROOT / "model-extension-v1"
LUNA_GAME_CALLS = (OPEN_WEIGHT_COMPARISON_NUM_ROUNDS - 1) * (NUM_AGENTS - 1)


@dataclass(frozen=True)
class LunaTask:
    objective: str
    initial_correct_support: int
    replicate: int
    seed: int
    output_path: Path
    model_id: str = MODEL_ID
    model_slug: str = MODEL_SLUG
    prompt_version: str = PROMPT_VERSION_V2
    prompt_condition: str | None = None
    memory_condition: str | None = None


def require_supported_python() -> None:
    if sys.version_info < (3, 10):
        version = ".".join(map(str, sys.version_info[:3]))
        raise SystemExit(
            f"Luna game campaigns require Python 3.10+; found {version}. "
            "Set AMOS_RUNNER_PYTHON to the project .venv/bin/python."
        )


def protocol_variant_for_version(prompt_version: str) -> str | None:
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError(f"unsupported prompt version: {prompt_version!r}")
    return OPEN_WEIGHT_COMPARISON_PROTOCOL_VARIANT if prompt_version == PROMPT_VERSION_V2 else None


def protocol_variant_for_task(task: LunaTask) -> str | None:
    return None if task.prompt_condition is not None else protocol_variant_for_version(
        task.prompt_version
    )


class RecordingLunaResponsesClient(StaySwitchResponsesClient):
    """Audit per-agent response chaining without retaining response IDs."""

    def __init__(
        self,
        *args: Any,
        memory_condition: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.memory_condition = memory_condition
        self._link_lock = threading.Lock()
        self._response_ids: set[str] = set()
        self._initial_calls = 0
        self._linked_calls = 0

    def create_action(
        self,
        *,
        instructions: str,
        prompt: str,
        previous_response_id: str | None,
        round_number: int | None = None,
    ):
        with self._link_lock:
            if self.memory_condition == LAST_STATE_ONLY and previous_response_id is not None:
                raise RuntimeError("last_state_only cannot send previous_response_id")
            if previous_response_id is None:
                self._initial_calls += 1
            else:
                if previous_response_id not in self._response_ids:
                    raise RuntimeError(
                        "Luna previous_response_id is not from an earlier response"
                    )
                self._linked_calls += 1
        response = super().create_action(
            instructions=instructions,
            prompt=prompt,
            previous_response_id=previous_response_id,
            round_number=round_number,
        )
        if self.memory_condition != LAST_STATE_ONLY:
            with self._link_lock:
                if response.response_id in self._response_ids:
                    raise RuntimeError("Luna API returned a duplicate response ID")
                self._response_ids.add(response.response_id)
        return response

    def linkage_record(self) -> dict[str, Any]:
        record = {
            "mode": "none" if self.memory_condition == LAST_STATE_ONLY else "per-agent response_id",
            "calls": self._initial_calls + self._linked_calls,
            "initial_calls": self._initial_calls,
            "linked_calls": self._linked_calls,
        }
        if self.memory_condition == LAST_STATE_ONLY:
            expected = {
                "mode": "none",
                "calls": LUNA_GAME_CALLS,
                "initial_calls": LUNA_GAME_CALLS,
                "linked_calls": 0,
            }
        else:
            expected = {
                "mode": "per-agent response_id",
                "calls": LUNA_GAME_CALLS,
                "initial_calls": NUM_AGENTS - 1,
                "linked_calls": LUNA_GAME_CALLS - (NUM_AGENTS - 1),
            }
        if record != expected:
            raise RuntimeError(f"Luna response chain was incomplete: {record}")
        return record


def build_tasks(
    objective: str,
    tag: str,
    task_cell: tuple[int, int] | None = None,
    *,
    model_id: str = MODEL_ID,
    prompt_version: str = PROMPT_VERSION_V2,
    prompt_condition: str | None = None,
    memory_condition: str | None = None,
) -> tuple[LunaTask, ...]:
    if objective not in OBJECTIVE_INSTRUCTION:
        raise ValueError(f"unsupported objective: {objective!r}")
    if model_id not in MODEL_SLUG_BY_ID:
        raise ValueError(f"unsupported Luna model: {model_id!r}")
    protocol_variant_for_version(prompt_version)
    if prompt_condition is not None and (
        prompt_version != PROMPT_VERSION_V2
        or prompt_condition not in ROBUSTNESS_CONDITIONS
    ):
        raise ValueError("prompt ablations require a registered v2 robustness condition")
    if memory_condition is not None and (
        prompt_version != PROMPT_VERSION_V2
        or prompt_condition is not None
        or memory_condition not in MEMORY_TREATMENTS
    ):
        raise ValueError("memory treatments require canonical v2 without a prompt condition")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", tag):
        raise ValueError("tag must be 1–64 lowercase letters, digits, or hyphens")
    if (prompt_version != PROMPT_VERSION_V2 or memory_condition is not None) and prompt_version not in tag.split("-"):
        raise ValueError("v3/v4/v5 campaign tags must name their prompt version")
    if task_cell is not None:
        support, replicate = task_cell
        if support not in OPEN_WEIGHT_COMPARISON_SUPPORT_LEVELS:
            raise ValueError(f"unregistered initial support: {support}")
        if not 1 <= replicate <= len(OPEN_WEIGHT_COMPARISON_SEEDS):
            raise ValueError(f"unregistered replicate: {replicate}")
        if "smoke" not in tag:
            raise ValueError("single-cell runs require a smoke-specific campaign tag")
    model_slug = MODEL_SLUG_BY_ID[model_id]
    if memory_condition is not None:
        directory = (
            RESULTS_ROOT / "prompt-v2-memory-treatments-50-v1" / tag
            / model_slug / memory_condition / objective
        )
    elif prompt_condition is None:
        directory = CAMPAIGN_ROOT / model_slug / tag / objective
    else:
        directory = (
            RESULTS_ROOT / "prompt-ablations" / tag / model_slug / objective
            / prompt_condition
        )
    tasks = tuple(
        LunaTask(
            objective=objective,
            initial_correct_support=support,
            replicate=replicate,
            seed=seed,
            model_id=model_id,
            model_slug=model_slug,
            prompt_version=prompt_version,
            prompt_condition=prompt_condition,
            memory_condition=memory_condition,
            output_path=directory / (
                f"{tag}-{model_slug}-{objective}-support-{support:02d}-"
                f"rep-{replicate:02d}-seed-{seed}.json"
            ),
        )
        for support in OPEN_WEIGHT_COMPARISON_SUPPORT_LEVELS
        for replicate, seed in enumerate(OPEN_WEIGHT_COMPARISON_SEEDS, 1)
        if task_cell is None or (support, replicate) == task_cell
    )
    return tasks


def task_record(task: LunaTask) -> dict[str, Any]:
    record = {
        "model": task.model_id,
        "model_slug": task.model_slug,
        "objective": task.objective,
        "initial_correct_support": task.initial_correct_support,
        "replicate": task.replicate,
        "seed": task.seed,
        "output": task.output_path.as_posix(),
        "prompt_version": task.prompt_version,
        "prompt_condition": task.prompt_condition,
        "protocol_variant": protocol_variant_for_task(task),
    }
    if task.memory_condition is not None:
        record["memory_condition"] = task.memory_condition
    return record


def validate_task_artifact(task: LunaTask) -> dict[str, Any]:
    result = load_artifact(task.output_path)
    validate_artifact(result, label=str(task.output_path))
    config = result["config"]
    expected_config = {
        "model": task.model_id,
        "num_rounds": OPEN_WEIGHT_COMPARISON_NUM_ROUNDS,
        "post_consensus_rounds": OPEN_WEIGHT_COMPARISON_POST_CONSENSUS_ROUNDS,
        "initialization": INITIALIZATION_EXACT_CORRECT_SUPPORT,
        "initial_correct_support": task.initial_correct_support,
        "information_variant": INFORMATION_VARIANT_BASELINE,
        "instruction_variant": OBJECTIVE_INSTRUCTION[task.objective],
        "prompt_version": task.prompt_version,
        "prompt_condition": task.prompt_condition,
        "memory_condition": task.memory_condition,
        "memory_treatment_fingerprint": (
            treatment_fingerprint(_canonical_v2_prompt_fingerprints())
            if task.memory_condition is not None else None
        ),
        "protocol_variant": protocol_variant_for_task(task),
        "reasoning_effort": REASONING_EFFORT,
        "pricing_profile": LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
        "reasoning_summary": DEFAULT_REASONING_SUMMARY,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "automatic_retries_per_call": 0,
    }
    for key, expected in expected_config.items():
        if config.get(key) != expected:
            raise ValidationError(
                f"{task.output_path}: config {key} is {config.get(key)!r}, expected {expected!r}"
            )
    execution_metadata = config.get("execution_metadata")
    expected_execution_metadata = {
        "sampling": "api-default; temperature, top_p, and seed omitted",
        "automatic_retries_per_call": 0,
        "model_id": task.model_id,
        "previous_response_linkage": {
            "mode": "none" if task.memory_condition == LAST_STATE_ONLY else "per-agent response_id",
            "calls": LUNA_GAME_CALLS,
            "initial_calls": LUNA_GAME_CALLS if task.memory_condition == LAST_STATE_ONLY else NUM_AGENTS - 1,
            "linked_calls": 0 if task.memory_condition == LAST_STATE_ONLY else LUNA_GAME_CALLS - (NUM_AGENTS - 1),
        },
    }
    if task.memory_condition is not None:
        expected_execution_metadata.update(
            {
                "reasoning_context_requested": "current_turn",
                "reasoning_context_required": True,
                "memory_treatment_fingerprint": treatment_fingerprint(
                    _canonical_v2_prompt_fingerprints()
                ),
                "memory_treatment": {
                    "campaign_family": MEMORY_TREATMENT_CAMPAIGN_FAMILY,
                    "condition": task.memory_condition,
                },
            }
        )
    if type(execution_metadata) is not dict:
        raise ValidationError(f"{task.output_path}: execution metadata is missing")
    for key, expected in expected_execution_metadata.items():
        if execution_metadata.get(key) != expected:
            raise ValidationError(
                f"{task.output_path}: execution metadata {key} does not match the Luna profile"
            )
    expected_protocol = protocol_for_variants(
        INFORMATION_VARIANT_BASELINE,
        OBJECTIVE_INSTRUCTION[task.objective],
        prompt_version=task.prompt_version,
        prompt_condition=task.prompt_condition,
        protocol_variant=protocol_variant_for_task(task),
        memory_condition=task.memory_condition,
    )
    if result.get("protocol") != expected_protocol or result.get("seed") != task.seed:
        raise ValidationError(f"{task.output_path}: protocol, seed, or task identity mismatch")
    rounds = result.get("rounds")
    if (
        type(rounds) is not list
        or [row.get("round") for row in rounds]
        != list(range(OPEN_WEIGHT_COMPARISON_NUM_ROUNDS))
        or result.get("summary", {}).get("total_calls") != LUNA_GAME_CALLS
    ):
        raise ValidationError(f"{task.output_path}: complete R0--R14 game schedule is missing")
    return result


def manifest_template(
    objective: str,
    tag: str,
    tasks: tuple[LunaTask, ...],
    *,
    max_cost_usd: float,
    max_cost_per_game_usd: float,
    smoke_test_cell: tuple[int, int] | None = None,
    recovery_source: dict[str, str] | None = None,
) -> dict[str, Any]:
    paired_game_count = (2 if smoke_test_cell is not None else
                         len(tasks) if recovery_source is not None else 100)
    model_id = tasks[0].model_id
    model_slug = tasks[0].model_slug
    model_pricing = LUNA_EXTENSION_MODEL_PRICING[model_id]
    manifest = {
        "campaign_id": (
            f"{model_slug}-{tasks[0].prompt_version}-model-extension-{tag}-{objective}"
            + (f"-{tasks[0].prompt_condition.replace('_', '-')}"
               if tasks[0].prompt_condition else "")
            + (f"-{tasks[0].memory_condition.replace('_', '-')}"
               if tasks[0].memory_condition else "")
        ),
        "campaign_tag": tag,
        "model": model_id,
        "model_slug": model_slug,
        "objective": objective,
        "started_at": base.utc_now(),
        "protocol": protocol_for_variants(
            INFORMATION_VARIANT_BASELINE,
            OBJECTIVE_INSTRUCTION[objective],
            prompt_version=tasks[0].prompt_version,
            prompt_condition=tasks[0].prompt_condition,
            protocol_variant=protocol_variant_for_task(tasks[0]),
            memory_condition=tasks[0].memory_condition,
        ),
        "protocol_variant": protocol_variant_for_task(tasks[0]),
        "prompt_version": tasks[0].prompt_version,
        "prompt_condition": tasks[0].prompt_condition,
        "campaign_design": (
            "open_weight_v2_ablation_50_v1" if tasks[0].prompt_condition
            else "open_weight_comparison_50_v1"
            if tasks[0].prompt_version == PROMPT_VERSION_V2
            else f"open_weight_{tasks[0].prompt_version}_comparison_50_v1"
        ),
        "pricing": {
            "profile": LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
            "as_of": LUNA_EXTENSION_PRICING_AS_OF,
            "currency": "USD",
            "unit": "per_million_tokens",
            "model": model_id,
            "rates": asdict(model_pricing),
            "source": (
                "https://developers.openai.com/api/docs/models/" + model_id
            ),
        },
        "initial_correct_support_levels": (
            [smoke_test_cell[0]]
            if smoke_test_cell is not None
            else list(OPEN_WEIGHT_COMPARISON_SUPPORT_LEVELS)
        ),
        "replicate_seeds": (
            [tasks[0].seed]
            if smoke_test_cell is not None
            else list(OPEN_WEIGHT_COMPARISON_SEEDS)
        ),
        "schedule_scope": (
            "one frozen support/replicate smoke cell"
            if smoke_test_cell is not None
            else "failed cells only from a finished frozen objective campaign"
            if recovery_source is not None
            else "full frozen 50-cell objective schedule"
        ),
        "recovery_source": recovery_source,
        "model_games": len(tasks),
        "config": {
            "num_rounds": OPEN_WEIGHT_COMPARISON_NUM_ROUNDS,
            "post_consensus_rounds": OPEN_WEIGHT_COMPARISON_POST_CONSENSUS_ROUNDS,
            "initialization": INITIALIZATION_EXACT_CORRECT_SUPPORT,
            "information_variant": DEFAULT_INFORMATION_VARIANT,
            "instruction_variant": OBJECTIVE_INSTRUCTION[objective],
            "reasoning_effort": REASONING_EFFORT,
            "pricing_profile": LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
            "reasoning_summary": DEFAULT_REASONING_SUMMARY,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "sampling": "api-default; temperature, top_p, and seed omitted",
            "automatic_retries_per_call": 0,
            "maximum_parallel_games": MAX_PARALLEL_GAMES,
            "max_cost_usd_campaign": max_cost_usd,
            "max_cost_usd_per_game": max_cost_per_game_usd,
            "objective_reserved_cost_usd": max_cost_per_game_usd * len(tasks),
            "paired_cohort_reserved_cost_usd": max_cost_per_game_usd * paired_game_count,
            "smoke_test_cell": (
                {"support": smoke_test_cell[0], "replicate": smoke_test_cell[1]}
                if smoke_test_cell is not None
                else None
            ),
        },
        "tasks": [task_record(task) for task in tasks],
        "outcomes": [],
        "estimated_api_cost_usd_so_far": 0.0,
        "cost_accounting_complete": True,
        "unaccounted_cost_failures": 0,
        "controls": "not scheduled",
        "pseudocode_collection": (
            "not scheduled for prompt ablations" if tasks[0].prompt_condition
            else f"separate existing {tasks[0].prompt_version} collector job"
        ),
    }
    if tasks[0].memory_condition is not None:
        manifest.update(
            {
                "memory_condition": tasks[0].memory_condition,
                "memory_treatment_campaign_family": MEMORY_TREATMENT_CAMPAIGN_FAMILY,
                "memory_treatment_fingerprint": treatment_fingerprint(
                    _canonical_v2_prompt_fingerprints()
                ),
            }
        )
        manifest["config"].update(
            {
                "memory_condition": tasks[0].memory_condition,
                "reasoning_context_requested": "current_turn",
                "reasoning_context_required": True,
            }
        )
    return manifest


def failed_cells_from_manifest(
    source_path: Path, *, model_id: str, prompt_version: str, objective: str,
    prompt_condition: str | None = None,
    memory_condition: str | None = None,
) -> tuple[tuple[tuple[int, int], ...], dict[str, str]]:
    """Select failed cells from a terminal matching full-cohort manifest."""
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    if (source.get("model") != model_id or source.get("objective") != objective
            or source.get("prompt_version") != prompt_version
            or source.get("prompt_condition") != prompt_condition
            or source.get("memory_condition") != memory_condition
            or source.get("finished_at") is None):
        raise ValueError("recovery source must be a finished matching campaign")
    original = build_tasks(objective, source["campaign_tag"],
                           model_id=model_id, prompt_version=prompt_version,
                           prompt_condition=prompt_condition,
                           memory_condition=memory_condition)
    if [dict(row, prompt_condition=row.get("prompt_condition"))
            for row in source.get("tasks", [])] != [task_record(task) for task in original]:
        raise ValueError("recovery source does not match the frozen 50-cell schedule")
    outcomes = source.get("outcomes")
    if not isinstance(outcomes, list) or len(outcomes) != len(original):
        raise ValueError("recovery source is missing task outcomes")
    by_cell = {}
    for outcome in outcomes:
        cell = (outcome.get("initial_correct_support"), outcome.get("replicate"))
        if cell in by_cell or outcome.get("status") not in ("complete", "failed"):
            raise ValueError("recovery source has duplicate or unknown outcomes")
        by_cell[cell] = outcome
    failed = []
    for task in original:
        cell = (task.initial_correct_support, task.replicate)
        outcome = by_cell.get(cell)
        if outcome is None or any(outcome.get(key) != value
                                  for key, value in task_record(task).items()):
            raise ValueError("recovery source outcome identity does not match its task")
        if outcome["status"] == "complete":
            validate_task_artifact(task)
        else:
            failed.append(cell)
    if source.get("failures") != len(failed) or not failed:
        raise ValueError("recovery source failure count is inconsistent or zero")
    return tuple(failed), {
        "campaign_tag": source["campaign_tag"],
        "manifest": str(source_path.resolve()),
        "manifest_sha256": hashlib.sha256(source_bytes).hexdigest(),
    }


def _atomic_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(path)
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def checkpoint_estimated_cost(output_path: Path) -> tuple[float | None, bool]:
    """Return saved call cost and whether the checkpoint accounts for all usage."""
    try:
        artifact = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, False
    if not isinstance(artifact, dict):
        return None, False
    rounds = artifact.get("rounds")
    pending_round = artifact.get("pending_round")
    if not isinstance(rounds, list) or (
        pending_round is not None and not isinstance(pending_round, dict)
    ):
        return None, False
    calls: list[dict[str, Any]] = []
    for round_record in rounds:
        if not isinstance(round_record, dict) or not isinstance(
            round_record.get("calls"), list
        ):
            return None, False
        calls.extend(round_record["calls"])
    if pending_round is not None:
        if not isinstance(pending_round.get("calls"), list):
            return None, False
        calls.extend(pending_round["calls"])
    amounts: list[float] = []
    for call in calls:
        if not isinstance(call, dict):
            return None, False
        if call.get("decision_type", "llm") == "policy":
            continue
        amount = call.get("estimated_cost_usd")
        if (
            type(amount) not in (int, float)
            or not math.isfinite(amount)
            or amount < 0
        ):
            return None, False
        amounts.append(float(amount))
    unresolved_api_errors = bool(
        pending_round is not None and pending_round.get("errors")
    )
    return sum(amounts), not unresolved_api_errors


class CampaignRequestStopped(RuntimeError):
    """No request was started because the campaign context contract failed."""


def _canonical_v2_prompt_fingerprints() -> dict[str, str]:
    from consensus_dynamics.experiment import rules_for_instruction_variant
    from consensus_dynamics.prompt_ablations import fingerprint

    return {
        "collective": fingerprint(
            rules_for_instruction_variant("baseline", prompt_version=PROMPT_VERSION_V2)
        ),
        "individual": fingerprint(
            rules_for_instruction_variant(
                INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
                prompt_version=PROMPT_VERSION_V2,
            )
        ),
    }


def run_task(
    task: LunaTask,
    api_key: str,
    max_cost_per_game_usd: float,
    *,
    campaign_stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    if campaign_stop_event is not None and campaign_stop_event.is_set():
        raise CampaignRequestStopped("campaign stopped after an unconfirmed reasoning context")
    client = RecordingLunaResponsesClient(
        api_key,
        model=task.model_id,
        timeout_seconds=600.0,
        max_retries=0,
        reasoning_summary=DEFAULT_REASONING_SUMMARY,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        reasoning_context="current_turn" if task.memory_condition is not None else None,
        require_reasoning_context=task.memory_condition is not None,
        campaign_stop_event=campaign_stop_event,
        memory_condition=task.memory_condition,
    )
    result = run_stay_switch_experiment(
        client,
        seed=task.seed,
        output_path=task.output_path,
        model=task.model_id,
        max_cost_usd=max_cost_per_game_usd,
        num_rounds=OPEN_WEIGHT_COMPARISON_NUM_ROUNDS,
        reasoning_summary=DEFAULT_REASONING_SUMMARY,
        post_consensus_rounds=OPEN_WEIGHT_COMPARISON_POST_CONSENSUS_ROUNDS,
        initialization=INITIALIZATION_EXACT_CORRECT_SUPPORT,
        initial_correct_support=task.initial_correct_support,
        information_variant=INFORMATION_VARIANT_BASELINE,
        instruction_variant=OBJECTIVE_INSTRUCTION[task.objective],
        prompt_version=task.prompt_version,
        prompt_condition=task.prompt_condition,
        memory_condition=task.memory_condition,
        protocol_variant=protocol_variant_for_task(task),
        max_output_tokens=MAX_OUTPUT_TOKENS,
        pricing_profile=LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
        execution_metadata={
            "sampling": "api-default; temperature, top_p, and seed omitted",
            "automatic_retries_per_call": 0,
            "model_id": task.model_id,
            "campaign_cost_reservation_usd": max_cost_per_game_usd,
            "previous_response_linkage": {
                "mode": "none" if task.memory_condition == LAST_STATE_ONLY else "per-agent response_id",
                "calls": LUNA_GAME_CALLS,
                "initial_calls": LUNA_GAME_CALLS if task.memory_condition == LAST_STATE_ONLY else NUM_AGENTS - 1,
                "linked_calls": 0 if task.memory_condition == LAST_STATE_ONLY else LUNA_GAME_CALLS - (NUM_AGENTS - 1),
            },
            **(
                {
                    "reasoning_context_requested": "current_turn",
                    "reasoning_context_required": True,
                    "memory_treatment": {
                        "campaign_family": MEMORY_TREATMENT_CAMPAIGN_FAMILY,
                        "condition": task.memory_condition,
                    },
                    "memory_treatment_fingerprint": treatment_fingerprint(
                        _canonical_v2_prompt_fingerprints()
                    ),
                }
                if task.memory_condition is not None else {}
            ),
        },
    )
    result["config"]["execution_metadata"]["previous_response_linkage"] = (
        client.linkage_record()
    )
    _atomic_write(task.output_path, result)
    validated = validate_task_artifact(task)
    return {
        **task_record(task),
        "status": "complete",
        "summary": result["summary"],
        "validated_seed": validated["seed"],
    }


def run_campaign(
    tasks: tuple[LunaTask, ...],
    manifest: dict[str, Any],
    manifest_path: Path,
    api_key: str,
    max_cost_per_game_usd: float,
    *,
    task_runner: Callable[..., dict[str, Any]] | None = None,
) -> int:
    manifest_path.parent.mkdir(parents=True, exist_ok=False)
    _atomic_write(manifest_path, manifest)
    failures = 0
    total_estimated_cost = 0.0
    unaccounted_cost_failures = 0
    campaign_stop_event = threading.Event()
    selected_runner = run_task if task_runner is None else task_runner
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_PARALLEL_GAMES) as executor:
        futures = {
            executor.submit(
                selected_runner,
                task,
                api_key,
                max_cost_per_game_usd,
                campaign_stop_event=campaign_stop_event,
            ): task
            for task in tasks
        }
        for future in concurrent.futures.as_completed(futures):
            task = futures[future]
            try:
                outcome = future.result()
                task_cost = outcome["summary"]["total_estimated_cost_usd"]
                outcome["estimated_api_cost_usd"] = task_cost
                outcome["cost_accounting_complete"] = True
            except Exception as exc:
                stopped_without_request = isinstance(exc, CampaignRequestStopped)
                failures += 1
                if stopped_without_request and not task.output_path.exists():
                    task_cost, task_cost_complete = 0.0, True
                else:
                    task_cost, task_cost_complete = checkpoint_estimated_cost(
                        task.output_path
                    )
                outcome = {
                    **task_record(task),
                    "status": "unattempted" if stopped_without_request else "failed",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "estimated_api_cost_usd": task_cost,
                    "cost_accounting_complete": task_cost_complete,
                }
                evidence = getattr(exc, "evidence", None)
                if type(evidence) is dict:
                    outcome["evidence"] = evidence
                if isinstance(exc, ReasoningContextContractError):
                    campaign_stop_event.set()
                if not task_cost_complete:
                    unaccounted_cost_failures += 1
            if outcome["estimated_api_cost_usd"] is not None:
                total_estimated_cost += outcome["estimated_api_cost_usd"]
            manifest["outcomes"].append(outcome)
            manifest["estimated_api_cost_usd_so_far"] = total_estimated_cost
            manifest["cost_accounting_complete"] = unaccounted_cost_failures == 0
            manifest["unaccounted_cost_failures"] = unaccounted_cost_failures
            _atomic_write(manifest_path, manifest)
            print(
                f"{outcome['status']} support={task.initial_correct_support} rep={task.replicate}",
                flush=True,
            )
    manifest["outcomes"].sort(
        key=lambda row: (row["initial_correct_support"], row["replicate"])
    )
    manifest["failures"] = sum(
        outcome["status"] == "failed" for outcome in manifest["outcomes"]
    )
    unattempted_count = sum(
        outcome["status"] == "unattempted" for outcome in manifest["outcomes"]
    )
    if tasks[0].memory_condition is not None:
        manifest["unattempted"] = unattempted_count
    manifest["finished_at"] = base.utc_now()
    manifest["estimated_api_cost_usd"] = total_estimated_cost
    manifest["cost_accounting_complete"] = unaccounted_cost_failures == 0
    manifest["unaccounted_cost_failures"] = unaccounted_cost_failures
    _atomic_write(manifest_path, manifest)
    print(
        f"games={sum(row['status'] == 'complete' for row in manifest['outcomes'])}/{len(tasks)} "
        f"failed={manifest['failures']} unattempted={unattempted_count} "
        f"estimated_api_cost=${total_estimated_cost:.4f}"
    )
    return 0 if failures == 0 else 1


def main(argv: list[str] | None = None) -> int:
    require_supported_python()
    print(
        f"runner_python={sys.executable} python_version={sys.version.split()[0]}",
        flush=True,
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=tuple(MODEL_SLUG_BY_ID), default=MODEL_ID,
        help="Responses API model ID (default: GPT-5.6 Luna)",
    )
    parser.add_argument("--prompt-version", choices=PROMPT_VERSIONS, default=PROMPT_VERSION_V2)
    parser.add_argument("--prompt-condition", choices=ROBUSTNESS_CONDITIONS)
    parser.add_argument("--memory-condition", choices=MEMORY_TREATMENTS)
    parser.add_argument("--objective", choices=tuple(OBJECTIVE_INSTRUCTION), required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--max-cost-usd", type=float, required=True,
                        help="paired-cohort cost ceiling for the selected schedule")
    parser.add_argument("--max-cost-per-game-usd", type=float, required=True,
                        help="maximum estimated API cost reserved for each game")
    parser.add_argument(
        "--task-cell",
        help="run one registered SUPPORT:REPLICATE cell; requires a smoke-specific tag",
    )
    parser.add_argument(
        "--retry-failed-from", type=Path,
        help="run only failed cells from a finished matching 50-cell campaign",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.max_cost_usd <= 0 or args.max_cost_per_game_usd <= 0:
        parser.error("both cost ceilings must be positive")
    if args.prompt_condition is not None and args.prompt_version != PROMPT_VERSION_V2:
        parser.error("prompt conditions are registered only for prompt v2")
    if args.memory_condition is not None and (
        args.prompt_version != PROMPT_VERSION_V2 or args.prompt_condition is not None
    ):
        parser.error("memory treatments require canonical v2 without a prompt condition")
    if args.task_cell is not None and args.retry_failed_from is not None:
        parser.error("--task-cell and --retry-failed-from are mutually exclusive")
    if args.retry_failed_from is not None and (
        "recovery" not in args.tag
    ):
        parser.error("failed-cell recovery requires a distinct recovery tag")
    task_cell = None
    if args.task_cell is not None:
        match = re.fullmatch(r"([1-5]):([1-9]|10)", args.task_cell)
        if match is None:
            parser.error("--task-cell must be a registered SUPPORT:REPLICATE pair")
        task_cell = (int(match.group(1)), int(match.group(2)))
    tasks = build_tasks(
        args.objective, args.tag, task_cell=task_cell, model_id=args.model,
        prompt_version=args.prompt_version, prompt_condition=args.prompt_condition,
        memory_condition=args.memory_condition,
    )
    recovery_source = None
    if args.retry_failed_from is not None:
        failed_cells, recovery_source = failed_cells_from_manifest(
            args.retry_failed_from, model_id=args.model,
            prompt_version=args.prompt_version, objective=args.objective,
            prompt_condition=args.prompt_condition,
            memory_condition=args.memory_condition,
        )
        tasks = tuple(task for task in tasks if
                      (task.initial_correct_support, task.replicate) in failed_cells)
    paired_game_count = (2 if task_cell is not None else
                         len(tasks) if recovery_source is not None else 100)
    reserved = args.max_cost_per_game_usd * paired_game_count
    if reserved > args.max_cost_usd + 1e-9:
        parser.error(
            f"{paired_game_count} per-game cost reservations exceed the "
            "paired campaign-wide ceiling"
        )
    manifest = manifest_template(
        args.objective, args.tag, tasks,
        max_cost_usd=args.max_cost_usd,
        max_cost_per_game_usd=args.max_cost_per_game_usd,
        smoke_test_cell=task_cell,
        recovery_source=recovery_source,
    )
    manifest_path = tasks[0].output_path.parent / "campaign.json"
    collisions = [task.output_path for task in tasks if task.output_path.exists()]
    if collisions or manifest_path.exists():
        raise SystemExit("output collision; use a new campaign tag")
    print(
        f"objective={args.objective} games={len(tasks)} "
        f"supports={tuple(task.initial_correct_support for task in tasks)}"
    )
    if task_cell is not None:
        print(f"smoke_cell=support-{task_cell[0]} replicate-{task_cell[1]} seed={tasks[0].seed}")
    selected_protocol_variant = protocol_variant_for_task(tasks[0])
    print(f"seeds={len(OPEN_WEIGHT_COMPARISON_SEEDS)} rounds=R0-R14 prompt_version={args.prompt_version} prompt_condition={args.prompt_condition} memory_condition={args.memory_condition} protocol_variant={selected_protocol_variant}")
    print(
        f"model={args.model} workers={MAX_PARALLEL_GAMES} "
        f"paired_campaign_cost=${args.max_cost_usd:.2f} reserved=${reserved:.2f}"
    )
    print(f"output={manifest_path}")
    if args.dry_run:
        print("dry_run=True; credentials not inspected, no files written, and no API calls")
        return 0

    env_path = REPOSITORY_ROOT / ".env"
    secure_ignored_env_file(env_path, REPOSITORY_ROOT)
    load_env_file(env_path)
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is missing from the protected repository .env")
    return run_campaign(
        tasks, manifest, manifest_path, api_key, args.max_cost_per_game_usd
    )


if __name__ == "__main__":
    raise SystemExit(main())
