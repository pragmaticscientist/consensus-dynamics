"""Shared, treatment-neutral support for focal-agent control probes.

The probe launchers deliberately keep their design, scripted interventions,
qualification rules, and stopping behavior local.  This module owns the parts
that must be identical across those launchers: instruction-variant selection,
output namespacing, atomic artifact handling, call records, and simple state
bookkeeping.
"""

from __future__ import annotations

import dataclasses
import concurrent.futures
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

from consensus_dynamics.core import MODEL_PRICING, NUM_AGENTS, load_env_file
from consensus_dynamics.experiment import (
    ACTION_STAY,
    ACTION_SWITCH,
    LEGACY_INSTRUCTION_VARIANT as DEFAULT_INSTRUCTION_VARIANT,
    LEGACY_PROMPT_VERSION as DEFAULT_PROMPT_VERSION,
    INFORMATION_VARIANT_BASELINE,
    INSTRUCTION_VARIANT_BASELINE,
    INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
    INSTRUCTION_VARIANTS,
    PROMPT_VERSION_V1,
    PROMPT_VERSION_V2,
    PROTOCOL,
    Action,
    ActionResponse,
    protocol_for_variants,
    role_instructions,
)
from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics.storage import temporary_sibling


# Controls retain their registered v1/v2 treatments.
PROMPT_VERSIONS = (PROMPT_VERSION_V1, PROMPT_VERSION_V2)


@dataclass(frozen=True)
class InstructionContext:
    """Resolved prompt/protocol selection for one probe artifact."""

    instruction_variant: str
    prompt_version: str
    protocol: str
    probe_instructions: str


def instruction_context(
    instruction_variant: str = DEFAULT_INSTRUCTION_VARIANT,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> InstructionContext:
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError("control probes support only prompt v1 and v2")
    if instruction_variant not in INSTRUCTION_VARIANTS:
        raise ValueError(f"invalid instruction variant: {instruction_variant!r}")
    return InstructionContext(
        instruction_variant=instruction_variant,
        prompt_version=prompt_version,
        protocol=protocol_for_variants(
            INFORMATION_VARIANT_BASELINE,
            instruction_variant,
            prompt_version=prompt_version,
        ),
        probe_instructions=role_instructions(
            False,
            instruction_variant=instruction_variant,
            prompt_version=prompt_version,
        ),
    )


def campaign_id_for_variant(
    baseline_campaign_id: str,
    instruction_variant: str = DEFAULT_INSTRUCTION_VARIANT,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> str:
    instruction_context(instruction_variant, prompt_version)
    if prompt_version == PROMPT_VERSION_V1:
        if instruction_variant == INSTRUCTION_VARIANT_BASELINE:
            return baseline_campaign_id
        if instruction_variant == INSTRUCTION_VARIANT_INDIVIDUAL_GOAL:
            return f"{baseline_campaign_id}-individual-goal-v1"
    if prompt_version == PROMPT_VERSION_V2:
        objective = (
            "collective-objective"
            if instruction_variant == INSTRUCTION_VARIANT_BASELINE
            else "individual-objective"
        )
        return f"{baseline_campaign_id}-{objective}-v2"
    raise AssertionError("instruction_context accepted an unknown prompt selection")


def experiment_id_for_variant(
    baseline_experiment_id: str,
    instruction_variant: str = DEFAULT_INSTRUCTION_VARIANT,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> str:
    instruction_context(instruction_variant, prompt_version)
    if (
        prompt_version == PROMPT_VERSION_V1
        and instruction_variant == INSTRUCTION_VARIANT_BASELINE
    ):
        return baseline_experiment_id
    stem = (
        baseline_experiment_id[:-3]
        if baseline_experiment_id.endswith("_v1")
        else baseline_experiment_id
    )
    if prompt_version == PROMPT_VERSION_V1:
        return f"{stem}_individual_goal_v1"
    objective = (
        "collective_objective"
        if instruction_variant == INSTRUCTION_VARIANT_BASELINE
        else "individual_objective"
    )
    return f"{stem}_{objective}_v2"


def variant_metadata(context: InstructionContext) -> dict[str, str]:
    metadata = {"protocol": context.protocol}
    if context.prompt_version != DEFAULT_PROMPT_VERSION:
        metadata["prompt_version"] = context.prompt_version
    if context.instruction_variant != INSTRUCTION_VARIANT_BASELINE:
        metadata.update(
            {
                "instruction_variant": context.instruction_variant,
                "baseline_protocol_for_pairing": protocol_for_variants(
                    INFORMATION_VARIANT_BASELINE,
                    INSTRUCTION_VARIANT_BASELINE,
                    prompt_version=context.prompt_version,
                ),
            }
        )
    return metadata


def prompt_change_description(
    context: InstructionContext,
    *,
    v1_description: str = "none",
) -> str:
    if context.prompt_version == DEFAULT_PROMPT_VERSION:
        return v1_description
    return "registered objective prompt; game mechanics and information remain unchanged"


def task_variant_metadata(
    instruction_variant: str,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> dict[str, str]:
    instruction_context(instruction_variant, prompt_version)
    metadata: dict[str, str] = {}
    if instruction_variant != INSTRUCTION_VARIANT_BASELINE:
        metadata["instruction_variant"] = instruction_variant
    if prompt_version != DEFAULT_PROMPT_VERSION:
        metadata["prompt_version"] = prompt_version
    return metadata


def validate_artifact_context(
    result: dict[str, Any],
    instruction_variant: str = DEFAULT_INSTRUCTION_VARIANT,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> InstructionContext:
    context = instruction_context(instruction_variant, prompt_version)
    if result.get("protocol") != context.protocol:
        raise ValueError("artifact protocol does not match its instruction variant")
    recorded_variant = result.get("instruction_variant")
    if recorded_variant is None:
        # Historical artifacts predate the explicit field and are baseline only.
        recorded_variant = INSTRUCTION_VARIANT_BASELINE
    if recorded_variant != context.instruction_variant:
        raise ValueError("artifact instruction variant mismatch")
    recorded_prompt_version = result.get("prompt_version", DEFAULT_PROMPT_VERSION)
    if recorded_prompt_version != context.prompt_version:
        raise ValueError("artifact prompt version mismatch")
    return context


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(path)
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def archive_incomplete_artifact(
    path: Path,
    *,
    name_template: str = "{stem}-attempt-{attempt}-partial{suffix}",
) -> Path:
    for attempt in range(1, 100):
        archived = path.with_name(
            name_template.format(
                stem=path.stem,
                suffix=path.suffix,
                attempt=attempt,
            )
        )
        if not archived.exists():
            os.replace(path, archived)
            return archived
    raise RuntimeError(f"could not archive incomplete artifact: {path}")


def agree_disagree(votes: list[int], agent_index: int) -> tuple[int, int]:
    own_vote = votes[agent_index]
    agree = sum(
        vote == own_vote
        for index, vote in enumerate(votes)
        if index != agent_index
    )
    return agree, NUM_AGENTS - 1 - agree


def apply_actions(votes: list[int], actions: dict[int, Action]) -> list[int]:
    if set(actions) != set(range(NUM_AGENTS)):
        raise AssertionError("actions do not cover all participants")
    return [
        vote if actions[index] == ACTION_STAY else 1 - vote
        for index, vote in enumerate(votes)
    ]


def focal_call_record(
    *,
    agent: int,
    model: str,
    context: InstructionContext,
    agree_count: int,
    disagree_count: int,
    prompt: str,
    response: ActionResponse,
) -> dict[str, Any]:
    record = {
        "agent": agent,
        "is_source": False,
        "decision_type": "llm",
        "model": model,
        "instructions": context.probe_instructions,
        "agree_count": agree_count,
        "disagree_count": disagree_count,
        "prompt": prompt,
        "action": response.action,
        "usage": dataclasses.asdict(response.usage),
        "reasoning_summaries": list(response.reasoning_summaries),
        "estimated_cost_usd": response.usage.cost_usd_for(MODEL_PRICING[model]),
    }
    if response.activation_capture is not None:
        record["response_id"] = response.response_id
        record["activation_capture"] = dict(response.activation_capture)
    return record


def scripted_call_record(
    *,
    agent: int,
    is_source: bool,
    policy: str,
    agree_count: int,
    disagree_count: int,
    action: Action,
    decision_type: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "agent": agent,
        "is_source": is_source,
        "decision_type": decision_type
        or ("fixed_source_policy" if is_source else "scripted_policy"),
        "policy": policy,
        "agree_count": agree_count,
        "disagree_count": disagree_count,
        "action": action,
        "estimated_cost_usd": 0.0,
        "reasoning_summaries": [],
    }
    if extra:
        record.update(extra)
    return record


def llm_usage_summary(rounds: list[dict[str, Any]]) -> dict[str, int | float]:
    calls = [
        call
        for round_result in rounds
        for call in round_result.get("calls", [])
        if call.get("decision_type") == "llm"
    ]
    return {
        "total_calls": len(calls),
        "total_estimated_cost_usd": sum(
            call["estimated_cost_usd"] for call in calls
        ),
        "total_input_tokens": sum(call["usage"]["input_tokens"] for call in calls),
        "total_cached_input_tokens": sum(
            call["usage"]["cached_input_tokens"] for call in calls
        ),
        "total_cache_write_tokens": sum(
            call["usage"]["cache_write_tokens"] for call in calls
        ),
        "total_output_tokens": sum(call["usage"]["output_tokens"] for call in calls),
    }


def completed_outcome(outcome: dict[str, Any]) -> bool:
    return outcome.get("status") in ("complete", "already_complete")


def qualified_count(
    outcomes: list[dict[str, Any]],
    *,
    condition: str,
    summary_key: str,
) -> int:
    return sum(
        outcome.get("condition") == condition
        and completed_outcome(outcome)
        and outcome.get("summary", {}).get(summary_key) is True
        for outcome in outcomes
    )


def next_attempt(outcomes: list[dict[str, Any]], *, condition: str) -> int:
    return (
        max(
            (
                int(outcome["attempt"])
                for outcome in outcomes
                if outcome.get("condition") == condition
            ),
            default=0,
        )
        + 1
    )


TaskT = TypeVar("TaskT")


def run_qualified_attempt_campaign(
    *,
    manifest_path: Path,
    campaign_id: str,
    target_per_condition: int,
    max_attempts_per_condition: int,
    max_workers: int,
    max_cost_usd: float,
    conditions: tuple[str, ...],
    make_task: Callable[[str, int], TaskT],
    task_record: Callable[[TaskT], dict[str, Any]],
    run_task: Callable[[TaskT, str, float], dict[str, Any]],
    qualified: Callable[[list[dict[str, Any]], str], int],
    manifest_template: Callable[[], dict[str, Any]],
    summarize_campaign: Callable[[list[dict[str, Any]]], dict[str, Any]],
    finished_at: Callable[[], str],
    write_json: Callable[[Path, dict[str, Any]], None] = atomic_write_json,
    mark_exhausted_conditions_immediately: bool = True,
    submit_all_eligible_tasks: bool = False,
    missing_api_key_message: str = "OPENAI_API_KEY is missing",
) -> int:
    """Run the common qualified-attempt campaign lifecycle.

    Treatment construction and qualification remain callbacks.  The boolean
    exhaustion policy preserves the two historical scheduler behaviors: most
    probes fail as soon as any unfinished condition exhausts its attempts;
    strong-erosion/recent-growth continue other eligible conditions and fail
    once none remain.
    """

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("campaign_id") != campaign_id
            or manifest.get("target_qualified_tests_per_condition")
            != target_per_condition
        ):
            raise SystemExit("existing campaign identity or target differs")
    else:
        manifest = manifest_template()
        write_json(manifest_path, manifest)

    load_env_file(REPOSITORY_ROOT / ".env")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(missing_api_key_message)

    failures = 0
    while any(
        qualified(manifest["outcomes"], condition) < target_per_condition
        for condition in conditions
    ):
        tasks: list[TaskT] = []
        exhausted = 0
        for condition in conditions:
            if qualified(manifest["outcomes"], condition) >= target_per_condition:
                continue
            attempt = next_attempt(manifest["outcomes"], condition=condition)
            if attempt > max_attempts_per_condition:
                exhausted += 1
                continue
            tasks.append(make_task(condition, attempt))

        if mark_exhausted_conditions_immediately:
            failures += exhausted
        elif not tasks and exhausted:
            failures += 1
        if not submit_all_eligible_tasks:
            tasks = tasks[:max_workers]
        if not tasks:
            break

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(max_workers, len(tasks))
        ) as executor:
            futures = {
                executor.submit(run_task, task, api_key, max_cost_usd): task
                for task in tasks
            }
            for future in concurrent.futures.as_completed(futures):
                task = futures[future]
                try:
                    outcome = future.result()
                except Exception as exc:
                    failures += 1
                    outcome = {
                        **task_record(task),
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    }
                manifest["outcomes"].append(outcome)
                write_json(manifest_path, manifest)
                condition = getattr(task, "condition")
                attempt = getattr(task, "attempt")
                print(
                    f"{outcome['status']}: {condition} attempt {attempt:03d}",
                    flush=True,
                )
        if failures:
            break

    manifest["outcomes"].sort(
        key=lambda outcome: (outcome["condition"], outcome["attempt"])
    )
    manifest["summary"] = summarize_campaign(manifest["outcomes"])
    manifest["finished_at"] = finished_at()
    manifest["failures"] = failures
    write_json(manifest_path, manifest)
    print(json.dumps(manifest["summary"], indent=2))
    return 1 if failures else 0


def add_instruction_variant_argument(parser: Any) -> None:
    parser.add_argument(
        "--instruction-variant",
        choices=INSTRUCTION_VARIANTS,
        default=DEFAULT_INSTRUCTION_VARIANT,
    )
    parser.add_argument(
        "--prompt-version",
        choices=PROMPT_VERSIONS,
        default=DEFAULT_PROMPT_VERSION,
    )


__all__ = [
    "InstructionContext",
    "add_instruction_variant_argument",
    "agree_disagree",
    "apply_actions",
    "archive_incomplete_artifact",
    "atomic_write_json",
    "campaign_id_for_variant",
    "completed_outcome",
    "experiment_id_for_variant",
    "focal_call_record",
    "instruction_context",
    "llm_usage_summary",
    "next_attempt",
    "prompt_change_description",
    "qualified_count",
    "run_qualified_attempt_campaign",
    "scripted_call_record",
    "task_variant_metadata",
    "validate_artifact_context",
    "variant_metadata",
]
