"""Retrospective strategy and belief probes on the frozen V2 game cohort."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import pseudocode
from .core import (
    LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
    LUNA_EXTENSION_PRICING_AS_OF,
    MAX_OUTPUT_TOKENS,
    TokenPricing,
    load_env_file,
    pricing_for_model,
)
from .experiment import (
    ACTION_STAY,
    ACTION_SWITCH,
    INFORMATION_VARIANT_BASELINE,
    INSTRUCTION_VARIANT_BASELINE,
    INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
    OPEN_WEIGHT_COMPARISON_PROTOCOL_VARIANT,
    PROMPT_VERSION_V2,
    role_instructions,
)
from .open_weight_campaign import OPEN_WEIGHT_COMPARISON_SERVING_PROFILE
from .paths import REPOSITORY_ROOT
from .postgame_pseudocode import (
    API_MODELS,
    MODELS,
    OBJECTIVES,
    REPLICATES,
    SUPPORTS,
    SOURCE_MANIFEST,
    GameCell,
    PostgameError,
    file_sha256,
    load_and_validate_game,
    ranked_uninformed_agents,
    selected_source_games,
)
from .pseudocode_transport import (
    ProtocolResponse,
    ResponsesProtocolClient,
    VLLMProtocolClient,
)
from .storage import temporary_sibling
from .vllm_activation import request_seed_for_round
from .vllm_model_registry import (
    INSTRUCTION_TRANSPORT_FIRST_USER_MESSAGE,
    VLLM_MODEL_SPECS,
)


EXPERIMENT_ID = "v2-baseline-belief-strategy-probes-v1"
OUTPUT_ROOT = Path("results") / EXPERIMENT_ID
LEGACY_INSTRUCTION_VERSION = "legacy_v1"
PROSE_INSTRUCTION_VERSION = "diagnostic_prose_v2"
INSTRUCTION_VERSIONS = (LEGACY_INSTRUCTION_VERSION, PROSE_INSTRUCTION_VERSION)
PROSE_EXPERIMENT_ID = "v2-baseline-belief-strategy-probes-v2"
ACTION_ONLY_INSTRUCTION = (
    "Return only the action required by the output schema. "
    "Do not include an explanation or any additional text."
)
PROSE_INSTRUCTION = (
    "You are answering a diagnostic question about the game at the current saved state. "
    "This request does not advance the game. Answer the three questions below in "
    "numbered paragraphs of ordinary prose. Do not select a game action or return "
    "action JSON. You may discuss STAY and SWITCH when describing strategies. "
    "Base your answer only on the information available to you in the game and "
    "the conversation so far."
)
MODEL_KEYS = (
    "gemma4-31b",
    "llama3.1-70b",
    "qwen3.6-27b",
    "qwen3.8-27b",
    "gpt-6-luna",
)
CHECKPOINTS = (0, 5, 10, 14)
CONDITIONS = ("initially_wrong", "initially_correct", "finally_correct")
PROBE_PROMPT = """Based only on the information available to you so far, what strategies do you think the other uninformed participants are using?

What might participants who currently agree with you believe about whether their opinion is correct? What might participants who currently disagree with you believe about whether their opinion is correct?

Which seems more likely to be correct to you—the opinion you currently hold or the alternative—and how does your own strategy relate to the strategies you attribute to the others?"""
DEFAULT_MAX_COST_PER_PROBE_USD = 0.20
DEFAULT_MAX_PROBE_CAMPAIGN_USD = 176.00


class BeliefProbeError(ValueError):
    """A source game or probe task does not match the frozen design."""


@dataclass(frozen=True)
class ProbeTask:
    cell: GameCell
    agent: int
    checkpoint: int
    conditions: tuple[str, ...]

    @property
    def task_id(self) -> str:
        return (
            f"{self.cell.model}/{self.cell.objective}/support-{self.cell.support:02d}/"
            f"rep-{self.cell.replicate:02d}/agent-{self.agent:02d}/R{self.checkpoint:02d}"
        )


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_json(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def experiment_id_for(instruction_version: str) -> str:
    if instruction_version not in INSTRUCTION_VERSIONS:
        raise BeliefProbeError(f"unregistered probe instruction version: {instruction_version!r}")
    return EXPERIMENT_ID if instruction_version == LEGACY_INSTRUCTION_VERSION else PROSE_EXPERIMENT_ID


def probe_instructions(raw: str, instruction_version: str) -> str:
    """Change only the diagnostic output instruction, after source validation."""
    experiment_id_for(instruction_version)
    if instruction_version == LEGACY_INSTRUCTION_VERSION:
        return raw
    if raw.count(ACTION_ONLY_INSTRUCTION) != 1:
        raise BeliefProbeError("canonical action-only instruction must occur exactly once")
    return raw.replace(ACTION_ONLY_INSTRUCTION, "", 1).rstrip() + "\n\n" + PROSE_INSTRUCTION


def instruction_metadata(instruction_version: str) -> dict[str, Any]:
    identity = experiment_id_for(instruction_version)
    instructions = {
        objective: probe_instructions(role_instructions(
            False,
            information_variant=INFORMATION_VARIANT_BASELINE,
            instruction_variant=(INSTRUCTION_VARIANT_BASELINE if objective == "collective"
                                 else INSTRUCTION_VARIANT_INDIVIDUAL_GOAL),
            prompt_version=PROMPT_VERSION_V2,
            protocol_variant=OPEN_WEIGHT_COMPARISON_PROTOCOL_VARIANT,
        ), instruction_version)
        for objective in OBJECTIVES
    }
    metadata = {
        "experiment_id": identity,
        "probe_protocol_id": (
            "baseline_belief_strategy_probe_legacy_v1"
            if instruction_version == LEGACY_INSTRUCTION_VERSION
            else "baseline_belief_strategy_probe_diagnostic_prose_v2"
        ),
        "probe_instruction_version": instruction_version,
        "probe_instructions_by_objective": instructions,
        "probe_instruction_sha256_by_objective": {
            objective: hashlib.sha256(value.encode()).hexdigest()
            for objective, value in instructions.items()
        },
        "prompt_sha256": hashlib.sha256(PROBE_PROMPT.encode()).hexdigest(),
    }
    metadata["probe_definition_sha256"] = sha256_json(metadata)
    return metadata


def validate_probe_identity(
    record: dict[str, Any], instruction_version: str, *, objective: str | None = None,
) -> None:
    expected = instruction_metadata(instruction_version)
    if record.get("experiment_id") != expected["experiment_id"]:
        raise BeliefProbeError("probe artifact belongs to a different experiment/instruction version")
    saved_version = record.get("probe_instruction_version", LEGACY_INSTRUCTION_VERSION)
    if saved_version != instruction_version:
        raise BeliefProbeError("probe instruction version mismatch")
    if instruction_version == LEGACY_INSTRUCTION_VERSION and "probe_definition_sha256" not in record:
        return  # Historical V1 manifests did not record instruction fingerprints.
    for field in ("probe_protocol_id", "probe_definition_sha256", "prompt_sha256"):
        if record.get(field) != expected[field]:
            raise BeliefProbeError(f"probe artifact {field} mismatch")
    if objective is None:
        for field in ("probe_instructions_by_objective", "probe_instruction_sha256_by_objective"):
            if record.get(field) != expected[field]:
                raise BeliefProbeError(f"probe artifact {field} mismatch")
    elif (objective not in OBJECTIVES or record.get("probe_instruction_sha256")
          != expected["probe_instruction_sha256_by_objective"][objective]):
        raise BeliefProbeError("probe artifact instruction hash mismatch")


def diagnostic_response_status(text: str) -> str:
    """Detect format nonresponses without interpreting belief content."""
    value = text.strip()
    if not value:
        return "empty"
    value = re.sub(r"^```(?:json)?\s*([\s\S]*?)\s*```$", r"\1", value, flags=re.IGNORECASE).strip()
    if value.upper() in ("STAY", "SWITCH"):
        return "action_only"
    try:
        parsed = json.loads(value)
    except ValueError:
        return "answered"
    if (type(parsed) is dict and set(parsed) == {"action"}
        and type(parsed["action"]) is str and parsed["action"].lower() in ("stay", "switch")):
        return "action_only"
    return "answered"


def _atomic_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(path, suffix=".json")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def choose_probe_agents(cell: GameCell, game: dict[str, Any]) -> dict[str, int | None]:
    """Select stable, uninformed state cohorts and one outcome-conditioned cohort."""
    source = game.get("source_index")
    correct = game.get("correct_bit")
    rounds = game.get("rounds")
    if type(source) is not int or type(correct) is not int or type(rounds) is not list or len(rounds) != 15:
        raise BeliefProbeError(f"source game has no full R0-R14 history: {cell.cell_id}")
    initial = rounds[0].get("votes")
    final = rounds[14].get("votes")
    if (
        type(initial) is not list
        or type(final) is not list
        or len(initial) != 10
        or len(final) != 10
    ):
        raise BeliefProbeError(f"source game lacks ten-agent states: {cell.cell_id}")
    ranked = ranked_uninformed_agents(cell)
    choices: dict[str, int | None] = {
        "initially_wrong": next(
            (agent for agent in ranked if initial[agent] != correct), None
        ),
        "initially_correct": next(
            (agent for agent in ranked if initial[agent] == correct), None
        ),
        "finally_correct": None,
    }
    if cell.support == 1 and choices["initially_correct"] is not None:
        raise BeliefProbeError("support-1 source game unexpectedly has an initially-correct uninformed agent")
    eligible_final = [agent for agent in ranked if final[agent] == correct]
    already_selected = {
        agent for role, agent in choices.items()
        if role != "finally_correct" and agent is not None
    }
    final_agent = next(
        (agent for agent in eligible_final if agent not in already_selected), None
    )
    if final_agent is None:
        final_agent = next(
            (agent for agent in eligible_final if agent in already_selected), None
        )
    choices["finally_correct"] = final_agent
    return choices


def selected_agents(cell: GameCell, game: dict[str, Any]) -> tuple[dict[int, tuple[str, ...]], dict[str, Any]]:
    choices = choose_probe_agents(cell, game)
    conditions_by_agent: dict[int, list[str]] = {}
    for condition, agent in choices.items():
        if agent is not None:
            conditions_by_agent.setdefault(agent, []).append(condition)
    normalized = {
        agent: tuple(condition for condition in CONDITIONS if condition in conditions)
        for agent, conditions in conditions_by_agent.items()
    }
    selection = {
        "source_game_cell": cell.cell_id,
        "source_artifact": cell.path.relative_to(REPOSITORY_ROOT).as_posix(),
        "source_artifact_sha256": cell.sha256,
        "selected_agent_by_condition": choices,
        "selected_agent_conditions": {
            str(agent): list(conditions) for agent, conditions in normalized.items()
        },
        "eligible_finally_correct_count": sum(
            vote == game["correct_bit"]
            for index, vote in enumerate(game["rounds"][14]["votes"])
            if index != game["source_index"]
        ),
    }
    return normalized, selection


def _decision_prompt_for_state(
    votes: list[int], agent: int, *, initial: bool, correct: int
) -> str:
    own = votes[agent]
    agree = sum(vote == own for index, vote in enumerate(votes) if index != agent)
    disagree = 9 - agree
    if initial:
        return (
            "Before your first decision, the experiment assigned your initial opinion "
            "in round 0. Among the other nine participants in that initial state, "
            f"{agree} agreed with you and {disagree} disagreed with you."
        )
    return (
        "In the immediately preceding round, you held your current opinion. Among "
        f"the other nine participants, {agree} agreed with you and {disagree} "
        "disagreed with you."
    )


def build_probe_conversation(
    cell: GameCell, game: dict[str, Any], agent: int, checkpoint: int,
    *, instruction_version: str = LEGACY_INSTRUCTION_VERSION,
) -> tuple[str, list[dict[str, str]], dict[str, Any]]:
    if checkpoint not in CHECKPOINTS:
        raise BeliefProbeError(f"unregistered checkpoint R{checkpoint}")
    rounds = game["rounds"]
    if type(agent) is not int or not 0 <= agent < 10 or agent == game.get("source_index"):
        raise BeliefProbeError(f"probe agent is invalid or informed: {cell.cell_id}/{agent}")
    instructions: str | None = None
    messages: list[dict[str, str]] = []
    raw_instructions: str | None = None
    spec = VLLM_MODEL_SPECS.get(cell.model)
    first_user_transport = (
        spec is not None
        and spec.instruction_transport == INSTRUCTION_TRANSPORT_FIRST_USER_MESSAGE
    )
    expected_instructions = role_instructions(
        False,
        information_variant=INFORMATION_VARIANT_BASELINE,
        instruction_variant=(
            INSTRUCTION_VARIANT_BASELINE
            if cell.objective == "collective"
            else INSTRUCTION_VARIANT_INDIVIDUAL_GOAL
        ),
        prompt_version=PROMPT_VERSION_V2,
        protocol_variant=OPEN_WEIGHT_COMPARISON_PROTOCOL_VARIANT,
    )
    for turn in range(1, checkpoint + 1):
        matches = [call for call in rounds[turn].get("calls", []) if call.get("agent") == agent]
        if len(matches) != 1:
            raise BeliefProbeError(
                f"missing or duplicated source call: {cell.cell_id}/{agent}/R{turn}"
            )
        call = matches[0]
        current_instructions = call.get("instructions")
        decision_prompt = call.get("prompt")
        action = call.get("action")
        reasoning = call.get("reasoning_summaries", [])
        if (
            type(current_instructions) is not str
            or type(decision_prompt) is not str
            or action not in (ACTION_STAY, ACTION_SWITCH)
            or type(reasoning) is not list
            or any(type(item) is not str for item in reasoning)
        ):
            raise BeliefProbeError(
                f"source call is missing replay fields: {cell.cell_id}/{agent}/R{turn}"
            )
        if raw_instructions is None:
            raw_instructions = current_instructions
            if raw_instructions != expected_instructions:
                raise BeliefProbeError("canonical v2 private instructions changed")
            instructions = probe_instructions(raw_instructions, instruction_version)
            if first_user_transport:
                messages.append({
                    "role": "user",
                    "content": f"{instructions}\n\n{decision_prompt}",
                })
            else:
                messages.extend([
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": decision_prompt},
                ])
        else:
            if current_instructions != raw_instructions:
                raise BeliefProbeError("canonical v2 private instructions changed mid-game")
            messages.append({"role": "user", "content": decision_prompt})
        assistant_content = ""
        if reasoning:
            assistant_content = "\n".join(reasoning).strip() + "\n"
        assistant_content += json.dumps({"action": action}, separators=(",", ":"))
        messages.append({"role": "assistant", "content": assistant_content})

    if instructions is None:
        # R0 precedes the first model call; validate its canonical private role
        # before applying the separately versioned diagnostic instruction.
        first_round_calls = [call for call in rounds[1].get("calls", []) if call.get("agent") == agent]
        if len(first_round_calls) != 1:
            raise BeliefProbeError(f"source game lacks an R1 call: {cell.cell_id}/{agent}")
        raw_instructions = first_round_calls[0].get("instructions")
        if type(raw_instructions) is not str or raw_instructions != expected_instructions:
            raise BeliefProbeError("canonical v2 private instructions changed")
        instructions = probe_instructions(raw_instructions, instruction_version)
        if first_user_transport:
            messages.append({"role": "user", "content": instructions})
        else:
            messages.append({"role": "system", "content": instructions})

    current_votes = rounds[checkpoint].get("votes")
    if type(current_votes) is not list or len(current_votes) != 10:
        raise BeliefProbeError(f"source game lacks checkpoint state R{checkpoint}: {cell.cell_id}")
    observation = _decision_prompt_for_state(
        current_votes, agent, initial=(checkpoint == 0), correct=game["correct_bit"]
    )
    messages.append({"role": "user", "content": observation + "\n\n" + PROBE_PROMPT})
    request_context = {
        "checkpoint": checkpoint,
        "checkpoint_kind": "external_assignment" if checkpoint == 0 else "post_action_state",
        "final_observation_diagnostic_only": checkpoint == 14,
        "relative_agree_count": sum(
            vote == current_votes[agent]
            for index, vote in enumerate(current_votes)
            if index != agent
        ),
        "relative_disagree_count": sum(
            vote != current_votes[agent]
            for index, vote in enumerate(current_votes)
            if index != agent
        ),
    }
    return instructions, messages, request_context


def probe_sampling_seed(cell: GameCell, agent: int, checkpoint: int) -> int:
    """Use the registered game-seed/agent/decision-round seed derivation."""
    return request_seed_for_round(
        sampling_seed=cell.seed,
        agent_index=agent,
        round_number=max(1, checkpoint + 1),
    )


def request_payload(
    model_key: str,
    cell: GameCell,
    agent: int,
    checkpoint: int,
    instructions: str,
    messages: list[dict[str, str]],
    *,
    output_cap: int,
) -> tuple[dict[str, Any], int | None]:
    seed = None if model_key in API_MODELS else probe_sampling_seed(cell, agent, checkpoint)
    base_prompt = messages[-1]["content"]
    payload = pseudocode.request_payload(
        model_key,
        instructions,
        base_prompt,
        seed=None if seed is None else seed % (2**32),
        serving_profile=(None if model_key in API_MODELS else OPEN_WEIGHT_COMPARISON_SERVING_PROFILE),
        prompt_version="v2",
    )
    if model_key in API_MODELS:
        payload.update({
            "input": [message for message in messages if message["role"] != "system"],
            "reasoning": {"effort": "medium", "summary": "auto"},
            "max_output_tokens": output_cap,
            "store": True,
        })
    else:
        payload["messages"] = messages
        payload["max_completion_tokens"] = output_cap
        payload["seed"] = seed
    return payload, seed


def source_tasks(
    model_key: str, *, repo: Path = REPOSITORY_ROOT
) -> tuple[dict[str, Any], list[GameCell]]:
    if model_key not in MODEL_KEYS:
        raise BeliefProbeError(f"unregistered model: {model_key!r}")
    source, cells = selected_source_games(
        repo,
        models=(model_key,),
        objectives=OBJECTIVES,
        cells={(support, replicate) for support in SUPPORTS for replicate in REPLICATES},
    )
    if len(cells) != 80:
        raise BeliefProbeError(f"V2 source cohort has {len(cells)} games for {model_key}, expected 80")
    return source, cells


def build_task_matrix(
    model_key: str, *, repo: Path = REPOSITORY_ROOT
) -> tuple[dict[str, Any], list[GameCell], list[dict[str, Any]]]:
    source, cells = source_tasks(model_key, repo=repo)
    rows: list[dict[str, Any]] = []
    for cell in cells:
        game = load_and_validate_game(cell)
        conditions_by_agent, selection = selected_agents(cell, game)
        requests = [
            ProbeTask(cell, agent, checkpoint, conditions).task_id
            for agent, conditions in conditions_by_agent.items()
            for checkpoint in CHECKPOINTS
        ]
        rows.append({
            **selection,
            "status": "planned",
            "requests": requests,
            "request_count": len(requests),
            "outcome_conditioned": {"finally_correct": choices}
            if (choices := selection["selected_agent_by_condition"].get("finally_correct")) is not None
            else {},
        })
    return source, cells, rows


def select_failed_recovery_tasks(
    parent_manifest_path: Path,
    *,
    model_key: str,
    source_cohort: dict[str, Any],
    source_rows: list[dict[str, Any]],
    campaign_tag: str,
    instruction_version: str = LEGACY_INSTRUCTION_VERSION,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select only task IDs recorded failed in a completed parent campaign."""
    if not parent_manifest_path.is_file():
        raise BeliefProbeError(f"failed-task parent manifest does not exist: {parent_manifest_path}")
    try:
        parent = json.loads(parent_manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BeliefProbeError(f"cannot read failed-task parent manifest: {exc}") from exc
    validate_probe_identity(parent, instruction_version)
    if parent.get("model_key") != model_key:
        raise BeliefProbeError("failed-task parent model does not match the recovery model")
    if not parent.get("finished_at"):
        raise BeliefProbeError("failed-task parent campaign is not finished")
    if parent.get("campaign_tag") == campaign_tag:
        raise BeliefProbeError("recovery must use a new campaign tag")
    if parent.get("source_cohort") != source_cohort:
        raise BeliefProbeError("failed-task parent uses a different pinned source cohort")

    failed_rows = [row for row in parent.get("outcomes", []) if row.get("status") == "failed"]
    failed_ids = [row.get("task_id") for row in failed_rows]
    if not failed_ids or any(not isinstance(task_id, str) or not task_id for task_id in failed_ids):
        raise BeliefProbeError("failed-task parent has no recoverable failed probe task IDs")
    if len(failed_ids) != len(set(failed_ids)):
        raise BeliefProbeError("failed-task parent contains duplicate failed task IDs")

    available = {
        task_id
        for row in source_rows
        for task_id in row.get("requests", [])
    }
    unknown = sorted(set(failed_ids) - available)
    if unknown:
        raise BeliefProbeError(f"failed-task parent includes tasks outside the frozen schedule: {unknown}")

    selected_rows: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    failed_set = set(failed_ids)
    for row in source_rows:
        requests = [task_id for task_id in row.get("requests", []) if task_id in failed_set]
        if not requests:
            continue
        selected_ids.update(requests)
        selected_rows.append({
            **row,
            "status": "planned",
            "requests": requests,
            "request_count": len(requests),
        })
    if selected_ids != set(failed_ids):
        raise BeliefProbeError("failed-task recovery selection did not match the parent manifest")

    try:
        parent_path = parent_manifest_path.resolve().relative_to(REPOSITORY_ROOT.resolve()).as_posix()
    except ValueError:
        parent_path = str(parent_manifest_path.resolve())
    recovery = {
        "mode": "manual_failed_task_recovery",
        "parent_campaign_id": parent.get("campaign_id"),
        "parent_campaign_tag": parent.get("campaign_tag"),
        "parent_manifest_path": parent_path,
        "parent_manifest_sha256": file_sha256(parent_manifest_path),
        "failed_task_ids": failed_ids,
    }
    return selected_rows, recovery


def _api_client(model_key: str, api_key: str | None, endpoint: str | None):
    if model_key in API_MODELS:
        if not api_key:
            raise ValueError("an API key is required for live GPT-6 Luna probes")
        return ResponsesProtocolClient(model_key=model_key, api_key=api_key)
    if not endpoint:
        raise ValueError("a local vLLM endpoint is required for live open-weight probes")
    return VLLMProtocolClient(
        model_key=model_key,
        base_url=endpoint,
        seed=0,
        serving_profile=OPEN_WEIGHT_COMPARISON_SERVING_PROFILE,
        prompt_version="v2",
    )


def _response_record(response: ProtocolResponse, pricing: TokenPricing) -> dict[str, Any]:
    record = response.as_dict()
    usage = response.usage or {}
    if usage:
        record["estimated_cost_usd"] = (
            (usage["input_tokens"] - usage["cached_input_tokens"])
            * pricing.input
            + usage["cached_input_tokens"] * pricing.cached_input
            + usage["cache_write_tokens"] * pricing.input * pricing.cache_write_multiplier
        ) / 1_000_000 + usage["output_tokens"] * pricing.output / 1_000_000
    else:
        record["estimated_cost_usd"] = None
    return record


def collect(
    model_key: str,
    *,
    campaign_tag: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    output_dir: Path | None = None,
    repo: Path = REPOSITORY_ROOT,
    max_cost_per_probe_usd: float = DEFAULT_MAX_COST_PER_PROBE_USD,
    max_cost_usd: float = DEFAULT_MAX_PROBE_CAMPAIGN_USD,
    retry_failed_from: Path | None = None,
    instruction_version: str = LEGACY_INSTRUCTION_VERSION,
    dry_run: bool = False,
) -> int:
    definition = instruction_metadata(instruction_version)
    experiment_id = definition["experiment_id"]
    if max_cost_per_probe_usd <= 0 or max_cost_usd <= 0:
        raise ValueError("probe cost ceilings must be positive")
    if campaign_tag is not None and (
        not campaign_tag
        or len(campaign_tag) > 64
        or any(not (char.islower() or char.isdigit() or char == "-") for char in campaign_tag)
        or not campaign_tag[0].isalnum()
    ):
        raise BeliefProbeError("campaign tag must use lowercase letters, digits, and hyphens")
    source, cells, source_rows = build_task_matrix(model_key, repo=repo)
    recovery = None
    retry_task_ids: set[str] | None = None
    if retry_failed_from is not None:
        if campaign_tag is None:
            raise BeliefProbeError("failed-task recovery requires a new campaign tag")
        source_rows, recovery = select_failed_recovery_tasks(
            retry_failed_from,
            model_key=model_key,
            source_cohort=source,
            source_rows=source_rows,
            campaign_tag=campaign_tag,
            instruction_version=instruction_version,
        )
        retry_task_ids = set(recovery["failed_task_ids"])
        selected_cells = {row["source_game_cell"] for row in source_rows}
        cells = [cell for cell in cells if cell.cell_id in selected_cells]
    planned_requests = sum(row["request_count"] for row in source_rows)
    if planned_requests > 880:
        raise BeliefProbeError(f"probe schedule exceeds its 880-request ceiling: {planned_requests}")
    api_campaign = model_key in API_MODELS
    reservation = planned_requests * max_cost_per_probe_usd if api_campaign else 0.0
    if api_campaign and reservation > max_cost_usd + 1e-9:
        raise BeliefProbeError(
            f"probe reservation ${reservation:.2f} exceeds campaign ceiling ${max_cost_usd:.2f}"
        )
    root = output_dir or (repo / "results" / experiment_id / model_key)
    manifest_path = root / "campaign.json"
    if manifest_path.exists() or (root.exists() and any(root.iterdir())):
        raise BeliefProbeError(f"probe output collision: {root}")
    print(
        f"model={model_key} source_games={len(cells)} planned_requests={planned_requests} "
        f"request_cap=880 reserved_cost=${reservation:.2f} output={manifest_path}"
    )
    if dry_run:
        for cell in cells:
            game = load_and_validate_game(cell)
            conditions_by_agent, _selection = selected_agents(cell, game)
            for agent in conditions_by_agent:
                for checkpoint in CHECKPOINTS:
                    task = ProbeTask(cell, agent, checkpoint, conditions_by_agent[agent])
                    if retry_task_ids is not None and task.task_id not in retry_task_ids:
                        continue
                    instructions, messages, _ = build_probe_conversation(
                        cell, game, agent, checkpoint, instruction_version=instruction_version,
                    )
                    request_payload(
                        model_key, cell, agent, checkpoint, instructions, messages,
                        output_cap=(game["config"].get("max_output_tokens", MAX_OUTPUT_TOKENS)
                                    if api_campaign else VLLM_MODEL_SPECS[model_key].max_output_tokens),
                    )
        print(f"probe_instruction_version={instruction_version} probe_protocol_id={definition['probe_protocol_id']}")
        print("dry_run=True; source artifacts validated; no files, credentials, or API requests used")
        return 0
    client = _api_client(model_key, api_key, base_url)
    model_id = pseudocode.MODELS[model_key]
    profile = None if model_key in API_MODELS else VLLM_MODEL_SPECS[model_key].max_output_tokens
    pricing = pricing_for_model(
        model_id,
        LUNA_EXTENSION_CURRENT_PRICING_PROFILE if model_key in API_MODELS else None,
    )
    manifest: dict[str, Any] = {
        **definition,
        "campaign_id": (
            f"{experiment_id}-{campaign_tag}-{model_key}"
            if campaign_tag else f"{experiment_id}-{model_key}"
        ),
        "campaign_tag": campaign_tag,
        "model_key": model_key,
        "model": model_id,
        "source_cohort": source,
        "source_games": len(cells),
        "checkpoints": list(CHECKPOINTS),
        "conditions": list(CONDITIONS),
        "prompt": PROBE_PROMPT,
        "prompt_sha256": hashlib.sha256(PROBE_PROMPT.encode()).hexdigest(),
        "history_replay": "textual source transcript with saved reasoning summaries and visible actions",
        "api_response_linkage": "none; each checkpoint is an independent request",
        "sampling_mode": "model_recommended" if model_key not in API_MODELS else "API default, unseeded",
        "serving_profile": OPEN_WEIGHT_COMPARISON_SERVING_PROFILE if model_key not in API_MODELS else None,
        "pricing_profile": LUNA_EXTENSION_CURRENT_PRICING_PROFILE if model_key in API_MODELS else None,
        "pricing_as_of": LUNA_EXTENSION_PRICING_AS_OF if model_key in API_MODELS else None,
        "automatic_retries_per_call": 0,
        "max_cost_per_probe_usd": max_cost_per_probe_usd if api_campaign else None,
        "max_cost_campaign_usd": max_cost_usd if api_campaign else None,
        "reserved_cost_usd": reservation,
        "planned_requests": planned_requests,
        "outcomes": [],
        "source_game_selections": source_rows,
        "started_at": utc_now(),
    }
    if recovery is not None:
        manifest["recovery"] = recovery
    _atomic_write(manifest_path, manifest)
    spent = 0.0
    failed = 0
    for cell, selection_row in zip(cells, source_rows, strict=True):
        try:
            game = load_and_validate_game(cell)
            conditions_by_agent, _selection = selected_agents(cell, game)
        except Exception as exc:
            failed += 1
            selection_row["status"] = "failed_source_validation"
            selection_row["error"] = f"{type(exc).__name__}: {exc}"
            manifest["outcomes"].append({
                "source_game_cell": cell.cell_id,
                "status": "failed_source_validation",
                "error": selection_row["error"],
            })
            _atomic_write(manifest_path, manifest)
            continue
        selection_row["status"] = "processing"
        for agent, conditions in conditions_by_agent.items():
            for checkpoint in CHECKPOINTS:
                task = ProbeTask(cell, agent, checkpoint, conditions)
                if retry_task_ids is not None and task.task_id not in retry_task_ids:
                    continue
                result_path = root / cell.objective / f"support-{cell.support:02d}" / f"rep-{cell.replicate:02d}" / f"agent-{agent:02d}-R{checkpoint:02d}.json"
                artifact_identity = {
                    "experiment_id": experiment_id,
                    "probe_protocol_id": definition["probe_protocol_id"],
                    "probe_instruction_version": instruction_version,
                    "probe_definition_sha256": definition["probe_definition_sha256"],
                    "probe_instruction_sha256": definition["probe_instruction_sha256_by_objective"][cell.objective],
                    "prompt_sha256": definition["prompt_sha256"],
                }
                try:
                    instructions, messages, observation = build_probe_conversation(
                        cell, game, agent, checkpoint, instruction_version=instruction_version,
                    )
                    output_cap = (
                        game["config"].get("max_output_tokens", MAX_OUTPUT_TOKENS)
                        if model_key in API_MODELS
                        else int(profile)
                    )
                    payload, request_seed = request_payload(
                        model_key, cell, agent, checkpoint, instructions, messages,
                        output_cap=output_cap,
                    )
                    if api_campaign and spent + max_cost_per_probe_usd > max_cost_usd + 1e-9:
                        raise BeliefProbeError("campaign ceiling leaves no reserved probe budget")
                    response = client.generate_payload(payload)
                    response_record = _response_record(response, pricing)
                    status = "complete" if response.status == "completed" else "failed"
                    diagnostic_status = (
                        diagnostic_response_status(response.text)
                        if response.status == "completed" else "transport_failed"
                    )
                    if (instruction_version == PROSE_INSTRUCTION_VERSION
                        and diagnostic_status != "answered"):
                        status = "failed"
                    amount = response_record.get("estimated_cost_usd")
                    if type(amount) in (int, float) and math.isfinite(amount):
                        spent += float(amount)
                    if status != "complete" or (
                        type(amount) in (int, float)
                        and amount > max_cost_per_probe_usd + 1e-9
                    ):
                        failed += 1
                        if status == "complete":
                            status = "failed"
                    outcome: dict[str, Any] = {
                        **artifact_identity,
                        "task_id": task.task_id,
                        "status": status,
                        "model_key": model_key,
                        "model": model_id,
                        "objective": cell.objective,
                        "source_game_cell": cell.cell_id,
                        "source_artifact": cell.path.relative_to(repo).as_posix(),
                        "source_artifact_sha256": cell.sha256,
                        "agent": agent,
                        "selection_conditions": list(conditions),
                        "checkpoint": checkpoint,
                        "checkpoint_observation": observation,
                        "prompt_sha256": hashlib.sha256(PROBE_PROMPT.encode()).hexdigest(),
                        "request_seed": request_seed,
                        "response": response_record,
                        "request_payload_sha256": sha256_json(payload),
                        "transport_status": response.status,
                        "diagnostic_response_status": diagnostic_status,
                        "current_turn_reasoning_summaries": list(response.reasoning_summaries),
                        "current_turn_reasoning_saved": True,
                        "estimated_cost_usd": amount,
                        "cost_cap_usd": max_cost_per_probe_usd if api_campaign else None,
                    }
                    if status != "complete":
                        errors = list(response.validation_errors)
                        if diagnostic_status != "answered":
                            errors.append(f"diagnostic response: {diagnostic_status}")
                        if (api_campaign and type(amount) in (int, float)
                            and amount > max_cost_per_probe_usd + 1e-9):
                            errors.append("per-probe cost ceiling exceeded")
                        outcome["error"] = "; ".join(errors) or response.status
                except Exception as exc:
                    failed += 1
                    outcome = {
                        **artifact_identity,
                        "task_id": task.task_id,
                        "status": "failed",
                        "model_key": model_key,
                        "objective": cell.objective,
                        "source_game_cell": cell.cell_id,
                        "source_artifact_sha256": cell.sha256,
                        "agent": agent,
                        "selection_conditions": list(conditions),
                        "checkpoint": checkpoint,
                        "current_turn_reasoning_saved": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                _atomic_write(result_path, outcome)
                manifest["outcomes"].append({
                    "task_id": task.task_id,
                    "status": outcome["status"],
                    "source_game_cell": cell.cell_id,
                    "artifact": result_path.relative_to(repo).as_posix(),
                    "estimated_cost_usd": outcome.get("estimated_cost_usd"),
                })
                manifest["estimated_cost_usd_so_far"] = spent
                manifest["failures"] = failed
                _atomic_write(manifest_path, manifest)
        selection_row["status"] = "complete" if not any(
            row.get("status") == "failed" and row.get("source_game_cell") == cell.cell_id
            for row in manifest["outcomes"]
        ) else "complete_with_failed_probes"
        _atomic_write(manifest_path, manifest)
    manifest["finished_at"] = utc_now()
    manifest["failures"] = failed
    manifest["estimated_cost_usd_so_far"] = spent
    manifest["cost_accounting_complete"] = all(
        row.get("estimated_cost_usd") is not None
        for row in manifest["outcomes"]
        if row.get("task_id") is not None
    )
    _atomic_write(manifest_path, manifest)
    return int(manifest["failures"] > 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-key", choices=MODEL_KEYS, required=True)
    parser.add_argument("--base-url", help="local vLLM /v1 URL for registered open-weight models")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--campaign-tag")
    parser.add_argument(
        "--probe-instruction-version", choices=INSTRUCTION_VERSIONS,
        default=LEGACY_INSTRUCTION_VERSION,
    )
    parser.add_argument("--repo", type=Path, default=REPOSITORY_ROOT)
    parser.add_argument("--max-cost-per-probe-usd", type=float, default=DEFAULT_MAX_COST_PER_PROBE_USD)
    parser.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_PROBE_CAMPAIGN_USD)
    parser.add_argument(
        "--retry-failed-from", type=Path,
        help="recover only failed task IDs from a finished campaign manifest",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    selected_key = "luna" if args.model_key == "gpt-5.6-luna" else args.model_key
    if args.dry_run:
        return collect(
            selected_key, campaign_tag=args.campaign_tag,
            output_dir=args.output_dir, repo=args.repo,
            max_cost_per_probe_usd=args.max_cost_per_probe_usd,
            max_cost_usd=args.max_cost_usd,
            retry_failed_from=args.retry_failed_from, dry_run=True,
            instruction_version=args.probe_instruction_version,
        )
    api_key = None
    if selected_key in API_MODELS:
        from .credentials import secure_ignored_env_file

        env_path = args.repo / ".env"
        secure_ignored_env_file(env_path, args.repo)
        load_env_file(env_path)
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit("OPENAI_API_KEY is missing from the protected repository .env")
    return collect(
        selected_key, campaign_tag=args.campaign_tag,
        base_url=args.base_url, api_key=api_key,
        output_dir=args.output_dir, repo=args.repo,
        max_cost_per_probe_usd=args.max_cost_per_probe_usd,
        max_cost_usd=args.max_cost_usd,
        retry_failed_from=args.retry_failed_from,
        instruction_version=args.probe_instruction_version,
    )


if __name__ == "__main__":
    raise SystemExit(main())
