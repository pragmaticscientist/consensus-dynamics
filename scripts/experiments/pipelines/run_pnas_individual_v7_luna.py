#!/usr/bin/env python3
"""Run the registered individual-only PNAS V7 Luna game cells.

The initial stage is the wrong-majority baseline (supports 1--4); the later
baseline-remaining stage is a separate 50-cell campaign (supports 5--9). Each
stage has its own immutable campaign tag and manifest. Request journals make
every Responses API action at-most-once.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from consensus_dynamics import pnas_individual_v7 as pnas_v7
from consensus_dynamics.core import (
    LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
    LUNA_EXTENSION_MODEL_PRICING,
    LUNA_EXTENSION_PRICING_AS_OF,
    MAX_OUTPUT_TOKENS,
    NUM_AGENTS,
    REASONING_EFFORT,
    load_env_file,
    pricing_for_model,
)
from consensus_dynamics.credentials import (
    enclosing_checkout_with_env,
    secure_ignored_env_file,
)
from consensus_dynamics.experiment import (
    DEFAULT_REASONING_SUMMARY,
    INFORMATION_VARIANT_BASELINE,
    INITIALIZATION_EXACT_CORRECT_SUPPORT,
    INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
    PROMPT_VERSION_V7,
    ReasoningContextContractError,
    protocol_for_variants,
    role_instructions,
    rules_for_instruction_variant,
    run_stay_switch_experiment,
)
from consensus_dynamics.paths import REPOSITORY_ROOT, RESULTS_ROOT
from consensus_dynamics.storage import temporary_sibling
from consensus_dynamics.validation import (
    ValidationError,
    load_artifact,
    validate_artifact,
)
from scripts.experiments.pipelines.run_luna_extension_50_v1 import (
    RecordingLunaResponsesClient,
    checkpoint_estimated_cost as legacy_checkpoint_estimated_cost,
    require_supported_python,
)


MODEL_ID = "gpt-6-luna"
MODEL_SLUG = MODEL_ID
OBJECTIVE = "individual"
MAX_PARALLEL_GAMES = 2
MAX_COST_PER_GAME_USD = 0.25
POPULATION_MAX_COST_PER_GAME_USD = 0.50
BASELINE_LEDGER_CAP_USD = 25.0
BASELINE_STAGE = "baseline"
REMAINING_STAGE = "baseline-remaining"
POPULATION_STAGE = "population"
POPULATION_SIZES = tuple(pnas_v7.POPULATION_DESIGNS)
STAGES = (BASELINE_STAGE, REMAINING_STAGE, POPULATION_STAGE)
CAMPAIGN_FAMILY = pnas_v7.CAMPAIGN_FAMILY
CAMPAIGN_ROOT = RESULTS_ROOT / CAMPAIGN_FAMILY / MODEL_SLUG
SCHEMA_VERSION = "pnas_individual_v7_luna_campaign_v1"
REQUEST_JOURNAL_SCHEMA = "pnas_individual_v7_luna_request_v1"
SAMPLING_PROFILE = "api-default; temperature, top_p, and seed omitted"
def game_calls(population_size: int) -> int:
    return (pnas_v7.NUM_ROUNDS - 1) * (population_size - 1)


GAME_CALLS = game_calls(NUM_AGENTS)


def per_game_cap_for_stage(stage: str) -> float:
    return POPULATION_MAX_COST_PER_GAME_USD if stage == POPULATION_STAGE else MAX_COST_PER_GAME_USD
DEFAULT_TIMEOUT_SECONDS = 600
DEFAULT_DRAIN_SECONDS = 1_800
DEFAULT_CAMPAIGN_DEADLINE_SECONDS = 43_200


@dataclass(frozen=True)
class PnasLunaTask:
    stage: str
    campaign_tag: str
    design_id: str
    population_size: int
    max_cost_per_game_usd: float
    support: int
    replicate: int
    seed: int
    condition: str | None
    memory_condition: str | None
    protocol_id: str
    task_sha256: str
    output_path: Path
    request_journal_dir: Path
    task_journal_path: Path

    @property
    def cell(self) -> tuple[int, int]:
        return self.support, self.replicate


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _atomic_json(path: Path, value: dict[str, Any], *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        descriptor = os.open(path, flags, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        return
    temporary = temporary_sibling(path)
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


def default_output_root(
    stage: str,
    tag: str,
    condition: str | None,
    memory_condition: str | None,
    population_size: int = NUM_AGENTS,
) -> Path:
    treatment = condition or memory_condition or "baseline"
    stage_path = f"population-n{population_size}" if stage == POPULATION_STAGE else stage
    return CAMPAIGN_ROOT / stage_path / treatment / tag


def default_baseline_ledger_root(tag: str) -> Path:
    return CAMPAIGN_ROOT / "baseline-ledgers" / tag


def ledger_path(root: Path) -> Path:
    return root if root.suffix == ".json" else root / "baseline-ledger.json"


def registered_design(
    stage: str,
    *,
    condition: str | None,
    memory_condition: str | None,
    population_size: int = NUM_AGENTS,
) -> str:
    if stage == POPULATION_STAGE:
        try:
            return pnas_v7.POPULATION_DESIGNS[population_size]
        except KeyError as exc:
            raise ValueError("population stage requires N=20 or N=30") from exc
    if stage == REMAINING_STAGE:
        return pnas_v7.REMAINING_BASELINE_DESIGN
    if memory_condition is not None:
        return pnas_v7.MEMORY_DESIGN
    return pnas_v7.BASELINE_DESIGN


def protocol_family(
    stage: str,
    *,
    condition: str | None,
    memory_condition: str | None,
) -> str | None:
    if memory_condition is not None:
        return pnas_v7.MEMORY_DESIGN
    return (
        pnas_v7.REMAINING_BASELINE_DESIGN
        if stage == REMAINING_STAGE
        else pnas_v7.BASELINE_DESIGN
    )


def selected_protocol_id(
    stage: str,
    *,
    condition: str | None,
    memory_condition: str | None,
) -> str:
    return pnas_v7.protocol_id(
        condition=condition,
        family=protocol_family(
            stage, condition=condition, memory_condition=memory_condition
        ),
        population_size=NUM_AGENTS,
        memory_condition=memory_condition,
    )


def prompt_fingerprints(
    *, condition: str | None, memory_condition: str | None,
    protocol_variant: str,
    population_size: int = NUM_AGENTS,
) -> dict[str, str]:
    common = {
        "information_variant": INFORMATION_VARIANT_BASELINE,
        "instruction_variant": INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
        "prompt_version": PROMPT_VERSION_V7,
        "prompt_condition": condition,
        "protocol_variant": protocol_variant,
        "memory_condition": memory_condition,
        "population_size": population_size,
    }
    return {
        "rules": pnas_v7.fingerprint(rules_for_instruction_variant(
            INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
            prompt_version=PROMPT_VERSION_V7,
            prompt_condition=condition,
        )),
        "source_instruction": pnas_v7.fingerprint(role_instructions(
            True, **common,
        )),
        "uninformed_instruction": pnas_v7.fingerprint(role_instructions(
            False, **common,
        )),
        **(
            {"memory_treatment": pnas_v7.memory_fingerprint(memory_condition)}
            if memory_condition is not None else {}
        ),
    }


def task_identity(
    *, stage: str, design_id: str, support: int, replicate: int, seed: int,
    condition: str | None, memory_condition: str | None, protocol: str,
    fingerprints: dict[str, str],
    population_size: int = NUM_AGENTS,
    max_cost_per_game_usd: float = MAX_COST_PER_GAME_USD,
) -> dict[str, Any]:
    return {
        "campaign_family": CAMPAIGN_FAMILY,
        "campaign_design": design_id,
        "stage": stage,
        "model": MODEL_ID,
        "population_size": population_size,
        "objective": OBJECTIVE,
        "prompt_version": PROMPT_VERSION_V7,
        "prompt_condition": condition,
        "memory_condition": memory_condition,
        "protocol_id": protocol,
        "initialization": INITIALIZATION_EXACT_CORRECT_SUPPORT,
        "initial_correct_support": support,
        "replicate": replicate,
        "seed": seed,
        "num_rounds": pnas_v7.NUM_ROUNDS,
        "post_consensus_rounds": None,
        "reasoning_effort": REASONING_EFFORT,
        "reasoning_summary": DEFAULT_REASONING_SUMMARY,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "max_cost_per_game_usd": max_cost_per_game_usd,
        "pricing_profile": LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
        "sampling": SAMPLING_PROFILE,
        "automatic_retries_per_call": 0,
        "maximum_parallel_games": MAX_PARALLEL_GAMES,
        "prompt_fingerprints": fingerprints,
    }


def task_record(task: PnasLunaTask) -> dict[str, Any]:
    return {
        "task_sha256": task.task_sha256,
        "campaign_family": CAMPAIGN_FAMILY,
        "campaign_design": task.design_id,
        "stage": task.stage,
        "model": MODEL_ID,
        "population_size": task.population_size,
        "max_cost_per_game_usd": task.max_cost_per_game_usd,
        "objective": OBJECTIVE,
        "prompt_version": PROMPT_VERSION_V7,
        "prompt_condition": task.condition,
        "memory_condition": task.memory_condition,
        "protocol_id": task.protocol_id,
        "initial_correct_support": task.support,
        "replicate": task.replicate,
        "seed": task.seed,
        "output": str(task.output_path.resolve()),
        "task_journal": str(task.task_journal_path.resolve()),
        "request_journal_dir": str(task.request_journal_dir.resolve()),
    }


def build_tasks(
    stage: str,
    tag: str,
    *,
    condition: str | None = None,
    memory_condition: str | None = None,
    output_root: Path | None = None,
    population_size: int = NUM_AGENTS,
) -> tuple[PnasLunaTask, ...]:
    if stage not in STAGES:
        raise ValueError(f"unsupported stage: {stage!r}")
    if stage == POPULATION_STAGE:
        if population_size not in POPULATION_SIZES:
            raise ValueError("population stage requires N=20 or N=30")
        if condition is not None or memory_condition is not None:
            raise ValueError("population stage is restricted to the homogeneous V7 baseline")
    elif population_size != NUM_AGENTS:
        raise ValueError("N=20/N=30 require the separate population stage")
    pnas_v7.validate_tag(tag)
    if condition is not None and condition not in pnas_v7.PROMPT_CONDITIONS:
        raise ValueError(f"unregistered V7 prompt condition: {condition!r}")
    if memory_condition is not None and memory_condition not in pnas_v7.V7_MEMORY_CONDITIONS:
        raise ValueError(f"unregistered V7 memory condition: {memory_condition!r}")
    if condition is not None and memory_condition is not None:
        raise ValueError("V7 prompt conditions and memory conditions are separate designs")
    if stage == REMAINING_STAGE and (condition is not None or memory_condition is not None):
        raise ValueError("baseline-remaining is restricted to the homogeneous V7 baseline")
    pnas_v7.check_prompt_contract()
    design_id = registered_design(
        stage, condition=condition, memory_condition=memory_condition,
        population_size=population_size,
    )
    protocol = pnas_v7.protocol_id(
        condition=condition,
        family=design_id,
        population_size=population_size,
        memory_condition=memory_condition,
    )
    fingerprints = prompt_fingerprints(
        condition=condition, memory_condition=memory_condition,
        protocol_variant=design_id, population_size=population_size,
    )
    task_root = output_root or default_output_root(
        stage, tag, condition, memory_condition, population_size
    )
    max_cost_per_game_usd = per_game_cap_for_stage(stage)
    support_levels = pnas_v7.supports_for_design(design_id)
    tasks: list[PnasLunaTask] = []
    for support in support_levels:
        for replicate, seed in enumerate(pnas_v7.SEEDS, 1):
            identity = task_identity(
                stage=stage, design_id=design_id, support=support,
                replicate=replicate, seed=seed, condition=condition,
                memory_condition=memory_condition, protocol=protocol,
                fingerprints=fingerprints,
                population_size=population_size,
                max_cost_per_game_usd=max_cost_per_game_usd,
            )
            task_hash = sha256_json(identity)
            stem = (
                f"{tag}-{MODEL_SLUG}-{OBJECTIVE}-support-{support:02d}-"
                f"rep-{replicate:02d}-seed-{seed}"
            )
            tasks.append(PnasLunaTask(
                stage=stage,
                campaign_tag=tag,
                design_id=design_id,
                population_size=population_size,
                max_cost_per_game_usd=max_cost_per_game_usd,
                support=support,
                replicate=replicate,
                seed=seed,
                condition=condition,
                memory_condition=memory_condition,
                protocol_id=protocol,
                task_sha256=task_hash,
                output_path=task_root / "games" / f"{stem}.json",
                request_journal_dir=task_root / "request-journals" / stem,
                task_journal_path=task_root / "task-journals" / f"{stem}.started.json",
            ))
    return tuple(tasks)


def select_clue_task_cells(
    tasks: tuple[PnasLunaTask, ...], task_cells: str,
) -> tuple[PnasLunaTask, ...]:
    """Select unchanged registered clue games for an explicitly approved recovery."""
    if not tasks or any(
        task.stage != BASELINE_STAGE or task.condition not in
        {"v7_same_model", "v7_coord", "v7_coord_plus"}
        or task.memory_condition is not None for task in tasks
    ):
        raise ValueError("Luna task-cell recovery is restricted to registered clue conditions")
    cells = task_cells.split(",")
    if not cells or any(not re.fullmatch(r"[1-9][0-9]*:[1-9][0-9]*", cell) for cell in cells):
        raise ValueError("task cells must be comma-separated support:replicate pairs")
    requested = [tuple(map(int, cell.split(":"))) for cell in cells]
    if len(set(requested)) != len(requested):
        raise ValueError("duplicate task cells are not allowed")
    registered = {task.cell for task in tasks}
    if not set(requested) <= registered:
        raise ValueError("task cell is outside the registered clue schedule")
    return tuple(task for task in tasks if task.cell in set(requested))


def campaign_definition(
    stage: str,
    tag: str,
    tasks: tuple[PnasLunaTask, ...],
    *,
    condition: str | None,
    memory_condition: str | None,
    output_root: Path,
    max_cost_usd: float,
    max_cost_per_game_usd: float,
    baseline_parent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    design = tasks[0].design_id
    population_size = tasks[0].population_size
    if any(
        not math.isclose(
            task.max_cost_per_game_usd, max_cost_per_game_usd,
            rel_tol=0, abs_tol=1e-9,
        )
        for task in tasks
    ):
        raise ValueError("campaign per-game cap differs from its frozen task identities")
    protocol = tasks[0].protocol_id
    supports = list(pnas_v7.supports_for_design(design))
    task_hashes = [task.task_sha256 for task in tasks]
    selected_tasks_sha256 = sha256_json(task_hashes)
    fingerprint_map = prompt_fingerprints(
        condition=condition, memory_condition=memory_condition,
        protocol_variant=design, population_size=population_size,
    )
    model_pricing = LUNA_EXTENSION_MODEL_PRICING[MODEL_ID]
    definition = {
        "schema_version": SCHEMA_VERSION,
        "campaign_family": CAMPAIGN_FAMILY,
        "campaign_design": design,
        "stage": stage,
        "campaign_tag": tag,
        "model": MODEL_ID,
        "model_slug": MODEL_SLUG,
        "objective": OBJECTIVE,
        "prompt_version": PROMPT_VERSION_V7,
        "prompt_condition": condition,
        "memory_condition": memory_condition,
        "protocol_id": protocol,
        "protocol": protocol_for_variants(
            INFORMATION_VARIANT_BASELINE,
            INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
            prompt_version=PROMPT_VERSION_V7,
            prompt_condition=condition,
            protocol_variant=design,
            memory_condition=memory_condition,
            population_size=population_size,
        ),
        "prompt_fingerprints": fingerprint_map,
        "schedule": {
            "initialization": INITIALIZATION_EXACT_CORRECT_SUPPORT,
            "population_size": population_size,
            "supports": supports,
            "replicates": len(pnas_v7.SEEDS),
            "seeds": list(pnas_v7.SEEDS),
            "task_count": len(tasks),
            "num_rounds": pnas_v7.NUM_ROUNDS,
            "post_consensus_rounds": None,
            "selection": "full registered support by ten-seed grid",
        },
        "selected_tasks_sha256": selected_tasks_sha256,
        "task_sha256s": task_hashes,
        "output_root": str(output_root.resolve()),
        "baseline_parent": baseline_parent,
        "pricing": {
            "profile": LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
            "as_of": LUNA_EXTENSION_PRICING_AS_OF,
            "currency": "USD",
            "unit": "per_million_tokens",
            "model": MODEL_ID,
            "rates": dataclasses.asdict(model_pricing),
            "source": "https://developers.openai.com/api/docs/models/" + MODEL_ID,
        },
        "serving": {
            "reasoning_effort": REASONING_EFFORT,
            "reasoning_summary": DEFAULT_REASONING_SUMMARY,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "sampling": SAMPLING_PROFILE,
            "automatic_retries_per_call": 0,
            "previous_response_linkage": "per-agent response_id"
            if memory_condition != "last_state_only" else "none",
            "maximum_parallel_games": MAX_PARALLEL_GAMES,
        },
        "cost": {
            "max_cost_usd_campaign": max_cost_usd,
            "max_cost_usd_per_game": max_cost_per_game_usd,
            "stage_reserved_usd": max_cost_per_game_usd * len(tasks),
            "baseline_ledger_cap_usd": (
                BASELINE_LEDGER_CAP_USD
                if stage in (BASELINE_STAGE, REMAINING_STAGE)
                and condition is None and memory_condition is None else None
            ),
        },
        "tasks": [task_record(task) for task in tasks],
    }
    full_count = len(supports) * len(pnas_v7.SEEDS)
    if len(tasks) != full_count:
        definition["schedule"].update(
            selection="explicit registered task cells",
            full_registered_task_count=full_count,
            selected_cells=[f"{task.support}:{task.replicate}" for task in tasks],
        )
    definition["definition_sha256"] = sha256_json(definition)
    return definition


def manifest_template(definition: dict[str, Any]) -> dict[str, Any]:
    return {
        **definition,
        "started_at": utc_now(),
        "finished_at": None,
        "job_ids": [],
        "resuming_incomplete_campaign": False,
        "outcomes": [
            {**task, "status": "pending"}
            for task in definition["tasks"]
        ],
        "estimated_api_cost_usd_so_far": 0.0,
        "known_api_cost_usd_so_far": 0.0,
        "unknown_usage_reserve_usd_so_far": 0.0,
        "cost_accounting_complete": True,
        "failures": 0,
        "unattempted": len(definition["tasks"]),
        "campaign_status": "planned",
    }


def _usage_cost(usage: dict[str, Any]) -> float:
    required = (
        "input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens"
    )
    values = [usage.get(field) for field in required]
    if not all(type(value) is int and value >= 0 for value in values):
        raise ValueError("journal contains invalid API usage")
    if values[1] > values[0] or values[2] > values[0]:
        raise ValueError("journal token cache counts exceed input tokens")
    from consensus_dynamics.core import Usage
    return Usage(*values).cost_usd_for(pricing_for_model(
        MODEL_ID, LUNA_EXTENSION_CURRENT_PRICING_PROFILE
    ))


def _request_journal_path(task: PnasLunaTask, round_number: int, agent: int) -> Path:
    return task.request_journal_dir / f"round-{round_number:02d}-agent-{agent:02d}.json"


class JournaledRecordingLunaResponsesClient(RecordingLunaResponsesClient):
    """Record an at-most-once, content-free journal for every API action."""

    def __init__(self, *args: Any, task: PnasLunaTask, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.task = task
        self._agent_rounds: dict[int, int] = {}
        self._agent_round_lock = threading.Lock()

    def linkage_record(self) -> dict[str, Any]:
        population = self.task.population_size
        calls = game_calls(population)
        no_linkage = self.memory_condition == "last_state_only"
        record = {
            "mode": "none" if no_linkage else "per-agent response_id",
            "calls": self._initial_calls + self._linked_calls,
            "initial_calls": self._initial_calls,
            "linked_calls": self._linked_calls,
        }
        expected = (
            {
                "mode": "none",
                "calls": calls,
                "initial_calls": calls,
                "linked_calls": 0,
            }
            if no_linkage else {
                "mode": "per-agent response_id",
                "calls": calls,
                "initial_calls": population - 1,
                "linked_calls": calls - (population - 1),
            }
        )
        if record != expected:
            raise RuntimeError(f"V7 Luna response chain was incomplete: {record}")
        return record

    def create_agent_action(
        self,
        *,
        agent_index: int,
        instructions: str,
        prompt: str,
        previous_response_id: str | None,
        round_number: int | None = None,
    ):
        with self._agent_round_lock:
            inferred_round = self._agent_rounds.get(agent_index, 0) + 1
            round_number = inferred_round if round_number is None else round_number
            if round_number != inferred_round:
                raise RuntimeError("V7 request round does not match the agent's frozen sequence")
            self._agent_rounds[agent_index] = round_number
        if agent_index not in range(self.task.population_size) or round_number not in range(1, pnas_v7.NUM_ROUNDS):
            raise RuntimeError("V7 request journal identity is outside the registered game")
        path = _request_journal_path(self.task, round_number, agent_index)
        journal = {
            "schema_version": REQUEST_JOURNAL_SCHEMA,
            "campaign_family": CAMPAIGN_FAMILY,
            "campaign_design": self.task.design_id,
            "campaign_tag": self.task.campaign_tag,
            "task_sha256": self.task.task_sha256,
            "support": self.task.support,
            "population_size": self.task.population_size,
            "replicate": self.task.replicate,
            "seed": self.task.seed,
            "round": round_number,
            "agent": agent_index,
            "attempt": 1,
            "status": "started",
            "started_at": utc_now(),
            "instructions_sha256": hashlib.sha256(instructions.encode("utf-8")).hexdigest(),
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "previous_response_id_sha256": (
                hashlib.sha256(previous_response_id.encode("utf-8")).hexdigest()
                if previous_response_id is not None else None
            ),
            "sampling": SAMPLING_PROFILE,
            "automatic_retries": 0,
        }
        _atomic_json(path, journal, exclusive=True)
        response = super().create_action(
            instructions=instructions,
            prompt=prompt,
            previous_response_id=previous_response_id,
            round_number=round_number,
        )
        journal.update({
            "status": "accepted",
            "response_id_sha256": hashlib.sha256(
                response.response_id.encode("utf-8")
            ).hexdigest(),
            "usage": dataclasses.asdict(response.usage),
            "finished_at": utc_now(),
        })
        _atomic_json(path, journal)
        return response


class _AgentClient:
    def __init__(self, shared: JournaledRecordingLunaResponsesClient, agent_index: int):
        self.shared = shared
        self.agent_index = agent_index

    def create_action(self, **kwargs: Any):
        return self.shared.create_agent_action(
            agent_index=self.agent_index, **kwargs
        )


def validate_request_journals(
    task: PnasLunaTask,
    artifact: dict[str, Any],
    *,
    strict_complete: bool = True,
) -> tuple[float, bool]:
    source = artifact.get("source_index")
    if type(source) is not int or source not in range(task.population_size):
        raise ValidationError("V7 artifact has an invalid source index")
    expected_keys = {
        (agent, round_number)
        for agent in range(task.population_size) if agent != source
        for round_number in range(1, pnas_v7.NUM_ROUNDS)
    }
    journals: dict[tuple[int, int], dict[str, Any]] = {}
    known_cost = 0.0
    complete = True
    for path in sorted(task.request_journal_dir.glob("*.json")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            complete = False
            continue
        if type(row) is not dict:
            complete = False
            continue
        key = (row.get("agent"), row.get("round"))
        if (
            row.get("schema_version") != REQUEST_JOURNAL_SCHEMA
            or row.get("task_sha256") != task.task_sha256
            or row.get("campaign_tag") != task.campaign_tag
            or key not in expected_keys
            or key in journals
        ):
            raise ValidationError("V7 API request journal does not match its frozen task")
        journals[key] = row
        if row.get("status") == "accepted":
            usage = row.get("usage")
            try:
                known_cost += _usage_cost(usage)
            except (TypeError, ValueError):
                complete = False
        else:
            complete = False
    if set(journals) != expected_keys:
        complete = False
    for agent in range(task.population_size):
        if agent == source:
            continue
        prior_response_sha: str | None = None
        for round_number in range(1, pnas_v7.NUM_ROUNDS):
            row = journals.get((agent, round_number))
            if row is None or row.get("status") != "accepted":
                prior_response_sha = None
                continue
            linkage = row.get("previous_response_id_sha256")
            if task.memory_condition == "last_state_only":
                if linkage is not None:
                    raise ValidationError("V7 last_state_only API request included response linkage")
            elif linkage != prior_response_sha:
                raise ValidationError("V7 API request journals do not show a private per-agent chain")
            response_sha = row.get("response_id_sha256")
            if type(response_sha) is not str or len(response_sha) != 64:
                complete = False
                prior_response_sha = None
            else:
                prior_response_sha = response_sha
    if strict_complete and not complete:
        raise ValidationError("V7 completed game is missing accepted at-most-once request journals")

    call_rows: dict[tuple[int, int], dict[str, Any]] = {}
    for round_row in artifact.get("rounds", [])[1:]:
        round_number = round_row.get("round")
        for call in round_row.get("calls", []):
            if call.get("decision_type", "llm") == "llm":
                call_rows[(call.get("agent"), round_number)] = call
    for key in expected_keys.intersection(call_rows):
        journal = journals.get(key)
        call = call_rows[key]
        if journal is None or journal.get("status") != "accepted":
            continue
        if journal.get("usage") != call.get("usage"):
            raise ValidationError("V7 request journal usage differs from the game artifact")
        if journal.get("prompt_sha256") != hashlib.sha256(
            str(call.get("prompt", "")).encode("utf-8")
        ).hexdigest():
            raise ValidationError("V7 request journal prompt hash differs from the artifact")
    return known_cost, complete


def validate_task_artifact(
    task: PnasLunaTask,
    *,
    require_journals: bool = True,
) -> dict[str, Any]:
    result = load_artifact(task.output_path)
    validate_artifact(result, label=str(task.output_path))
    config = result.get("config", {})
    expected_config = {
        "model": MODEL_ID,
        "num_agents": task.population_size,
        "num_rounds": pnas_v7.NUM_ROUNDS,
        "post_consensus_rounds": None,
        "initialization": INITIALIZATION_EXACT_CORRECT_SUPPORT,
        "initial_correct_support": task.support,
        "information_variant": INFORMATION_VARIANT_BASELINE,
        "instruction_variant": INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
        "prompt_version": PROMPT_VERSION_V7,
        "prompt_condition": task.condition,
        "memory_condition": task.memory_condition,
        "protocol_variant": task.design_id,
        "reasoning_effort": REASONING_EFFORT,
        "reasoning_summary": DEFAULT_REASONING_SUMMARY,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "pricing_profile": LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
        "max_cost_usd": task.max_cost_per_game_usd,
        "automatic_retries_per_call": 0,
    }
    for key, expected in expected_config.items():
        if config.get(key) != expected:
            raise ValidationError(
                f"{task.output_path}: config {key} is {config.get(key)!r}, expected {expected!r}"
            )
    execution = config.get("execution_metadata")
    calls = game_calls(task.population_size)
    expected_linkage = (
        {"mode": "none", "calls": calls, "initial_calls": calls, "linked_calls": 0}
        if task.memory_condition == "last_state_only"
        else {
            "mode": "per-agent response_id", "calls": calls,
            "initial_calls": task.population_size - 1,
            "linked_calls": calls - (task.population_size - 1),
        }
    )
    expected_execution = {
        "sampling": SAMPLING_PROFILE,
        "automatic_retries_per_call": 0,
        "model_id": MODEL_ID,
        "campaign_design": task.design_id,
        "campaign_family": CAMPAIGN_FAMILY,
        "campaign_tag": task.campaign_tag,
        "task_sha256": task.task_sha256,
        "campaign_cost_reservation_usd": task.max_cost_per_game_usd,
        "previous_response_linkage": expected_linkage,
    }
    if task.memory_condition is not None:
        expected_execution.update({
            "reasoning_context_requested": "current_turn",
            "reasoning_context_required": True,
            "memory_treatment_fingerprint": pnas_v7.memory_fingerprint(
                task.memory_condition
            ),
            "memory_treatment": {
                "campaign_family": pnas_v7.MEMORY_DESIGN,
                "condition": task.memory_condition,
            },
        })
    if type(execution) is not dict:
        raise ValidationError("V7 Luna artifact has no execution metadata")
    for key, expected in expected_execution.items():
        if execution.get(key) != expected:
            raise ValidationError(f"{task.output_path}: execution metadata {key} mismatch")
    if result.get("protocol") != protocol_for_variants(
        INFORMATION_VARIANT_BASELINE,
        INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
        prompt_version=PROMPT_VERSION_V7,
        prompt_condition=task.condition,
        protocol_variant=task.design_id,
        memory_condition=task.memory_condition,
        population_size=task.population_size,
    ) or result.get("seed") != task.seed:
        raise ValidationError("V7 artifact protocol or seed does not match the task")
    rounds = result.get("rounds")
    if (
        type(rounds) is not list
        or [row.get("round") for row in rounds] != list(range(pnas_v7.NUM_ROUNDS))
        or result.get("summary", {}).get("total_calls") != calls
        or result.get("summary", {}).get("termination_reason") != "max_rounds"
    ):
        raise ValidationError("V7 artifact is missing its complete R0--R14 game")
    cost = result.get("summary", {}).get("total_estimated_cost_usd")
    if type(cost) not in (int, float) or not math.isfinite(cost) or cost > task.max_cost_per_game_usd + 1e-9:
        raise ValidationError("V7 game cost exceeds its registered per-game cap")
    if require_journals:
        validate_request_journals(task, result, strict_complete=True)
    return result


def _write_task_journal(task: PnasLunaTask, definition: dict[str, Any], job_id: str | None) -> None:
    _atomic_json(task.task_journal_path, {
        "schema_version": SCHEMA_VERSION,
        "definition_sha256": definition["definition_sha256"],
        "task_sha256": task.task_sha256,
        "campaign_tag": task.campaign_tag,
        "campaign_design": task.design_id,
        "stage": task.stage,
        "support": task.support,
        "population_size": task.population_size,
        "max_cost_per_game_usd": task.max_cost_per_game_usd,
        "replicate": task.replicate,
        "seed": task.seed,
        "started_at": utc_now(),
        "job_id": job_id,
        "at_most_once": True,
    }, exclusive=True)


def run_task(
    task: PnasLunaTask,
    definition: dict[str, Any],
    api_key: str,
    *,
    campaign_stop_event: threading.Event | None = None,
    job_id: str | None = None,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    _write_task_journal(task, definition, job_id)
    client = JournaledRecordingLunaResponsesClient(
        api_key,
        model=MODEL_ID,
        timeout_seconds=timeout_seconds,
        max_retries=0,
        reasoning_summary=DEFAULT_REASONING_SUMMARY,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        reasoning_context="current_turn" if task.memory_condition is not None else None,
        require_reasoning_context=task.memory_condition is not None,
        campaign_stop_event=campaign_stop_event,
        memory_condition=task.memory_condition,
        task=task,
    )
    agent_clients = {
        agent: _AgentClient(client, agent) for agent in range(task.population_size)
    }
    result = run_stay_switch_experiment(
        client,
        seed=task.seed,
        output_path=task.output_path,
        model=MODEL_ID,
        max_cost_usd=task.max_cost_per_game_usd,
        num_rounds=pnas_v7.NUM_ROUNDS,
        reasoning_summary=DEFAULT_REASONING_SUMMARY,
        post_consensus_rounds=None,
        initialization=INITIALIZATION_EXACT_CORRECT_SUPPORT,
        initial_correct_support=task.support,
        information_variant=INFORMATION_VARIANT_BASELINE,
        instruction_variant=INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
        prompt_version=PROMPT_VERSION_V7,
        prompt_condition=task.condition,
        protocol_variant=task.design_id,
        memory_condition=task.memory_condition,
        population_size=task.population_size,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        pricing_profile=LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
        agent_clients=agent_clients,
        execution_metadata={
            "sampling": SAMPLING_PROFILE,
            "automatic_retries_per_call": 0,
            "model_id": MODEL_ID,
            "campaign_design": task.design_id,
            "campaign_family": CAMPAIGN_FAMILY,
            "campaign_tag": task.campaign_tag,
            "task_sha256": task.task_sha256,
            "campaign_cost_reservation_usd": task.max_cost_per_game_usd,
            **(
                {
                    "reasoning_context_requested": "current_turn",
                    "reasoning_context_required": True,
                    "memory_treatment": {
                        "campaign_family": pnas_v7.MEMORY_DESIGN,
                        "condition": task.memory_condition,
                    },
                    "memory_treatment_fingerprint": pnas_v7.memory_fingerprint(
                        task.memory_condition
                    ),
                }
                if task.memory_condition is not None else {}
            ),
        },
    )
    result["config"]["execution_metadata"]["previous_response_linkage"] = client.linkage_record()
    _atomic_json(task.output_path, result)
    artifact = validate_task_artifact(task, require_journals=True)
    return {
        "status": "complete",
        "summary": artifact["summary"],
        "artifact_sha256": hashlib.sha256(task.output_path.read_bytes()).hexdigest(),
    }


def _journal_cost(task: PnasLunaTask) -> tuple[float, bool, int, int]:
    known = 0.0
    unknown_requests = 0
    total = 0
    for path in sorted(task.request_journal_dir.glob("*.json")):
        total += 1
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            if type(row) is not dict or row.get("task_sha256") != task.task_sha256:
                return known, False, total, unknown_requests + 1
            if row.get("status") == "accepted":
                known += _usage_cost(row.get("usage", {}))
            else:
                unknown_requests += 1
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            unknown_requests += 1
    return known, unknown_requests == 0, total, unknown_requests


def _task_cost(
    task: PnasLunaTask,
    *,
    successful_cost: float | None = None,
    successful: bool = False,
) -> tuple[float, float, float, bool]:
    if successful and successful_cost is not None:
        return successful_cost, successful_cost, 0.0, True
    known, journals_complete, journal_count, unknown_requests = _journal_cost(task)
    if journal_count == 0:
        if task.output_path.exists():
            checkpoint_cost, checkpoint_complete = legacy_checkpoint_estimated_cost(
                task.output_path
            )
            if checkpoint_cost is not None and checkpoint_complete:
                return checkpoint_cost, checkpoint_cost, 0.0, True
            charged = task.max_cost_per_game_usd
            return charged, 0.0, charged, False
        # No request-sidecar means no request entered the transport.
        return 0.0, 0.0, 0.0, True
    if journals_complete:
        return known, known, 0.0, True
    # Every cell has a frozen per-game reservation. Charge the remainder as an
    # unknown-usage reserve and stop admitting more cells in this process.
    charged = max(known, task.max_cost_per_game_usd)
    unknown = max(0.0, charged - known)
    return charged, known, unknown, False


def _outcome_for_existing(task: PnasLunaTask) -> dict[str, Any] | None:
    if task.output_path.exists():
        try:
            artifact = validate_task_artifact(task, require_journals=False)
            cost = float(artifact["summary"]["total_estimated_cost_usd"])
            return {
                "status": "complete",
                "summary": artifact["summary"],
                "artifact_sha256": hashlib.sha256(task.output_path.read_bytes()).hexdigest(),
                "skipped_existing_valid_artifact": True,
                "known_api_cost_usd": cost,
                "unknown_usage_reserve_usd": 0.0,
                "estimated_api_cost_usd": cost,
                "cost_accounting_complete": True,
                "request_journal_inventory_complete": validate_request_journals(
                    task, artifact, strict_complete=False
                )[1],
            }
        except Exception as exc:
            charged, known, unknown, complete = _task_cost(task)
            return {
                "status": "failed",
                "error_type": type(exc).__name__,
                "message": str(exc),
                "skipped_existing_invalid_artifact": True,
                "known_api_cost_usd": known,
                "unknown_usage_reserve_usd": unknown,
                "estimated_api_cost_usd": charged,
                "cost_accounting_complete": complete,
            }
    if task.task_journal_path.exists():
        charged, known, unknown, complete = _task_cost(task)
        request_count = len(list(task.request_journal_dir.glob("*.json")))
        return {
            "status": "uncertain_at_most_once" if request_count else "failed",
            "error_type": "InterruptedGameRequest",
            "message": "game task journal exists without a valid completed artifact",
            "known_api_cost_usd": known,
            "unknown_usage_reserve_usd": unknown,
            "estimated_api_cost_usd": charged,
            "cost_accounting_complete": complete,
        }
    if task.request_journal_dir.exists() and any(task.request_journal_dir.iterdir()):
        charged, known, unknown, complete = _task_cost(task)
        return {
            "status": "uncertain_at_most_once",
            "error_type": "OrphanedRequestJournal",
            "message": "request journal exists without its task journal or completed artifact",
            "known_api_cost_usd": known,
            "unknown_usage_reserve_usd": unknown,
            "estimated_api_cost_usd": charged,
            "cost_accounting_complete": complete,
        }
    return None


def _campaign_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    stream = (root / ".campaign.lock").open("a+")
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        raise RuntimeError("another V7 Luna process holds this campaign output root")
    return stream


def _load_or_initialize_manifest(
    definition: dict[str, Any], manifest_path: Path, job_id: str | None
) -> dict[str, Any]:
    if manifest_path.exists():
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            type(current) is not dict
            or current.get("definition_sha256") != definition["definition_sha256"]
            or current.get("task_sha256s") != definition["task_sha256s"]
            or current.get("tasks") != definition["tasks"]
        ):
            raise ValueError("existing campaign manifest differs from the frozen V7 definition")
        current.setdefault("job_ids", [])
        if current.get("campaign_status") == "complete":
            return current
        current["resuming_incomplete_campaign"] = bool(
            current.get("finished_at") is not None
            and current.get("campaign_status") == "incomplete"
        )
        current["finished_at"] = None
        if job_id and job_id not in current["job_ids"]:
            current["job_ids"].append(job_id)
        return current
    manifest = manifest_template(definition)
    if job_id:
        manifest["job_ids"].append(job_id)
    _atomic_json(manifest_path, manifest)
    return manifest


def _outcome_index(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["task_sha256"]: row for row in manifest["outcomes"]}


def _set_outcome(
    manifest: dict[str, Any], task: PnasLunaTask, value: dict[str, Any]
) -> None:
    outcomes = _outcome_index(manifest)
    row = outcomes[task.task_sha256]
    row.update(value)
    row.update(task_record(task))


def _finalize_manifest(manifest: dict[str, Any], *, finished: bool) -> None:
    outcomes = manifest["outcomes"]
    known = sum(float(row.get("known_api_cost_usd", 0.0)) for row in outcomes)
    unknown = sum(float(row.get("unknown_usage_reserve_usd", 0.0)) for row in outcomes)
    manifest["known_api_cost_usd_so_far"] = known
    manifest["unknown_usage_reserve_usd_so_far"] = unknown
    manifest["estimated_api_cost_usd_so_far"] = known + unknown
    manifest["estimated_api_cost_usd"] = manifest["estimated_api_cost_usd_so_far"]
    manifest["cost_accounting_complete"] = all(
        row.get("cost_accounting_complete", True) is True for row in outcomes
    )
    manifest["failures"] = sum(
        row.get("status") in ("failed", "uncertain_at_most_once") for row in outcomes
    )
    manifest["unattempted"] = sum(
        row.get("status") in ("pending", "unattempted") for row in outcomes
    )
    if finished:
        manifest["finished_at"] = utc_now()
        manifest["campaign_status"] = (
            "complete"
            if all(row.get("status") == "complete" for row in outcomes)
            else "incomplete"
        )
    else:
        manifest["campaign_status"] = "running"


def _ledger_template(tag: str) -> dict[str, Any]:
    return {
        "schema_version": "pnas_individual_v7_luna_baseline_ledger_v1",
        "campaign_family": CAMPAIGN_FAMILY,
        "model": MODEL_ID,
        "objective": OBJECTIVE,
        "baseline_group_tag": tag,
        "max_cost_usd_combined": BASELINE_LEDGER_CAP_USD,
        "max_cost_usd_per_game": MAX_COST_PER_GAME_USD,
        "pricing_profile": LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
        "campaigns": {},
        "updated_at": utc_now(),
    }


def _campaign_ledger_row(
    manifest: dict[str, Any], *, manifest_path: Path
) -> dict[str, Any]:
    outcomes = manifest["outcomes"]
    return {
        "stage": manifest["stage"],
        "campaign_tag": manifest["campaign_tag"],
        "campaign_design": manifest["campaign_design"],
        "manifest": str(manifest_path.resolve()),
        "manifest_definition_sha256": manifest["definition_sha256"],
        "selected_tasks_sha256": manifest["selected_tasks_sha256"],
        "task_sha256s": manifest["task_sha256s"],
        "baseline_parent": manifest.get("baseline_parent"),
        "reserved_usd": manifest["cost"]["stage_reserved_usd"],
        "known_api_cost_usd": sum(float(row.get("known_api_cost_usd", 0.0)) for row in outcomes),
        "unknown_usage_reserve_usd": sum(float(row.get("unknown_usage_reserve_usd", 0.0)) for row in outcomes),
        "budget_consumed_usd": sum(float(row.get("estimated_api_cost_usd", 0.0)) for row in outcomes),
        "cost_accounting_complete": all(
            row.get("cost_accounting_complete", True) is True for row in outcomes
        ),
        "status_counts": {
            status: sum(row.get("status") == status for row in outcomes)
            for status in ("pending", "running", "complete", "failed", "uncertain_at_most_once", "unattempted")
        },
        "updated_at": utc_now(),
    }


def _update_baseline_ledger(
    root: Path,
    manifest: dict[str, Any],
    manifest_path: Path,
    *,
    initial_tag: str | None = None,
) -> None:
    path = ledger_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        if path.exists():
            ledger = json.loads(path.read_text(encoding="utf-8"))
            if (
                ledger.get("schema_version") != "pnas_individual_v7_luna_baseline_ledger_v1"
                or ledger.get("model") != MODEL_ID
                or ledger.get("max_cost_usd_combined") != BASELINE_LEDGER_CAP_USD
            ):
                raise ValueError("baseline ledger is incompatible with the registered V7 Luna budget")
        else:
            if manifest["stage"] != BASELINE_STAGE:
                raise ValueError("baseline-remaining requires the original baseline ledger")
            ledger = _ledger_template(initial_tag or manifest["campaign_tag"])
        if initial_tag is not None and ledger.get("baseline_group_tag") != initial_tag:
            raise ValueError("baseline ledger group tag differs from the selected source")
        key = manifest["stage"]
        prior = ledger["campaigns"].get(key)
        row = _campaign_ledger_row(manifest, manifest_path=manifest_path)
        if prior is not None and (
            prior.get("campaign_tag") != row["campaign_tag"]
            or prior.get("manifest_definition_sha256") != row["manifest_definition_sha256"]
            or prior.get("task_sha256s") != row["task_sha256s"]
        ):
            raise ValueError(f"baseline ledger already binds a different {key} campaign")
        other_spend = sum(
            float(value.get("budget_consumed_usd", 0.0))
            for name, value in ledger["campaigns"].items() if name != key
        )
        if other_spend + float(row["budget_consumed_usd"]) > BASELINE_LEDGER_CAP_USD + 1e-9:
            raise ValueError("combined V7 Luna baseline ledger would exceed $25")
        reserved_other = sum(
            float(value.get("reserved_usd", 0.0))
            for name, value in ledger["campaigns"].items() if name != key
        )
        if reserved_other + float(row["reserved_usd"]) > BASELINE_LEDGER_CAP_USD + 1e-9:
            raise ValueError("combined V7 Luna baseline reservations would exceed $25")
        ledger["campaigns"][key] = row
        ledger["budget_consumed_usd"] = sum(
            float(value.get("budget_consumed_usd", 0.0))
            for value in ledger["campaigns"].values()
        )
        ledger["reserved_usd"] = sum(
            float(value.get("reserved_usd", 0.0))
            for value in ledger["campaigns"].values()
        )
        ledger["cost_accounting_complete"] = all(
            value.get("cost_accounting_complete") is True
            for value in ledger["campaigns"].values()
        )
        ledger["updated_at"] = utc_now()
        _atomic_json(path, ledger)


def _load_baseline_source(root: Path) -> dict[str, Any]:
    path = ledger_path(root)
    if not path.is_file():
        raise ValueError("baseline-remaining requires an existing baseline ledger")
    ledger = json.loads(path.read_text(encoding="utf-8"))
    if (
        type(ledger) is not dict
        or ledger.get("schema_version") != "pnas_individual_v7_luna_baseline_ledger_v1"
        or ledger.get("campaign_family") != CAMPAIGN_FAMILY
        or ledger.get("model") != MODEL_ID
        or ledger.get("objective") != OBJECTIVE
        or ledger.get("max_cost_usd_combined") != BASELINE_LEDGER_CAP_USD
    ):
        raise ValueError("baseline ledger does not match the frozen V7 Luna campaign")
    baseline = ledger.get("campaigns", {}).get(BASELINE_STAGE)
    if type(baseline) is not dict or baseline.get("campaign_design") != pnas_v7.BASELINE_DESIGN:
        raise ValueError("baseline ledger is missing the original support 1--4 campaign")
    if baseline.get("stage") != BASELINE_STAGE:
        raise ValueError("baseline ledger source has an invalid stage")
    manifest_path = Path(baseline.get("manifest", ""))
    if not manifest_path.is_file():
        raise ValueError("baseline source manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("definition_sha256") != baseline.get("manifest_definition_sha256")
        or manifest.get("campaign_tag") != baseline.get("campaign_tag")
        or manifest.get("stage") != BASELINE_STAGE
        or manifest.get("prompt_condition") is not None
        or manifest.get("memory_condition") is not None
        or manifest.get("campaign_design") != pnas_v7.BASELINE_DESIGN
        or manifest.get("task_sha256s") != baseline.get("task_sha256s")
    ):
        raise ValueError("baseline source manifest differs from its ledger binding")
    outcomes = manifest.get("outcomes")
    if (
        type(outcomes) is not list
        or len(outcomes) != 40
        or any(row.get("status") in ("pending", "running", "unattempted") for row in outcomes)
        or manifest.get("finished_at") is None
    ):
        raise ValueError("baseline support 1--4 schedule has unattempted tasks; resume it first")
    consumed = sum(float(row.get("estimated_api_cost_usd", 0.0)) for row in outcomes)
    reserved = float(baseline.get("reserved_usd", 0.0))
    if abs(reserved - 10.0) > 1e-9 or consumed > 10.0 + 1e-9:
        raise ValueError("initial baseline ledger reservation or usage is inconsistent")
    baseline["budget_consumed_usd"] = consumed
    baseline["known_api_cost_usd"] = sum(
        float(row.get("known_api_cost_usd", 0.0)) for row in outcomes
    )
    baseline["unknown_usage_reserve_usd"] = sum(
        float(row.get("unknown_usage_reserve_usd", 0.0)) for row in outcomes
    )
    return {"ledger": ledger, "baseline": baseline, "manifest": manifest, "path": str(path.resolve())}


def _baseline_parent_record(source: dict[str, Any]) -> dict[str, Any]:
    manifest_path = Path(source["baseline"]["manifest"])
    manifest = source["manifest"]
    return {
        "campaign_tag": source["baseline"]["campaign_tag"],
        "campaign_design": pnas_v7.BASELINE_DESIGN,
        "manifest": str(manifest_path.resolve()),
        "manifest_definition_sha256": source["baseline"]["manifest_definition_sha256"],
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "selected_tasks_sha256": manifest["selected_tasks_sha256"],
        "ledger_path": source["path"],
        "budget_consumed_usd": source["baseline"]["budget_consumed_usd"],
    }


def _preflight_baseline_ledger(
    *, stage: str, tag: str, root: Path, definition: dict[str, Any],
) -> dict[str, Any] | None:
    path = ledger_path(root)
    if stage == BASELINE_STAGE:
        if path.exists():
            ledger = json.loads(path.read_text(encoding="utf-8"))
            if (
                ledger.get("schema_version") != "pnas_individual_v7_luna_baseline_ledger_v1"
                or ledger.get("model") != MODEL_ID
                or ledger.get("max_cost_usd_combined") != BASELINE_LEDGER_CAP_USD
            ):
                raise ValueError("existing baseline ledger is incompatible")
            prior = ledger.get("campaigns", {}).get(BASELINE_STAGE)
            if ledger.get("baseline_group_tag") != tag:
                raise ValueError("baseline ledger group tag differs from the selected campaign tag")
            if prior is not None and (
                prior.get("campaign_tag") != tag
                or prior.get("manifest_definition_sha256") != definition["definition_sha256"]
            ):
                raise ValueError("baseline ledger is frozen to another initial campaign tag or definition")
        return None
    source = _load_baseline_source(root)
    baseline_tag = source["baseline"]["campaign_tag"]
    if tag == baseline_tag:
        raise ValueError("baseline-remaining requires a distinct campaign tag")
    prior_remaining = source["ledger"].get("campaigns", {}).get(REMAINING_STAGE)
    if prior_remaining is not None and (
        prior_remaining.get("campaign_tag") != tag
        or prior_remaining.get("manifest_definition_sha256") != definition["definition_sha256"]
    ):
        raise ValueError("baseline-remaining tag/definition is frozen; use that same campaign to continue")
    consumed = float(source["baseline"].get("budget_consumed_usd", 0.0))
    remaining_reserve = float(definition["cost"]["stage_reserved_usd"])
    if consumed + remaining_reserve > BASELINE_LEDGER_CAP_USD + 1e-9:
        raise ValueError("baseline-remaining reservations exceed the combined $25 ledger")
    expected_parent = _baseline_parent_record(source)
    if definition.get("baseline_parent") != expected_parent:
        raise ValueError("baseline-remaining definition is not bound to its exact baseline parent")
    return {
        "baseline_campaign_tag": baseline_tag,
        "baseline_manifest": source["baseline"]["manifest"],
        "baseline_manifest_definition_sha256": source["baseline"]["manifest_definition_sha256"],
        "baseline_manifest_sha256": hashlib.sha256(
            Path(source["baseline"]["manifest"]).read_bytes()
        ).hexdigest(),
        "baseline_budget_consumed_usd": consumed,
        "remaining_stage_reserved_usd": remaining_reserve,
        "combined_reserved_upper_bound_usd": consumed + remaining_reserve,
        "baseline_ledger_path": source["path"],
    }


def _preflight_manifest(definition: dict[str, Any], output_root: Path) -> str:
    manifest_path = output_root / "campaign.json"
    if not manifest_path.exists():
        return "new_campaign"
    current = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        type(current) is not dict
        or current.get("definition_sha256") != definition["definition_sha256"]
        or current.get("tasks") != definition["tasks"]
    ):
        raise ValueError("existing output root contains a different frozen V7 campaign")
    return "resume_same_definition"


def print_preflight(
    definition: dict[str, Any], *, output_root: Path,
    ledger_info: dict[str, Any] | None, baseline_ledger_root: Path | None,
    resume_state: str,
) -> None:
    schedule = definition["schedule"]
    print(
        f"stage={definition['stage']} design={definition['campaign_design']} "
        f"model={MODEL_ID} objective={OBJECTIVE} condition={definition['prompt_condition'] or 'baseline'} "
        f"memory={definition['memory_condition'] or 'none'}"
    )
    print(
        f"prompt_version={PROMPT_VERSION_V7} protocol_id={definition['protocol_id']} "
        f"population_size={schedule['population_size']} "
        f"supports={schedule['supports']} seeds={len(schedule['seeds'])} "
        f"games={schedule['task_count']} rounds=R0-R14"
    )
    print(
        f"selected_tasks_sha256={definition['selected_tasks_sha256']} "
        f"definition_sha256={definition['definition_sha256']}"
    )
    print(
        f"parallel_games={MAX_PARALLEL_GAMES} reasoning={REASONING_EFFORT} "
        f"max_output_tokens={MAX_OUTPUT_TOKENS} sampling=api-default/no-seed/no-temperature "
        f"pricing={LUNA_EXTENSION_CURRENT_PRICING_PROFILE} "
        f"drain_reserve_seconds>={DEFAULT_DRAIN_SECONDS} "
        "dynamic_drain_rule=1.5x_longest_completed_game"
    )
    print(
        f"campaign_reserved=${definition['cost']['stage_reserved_usd']:.2f} "
        f"campaign_cap=${definition['cost']['max_cost_usd_campaign']:.2f} "
        f"per_game_cap=${definition['cost']['max_cost_usd_per_game']:.2f}"
    )
    if ledger_info is not None:
        print(
            f"baseline_parent_tag={ledger_info['baseline_campaign_tag']} "
            f"baseline_manifest_sha256={ledger_info['baseline_manifest_sha256']} "
            f"combined_reserved_upper_bound=${ledger_info['combined_reserved_upper_bound_usd']:.2f}/$25.00"
        )
    elif baseline_ledger_root is not None:
        print(
            f"baseline_ledger_root={baseline_ledger_root} "
            f"combined_ledger_cap=${BASELINE_LEDGER_CAP_USD:.2f}"
        )
    print(f"output_root={output_root}")
    print(f"existing_campaign_state={resume_state}")


def _deadline_seconds_from_slurm() -> float | None:
    value = os.environ.get("SLURM_JOB_END_TIME")
    if not value:
        return None
    try:
        return float(value) - time.time()
    except ValueError:
        return None


def luna_api_available(api_key: str) -> bool:
    request = urllib.request.Request(
        "https://api.openai.com/v1/models",
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "amos-pnas-v7-preflight/1.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=20.0) as response:
            return response.status == 200
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
        return False


def _read_existing_cost(task: PnasLunaTask, row: dict[str, Any]) -> None:
    charged, known, unknown, complete = _task_cost(
        task,
        successful_cost=(float(row["summary"]["total_estimated_cost_usd"])
                         if row.get("status") == "complete" and row.get("summary") else None),
        successful=row.get("status") == "complete" and bool(row.get("summary")),
    )
    row["known_api_cost_usd"] = known
    row["unknown_usage_reserve_usd"] = unknown
    row["estimated_api_cost_usd"] = charged
    row["cost_accounting_complete"] = complete


def run_campaign(
    tasks: tuple[PnasLunaTask, ...],
    definition: dict[str, Any],
    *,
    api_key: str,
    output_root: Path,
    job_id: str | None,
    deadline_seconds: float | None,
    drain_seconds: int,
    timeout_seconds: int,
    baseline_ledger_root: Path | None,
    baseline_initial_tag: str | None,
) -> int:
    lock_stream = _campaign_lock(output_root)
    manifest_path = output_root / "campaign.json"
    try:
        manifest = _load_or_initialize_manifest(definition, manifest_path, job_id)
        if (
            baseline_ledger_root is not None
            and definition["stage"] == REMAINING_STAGE
        ):
            source = _load_baseline_source(baseline_ledger_root)
            _update_baseline_ledger(
                baseline_ledger_root,
                source["manifest"],
                Path(source["baseline"]["manifest"]),
                initial_tag=source["baseline"]["campaign_tag"],
            )
        if manifest.get("campaign_status") == "complete":
            for task in tasks:
                validate_task_artifact(task, require_journals=True)
            if baseline_ledger_root is not None and definition["prompt_condition"] is None and definition["memory_condition"] is None:
                _update_baseline_ledger(
                    baseline_ledger_root, manifest, manifest_path,
                    initial_tag=baseline_initial_tag,
                )
            print("campaign is already complete; all valid artifacts were skipped", flush=True)
            return 0
        if baseline_ledger_root is not None and definition["prompt_condition"] is None and definition["memory_condition"] is None:
            _update_baseline_ledger(
                baseline_ledger_root, manifest, manifest_path,
                initial_tag=baseline_initial_tag,
            )
        index = _outcome_index(manifest)
        stop_admissions = False

        # Reconcile completed files and at-most-once journals before admitting
        # any missing task. Existing valid artifacts are never requested again.
        for task in tasks:
            outcome = index[task.task_sha256]
            if outcome.get("status") in ("complete", "failed", "uncertain_at_most_once"):
                if outcome.get("status") == "complete" and task.output_path.exists():
                    try:
                        artifact = validate_task_artifact(task, require_journals=False)
                        outcome["artifact_sha256"] = hashlib.sha256(
                            task.output_path.read_bytes()
                        ).hexdigest()
                        outcome["summary"] = artifact["summary"]
                        _read_existing_cost(task, outcome)
                    except Exception as exc:
                        outcome.update({
                            "status": "failed",
                            "error_type": type(exc).__name__,
                            "message": str(exc),
                        })
                        _read_existing_cost(task, outcome)
                continue
            existing = _outcome_for_existing(task)
            if existing is not None:
                _set_outcome(manifest, task, existing)
        rescheduled_unattempted: list[PnasLunaTask] = []
        if manifest.get("resuming_incomplete_campaign"):
            outcomes = _outcome_index(manifest)
            for task in tasks:
                row = outcomes[task.task_sha256]
                if row.get("status") != "unattempted":
                    continue
                has_request_journal = (
                    task.request_journal_dir.exists()
                    and any(task.request_journal_dir.iterdir())
                )
                if task.output_path.exists() or task.task_journal_path.exists() or has_request_journal:
                    continue
                row.setdefault("prior_statuses", []).append({
                    "status": "unattempted",
                    "recorded_at": manifest.get("finished_at"),
                    "reason": row.get("reason"),
                })
                row["status"] = "pending"
                row.pop("reason", None)
                rescheduled_unattempted.append(task)
            if rescheduled_unattempted and manifest.get("failures", 0):
                if not luna_api_available(api_key):
                    for task in rescheduled_unattempted:
                        row = _outcome_index(manifest)[task.task_sha256]
                        row["status"] = "unattempted"
                        row["reason"] = "Luna API health check failed before recovery admission"
                    _finalize_manifest(manifest, finished=True)
                    manifest["resuming_incomplete_campaign"] = False
                    _atomic_json(manifest_path, manifest)
                    if baseline_ledger_root is not None and definition["prompt_condition"] is None and definition["memory_condition"] is None:
                        _update_baseline_ledger(
                            baseline_ledger_root, manifest, manifest_path,
                            initial_tag=baseline_initial_tag,
                        )
                    print("API unavailable; unattempted games remain frozen for a later continuation", flush=True)
                    return 1
        _finalize_manifest(manifest, finished=False)
        _atomic_json(manifest_path, manifest)
        if baseline_ledger_root is not None and definition["prompt_condition"] is None and definition["memory_condition"] is None:
            _update_baseline_ledger(
                baseline_ledger_root, manifest, manifest_path,
                initial_tag=baseline_initial_tag,
            )

        pending = [
            task for task in tasks
            if _outcome_index(manifest)[task.task_sha256].get("status") == "pending"
        ]
        task_runner = lambda task: run_task(
            task, definition, api_key,
            campaign_stop_event=None,
            job_id=job_id,
            timeout_seconds=timeout_seconds,
        )
        active: dict[concurrent.futures.Future[dict[str, Any]], PnasLunaTask] = {}
        charged_terminal = sum(
            float(row.get("estimated_api_cost_usd", 0.0))
            for row in manifest["outcomes"]
            if row.get("status") not in ("pending", "running")
        )
        pending_queue = list(pending)
        overall_deadline = (
            time.monotonic() + deadline_seconds if deadline_seconds is not None else None
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_PARALLEL_GAMES) as executor:
            while active or pending_queue:
                while not stop_admissions and len(active) < MAX_PARALLEL_GAMES and pending_queue:
                    longest_game = float(manifest.get("longest_game_runtime_seconds", 0.0))
                    effective_drain = max(drain_seconds, math.ceil(1.5 * longest_game))
                    if overall_deadline is not None and (
                        overall_deadline - time.monotonic() <= effective_drain
                    ):
                        stop_admissions = True
                        print("stopping new V7 games to preserve deadline drain reserve", flush=True)
                        break
                    task = pending_queue.pop(0)
                    reserved_if_started = charged_terminal + (
                        len(active) + 1 + len(pending_queue)
                    ) * float(definition["cost"]["max_cost_usd_per_game"])
                    if reserved_if_started > definition["cost"]["max_cost_usd_campaign"] + 1e-9:
                        stop_admissions = True
                        pending_queue.insert(0, task)
                        break
                    outcome = _outcome_index(manifest)[task.task_sha256]
                    outcome["status"] = "running"
                    outcome["admitted_at"] = utc_now()
                    outcome["admitted_at_epoch"] = time.time()
                    _finalize_manifest(manifest, finished=False)
                    _atomic_json(manifest_path, manifest)
                    if baseline_ledger_root is not None and definition["prompt_condition"] is None and definition["memory_condition"] is None:
                        _update_baseline_ledger(
                            baseline_ledger_root, manifest, manifest_path,
                            initial_tag=baseline_initial_tag,
                        )
                    active[executor.submit(task_runner, task)] = task
                if not active:
                    break
                done, _ = concurrent.futures.wait(
                    active, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for future in done:
                    task = active.pop(future)
                    task_started_epoch = float(
                        _outcome_index(manifest)[task.task_sha256].get(
                            "admitted_at_epoch", time.time()
                        )
                    )
                    task_runtime = max(0.0, time.time() - task_started_epoch)
                    try:
                        result = future.result()
                        artifact = validate_task_artifact(task, require_journals=True)
                        task_cost = float(artifact["summary"]["total_estimated_cost_usd"])
                        outcome_value = {
                            **result,
                            "known_api_cost_usd": task_cost,
                            "unknown_usage_reserve_usd": 0.0,
                            "estimated_api_cost_usd": task_cost,
                            "cost_accounting_complete": True,
                            "request_journal_inventory_complete": True,
                            "runtime_seconds": task_runtime,
                            "finished_at": utc_now(),
                        }
                        charged_terminal += task_cost
                    except Exception as exc:
                        charged, known, unknown, complete = _task_cost(task)
                        outcome_value = {
                            "status": "failed",
                            "error_type": type(exc).__name__,
                            "message": str(exc),
                            "known_api_cost_usd": known,
                            "unknown_usage_reserve_usd": unknown,
                            "estimated_api_cost_usd": charged,
                            "cost_accounting_complete": complete,
                            "request_journal_inventory_complete": complete,
                            "runtime_seconds": task_runtime,
                            "finished_at": utc_now(),
                        }
                        charged_terminal += charged
                        if not complete:
                            stop_admissions = True
                            print("stopping new V7 games after a request with unknown usage", flush=True)
                        elif not luna_api_available(api_key):
                            stop_admissions = True
                            print("stopping new V7 games because the Luna API is unavailable", flush=True)
                    _set_outcome(manifest, task, outcome_value)
                    manifest["longest_game_runtime_seconds"] = max(
                        float(manifest.get("longest_game_runtime_seconds", 0.0)),
                        task_runtime,
                    )
                    _finalize_manifest(manifest, finished=False)
                    _atomic_json(manifest_path, manifest)
                    if baseline_ledger_root is not None and definition["prompt_condition"] is None and definition["memory_condition"] is None:
                        _update_baseline_ledger(
                            baseline_ledger_root, manifest, manifest_path,
                            initial_tag=baseline_initial_tag,
                        )
                    print(
                        f"{outcome_value.get('status')} support={task.support} "
                        f"replicate={task.replicate}", flush=True,
                    )
                if stop_admissions:
                    # Active games drain; the remaining queue is recorded as
                    # unattempted after all futures settle.
                    pass

        # Any tasks left without a task journal remain unattempted and cost-free.
        for task in tasks:
            row = _outcome_index(manifest)[task.task_sha256]
            if row.get("status") == "pending":
                row.update({
                    "status": "unattempted",
                    "reason": "campaign admission stopped before API request",
                    "known_api_cost_usd": 0.0,
                    "unknown_usage_reserve_usd": 0.0,
                    "estimated_api_cost_usd": 0.0,
                    "cost_accounting_complete": True,
                })
        _finalize_manifest(manifest, finished=True)
        manifest["resuming_incomplete_campaign"] = False
        _atomic_json(manifest_path, manifest)
        if baseline_ledger_root is not None and definition["prompt_condition"] is None and definition["memory_condition"] is None:
            _update_baseline_ledger(
                baseline_ledger_root, manifest, manifest_path,
                initial_tag=baseline_initial_tag,
            )
        print(
            f"games={sum(row.get('status') == 'complete' for row in manifest['outcomes'])}/"
            f"{len(tasks)} failed={manifest['failures']} unattempted={manifest['unattempted']} "
            f"known_api_cost=${manifest['known_api_cost_usd_so_far']:.4f} "
            f"unknown_reserve=${manifest['unknown_usage_reserve_usd_so_far']:.4f}",
            flush=True,
        )
        return 0 if manifest["campaign_status"] == "complete" else 1
    finally:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
        lock_stream.close()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--population-size", type=int, choices=POPULATION_SIZES)
    parser.add_argument("--campaign-tag", "--tag", dest="tag", required=True)
    parser.add_argument("--condition", choices=pnas_v7.PROMPT_CONDITIONS)
    parser.add_argument("--memory-condition", choices=pnas_v7.V7_MEMORY_CONDITIONS)
    parser.add_argument("--task-cells", help="explicit registered clue cells for a fresh recovery campaign")
    parser.add_argument("--max-cost-usd", type=float, required=True,
                        help="stage-specific reservation; population campaigns have independent caps")
    parser.add_argument("--max-cost-per-game-usd", type=float, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--baseline-ledger-root", type=Path)
    parser.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID"))
    parser.add_argument("--deadline-seconds", type=float,
                        default=DEFAULT_CAMPAIGN_DEADLINE_SECONDS,
                        help="maximum remaining wall time before the drain reserve")
    parser.add_argument("--drain-seconds", type=int, default=DEFAULT_DRAIN_SECONDS)
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    require_supported_python()
    args = _build_parser().parse_args(argv)
    try:
        pnas_v7.validate_tag(args.tag)
        if args.stage == REMAINING_STAGE and (
            args.condition is not None or args.memory_condition is not None
        ):
            raise ValueError("baseline-remaining accepts only the homogeneous baseline")
        if args.condition is not None and args.memory_condition is not None:
            raise ValueError("prompt and memory treatments require separate campaigns")
        if args.stage == REMAINING_STAGE and args.baseline_ledger_root is None:
            raise ValueError("baseline-remaining requires --baseline-ledger-root")
        if args.stage == POPULATION_STAGE and args.population_size is None:
            raise ValueError("population stage requires --population-size 20 or 30")
        if args.stage != POPULATION_STAGE and args.population_size is not None:
            raise ValueError("--population-size is valid only with --stage population")
        if args.stage == POPULATION_STAGE and args.baseline_ledger_root is not None:
            raise ValueError("population campaigns use an independent campaign ledger")
        expected_per_game_cap = per_game_cap_for_stage(args.stage)
        if args.max_cost_per_game_usd != expected_per_game_cap:
            raise ValueError(
                f"{args.stage} Luna per-game cap is frozen at ${expected_per_game_cap:.2f}"
            )
        if args.baseline_ledger_root is not None and (
            args.condition is not None or args.memory_condition is not None
        ):
            raise ValueError("the combined baseline ledger applies only to the homogeneous baseline")
        if args.drain_seconds < DEFAULT_DRAIN_SECONDS or args.timeout_seconds <= 0:
            raise ValueError(
                "drain reserve must be at least 1800 seconds and timeout must be positive"
            )
        output_root = args.output_root or default_output_root(
            args.stage, args.tag, args.condition, args.memory_condition,
            args.population_size or NUM_AGENTS,
        )
        tasks = build_tasks(
            args.stage, args.tag, condition=args.condition,
            memory_condition=args.memory_condition, output_root=output_root,
            population_size=args.population_size or NUM_AGENTS,
        )
        if args.task_cells is not None:
            tasks = select_clue_task_cells(tasks, args.task_cells)
        stage_reserve = args.max_cost_per_game_usd * len(tasks)
        expected_stage_cap = stage_reserve
        if not math.isclose(args.max_cost_usd, expected_stage_cap, rel_tol=0, abs_tol=1e-9):
            raise ValueError(
                f"{args.stage} schedule reserves ${expected_stage_cap:.2f}; "
                "set --max-cost-usd to that stage-specific amount"
            )
        baseline_condition = (
            args.stage in (BASELINE_STAGE, REMAINING_STAGE)
            and args.condition is None and args.memory_condition is None
        )
        ledger_root = args.baseline_ledger_root
        if baseline_condition and args.stage == BASELINE_STAGE and ledger_root is None:
            ledger_root = default_baseline_ledger_root(args.tag)
        ledger_info = None
        baseline_parent = None
        if baseline_condition:
            if ledger_root is None:
                raise ValueError("baseline stage requires a baseline ledger root")
            if args.stage == REMAINING_STAGE:
                baseline_parent = _baseline_parent_record(
                    _load_baseline_source(ledger_root)
                )
        definition = campaign_definition(
            args.stage, args.tag, tasks,
            condition=args.condition,
            memory_condition=args.memory_condition,
            output_root=output_root,
            max_cost_usd=args.max_cost_usd,
            max_cost_per_game_usd=args.max_cost_per_game_usd,
            baseline_parent=baseline_parent,
        )
        if baseline_condition:
            ledger_info = _preflight_baseline_ledger(
                stage=args.stage, tag=args.tag, root=ledger_root, definition=definition
            )
        resume_state = _preflight_manifest(definition, output_root)
    except (OSError, ValueError, json.JSONDecodeError, ValidationError) as exc:
        raise SystemExit(f"V7 Luna preflight failed: {exc}") from exc

    print_preflight(
        definition, output_root=output_root,
        ledger_info=ledger_info, baseline_ledger_root=ledger_root,
        resume_state=resume_state,
    )
    if args.preflight or args.dry_run:
        print("preflight=True; no credentials inspected, no files written, no API calls sent")
        return 0

    credentials_root = enclosing_checkout_with_env(REPOSITORY_ROOT)
    env_path = credentials_root / ".env"
    # Slurm submissions can inherit caller variables; this campaign accepts
    # credentials only from the protected repository .env file.
    os.environ.pop("OPENAI_API_KEY", None)
    secure_ignored_env_file(env_path, credentials_root)
    load_env_file(env_path)
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is missing from the protected repository .env")

    baseline_initial_tag = None
    if baseline_condition and args.stage == BASELINE_STAGE:
        baseline_initial_tag = args.tag
    elif baseline_condition and args.stage == REMAINING_STAGE:
        assert ledger_root is not None
        source = _load_baseline_source(ledger_root)
        baseline_initial_tag = source["baseline"]["campaign_tag"]
    deadline_seconds = args.deadline_seconds
    slurm_remaining = _deadline_seconds_from_slurm()
    if slurm_remaining is not None:
        deadline_seconds = min(deadline_seconds, slurm_remaining)
    return run_campaign(
        tasks,
        definition,
        api_key=api_key,
        output_root=output_root,
        job_id=args.job_id,
        deadline_seconds=deadline_seconds,
        drain_seconds=args.drain_seconds,
        timeout_seconds=args.timeout_seconds,
        baseline_ledger_root=ledger_root if baseline_condition else None,
        baseline_initial_tag=baseline_initial_tag,
    )


if __name__ == "__main__":
    raise SystemExit(main())
