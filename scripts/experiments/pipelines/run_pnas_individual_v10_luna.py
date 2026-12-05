#!/usr/bin/env python3
"""Run the registered individual-only PNAS V10 Luna game cells.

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

from consensus_dynamics import pnas_individual_v10 as pnas_v10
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
    PROMPT_VERSION_V10,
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
BASELINE_LEDGER_CAP_USD = 25.0
BASELINE_STAGE = "baseline"
REMAINING_STAGE = "baseline-remaining"
POPULATION_BY_STAGE = {key: size for size, key in pnas_v10.POPULATION_FAMILIES.items()}
STAGES = (BASELINE_STAGE, REMAINING_STAGE, *POPULATION_BY_STAGE)
CAMPAIGN_FAMILY = pnas_v10.CAMPAIGN_FAMILY
CAMPAIGN_ROOT = RESULTS_ROOT / CAMPAIGN_FAMILY / MODEL_SLUG
SCHEMA_VERSION = "pnas_individual_v10_luna_campaign_v1"
REQUEST_JOURNAL_SCHEMA = "pnas_individual_v10_luna_request_v1"
SAMPLING_PROFILE = "api-default; temperature, top_p, and seed omitted"
def game_calls(population_size: int) -> int:
    return (pnas_v10.NUM_ROUNDS - 1) * (population_size - 1)


GAME_CALLS = game_calls(NUM_AGENTS)


def per_game_cap_for_stage(stage: str) -> float:
    return MAX_COST_PER_GAME_USD
DEFAULT_TIMEOUT_SECONDS = 1_800
MAX_TIMEOUT_SECONDS = 1_800
DEFAULT_DRAIN_SECONDS = 1_800
DEFAULT_CAMPAIGN_DEADLINE_SECONDS = 43_200


def api_transport(timeout_seconds: int) -> dict[str, Any]:
    """Record the actual stdlib socket timeout, without changing API payloads."""
    if type(timeout_seconds) is not int or not 0 < timeout_seconds <= MAX_TIMEOUT_SECONDS:
        raise ValueError("V10 Luna socket timeout must be between 1 and 1800 seconds")
    return {
        "implementation": "stdlib.urllib.request.urlopen",
        "socket_timeout_seconds": timeout_seconds,
    }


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
    return CAMPAIGN_ROOT / stage / treatment / tag


def default_baseline_ledger_root(tag: str) -> Path:
    return CAMPAIGN_ROOT / "baseline-ledgers" / tag


def ledger_path(root: Path) -> Path:
    return root if root.suffix == ".json" else root / "baseline-ledger.json"


def registered_design(stage, *, condition, memory_condition, population_size=NUM_AGENTS):
    if stage in POPULATION_BY_STAGE:
        if (POPULATION_BY_STAGE[stage] != population_size
                or condition is not None or memory_condition is not None):
            raise ValueError("V10 Luna scaling requires its registered full-history population")
        return pnas_v10.POPULATION_DESIGNS[population_size]
    if memory_condition is not None or population_size != 10:
        raise ValueError("this V10 Luna stage requires N=10 and full history")
    if condition is not None:
        if stage != BASELINE_STAGE or condition not in pnas_v10.CLUES:
            raise ValueError("unregistered V10 Luna clue schedule")
        pnas_v10.check_clue_contract()
        return pnas_v10.CLUE_DESIGN
    if stage == BASELINE_STAGE:return pnas_v10.WRONG_MAJORITY_DESIGN
    if stage == REMAINING_STAGE:return pnas_v10.REMAINING_BASELINE_DESIGN
    raise ValueError("unregistered V10 API stage")

def protocol_family(stage, *, condition, memory_condition):
    return registered_design(stage, condition=condition, memory_condition=memory_condition,
                             population_size=POPULATION_BY_STAGE.get(stage, NUM_AGENTS))


def selected_protocol_id(
    stage: str,
    *,
    condition: str | None,
    memory_condition: str | None,
) -> str:
    return pnas_v10.protocol_id(
        condition=condition,
        family=protocol_family(
            stage, condition=condition, memory_condition=memory_condition
        ),
        population_size=POPULATION_BY_STAGE.get(stage, NUM_AGENTS),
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
        "prompt_version": PROMPT_VERSION_V10,
        "prompt_condition": condition,
        "protocol_variant": protocol_variant,
        "memory_condition": memory_condition,
        "population_size": population_size,
    }
    return {
        "rules": pnas_v10.fingerprint(rules_for_instruction_variant(
            INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
            prompt_version=PROMPT_VERSION_V10,
            prompt_condition=condition,
            population_size=population_size,
        )),
        "source_instruction": pnas_v10.fingerprint(role_instructions(
            True, **common,
        )),
        "uninformed_instruction": pnas_v10.fingerprint(role_instructions(
            False, **common,
        )),
        **(
            {"memory_treatment": pnas_v10.memory_fingerprint(memory_condition)}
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
        "prompt_version": PROMPT_VERSION_V10,
        "prompt_condition": condition,
        "memory_condition": memory_condition,
        "protocol_id": protocol,
        "initialization": INITIALIZATION_EXACT_CORRECT_SUPPORT,
        "initial_correct_support": support,
        "replicate": replicate,
        "seed": seed,
        "num_rounds": pnas_v10.NUM_ROUNDS,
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
        "prompt_version": PROMPT_VERSION_V10,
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
    population_size = POPULATION_BY_STAGE.get(stage, population_size)
    if stage in POPULATION_BY_STAGE:
        pnas_v10.check_appendix_population_contract()
    pnas_v10.validate_tag(tag)
    if condition is not None and condition not in pnas_v10.PROMPT_CONDITIONS:
        raise ValueError(f"unregistered V10 prompt condition: {condition!r}")
    if memory_condition is not None and memory_condition not in pnas_v10.V10_MEMORY_CONDITIONS:
        raise ValueError(f"unregistered V10 memory condition: {memory_condition!r}")
    if condition is not None and memory_condition is not None:
        raise ValueError("V10 prompt conditions and memory conditions are separate designs")
    if stage == REMAINING_STAGE and (condition is not None or memory_condition is not None):
        raise ValueError("baseline-remaining is restricted to the homogeneous V10 baseline")
    pnas_v10.check_prompt_contract()
    design_id = registered_design(
        stage, condition=condition, memory_condition=memory_condition,
        population_size=population_size,
    )
    protocol = pnas_v10.protocol_id(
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
    support_levels = pnas_v10.supports_for_design(design_id)
    tasks: list[PnasLunaTask] = []
    for support in support_levels:
        for replicate, seed in enumerate(pnas_v10.SEEDS, 1):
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
    if not tasks or any(task.memory_condition is not None or task.condition not in
        (None, "v10_same_model", "v10_coord", "v10_coord_plus", *pnas_v10.COORDINATION_CONDITIONS) for task in tasks):
        raise ValueError("Luna recovery selects only registered baseline or clue cells")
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
    timeout_seconds: int | None = DEFAULT_TIMEOUT_SECONDS,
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
    supports = list(pnas_v10.supports_for_design(design))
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
        "prompt_version": PROMPT_VERSION_V10,
        "prompt_condition": condition,
        "memory_condition": memory_condition,
        "protocol_id": protocol,
        "protocol": protocol_for_variants(
            INFORMATION_VARIANT_BASELINE,
            INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
            prompt_version=PROMPT_VERSION_V10,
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
            "replicates": len(pnas_v10.SEEDS),
            "seeds": list(pnas_v10.SEEDS),
            "task_count": len(tasks),
            "num_rounds": pnas_v10.NUM_ROUNDS,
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
    # None is used only by the read-only controller to reconstruct historical
    # V10 definitions which predate explicit transport provenance.
    if timeout_seconds is not None:
        definition["serving"]["api_transport"] = api_transport(timeout_seconds)
    full_count = len(supports) * len(pnas_v10.SEEDS)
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
            raise RuntimeError(f"V10 Luna response chain was incomplete: {record}")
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
                raise RuntimeError("V10 request round does not match the agent's frozen sequence")
            self._agent_rounds[agent_index] = round_number
        if agent_index not in range(self.task.population_size) or round_number not in range(1, pnas_v10.NUM_ROUNDS):
            raise RuntimeError("V10 request journal identity is outside the registered game")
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
            "api_transport": api_transport(self.timeout_seconds),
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
        raise ValidationError("V10 artifact has an invalid source index")
    expected_keys = {
        (agent, round_number)
        for agent in range(task.population_size) if agent != source
        for round_number in range(1, pnas_v10.NUM_ROUNDS)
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
            raise ValidationError("V10 API request journal does not match its frozen task")
        journals[key] = row
        transport = artifact.get("config", {}).get("execution_metadata", {}).get("api_transport")
        if transport is not None and row.get("api_transport") != transport:
            raise ValidationError("V10 API request journal transport differs from the game artifact")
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
        for round_number in range(1, pnas_v10.NUM_ROUNDS):
            row = journals.get((agent, round_number))
            if row is None or row.get("status") != "accepted":
                prior_response_sha = None
                continue
            linkage = row.get("previous_response_id_sha256")
            if task.memory_condition == "last_state_only":
                if linkage is not None:
                    raise ValidationError("V10 last_state_only API request included response linkage")
            elif linkage != prior_response_sha:
                raise ValidationError("V10 API request journals do not show a private per-agent chain")
            response_sha = row.get("response_id_sha256")
            if type(response_sha) is not str or len(response_sha) != 64:
                complete = False
                prior_response_sha = None
            else:
                prior_response_sha = response_sha
    if strict_complete and not complete:
        raise ValidationError("V10 completed game is missing accepted at-most-once request journals")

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
            raise ValidationError("V10 request journal usage differs from the game artifact")
        if journal.get("prompt_sha256") != hashlib.sha256(
            str(call.get("prompt", "")).encode("utf-8")
        ).hexdigest():
            raise ValidationError("V10 request journal prompt hash differs from the artifact")
    return known_cost, complete


def validate_task_artifact(
    task: PnasLunaTask,
    *,
    require_journals: bool = True,
    timeout_seconds: int | None = None,
) -> dict[str, Any]:
    result = load_artifact(task.output_path)
    validate_artifact(result, label=str(task.output_path))
    config = result.get("config", {})
    expected_config = {
        "model": MODEL_ID,
        "num_agents": task.population_size,
        "num_rounds": pnas_v10.NUM_ROUNDS,
        "post_consensus_rounds": None,
        "initialization": INITIALIZATION_EXACT_CORRECT_SUPPORT,
        "initial_correct_support": task.support,
        "information_variant": INFORMATION_VARIANT_BASELINE,
        "instruction_variant": INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
        "prompt_version": PROMPT_VERSION_V10,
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
            "memory_treatment_fingerprint": pnas_v10.memory_fingerprint(
                task.memory_condition
            ),
            "memory_treatment": {
                "campaign_family": pnas_v10.MEMORY_DESIGN,
                "condition": task.memory_condition,
            },
        })
    if type(execution) is not dict:
        raise ValidationError("V10 Luna artifact has no execution metadata")
    if timeout_seconds is not None:
        expected_execution["api_transport"] = api_transport(timeout_seconds)
    elif "api_transport" in execution:
        transport = execution["api_transport"]
        try:
            if transport != api_transport(transport["socket_timeout_seconds"]):
                raise ValueError("unexpected transport fields")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError("V10 Luna artifact has invalid transport provenance") from exc
    for key, expected in expected_execution.items():
        if execution.get(key) != expected:
            raise ValidationError(f"{task.output_path}: execution metadata {key} mismatch")
    if result.get("protocol") != protocol_for_variants(
        INFORMATION_VARIANT_BASELINE,
        INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
        prompt_version=PROMPT_VERSION_V10,
        prompt_condition=task.condition,
        protocol_variant=task.design_id,
        memory_condition=task.memory_condition,
        population_size=task.population_size,
    ) or result.get("seed") != task.seed:
        raise ValidationError("V10 artifact protocol or seed does not match the task")
    rounds = result.get("rounds")
    if (
        type(rounds) is not list
        or [row.get("round") for row in rounds] != list(range(pnas_v10.NUM_ROUNDS))
        or result.get("summary", {}).get("total_calls") != calls
        or result.get("summary", {}).get("termination_reason") != "max_rounds"
    ):
        raise ValidationError("V10 artifact is missing its complete R0--R15 game")
    cost = result.get("summary", {}).get("total_estimated_cost_usd")
    if type(cost) not in (int, float) or not math.isfinite(cost) or cost > task.max_cost_per_game_usd + 1e-9:
        raise ValidationError("V10 game cost exceeds its registered per-game cap")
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
    transport = api_transport(timeout_seconds)
    declared_transport = definition["serving"].get("api_transport")
    if declared_transport != transport:
        raise ValueError("V10 Luna runtime timeout differs from its frozen campaign definition")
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
        num_rounds=pnas_v10.NUM_ROUNDS,
        reasoning_summary=DEFAULT_REASONING_SUMMARY,
        post_consensus_rounds=None,
        initialization=INITIALIZATION_EXACT_CORRECT_SUPPORT,
        initial_correct_support=task.support,
        information_variant=INFORMATION_VARIANT_BASELINE,
        instruction_variant=INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
        prompt_version=PROMPT_VERSION_V10,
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
            "api_transport": transport,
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
                        "campaign_family": pnas_v10.MEMORY_DESIGN,
                        "condition": task.memory_condition,
                    },
                    "memory_treatment_fingerprint": pnas_v10.memory_fingerprint(
                        task.memory_condition
                    ),
                }
                if task.memory_condition is not None else {}
            ),
        },
    )
    result["config"]["execution_metadata"]["previous_response_linkage"] = client.linkage_record()
    _atomic_json(task.output_path, result)
    artifact = validate_task_artifact(task, require_journals=True, timeout_seconds=timeout_seconds)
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
        raise RuntimeError("another V10 Luna process holds this campaign output root")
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
            raise ValueError("existing campaign manifest differs from the frozen V10 definition")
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
        "schema_version": "pnas_individual_v10_luna_baseline_ledger_v1",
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
                ledger.get("schema_version") != "pnas_individual_v10_luna_baseline_ledger_v1"
                or ledger.get("model") != MODEL_ID
                or ledger.get("max_cost_usd_combined") != BASELINE_LEDGER_CAP_USD
            ):
                raise ValueError("baseline ledger is incompatible with the registered V10 Luna budget")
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
            raise ValueError("combined V10 Luna baseline ledger would exceed $25")
        reserved_other = sum(
            float(value.get("reserved_usd", 0.0))
            for name, value in ledger["campaigns"].items() if name != key
        )
        if reserved_other + float(row["reserved_usd"]) > BASELINE_LEDGER_CAP_USD + 1e-9:
            raise ValueError("combined V10 Luna baseline reservations would exceed $25")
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


def _verified_baseline_union(baseline: dict[str, Any], manifest_path: Path) -> dict[str, Any]:
    """Bind a recovered forty-cell parent without rewriting its original manifest."""
    from .pnas_v10_controller import verify_audit

    binding = baseline["native_union"]
    if type(binding) is not dict or set(binding) != {"path", "sha256"}:
        raise ValueError("baseline native union requires an exact hash-bound audit")
    audit_path = Path(binding["path"])
    if hashlib.sha256(audit_path.read_bytes()).hexdigest() != binding["sha256"]:
        raise ValueError("baseline native union source hash differs")
    audit = verify_audit(audit_path)
    expected = {f"support-{support:02d}/rep-{rep:02d}"
                for support in pnas_v10.SUPPORTS for rep in range(1, 11)}
    if (
        audit.get("schema_version") != "pnas_v10_native_terminal_audit_v1"
        or audit.get("logical_campaign") != "baseline/gpt-6-luna/baseline"
        or audit.get("family") != BASELINE_STAGE
        or audit.get("model") != MODEL_ID
        or audit.get("condition") is not None
        or audit.get("native_validation") is not True
        or audit.get("terminal_inputs") is not True
        or audit.get("smoke") is not False
        or any(audit.get(key) for key in ("failed_task_ids", "missing_task_ids", "unexpected_artifacts"))
        or any(len(audit.get(key, [])) != 40 or set(audit.get(key, [])) != expected
               for key in ("expected_task_ids", "valid_task_ids"))
        or set(audit.get("tasks", {})) != expected
        or any(row.get("status") != "valid"
               or sum(attempt.get("status") == "valid" for attempt in row.get("attempts", [])) != 1
               for row in audit.get("tasks", {}).values())
    ):
        raise ValueError("baseline native union requires exactly forty unreplayed valid cells")
    if not any(row.get("path") == str(manifest_path.resolve())
               and row.get("kind") == "native_definition"
               and row.get("sha256") == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
               for row in audit.get("inputs", [])):
        raise ValueError("baseline native union lacks its exact original source manifest")
    costs = audit.get("costs_by_root", {})
    if (set(costs) != set(audit.get("roots", [])) or not costs
            or len(audit["roots"]) != len(costs)
            or len(audit["source_records"]) != len(set(audit["source_records"]))):
        raise ValueError("baseline native union cost roots differ")
    known = sum(float(row["known_api_cost_usd"]) for row in costs.values())
    unknown = sum(float(row["unknown_usage_reserve_usd"]) for row in costs.values())
    for key, expected_cost in (("known_api_cost_usd", known),
                               ("unknown_usage_reserve_usd", unknown),
                               ("budget_consumed_usd", known + unknown)):
        if (not math.isfinite(expected_cost) or not math.isfinite(float(baseline.get(key, -1)))
                or abs(float(baseline.get(key, -1)) - expected_cost) > 1e-9):
            raise ValueError("baseline native union must retain every source cost and unknown reserve")
    if known < 0 or unknown < 0 or known + unknown > 10.0 + 1e-9:
        raise ValueError("baseline native union usage exceeds its initial reservation")
    return {"path": str(audit_path.resolve()), "sha256": binding["sha256"],
            "audit_sha256": audit["audit_sha256"], "source_records": audit["source_records"]}


def _load_baseline_source(root: Path) -> dict[str, Any]:
    path = ledger_path(root)
    if not path.is_file():
        raise ValueError("baseline-remaining requires an existing baseline ledger")
    ledger = json.loads(path.read_text(encoding="utf-8"))
    if (
        type(ledger) is not dict
        or ledger.get("schema_version") != "pnas_individual_v10_luna_baseline_ledger_v1"
        or ledger.get("campaign_family") != CAMPAIGN_FAMILY
        or ledger.get("model") != MODEL_ID
        or ledger.get("objective") != OBJECTIVE
        or ledger.get("max_cost_usd_combined") != BASELINE_LEDGER_CAP_USD
    ):
        raise ValueError("baseline ledger does not match the frozen V10 Luna campaign")
    baseline = ledger.get("campaigns", {}).get(BASELINE_STAGE)
    if type(baseline) is not dict or baseline.get("campaign_design") != pnas_v10.BASELINE_DESIGN:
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
        or manifest.get("campaign_design") != pnas_v10.BASELINE_DESIGN
        or manifest.get("task_sha256s") != baseline.get("task_sha256s")
    ):
        raise ValueError("baseline source manifest differs from its ledger binding")
    if "native_union" in baseline:
        if abs(float(baseline.get("reserved_usd", 0.0)) - 10.0) > 1e-9:
            raise ValueError("baseline native union initial reservation differs")
        native_union = _verified_baseline_union(baseline, manifest_path)
        return {"ledger": ledger, "baseline": baseline, "manifest": manifest,
                "path": str(path.resolve()), "native_union": native_union}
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
    record = {
        "campaign_tag": source["baseline"]["campaign_tag"],
        "campaign_design": pnas_v10.BASELINE_DESIGN,
        "manifest": str(manifest_path.resolve()),
        "manifest_definition_sha256": source["baseline"]["manifest_definition_sha256"],
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "selected_tasks_sha256": manifest["selected_tasks_sha256"],
        "ledger_path": source["path"],
        "budget_consumed_usd": source["baseline"]["budget_consumed_usd"],
    }
    if "native_union" in source:
        record["native_union"] = source["native_union"]
    return record


def _preflight_baseline_ledger(
    *, stage: str, tag: str, root: Path, definition: dict[str, Any],
) -> dict[str, Any] | None:
    path = ledger_path(root)
    if stage == BASELINE_STAGE:
        if path.exists():
            ledger = json.loads(path.read_text(encoding="utf-8"))
            if (
                ledger.get("schema_version") != "pnas_individual_v10_luna_baseline_ledger_v1"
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
        raise ValueError("existing output root contains a different frozen V10 campaign")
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
        f"prompt_version={PROMPT_VERSION_V10} protocol_id={definition['protocol_id']} "
        f"population_size={schedule['population_size']} "
        f"supports={schedule['supports']} seeds={len(schedule['seeds'])} "
        f"games={schedule['task_count']} rounds=R0-R15"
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
    print(f"api_transport={definition['serving'].get('api_transport')} automatic_retries=0")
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
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "amos-pnas-v10-preflight/1.0"},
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
    if definition["serving"].get("api_transport") != api_transport(timeout_seconds):
        raise ValueError("V10 Luna runtime timeout differs from its frozen campaign definition")
    if drain_seconds < max(DEFAULT_DRAIN_SECONDS, timeout_seconds):
        raise ValueError("V10 Luna drain reserve must cover the bounded socket timeout")
    lock_stream = _campaign_lock(output_root)
    manifest_path = output_root / "campaign.json"
    try:
        manifest = _load_or_initialize_manifest(definition, manifest_path, job_id)
        if (
            baseline_ledger_root is not None
            and definition["stage"] == REMAINING_STAGE
        ):
            source = _load_baseline_source(baseline_ledger_root)
            if "native_union" not in source:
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
                        print("stopping new V10 games to preserve deadline drain reserve", flush=True)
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
                            print("stopping new V10 games after a request with unknown usage", flush=True)
                        elif not luna_api_available(api_key):
                            stop_admissions = True
                            print("stopping new V10 games because the Luna API is unavailable", flush=True)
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
    parser.add_argument("--campaign-tag", "--tag", dest="tag", required=True)
    parser.add_argument("--condition", choices=pnas_v10.PROMPT_CONDITIONS)
    parser.add_argument("--memory-condition", choices=pnas_v10.V10_MEMORY_CONDITIONS)
    parser.add_argument("--task-cells", help="explicit registered clue cells for a fresh recovery campaign")
    parser.add_argument("--max-cost-usd", type=float, required=True,
                        help="selected-game reservation within the cumulative V10 wave ledger")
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
        pnas_v10.validate_tag(args.tag)
        if args.stage == REMAINING_STAGE and (
            args.condition is not None or args.memory_condition is not None
        ):
            raise ValueError("baseline-remaining accepts only the homogeneous baseline")
        if args.condition is not None and args.memory_condition is not None:
            raise ValueError("prompt and memory treatments require separate campaigns")
        if False: # V10 remaining is a fresh initial60 slice admitted by the shared wave ledger
            raise ValueError("baseline-remaining requires --baseline-ledger-root")
        expected_per_game_cap = per_game_cap_for_stage(args.stage)
        if args.max_cost_per_game_usd != expected_per_game_cap:
            raise ValueError(
                f"{args.stage} Luna per-game cap is frozen at ${expected_per_game_cap:.2f}"
            )
        if args.baseline_ledger_root is not None and (
            args.condition is not None or args.memory_condition is not None
        ):
            raise ValueError("the combined baseline ledger applies only to the homogeneous baseline")
        api_transport(args.timeout_seconds)
        if args.drain_seconds < max(DEFAULT_DRAIN_SECONDS, args.timeout_seconds):
            raise ValueError(
                "drain reserve must cover the socket timeout and be at least 1800 seconds"
            )
        population_size = POPULATION_BY_STAGE.get(args.stage, NUM_AGENTS)
        output_root = args.output_root or default_output_root(
            args.stage, args.tag, args.condition, args.memory_condition, population_size,
        )
        tasks = build_tasks(
            args.stage, args.tag, condition=args.condition,
            memory_condition=args.memory_condition, output_root=output_root,
            population_size=population_size,
        )
        if args.task_cells is not None:
            if args.stage in POPULATION_BY_STAGE:
                raise ValueError("the initial V10 scaling campaign uses all 40 registered cells")
            tasks = select_clue_task_cells(tasks, args.task_cells)
        stage_reserve = args.max_cost_per_game_usd * len(tasks)
        expected_stage_cap = stage_reserve
        if not math.isclose(args.max_cost_usd, expected_stage_cap, rel_tol=0, abs_tol=1e-9):
            raise ValueError(
                f"{args.stage} schedule reserves ${expected_stage_cap:.2f}; "
                "set --max-cost-usd to that stage-specific amount"
            )
        baseline_condition = False  # V10 uses only the shared operational wave ledger.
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
            timeout_seconds=args.timeout_seconds,
        )
        if baseline_condition:
            ledger_info = _preflight_baseline_ledger(
                stage=args.stage, tag=args.tag, root=ledger_root, definition=definition
            )
        resume_state = _preflight_manifest(definition, output_root)
    except (OSError, ValueError, json.JSONDecodeError, ValidationError) as exc:
        raise SystemExit(f"V10 Luna preflight failed: {exc}") from exc

    print_preflight(
        definition, output_root=output_root,
        ledger_info=ledger_info, baseline_ledger_root=ledger_root,
        resume_state=resume_state,
    )
    if args.preflight or args.dry_run:
        print("preflight=True; no credentials inspected, no files written, no API calls sent")
        return 0

    from .pnas_v9_policy import require_reservation
    family = ("clues" if args.condition else args.stage if args.stage in POPULATION_BY_STAGE
              else "wrong-majority" if args.stage == BASELINE_STAGE else "remaining")
    require_reservation(os.environ.get("AMOS_PNAS_V10_WAVE_LEDGER"), campaign_root=output_root,
        bucket="clues" if args.condition else "main-baseline", games=len(tasks),
        logical_campaign=f"{family}/{MODEL_ID}/{args.condition or 'baseline'}")
    smoke = "smoke" in args.tag.split("-") and args.task_cells == "1:1" and args.stage==BASELINE_STAGE and args.condition is None
    if args.task_cells is not None and not smoke:
        from .pnas_v9_policy import require_recovery_selection
        require_recovery_selection(os.environ.get("AMOS_PNAS_V10_RECOVERY_RECEIPT"),ledger_path=os.environ.get("AMOS_PNAS_V10_WAVE_LEDGER"),campaign_root=output_root,selected_ids=[f"support-{task.support:02d}/rep-{task.replicate:02d}" for task in tasks],logical_campaign=f"{'clues' if args.condition else 'wrong-majority' if args.stage == BASELINE_STAGE else 'remaining'}/{MODEL_ID}/{args.condition or 'baseline'}")
    if resume_state != "new_campaign":
        raise SystemExit("V10 terminal continuation requires a fresh root and the single audited recovery batch")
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
