#!/usr/bin/env python3
"""Run one registered V10 Gemma4-31B / GPT-6 Luna individual game at a time.

Preflight is the default. Use ``--run`` only from the coordinator after a live
campaign has been explicitly authorized. Every game and every Luna request is
journaled before it can be sent, so attempted API requests are never replayed.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from consensus_dynamics import gemma_luna_online_mixture as v2_hybrid_design
from consensus_dynamics import pnas_individual_v10 as pnas_v10
from consensus_dynamics.core import (
    LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
    LUNA_EXTENSION_MODEL_PRICING,
    LUNA_EXTENSION_PRICING_AS_OF,
    MAX_OUTPUT_TOKENS,
    REASONING_EFFORT,
    Usage,
    load_env_file,
    pricing_for_model,
)
from consensus_dynamics.credentials import (
    enclosing_checkout_with_env,
    secure_ignored_env_file,
)
from consensus_dynamics.experiment import (
    ExperimentError,
    INITIALIZATION_EXACT_CORRECT_SUPPORT,
    INFORMATION_VARIANT_BASELINE,
    INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
    PROMPT_VERSION_V10,
    StaySwitchResponsesClient,
    _parse_usage,
    protocol_for_variants,
    role_instructions,
    rules_for_instruction_variant,
    run_stay_switch_experiment,
)
from consensus_dynamics.experiment_config import ExperimentSpec
from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics.storage import temporary_sibling
from consensus_dynamics.validation import ValidationError, load_artifact, validate_artifact
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS
from scripts.experiments.pipelines import run_pnas_individual_v10_local as local_runner
from scripts.experiments.pipelines import run_pnas_individual_v10_luna as luna_runner


FAMILY = "gemma-luna-mixtures"
MODEL_KEY = "gemma4-31b"
GEMMA_MODEL = VLLM_MODEL_SPECS[MODEL_KEY].served_model
LUNA_MODEL = "gpt-6-luna"
DESIGN_ID = pnas_v10.HYBRID_DESIGN
MODEL_ASSIGNMENT_SCHEME = v2_hybrid_design.MODEL_ASSIGNMENT_SCHEME
SUPPORTS = pnas_v10.supports_for_design(DESIGN_ID)
SEEDS = pnas_v10.seeds_for_family(FAMILY)
LUNA_COUNTS = tuple(range(1, 9))
NUM_AGENTS = 10
NUM_ROUNDS = pnas_v10.NUM_ROUNDS
LOCAL_OUTPUT_CAP = VLLM_MODEL_SPECS[MODEL_KEY].max_output_tokens
LOCAL_THINKING_BUDGET = VLLM_MODEL_SPECS[MODEL_KEY].thinking_token_budget
LUNA_OUTPUT_CAP = MAX_OUTPUT_TOKENS
LUNA_REASONING_EFFORT = REASONING_EFFORT
MAX_PARALLEL_GAMES = 1
DEFAULT_TIMEOUT_SECONDS = 600
DEFAULT_DRAIN_SECONDS = 1800
DEFAULT_MANUAL_DEADLINE_SECONDS = 43_200
SCHEMA_VERSION = "pnas_individual_v10_hybrid_campaign_wrong_majority_v1"
ATTEMPT_SCHEMA = "pnas_individual_v10_hybrid_attempt_v1"
RECEIPT_SCHEMA = "pnas_individual_v10_hybrid_luna_receipt_v1"
SOURCE_PATHS = (
    "scripts/experiments/pipelines/pnas_v9_policy.py",
    "consensus_dynamics/core.py",
    "consensus_dynamics/experiment.py",
    "consensus_dynamics/experiment_config.py",
    "consensus_dynamics/gemma_luna_online_mixture.py",
    "consensus_dynamics/pnas_individual_v10.py",
    "consensus_dynamics/pnas_individual_v10_contract.json",
    "consensus_dynamics/pnas_v10_appendix_population_contract.json",
    "consensus_dynamics/validation.py",
    "consensus_dynamics/vllm.py",
    "consensus_dynamics/vllm_model_registry.py",
    "scripts/experiments/pipelines/run_pnas_individual_v10_local.py",
    "scripts/experiments/pipelines/run_pnas_individual_v10_luna.py",
    "scripts/experiments/pipelines/run_pnas_individual_v10_hybrid.py",
)


@dataclass(frozen=True)
class HybridTask:
    n_luna: int
    support: int
    replicate: int
    seed: int

    @property
    def n_gemma(self) -> int:
        return NUM_AGENTS - 1 - self.n_luna

    @property
    def task_id(self) -> str:
        return (
            f"individual/luna-{self.n_luna:02d}/support-{self.support:02d}/"
            f"rep-{self.replicate:02d}/seed-{self.seed}"
        )


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def atomic_json(path: Path, value: Any, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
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
        temporary.unlink(missing_ok=True)


def _source_hashes() -> dict[str, str]:
    result = {}
    for relative in SOURCE_PATHS:
        path = REPOSITORY_ROOT / relative
        result[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _group_indices(task: HybridTask) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """Use the frozen V2 assignment namespace with the full V10 ten-seed grid."""
    if task.n_luna not in LUNA_COUNTS or task.seed not in SEEDS:
        raise ValueError("hybrid assignment is outside the registered V10 schedule")
    from consensus_dynamics.experiment import build_design

    source = build_design(task.seed).source_index
    uninformed = [index for index in range(NUM_AGENTS) if index != source]
    random.Random(f"{MODEL_ASSIGNMENT_SCHEME}:{task.seed}").shuffle(uninformed)
    luna = tuple(sorted(uninformed[:task.n_luna]))
    gemma = tuple(sorted(uninformed[task.n_luna:]))
    return source, gemma, luna


def build_tasks(shard_index: int = 0, shard_count: int = 1) -> tuple[HybridTask, ...]:
    if type(shard_count) is not int or shard_count < 1:
        raise ValueError("shard count must be a positive integer")
    if type(shard_index) is not int or not 0 <= shard_index < shard_count:
        raise ValueError("shard index must select a shard in the registered count")
    pnas_v10.check_prompt_contract()
    pnas_v10.check_appendix_population_contract()
    all_tasks = tuple(
        HybridTask(n_luna, support, replicate, seed)
        for n_luna in LUNA_COUNTS
        for support in SUPPORTS
        for replicate, seed in enumerate(SEEDS, 1)
    )
    tasks = tuple(task for ordinal, task in enumerate(all_tasks)
                  if ordinal % shard_count == shard_index)
    if not tasks:
        raise ValueError("selected shard has no V10 hybrid tasks")
    return tasks


def selected_tasks(args):
    tasks = build_tasks(args.shard_index, args.shard_count)
    path = getattr(args, "task_ids_file", None)
    if path is None:
        return tasks
    raise ValueError("the initial V10 mixture campaign requires its complete registered shard")


def task_identity(task: HybridTask, campaign_tag: str, per_game_cap: float) -> dict[str, Any]:
    source, gemma, luna = _group_indices(task)
    return {
        "campaign_family": pnas_v10.CAMPAIGN_FAMILY,
        "campaign_design": DESIGN_ID,
        "family": FAMILY,
        "campaign_tag": campaign_tag,
        "objective": "individual",
        "model_key": MODEL_KEY,
        "gemma_model": GEMMA_MODEL,
        "luna_model": LUNA_MODEL,
        "n_agents": NUM_AGENTS,
        "source_index": source,
        "gemma_agent_indices": list(gemma),
        "luna_agent_indices": list(luna),
        "n_luna": task.n_luna,
        "initialization": INITIALIZATION_EXACT_CORRECT_SUPPORT,
        "initial_correct_support": task.support,
        "replicate": task.replicate,
        "seed": task.seed,
        "num_rounds": NUM_ROUNDS,
        "post_consensus_rounds": None,
        "prompt_version": PROMPT_VERSION_V10,
        "protocol_id": pnas_v10.protocol_id(family=DESIGN_ID),
        "max_cost_per_game_usd": per_game_cap,
        "agent_output_token_caps": {
            "gemma4-31b": LOCAL_OUTPUT_CAP,
            LUNA_MODEL: LUNA_OUTPUT_CAP,
        },
        "reasoning": {
            "gemma_thinking_token_budget": LOCAL_THINKING_BUDGET,
            "luna_effort": LUNA_REASONING_EFFORT,
            "luna_max_output_tokens": LUNA_OUTPUT_CAP,
        },
    }


def task_paths(campaign_root: Path, task: HybridTask) -> tuple[Path, Path, Path]:
    safe = task.task_id.replace("/", "-")
    game_dir = campaign_root / "games" / safe
    return (
        game_dir / "game.json",
        game_dir / "attempt.json",
        game_dir,
    )


def campaign_definition(args: argparse.Namespace) -> dict[str, Any]:
    tasks = selected_tasks(args)
    pnas_v10.validate_tag(args.campaign_tag)
    if args.model != MODEL_KEY:
        raise ValueError("V10 hybrid composition is registered only for --model gemma4-31b")
    if args.max_cost_per_game_usd != .25:
        raise ValueError("V10 hybrid per-game API ceiling is frozen at $0.25")
    if not (math.isfinite(args.max_cost_usd) and args.max_cost_usd > 0
            and math.isfinite(args.max_cost_per_game_usd)
            and args.max_cost_per_game_usd > 0):
        raise ValueError("supply positive finite campaign and per-game API cost ceilings")
    from .pnas_v9_policy import hybrid_reservation
    reserved, budget_profile = hybrid_reservation(len(tasks), args.max_cost_per_game_usd, args.max_cost_usd)
    if budget_profile is not None or args.max_cost_usd != reserved:
        raise ValueError("the V10 supported shard cap must equal its exact per-game reservation")
    protocol = pnas_v10.protocol_id(family=DESIGN_ID)
    rules = rules_for_instruction_variant(
        INSTRUCTION_VARIANT_INDIVIDUAL_GOAL, prompt_version=PROMPT_VERSION_V10,
    )
    fingerprints = {
        "rules": pnas_v10.fingerprint(rules),
        "source_instruction": pnas_v10.fingerprint(role_instructions(
            True, information_variant=INFORMATION_VARIANT_BASELINE,
            instruction_variant=INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
            prompt_version=PROMPT_VERSION_V10, protocol_variant=DESIGN_ID,
        )),
        "uninformed_instruction": pnas_v10.fingerprint(role_instructions(
            False, information_variant=INFORMATION_VARIANT_BASELINE,
            instruction_variant=INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
            prompt_version=PROMPT_VERSION_V10, protocol_variant=DESIGN_ID,
        )),
    }
    selected = [task_identity(task, args.campaign_tag, args.max_cost_per_game_usd)
                for task in tasks]
    serving = asdict(v2_hybrid_design.serving_config())
    model_path = local_runner._default_model_path(MODEL_KEY)
    model_revision, checkpoint_hashes = local_runner._validate_snapshot(model_path)
    luna_prices = LUNA_EXTENSION_MODEL_PRICING[LUNA_MODEL]
    definition = {
        "schema_version": SCHEMA_VERSION,
        "campaign_family": pnas_v10.CAMPAIGN_FAMILY,
        "campaign_design": DESIGN_ID,
        "family": FAMILY,
        "campaign_tag": args.campaign_tag,
        "model": args.model,
        "output_root": str(campaign_root(args).resolve()),
        "checkpoint": {
            "model_path": str(model_path.resolve()),
            "revision": model_revision,
            "metadata_sha256": checkpoint_hashes,
        },
        "objective": "individual",
        "prompt_version": PROMPT_VERSION_V10,
        "protocol_id": protocol,
        "protocol": protocol_for_variants(
            INFORMATION_VARIANT_BASELINE,
            INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
            prompt_version=PROMPT_VERSION_V10,
            protocol_variant=DESIGN_ID,
            population_size=NUM_AGENTS,
        ),
        "prompt_fingerprints": fingerprints,
        "population_size": NUM_AGENTS,
        "schedule": {
            "initialization": INITIALIZATION_EXACT_CORRECT_SUPPORT,
            "supports": list(SUPPORTS),
            "luna_counts": list(LUNA_COUNTS),
            "seeds": list(SEEDS),
            "replicates_per_support_composition": len(SEEDS),
            "num_rounds": NUM_ROUNDS,
            "post_consensus_rounds": None,
            "full_task_count": len(LUNA_COUNTS) * len(SUPPORTS) * len(SEEDS),
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
            "selected_task_count": len(tasks),
            "selected_task_sha256": sha256_json(selected),
            "model_assignment_scheme": MODEL_ASSIGNMENT_SCHEME,
            "source_policy": "Gemma source remains fixed and is excluded from the Luna assignment",
            "model_updates": "synchronous; one independent client per participant",
        },
        "tasks": selected,
        "serving": {
            "local_gemma": serving,
            "local_model_id": GEMMA_MODEL,
            "local_model_output_tokens": LOCAL_OUTPUT_CAP,
            "local_thinking_token_budget": LOCAL_THINKING_BUDGET,
            "local_reasoning_history": "preserve and replay native Gemma reasoning when returned",
            "luna_model_id": LUNA_MODEL,
            "luna_inference_backend": "OpenAI Responses API",
            "luna_reasoning_effort": LUNA_REASONING_EFFORT,
            "luna_reasoning_summary": "auto",
            "luna_max_output_tokens": LUNA_OUTPUT_CAP,
            "luna_timeout_seconds": DEFAULT_TIMEOUT_SECONDS,
            "luna_automatic_retries_per_call": 0,
            "luna_sampling": "api-default; temperature, top_p, and seed omitted",
            "luna_history": "one private previous_response_id chain per Luna participant per game",
            "parallel_games": MAX_PARALLEL_GAMES,
        },
        "pricing": {
            "profile": LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
            "as_of": LUNA_EXTENSION_PRICING_AS_OF,
            "currency": "USD",
            "unit": "per_million_tokens",
            "model": LUNA_MODEL,
            "rates": asdict(luna_prices),
            "source": f"https://developers.openai.com/api/docs/models/{LUNA_MODEL}",
        },
        "cost": {
            "scope": "independent API campaign cap; not linked to the homogeneous baseline ledger",
            "max_cost_usd_campaign": args.max_cost_usd,
            "max_cost_usd_per_game": args.max_cost_per_game_usd,
            "reserved_usd": reserved,
            "budget_profile": budget_profile,
            "admission_rule": "one serial game; require remaining known-plus-unknown headroom >= full per-game cap; stop after unknown usage",
            "known_and_unknown_usage_accounted_separately": True,
        },
        "deadline": {
            "drain_seconds_minimum": args.drain_seconds,
            "dynamic_drain_rule": "max(minimum, 1.5x longest completed game)",
        },
        "source_sha256": _source_hashes(),
    }
    definition["definition_sha256"] = sha256_json(definition)
    return definition


def campaign_root(args: argparse.Namespace) -> Path:
    root = args.output_root
    if args.shard_count > 1:
        root = root / f"shard-{args.shard_index:03d}-of-{args.shard_count:03d}"
    return root


def _receipt_path(game_dir: Path, agent: int) -> Path:
    return game_dir / f"luna-usage-agent-{agent:02d}.json"


def _usage_cost(usage: dict[str, Any]) -> float:
    required = ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens")
    values = [usage.get(name) for name in required]
    if not all(type(value) is int and value >= 0 for value in values):
        raise ValueError("V10 hybrid receipt has invalid token usage")
    if values[1] > values[0] or values[2] > values[0]:
        raise ValueError("V10 hybrid receipt has cache counts above input tokens")
    return Usage(*values).cost_usd_for(pricing_for_model(
        LUNA_MODEL, LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
    ))


def usage_accounting(
    game_dir: Path,
    task: HybridTask,
    definition: dict[str, Any],
) -> tuple[float, float, bool]:
    """Return known USD, unknown reservation, and completeness for Luna usage."""
    _, _, luna_agents = _group_indices(task)
    known = 0.0
    unknown_detected = False
    complete = True
    definition_hash = definition["definition_sha256"]
    game_cap = float(definition["cost"]["max_cost_usd_per_game"])
    for agent in luna_agents:
        path = _receipt_path(game_dir, agent)
        if not path.is_file():
            complete = False
            continue
        try:
            receipt = json.loads(path.read_text(encoding="utf-8"))
            requests = receipt.get("requests")
            if (
                receipt.get("schema_version") != RECEIPT_SCHEMA
                or receipt.get("task_id") != task.task_id
                or receipt.get("task_sha256") != _task_artifact_hash(task, definition)
                or receipt.get("definition_sha256") != definition_hash
                or receipt.get("campaign_tag") != definition["campaign_tag"]
                or receipt.get("agent") != agent
                or receipt.get("model") != LUNA_MODEL
                or type(requests) is not list
                or len(requests) > NUM_ROUNDS - 1
                or [row.get("request") for row in requests] != list(range(1, len(requests) + 1))
            ):
                raise ValueError("V10 hybrid Luna receipt identity or request sequence mismatch")
            for request in requests:
                if type(request) is not dict:
                    unknown_detected = True
                    complete = False
                    continue
                if request.get("status") != "received":
                    unknown_detected = True
                    complete = False
                    continue
                try:
                    amount = _usage_cost(request.get("usage", {}))
                    if not math.isclose(
                        amount, request.get("estimated_cost_usd"),
                        rel_tol=0, abs_tol=1e-12,
                    ):
                        raise ValueError("receipt price differs from registered current rates")
                except (TypeError, ValueError):
                    unknown_detected = True
                    complete = False
                    continue
                known += amount
        except (OSError, json.JSONDecodeError, TypeError, ValueError, AttributeError):
            unknown_detected = True
            complete = False
    unknown = max(0.0, game_cap - known) if unknown_detected else 0.0
    return known, unknown, complete


class V10HybridLunaClient(StaySwitchResponsesClient):
    """A per-agent Responses client that writes a request receipt before sending."""

    def __init__(
        self,
        api_key: str,
        *,
        task: HybridTask,
        agent: int,
        game_dir: Path,
        definition: dict[str, Any],
    ) -> None:
        super().__init__(
            api_key,
            model=LUNA_MODEL,
            timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
            max_retries=0,
            reasoning_summary="auto",
            max_output_tokens=LUNA_OUTPUT_CAP,
        )
        if LUNA_REASONING_EFFORT != REASONING_EFFORT:
            raise ValueError("V10 hybrid API client and Responses transport disagree on reasoning effort")
        # StaySwitchResponsesClient serializes the registered global effort
        # into every Responses request; retain it here for provenance checks.
        self.reasoning_effort = LUNA_REASONING_EFFORT
        self.task = task
        self.agent = agent
        self.game_dir = game_dir
        self.definition = definition
        self.path = _receipt_path(game_dir, agent)
        if self.path.exists():
            raise RuntimeError("V10 hybrid Luna receipt exists; this agent cannot be retried")
        self.receipt = {
            "schema_version": RECEIPT_SCHEMA,
            "campaign_tag": definition["campaign_tag"],
            "definition_sha256": definition["definition_sha256"],
            "task_id": task.task_id,
            "task_sha256": _task_artifact_hash(task, definition),
            "agent": agent,
            "model": LUNA_MODEL,
            "requests": [],
        }
        self.previous_response_id: str | None = None
        self.response_ids: set[str] = set()

    def _send_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.receipt["requests"]:
            previous = self.receipt["requests"][-1]
            if previous.get("status") != "received":
                raise RuntimeError("V10 hybrid Luna chain stopped after an unaccounted request")
        request = {
            "request": len(self.receipt["requests"]) + 1,
            "started_at": time.time(),
            "initial": payload.get("previous_response_id") is None,
            "previous_response_id_sha256": (
                hashlib.sha256(payload["previous_response_id"].encode("utf-8")).hexdigest()
                if payload.get("previous_response_id") else None
            ),
            "instructions_sha256": hashlib.sha256(
                str(payload.get("instructions", "")).encode("utf-8")
            ).hexdigest(),
            "input_sha256": sha256_json(payload.get("input", [])),
            "status": "started",
        }
        self.receipt["requests"].append(request)
        atomic_json(self.path, self.receipt)
        try:
            raw = super()._send_payload(payload)
            usage = _parse_usage(raw)
        except Exception as exc:
            request.update({
                "status": "unaccounted",
                "error_type": type(exc).__name__,
                "finished_at": time.time(),
            })
            atomic_json(self.path, self.receipt)
            raise
        amount = usage.cost_usd_for(pricing_for_model(
            LUNA_MODEL, LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
        ))
        request.update({
            "status": "received",
            "finished_at": time.time(),
            "usage": asdict(usage),
            "estimated_cost_usd": amount,
            "response_id_sha256": hashlib.sha256(
                str(raw.get("id", "")).encode("utf-8")
            ).hexdigest(),
        })
        atomic_json(self.path, self.receipt)
        return raw

    def create_action(
        self,
        *,
        instructions: str,
        prompt: str,
        previous_response_id: str | None,
        round_number: int | None = None,
    ):
        if previous_response_id != self.previous_response_id:
            raise RuntimeError("V10 hybrid Luna response chain crossed agent boundaries")
        if len(self.receipt["requests"]) >= NUM_ROUNDS - 1:
            raise RuntimeError("V10 hybrid Luna agent exceeded its fifteen-request schedule")
        response = super().create_action(
            instructions=instructions,
            prompt=prompt,
            previous_response_id=previous_response_id,
            round_number=round_number,
        )
        if response.response_id in self.response_ids:
            raise RuntimeError("V10 hybrid Luna returned a duplicate response ID")
        self.response_ids.add(response.response_id)
        self.previous_response_id = response.response_id
        return response


def _serving_metadata() -> dict[str, Any]:
    local = asdict(v2_hybrid_design.serving_config())
    spec = VLLM_MODEL_SPECS[MODEL_KEY]
    expected = {
        "profile_id": local_runner.SERIAL_SERVING_PROFILE,
        "parallel_games": 1,
        "mode": "compiled",
        "gpu_type": "h100",
        "gpu_count": spec.tensor_parallel_size,
        "tensor_parallel_size": spec.tensor_parallel_size,
        "dtype": "bfloat16",
        "prefix_cache_mode": "enabled",
        "capture_activations": False,
    }
    if any(local.get(key) != value for key, value in expected.items()):
        raise ValueError("registered serial Gemma serving profile differs from V10 hybrid requirements")
    return local


def _task_artifact_hash(task: HybridTask, definition: dict[str, Any]) -> str:
    row = next(item for item in definition["tasks"] if item["seed"] == task.seed
               and item["n_luna"] == task.n_luna and item["initial_correct_support"] == task.support
               and item["replicate"] == task.replicate)
    return sha256_json(row)


def validate_game(
    path: Path,
    task: HybridTask,
    definition: dict[str, Any],
    *,
    strict_receipts: bool = True,
) -> dict[str, Any]:
    result = load_artifact(path)
    validate_artifact(result, label=str(path))
    config = result.get("config", {})
    execution = config.get("execution_metadata", {})
    source, gemma_agents, luna_agents = _group_indices(task)
    expected_models = {
        str(index): LUNA_MODEL if index in luna_agents else GEMMA_MODEL
        for index in range(NUM_AGENTS)
    }
    expected_caps = {
        str(index): LUNA_OUTPUT_CAP if index in luna_agents else LOCAL_OUTPUT_CAP
        for index in range(NUM_AGENTS)
    }
    expected_summaries = {
        str(index): "auto" if index in luna_agents else None
        for index in range(NUM_AGENTS)
    }
    calls = (NUM_ROUNDS - 1) * (NUM_AGENTS - 1)
    expected_protocol = pnas_v10.protocol_id(family=DESIGN_ID)
    expected = {
        "model": GEMMA_MODEL,
        "num_agents": NUM_AGENTS,
        "num_rounds": NUM_ROUNDS,
        "post_consensus_rounds": None,
        "initialization": INITIALIZATION_EXACT_CORRECT_SUPPORT,
        "initial_correct_support": task.support,
        "information_variant": INFORMATION_VARIANT_BASELINE,
        "instruction_variant": INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
        "prompt_version": PROMPT_VERSION_V10,
        "prompt_condition": None,
        "protocol_variant": DESIGN_ID,
        "reasoning_effort": REASONING_EFFORT,
        "reasoning_summary": None,
        "max_output_tokens": LOCAL_OUTPUT_CAP,
        "max_cost_usd": definition["cost"]["max_cost_usd_per_game"],
        "pricing_profile": LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
        "agent_models": expected_models,
        "agent_max_output_tokens": expected_caps,
        "agent_reasoning_summaries": expected_summaries,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValidationError(f"{path}: config {key} differs from its frozen hybrid task")
    if result.get("protocol") != expected_protocol or result.get("seed") != task.seed:
        raise ValidationError(f"{path}: protocol or seed differs from the V10 hybrid identity")
    if result.get("source_index") != source:
        raise ValidationError(f"{path}: informed source index differs from the assignment schedule")
    if (
        type(result.get("rounds")) is not list
        or [row.get("round") for row in result["rounds"]] != list(range(NUM_ROUNDS))
        or result.get("summary", {}).get("total_calls") != calls
        or result.get("summary", {}).get("termination_reason") != "max_rounds"
    ):
        raise ValidationError(f"{path}: V10 hybrid game is missing full R0--R15 synchronous states")
    task_record = {
        "task_id": task.task_id,
        "n_luna": task.n_luna,
        "n_gemma": task.n_gemma,
        "support": task.support,
        "replicate": task.replicate,
        "seed": task.seed,
    }
    expected_execution = {
        "campaign_family": pnas_v10.CAMPAIGN_FAMILY,
        "campaign_design": DESIGN_ID,
        "family": FAMILY,
        "campaign_tag": definition["campaign_tag"],
        "task_id": task.task_id,
        "task_sha256": _task_artifact_hash(task, definition),
        "campaign_definition_sha256": definition["definition_sha256"],
        "model_revision": definition["checkpoint"]["revision"],
        "source_agent": source,
        "gemma_agent_indices": list(gemma_agents),
        "luna_agent_indices": list(luna_agents),
        "model_assignment_scheme": MODEL_ASSIGNMENT_SCHEME,
        "local_serving_profile": definition["serving"]["local_gemma"],
        "local_reasoning_history": definition["serving"]["local_reasoning_history"],
        "luna_serving_profile": {
            "model": LUNA_MODEL,
            "reasoning_effort": LUNA_REASONING_EFFORT,
            "reasoning_summary": "auto",
            "max_output_tokens": LUNA_OUTPUT_CAP,
            "automatic_retries_per_call": 0,
            "sampling": "api-default; temperature, top_p, and seed omitted",
            "pricing_profile": LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
        },
        "luna_previous_response_linkage": {
            "calls": (NUM_ROUNDS - 1) * len(luna_agents),
            "initial_calls": len(luna_agents),
            "linked_calls": (NUM_ROUNDS - 2) * len(luna_agents),
        },
    }
    if execution.get("hybrid_task") != task_record:
        raise ValidationError(f"{path}: execution task metadata mismatch")
    for key, value in expected_execution.items():
        if execution.get(key) != value:
            raise ValidationError(f"{path}: execution metadata {key} mismatch")
    for agent in luna_agents:
        receipt_path = _receipt_path(path.parent, agent)
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            if strict_receipts:
                raise ValidationError(f"{path}: missing or invalid Luna receipt for agent {agent}") from exc
            continue
        requests = receipt.get("requests")
        if (
            receipt.get("schema_version") != RECEIPT_SCHEMA
            or receipt.get("campaign_tag") != definition["campaign_tag"]
            or receipt.get("definition_sha256") != definition["definition_sha256"]
            or receipt.get("task_id") != task.task_id
            or receipt.get("task_sha256") != _task_artifact_hash(task, definition)
            or receipt.get("model") != LUNA_MODEL
            or receipt.get("agent") != agent
            or not isinstance(requests, list)
            or len(requests) != NUM_ROUNDS - 1
            or [row.get("request") for row in requests] != list(range(1, NUM_ROUNDS))
            or [row.get("initial") for row in requests] != [True] + [False] * (NUM_ROUNDS - 2)
            or any(row.get("status") != "received" for row in requests)
        ):
            raise ValidationError(f"{path}: Luna chain receipt is incomplete for agent {agent}")
        prior_response_hash = None
        for request in requests:
            if request.get("previous_response_id_sha256") != prior_response_hash:
                raise ValidationError(f"{path}: Luna chain receipt crossed agents for {agent}")
            prior_response_hash = request.get("response_id_sha256")
        saved_calls = {
            (round_row.get("round"), call.get("agent")): call
            for round_row in result["rounds"][1:]
            for call in round_row.get("calls", [])
            if call.get("agent") == agent
        }
        if len(saved_calls) != NUM_ROUNDS - 1:
            raise ValidationError(f"{path}: artifact lacks all Luna actions for agent {agent}")
        for round_number, request in enumerate(requests, 1):
            call = saved_calls.get((round_number, agent))
            if call is None or call.get("usage") != request.get("usage"):
                raise ValidationError(f"{path}: receipt usage differs from action for agent {agent}")
    known, unknown, accounted = usage_accounting(path.parent, task, definition)
    if strict_receipts and (not accounted or unknown):
        raise ValidationError(f"{path}: V10 hybrid API usage cannot be fully accounted")
    return result


def _write_attempt(
    task: HybridTask,
    definition: dict[str, Any],
    path: Path,
    job_id: str,
) -> None:
    atomic_json(path, {
        "schema_version": ATTEMPT_SCHEMA,
        "campaign_tag": definition["campaign_tag"],
        "definition_sha256": definition["definition_sha256"],
        "task_sha256": _task_artifact_hash(task, definition),
        "task_id": task.task_id,
        "job_id": job_id,
        "support": task.support,
        "n_luna": task.n_luna,
        "replicate": task.replicate,
        "seed": task.seed,
        "started_at": time.time(),
        "at_most_once": True,
    }, exclusive=True)


def play_game(
    args: argparse.Namespace,
    task: HybridTask,
    game_path: Path,
    attempt_path: Path,
    game_dir: Path,
    definition: dict[str, Any],
    api_key: str,
) -> dict[str, Any]:
    _write_attempt(task, definition, attempt_path, args.job_id)
    source, gemma_agents, luna_agents = _group_indices(task)
    clients: dict[int, Any] = {}
    for agent in range(NUM_AGENTS):
        if agent in luna_agents:
            clients[agent] = V10HybridLunaClient(
                api_key,
                task=task,
                agent=agent,
                game_dir=game_dir,
                definition=definition,
            )
        else:
            clients[agent] = local_runner.build_client(
                MODEL_KEY, args.base_url, task.seed, agent,
            )
    agent_models = {
        agent: LUNA_MODEL if agent in luna_agents else GEMMA_MODEL
        for agent in range(NUM_AGENTS)
    }
    agent_caps = {
        agent: LUNA_OUTPUT_CAP if agent in luna_agents else LOCAL_OUTPUT_CAP
        for agent in range(NUM_AGENTS)
    }
    agent_summaries = {
        agent: "auto" if agent in luna_agents else None
        for agent in range(NUM_AGENTS)
    }
    execution_metadata = {
        "campaign_family": pnas_v10.CAMPAIGN_FAMILY,
        "campaign_design": DESIGN_ID,
        "family": FAMILY,
        "campaign_tag": definition["campaign_tag"],
        "task_id": task.task_id,
        "task_sha256": _task_artifact_hash(task, definition),
        "campaign_definition_sha256": definition["definition_sha256"],
        "model_revision": definition["checkpoint"]["revision"],
        "hybrid_task": {
            "task_id": task.task_id,
            "n_luna": task.n_luna,
            "n_gemma": task.n_gemma,
            "support": task.support,
            "replicate": task.replicate,
            "seed": task.seed,
        },
        "source_agent": source,
        "gemma_agent_indices": list(gemma_agents),
        "luna_agent_indices": list(luna_agents),
        "model_assignment_scheme": MODEL_ASSIGNMENT_SCHEME,
        "local_serving_profile": definition["serving"]["local_gemma"],
        "local_reasoning_history": definition["serving"]["local_reasoning_history"],
        "luna_serving_profile": {
            "model": LUNA_MODEL,
            "reasoning_effort": LUNA_REASONING_EFFORT,
            "reasoning_summary": "auto",
            "max_output_tokens": LUNA_OUTPUT_CAP,
            "automatic_retries_per_call": 0,
            "sampling": "api-default; temperature, top_p, and seed omitted",
            "pricing_profile": LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
        },
        "luna_previous_response_linkage": {
            "calls": (NUM_ROUNDS - 1) * len(luna_agents),
            "initial_calls": len(luna_agents),
            "linked_calls": (NUM_ROUNDS - 2) * len(luna_agents),
        },
    }
    spec = ExperimentSpec(
        model=GEMMA_MODEL,
        objective="individual",
        protocol=pnas_v10.protocol_id(family=DESIGN_ID),
        prompt_version=PROMPT_VERSION_V10,
        initialization=INITIALIZATION_EXACT_CORRECT_SUPPORT,
        initial_conditions=SUPPORTS,
        seeds=SEEDS,
        treatment=DESIGN_ID,
        sampling_mode="model_recommended",
        campaign_id=f"{DESIGN_ID}-{definition['campaign_tag']}",
        provenance=(
            ("hybrid_family", FAMILY),
            ("model_assignment_scheme", MODEL_ASSIGNMENT_SCHEME),
            ("n_luna", task.n_luna),
        ),
    )
    # The primary V10 local client selects registered Gemma sampling, thinking,
    # history replay, and zero retries; API agents have their own private chain.
    result = run_stay_switch_experiment(
        clients[0],
        seed=task.seed,
        output_path=game_path,
        model=GEMMA_MODEL,
        max_cost_usd=args.max_cost_per_game_usd,
        num_rounds=NUM_ROUNDS,
        reasoning_summary=None,
        post_consensus_rounds=None,
        initialization=INITIALIZATION_EXACT_CORRECT_SUPPORT,
        initial_correct_support=task.support,
        information_variant=INFORMATION_VARIANT_BASELINE,
        instruction_variant=INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
        prompt_version=PROMPT_VERSION_V10,
        protocol_variant=DESIGN_ID,
        population_size=NUM_AGENTS,
        agent_clients=clients,
        agent_models=agent_models,
        agent_max_output_tokens=agent_caps,
        agent_reasoning_summaries=agent_summaries,
        max_output_tokens=LOCAL_OUTPUT_CAP,
        pricing_profile=LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
        execution_metadata={
            **execution_metadata,
            "experiment_spec": asdict(spec),
        },
    )
    # Some engine versions write the output themselves; atomically rewrite the
    # final JSON only after the request receipts and task-level validation pass.
    if not game_path.is_file():
        atomic_json(game_path, result)
    artifact = validate_game(game_path, task, definition)
    return artifact


def _api_available(api_key: str) -> tuple[bool, str]:
    request = urllib.request.Request(
        "https://api.openai.com/v1/models",
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "amos-pnas-v10-hybrid/1.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=20.0) as response:
            return response.status == 200, f"HTTP {response.status}"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, type(exc).__name__


def _campaign_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    stream = (root / ".campaign.lock").open("a+")
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        raise RuntimeError("another V10 hybrid process holds this campaign output root")
    return stream


def preflight(args: argparse.Namespace, definition: dict[str, Any]) -> str:
    root = campaign_root(args)
    manifest_path = root / "campaign.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved.get("definition_sha256") != definition["definition_sha256"]:
            raise ValueError("existing V10 hybrid output root has a different frozen definition")
        state = "resume_same_definition"
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError("V10 hybrid output root is not empty and has no campaign manifest")
        state = "new_campaign"
    expected_paths = {
        str(path.resolve())
        for task in selected_tasks(args)
        for path in task_paths(root, task)[:2]
    }
    for path in root.glob("games/**/game.json"):
        if str(path.resolve()) not in expected_paths:
            raise ValueError("unexpected game artifact under this frozen V10 hybrid root")
    for task in selected_tasks(args):
        game_path, attempt_path, game_dir = task_paths(root, task)
        if attempt_path.exists():
            journal = json.loads(attempt_path.read_text(encoding="utf-8"))
            if (
                journal.get("schema_version") != ATTEMPT_SCHEMA
                or journal.get("campaign_tag") != args.campaign_tag
                or journal.get("definition_sha256") != definition["definition_sha256"]
                or journal.get("task_sha256") != _task_artifact_hash(task, definition)
                or journal.get("at_most_once") is not True
            ):
                raise ValueError(f"hybrid attempt journal differs from frozen task: {attempt_path}")
        elif game_path.exists() or any(game_dir.glob("luna-usage-agent-*.json")):
            raise ValueError("hybrid game or Luna receipt exists without its at-most-once journal")
    return state


def _manifest_template(definition: dict[str, Any]) -> dict[str, Any]:
    return {
        **definition,
        "started_at": None,
        "finished_at": None,
        "job_ids": [],
        "outcomes": [
            {"task_sha256": sha256_json(task), **task, "status": "pending"}
            for task in definition["tasks"]
        ],
        "known_api_cost_usd": 0.0,
        "unknown_usage_reserve_usd": 0.0,
        "estimated_api_cost_usd": 0.0,
        "cost_accounting_complete": True,
        "campaign_status": "planned",
    }


def _update_manifest_cost(manifest: dict[str, Any]) -> None:
    manifest["known_api_cost_usd"] = sum(
        float(row.get("known_api_cost_usd", 0.0)) for row in manifest["outcomes"]
    )
    manifest["unknown_usage_reserve_usd"] = sum(
        float(row.get("unknown_usage_reserve_usd", 0.0)) for row in manifest["outcomes"]
    )
    manifest["estimated_api_cost_usd"] = (
        manifest["known_api_cost_usd"] + manifest["unknown_usage_reserve_usd"]
    )
    manifest["cost_accounting_complete"] = all(
        row.get("cost_accounting_complete", True) for row in manifest["outcomes"]
    )
    manifest["failures"] = sum(row.get("status") in ("failed", "uncertain") for row in manifest["outcomes"])
    manifest["unattempted"] = sum(row.get("status") in ("pending", "unattempted") for row in manifest["outcomes"])


def _reconcile_task(
    task: HybridTask,
    definition: dict[str, Any],
    root: Path,
) -> dict[str, Any] | None:
    game_path, attempt_path, game_dir = task_paths(root, task)
    if game_path.exists():
        try:
            artifact = validate_game(game_path, task, definition)
            known, unknown, complete = usage_accounting(game_dir, task, definition)
            return {
                "status": "complete", "output": str(game_path.resolve()),
                "artifact_sha256": hashlib.sha256(game_path.read_bytes()).hexdigest(),
                "known_api_cost_usd": known, "unknown_usage_reserve_usd": unknown,
                "estimated_api_cost_usd": known + unknown,
                "cost_accounting_complete": complete,
                "summary": artifact.get("summary"),
                "skipped_existing_valid_artifact": True,
            }
        except Exception as exc:
            known, unknown, complete = usage_accounting(game_dir, task, definition)
            return {
                "status": "failed", "error_type": type(exc).__name__,
                "error": str(exc), "known_api_cost_usd": known,
                "unknown_usage_reserve_usd": unknown,
                "estimated_api_cost_usd": known + unknown,
                "cost_accounting_complete": complete,
            }
    if attempt_path.exists():
        known, unknown, complete = usage_accounting(game_dir, task, definition)
        return {
            "status": "uncertain" if not complete else "failed",
            "error": "attempt journal exists without a valid completed artifact; never resend",
            "known_api_cost_usd": known, "unknown_usage_reserve_usd": unknown,
            "estimated_api_cost_usd": known + unknown,
            "cost_accounting_complete": complete,
        }
    return None


def run_campaign(
    args: argparse.Namespace,
    definition: dict[str, Any],
    *,
    api_key: str,
    deadline_seconds: float,
    health_api=_api_available,
    health_local=None,
    play=play_game,
    now=time.time,
) -> int:
    root = campaign_root(args)
    manifest_path = root / "campaign.json"
    lock = _campaign_lock(root)
    health_local = health_local or local_runner.shared_runner().check_vllm_server_health
    try:
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("definition_sha256") != definition["definition_sha256"]:
                raise ValueError("campaign manifest differs from its frozen definition")
        else:
            manifest = _manifest_template(definition)
        if args.job_id not in manifest["job_ids"]:
            manifest["job_ids"].append(args.job_id)
        manifest["started_at"] = manifest.get("started_at") or time.time()
        manifest["finished_at"] = None
        manifest["campaign_status"] = "running"
        outcome_index = {row["task_sha256"]: row for row in manifest["outcomes"]}
        tasks = selected_tasks(args)

        for task in tasks:
            task_hash = _task_artifact_hash(task, definition)
            current = outcome_index[task_hash]
            reconciled = _reconcile_task(task, definition, root)
            if reconciled is not None:
                current.update(reconciled)
            elif current.get("status") in ("failed", "uncertain", "complete"):
                # Only unattempted cells can be continued. Task journals are
                # the authority; status never grants permission to resend.
                current.update({
                    "status": "unattempted",
                    "reason": "cell has no request or task journal and remains eligible",
                    "known_api_cost_usd": 0.0,
                    "unknown_usage_reserve_usd": 0.0,
                    "estimated_api_cost_usd": 0.0,
                    "cost_accounting_complete": True,
                })
        _update_manifest_cost(manifest)
        atomic_json(manifest_path, manifest)

        deadline = deadline_seconds
        slurm_end = os.environ.get("SLURM_JOB_END_TIME")
        if slurm_end:
            try:
                deadline = min(deadline, float(slurm_end) - now())
            except ValueError:
                pass
        deadline_at = now() + max(0.0, deadline)
        longest_game = float(manifest.get("longest_game_seconds", 0.0))
        stop_new = False
        for ordinal, task in enumerate(tasks):
            task_hash = _task_artifact_hash(task, definition)
            outcome = outcome_index[task_hash]
            if outcome.get("status") == "complete":
                continue
            if outcome.get("status") in ("failed", "uncertain"):
                if (
                    outcome.get("unknown_usage_reserve_usd", 0.0)
                    or outcome.get("cost_accounting_complete") is not True
                ):
                    stop_new = True
                else:
                    local_ok, local_detail = health_local(args.base_url)
                    api_ok, api_detail = health_api(api_key)
                    outcome.update({
                        "local_server_healthy": local_ok,
                        "local_server_health_detail": local_detail,
                        "api_healthy": api_ok,
                        "api_health_detail": api_detail,
                    })
                    if not local_ok or not api_ok:
                        stop_new = True
                continue
            game_path, attempt_path, game_dir = task_paths(root, task)
            if attempt_path.exists():
                outcome.update({"status": "failed", "reason": "existing at-most-once journal"})
                continue
            _update_manifest_cost(manifest)
            remaining_cap = (
                float(definition["cost"]["max_cost_usd_campaign"])
                - float(manifest["estimated_api_cost_usd"])
            )
            if stop_new or remaining_cap + 1e-12 < float(definition["cost"]["max_cost_usd_per_game"]):
                outcome.update({"status": "unattempted", "reason": "campaign budget or API state stopped admission"})
                stop_new = True
                continue
            drain = max(args.drain_seconds, math.ceil(1.5 * longest_game))
            if deadline_at - now() <= drain:
                outcome.update({"status": "unattempted", "reason": "deadline drain reserve"})
                stop_new = True
                continue
            started = now()
            try:
                play(args, task, game_path, attempt_path, game_dir, definition, api_key)
                known, unknown, complete = usage_accounting(game_dir, task, definition)
                if not complete or unknown:
                    raise RuntimeError("V10 hybrid Luna usage is unknown; stop admissions")
                outcome.update({
                    "status": "complete",
                    "output": str(game_path.resolve()),
                    "artifact_sha256": hashlib.sha256(game_path.read_bytes()).hexdigest(),
                    "known_api_cost_usd": known,
                    "unknown_usage_reserve_usd": 0.0,
                    "estimated_api_cost_usd": known,
                    "cost_accounting_complete": True,
                    "summary": load_artifact(game_path).get("summary"),
                })
            except Exception as exc:
                known, unknown, complete = usage_accounting(game_dir, task, definition)
                outcome.update({
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "known_api_cost_usd": known,
                    "unknown_usage_reserve_usd": unknown,
                    "estimated_api_cost_usd": known + unknown,
                    "cost_accounting_complete": complete,
                })
                if not complete or unknown:
                    stop_new = True
                    outcome["stop_reason"] = "unknown Luna usage; no later games admitted"
                elif isinstance(exc, ExperimentError):
                    local_ok, local_detail = health_local(args.base_url)
                    api_ok, api_detail = health_api(api_key)
                    outcome.update({
                        "local_server_healthy": local_ok,
                        "local_server_health_detail": local_detail,
                        "api_healthy": api_ok,
                        "api_health_detail": api_detail,
                    })
                    if not local_ok or not api_ok:
                        stop_new = True
                else:
                    stop_new = True
            elapsed = max(0.0, now() - started)
            longest_game = max(longest_game, elapsed)
            manifest["longest_game_seconds"] = longest_game
            outcome.update({"elapsed_seconds": elapsed, "finished_at": time.time()})
            _update_manifest_cost(manifest)
            atomic_json(manifest_path, manifest)
            if stop_new:
                for future in tasks[ordinal + 1:]:
                    row = outcome_index[_task_artifact_hash(future, definition)]
                    if row.get("status") in ("pending", "unattempted"):
                        row.update({"status": "unattempted", "reason": "admission stopped after failure or outage"})
                break

        for task in tasks:
            row = outcome_index[_task_artifact_hash(task, definition)]
            if row.get("status") == "pending":
                row.update({"status": "unattempted", "reason": "not admitted in this job"})
        _update_manifest_cost(manifest)
        manifest["finished_at"] = time.time()
        manifest["campaign_status"] = (
            "complete" if all(row.get("status") == "complete" for row in manifest["outcomes"])
            else "incomplete"
        )
        atomic_json(manifest_path, manifest)
        print(
            f"campaign_status={manifest['campaign_status']} "
            f"complete={sum(row.get('status') == 'complete' for row in manifest['outcomes'])}/"
            f"{len(manifest['outcomes'])} failures={manifest['failures']} "
            f"unattempted={manifest['unattempted']} "
            f"known_api_cost=${manifest['known_api_cost_usd']:.4f} "
            f"unknown_reserve=${manifest['unknown_usage_reserve_usd']:.4f}",
            flush=True,
        )
        return 0 if manifest["campaign_status"] == "complete" else 1
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-ids-file", type=Path)
    parser.add_argument("--family", choices=(FAMILY,), required=True)
    parser.add_argument("--model", choices=(MODEL_KEY,), required=True)
    parser.add_argument("--campaign-tag", required=True)
    parser.add_argument("--output-root", type=Path, required=True,
                        help="frozen campaign/model artifact directory")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "manual"))
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--max-cost-usd", type=float, required=True,
                        help="explicit API spend ceiling for this selected shard")
    parser.add_argument("--max-cost-per-game-usd", type=float, required=True,
                        help="explicit API spend reservation for each selected game")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", dest="run", action="store_false",
                      help="validate without credentials, writes, or network; default")
    mode.add_argument("--run", dest="run", action="store_true",
                      help="execute the selected games after credential validation")
    parser.set_defaults(run=False)
    parser.add_argument("--deadline-seconds", type=float,
                        help="explicit admission deadline; default uses remaining Slurm allocation, or 12 hours outside Slurm")
    parser.add_argument("--drain-seconds", type=int, default=DEFAULT_DRAIN_SECONDS)
    return parser


def runtime_deadline_seconds(explicit: float | None, *, slurm_end_time: str | None,
                             now: float) -> float:
    """Use measured allocation limits without silently imposing a 12h ceiling."""
    if explicit is not None and (not math.isfinite(explicit) or explicit <= 0):
        raise ValueError("explicit deadline must be positive and finite")
    deadline = explicit if explicit is not None else DEFAULT_MANUAL_DEADLINE_SECONDS
    if slurm_end_time:
        remaining = float(slurm_end_time) - now
        if not math.isfinite(remaining):
            raise ValueError("Slurm end time must be finite")
        deadline = remaining if explicit is None else min(deadline, remaining)
    return max(0.0, deadline)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.family != FAMILY:
            raise ValueError("only gemma-luna-mixtures is registered for the V10 hybrid runner")
        if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
            raise ValueError("invalid shard index/count")
        if (args.drain_seconds < DEFAULT_DRAIN_SECONDS
                or args.deadline_seconds is not None and (
                    not math.isfinite(args.deadline_seconds)
                    or args.deadline_seconds <= args.drain_seconds)):
            raise ValueError("deadline must exceed the 1800-second minimum drain reserve")
        definition = campaign_definition(args)
        state = preflight(args, definition)
    except (OSError, ValueError, KeyError, json.JSONDecodeError, ValidationError) as exc:
        raise SystemExit(f"V10 hybrid preflight failed: {exc}") from exc
    selected = definition["tasks"]
    print(
        f"family={FAMILY} design={DESIGN_ID} model={MODEL_KEY} objective=individual "
        f"prompt=v10 protocol_id={definition['protocol_id']} games={len(selected)} "
        f"supports={SUPPORTS} luna_counts={LUNA_COUNTS} seeds={len(SEEDS)} "
        f"shard={args.shard_index}/{args.shard_count} parallel_games=1"
    )
    print(
        f"selected_tasks_sha256={definition['schedule']['selected_task_sha256']} "
        f"definition_sha256={definition['definition_sha256']} state={state}"
    )
    print(
        f"campaign_api_cap=${args.max_cost_usd:.2f} "
        f"reserved=${definition['cost']['reserved_usd']:.2f} "
        f"per_game_api_cap=${args.max_cost_per_game_usd:.2f} "
        f"luna_pricing={LUNA_EXTENSION_CURRENT_PRICING_PROFILE} "
        f"gemma_output_cap={LOCAL_OUTPUT_CAP} gemma_thinking_budget={LOCAL_THINKING_BUDGET} "
        f"luna_output_cap={LUNA_OUTPUT_CAP} luna_reasoning={LUNA_REASONING_EFFORT}"
    )
    print(f"campaign_root={campaign_root(args)}")
    if not args.run:
        print("preflight=True; credentials not inspected, no files written, no network calls")
        return 0
    if (args.job_id != os.environ.get("SLURM_JOB_ID") or not args.job_id.isdecimal()
            or os.environ.get("AMOS_SERVING_PROFILE") != local_runner.SERIAL_SERVING_PROFILE
            or os.environ.get("MAX_PARALLEL_GAMES") != "1"
            or os.environ.get("MAX_NUM_SEQS") != "10"
            or os.environ.get("AMOS_VLLM_EXECUTION_MODE") != "compiled"):
        raise SystemExit("V10 live mixtures require the registered serial Slurm serving profile")
    from .pnas_v9_policy import require_reservation
    require_reservation(os.environ.get("AMOS_PNAS_V10_WAVE_LEDGER"),campaign_root=campaign_root(args),bucket="hybrid",games=len(selected),logical_campaign=f"{FAMILY}/{MODEL_KEY}/baseline",campaign_cap=args.max_cost_usd,budget_profile=definition["cost"].get("budget_profile"))
    if state != "new_campaign":
        raise SystemExit("initial V10 mixture shards require a fresh campaign root")

    deadline = runtime_deadline_seconds(args.deadline_seconds,
        slurm_end_time=os.environ.get("SLURM_JOB_END_TIME"), now=time.time())
    if deadline <= args.drain_seconds:
        raise SystemExit("V10 hybrid allocation has no admission time beyond its drain reserve")
    credentials_root = enclosing_checkout_with_env(REPOSITORY_ROOT)
    env_path = credentials_root / ".env"
    os.environ.pop("OPENAI_API_KEY", None)
    secure_ignored_env_file(env_path, credentials_root)
    load_env_file(env_path)
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is missing from the protected primary-checkout .env")
    api_ok, detail = _api_available(api_key)
    if not api_ok:
        raise SystemExit(f"OpenAI API is unavailable before V10 hybrid execution: {detail}")
    return run_campaign(
        args, definition, api_key=api_key, deadline_seconds=deadline,
    )


if __name__ == "__main__":
    raise SystemExit(main())
