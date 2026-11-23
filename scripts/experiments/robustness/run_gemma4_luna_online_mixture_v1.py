"""Run the frozen serial live Gemma4-31B / GPT-6 Luna campaign."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from consensus_dynamics import gemma_luna_online_mixture as design
from consensus_dynamics import gemma_luna_online_mixture_remaining_seeds as remaining_seeds
from consensus_dynamics.core import (
    LUNA_EXTENSION_CURRENT_PRICING_PROFILE, Usage, load_env_file, pricing_for_model,
)
from consensus_dynamics.credentials import secure_ignored_env_file
from consensus_dynamics.experiment import (
    ExperimentError, INITIALIZATION_EXACT_CORRECT_SUPPORT, StaySwitchResponsesClient,
    _parse_usage, role_instructions, run_stay_switch_experiment,
)
from consensus_dynamics.experiment_config import ExperimentSpec
from consensus_dynamics.open_weight_sampling import resolve_sampling
from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics.validation import ValidationError, load_artifact, validate_artifact
from consensus_dynamics.vllm import VLLMStaySwitchClient
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS
from scripts.experiments.robustness import run_gemma4_online_disclosed_mixture_v1 as base

atomic_json = base.atomic_json
fingerprint = base.fingerprint
objective_selection = base.objective_selection
shared_runner = base.shared_runner
utc_now = base.utc_now


ORIGINAL_DESIGN = design


def registered_design(identifier):
    for candidate in (ORIGINAL_DESIGN, remaining_seeds):
        if identifier == candidate.CAMPAIGN_DESIGN:
            return candidate
    raise ValueError(f"unregistered Gemma/Luna design: {identifier}")


class CampaignError(RuntimeError):
    """A campaign-level mismatch that must stop further requests."""


def parser_hook(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--objectives", choices=("individual", "collective", "both"), default="individual")
    parser.add_argument("--campaign-tag", default=design.DEFAULT_TAG)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--check-live-access", action="store_true")
    parser.add_argument("--max-cost-usd", type=float)
    parser.add_argument("--max-cost-per-game-usd", type=float)
    parser.add_argument("--job-deadline-unix", type=float)
    parser.add_argument("--deadline-reserve-seconds", type=float, default=1800.0)


def submission_arguments(*, campaign_tag: str, objectives: str, model_path: Path,
                         output_dir: Path, resume: bool, job_id: str = "manual",
                         max_cost_usd: float | None = None,
                         max_cost_per_game_usd: float | None = None,
                         campaign_design: str = ORIGINAL_DESIGN.CAMPAIGN_DESIGN) -> list[str]:
    design = registered_design(campaign_design)
    args = base.submission_arguments(
        campaign_tag=campaign_tag, objectives=objectives, shard_index=0,
        model_path=model_path, output_dir=output_dir, resume=resume, job_id=job_id,
    )
    for key, value in {
        "--campaign-design": design.CAMPAIGN_DESIGN,
        "--campaign-id": f"{design.CAMPAIGN_DESIGN}-{campaign_tag}",
        "--shard-count": "1",
    }.items():
        args[args.index(key) + 1] = value
    for key, value in (("--max-cost-usd", max_cost_usd),
                       ("--max-cost-per-game-usd", max_cost_per_game_usd)):
        if value is not None:
            args.extend((key, str(value)))
    return args


def validate_settings(args: argparse.Namespace) -> None:
    design = registered_design(args.campaign_design)
    # Reuse the exact registry-derived Gemma serving constraints, retaining the
    # legacy campaign's two-shard contract rather than relaxing its validator.
    reference = copy.copy(args)
    reference.campaign_design = base.design.CAMPAIGN_DESIGN
    reference.campaign_id = f"{reference.campaign_design}-{args.campaign_tag}"
    reference.shard_count = 2
    base.validate_settings(reference)
    if (args.campaign_design != design.CAMPAIGN_DESIGN
            or args.campaign_id != f"{design.CAMPAIGN_DESIGN}-{args.campaign_tag}"
            or args.shard_count != 1 or args.shard_index != 0):
        raise ValueError("Gemma/Luna requires its registered single-partition campaign")
    caps = (args.max_cost_usd, args.max_cost_per_game_usd)
    if any(value is not None for value in caps):
        if any(value is None or not math.isfinite(value) or value <= 0 for value in caps):
            raise ValueError("supply positive finite campaign and per-game API cost ceilings together")
        reserved = len(design.tasks(objective_selection(args.objectives))) * args.max_cost_per_game_usd
        if args.max_cost_usd + 1e-12 < reserved:
            raise ValueError(f"campaign ceiling must cover the full per-game reservation (${reserved:.4f})")
    elif not (args.dry_run or args.preflight):
        raise ValueError("live execution requires both API cost ceilings")


def campaign_definition(args: argparse.Namespace) -> dict[str, Any]:
    design = registered_design(args.campaign_design)
    paths = [".download-complete", "config.json", "model.safetensors.index.json", "model.safetensors"]
    # Do not hash the multi-GB weights. Their pinned revision/inventory is
    # checked by the shared launcher; hash only the small checkpoint metadata.
    return {
        **design.descriptor(), "campaign_tag": args.campaign_tag,
        "campaign_id": args.campaign_id,
        "objectives": list(objective_selection(args.objectives)),
        "checkpoint_revision": shared_runner().read_model_revision(args.model_path),
        "checkpoint_metadata_sha256": {
            name: hashlib.sha256((args.model_path / name).read_bytes()).hexdigest()
            for name in paths if name != "model.safetensors" and (args.model_path / name).is_file()
        },
        "cost_limits": {"campaign_usd": args.max_cost_usd, "per_game_usd": args.max_cost_per_game_usd},
        "instruction_sha256": {
            objective: hashlib.sha256(role_instructions(
                False, instruction_variant="individual_goal" if objective == "individual" else "baseline",
                prompt_version="v2",
            ).encode()).hexdigest() for objective in objective_selection(args.objectives)
        },
        "source_sha256": {
            name: hashlib.sha256((REPOSITORY_ROOT / name).read_bytes()).hexdigest()
            for name in (
                "consensus_dynamics/core.py", "consensus_dynamics/experiment.py",
                "consensus_dynamics/validation.py", "consensus_dynamics/gemma_luna_online_mixture.py",
                "consensus_dynamics/vllm.py", "consensus_dynamics/vllm_model_registry.py",
                "consensus_dynamics/open_weight_sampling.py",
                "scripts/experiments/robustness/run_gemma4_luna_online_mixture_v1.py",
            ) + (("consensus_dynamics/gemma_luna_online_mixture_remaining_seeds.py",)
                 if design is remaining_seeds else ())
        },
    }


def game_path(root: Path, task: design.Task) -> Path:
    return root / "games" / task.task_id / "game.json"


def only_startup_metadata(root: Path) -> bool:
    """A failed server startup may leave operational logs without a campaign."""
    return all(path.is_file() and (
        path.name == ".lock"
        or re.fullmatch(r"(?:gpu-efficiency|run-campaign)-job-[A-Za-z0-9_.-]+\.json", path.name)
    ) for path in root.iterdir())


def preflight(args: argparse.Namespace, definition: dict[str, Any]) -> None:
    design = registered_design(definition["campaign_design"])
    saved = args.output_dir / "definition.json"
    if saved.exists():
        if load_artifact(saved) != definition:
            raise ValueError("resume definition differs from the frozen campaign")
        if not args.resume:
            raise ValueError("existing campaign requires explicit --resume")
    elif args.resume:
        raise ValueError("--resume requires an existing frozen campaign definition")
    elif args.output_dir.exists() and not only_startup_metadata(args.output_dir):
        raise ValueError("campaign output is not empty; choose a new tag")
    selection = design.tasks(tuple(definition["objectives"]))
    expected = {game_path(args.output_dir, task).parent for task in selection}
    for filename in ("game.json", "attempt.json"):
        if any(path.parent not in expected for path in args.output_dir.glob(f"games/**/{filename}")):
            raise ValueError("unexpected game cell under this campaign root")
    for task in selection:
        path = game_path(args.output_dir, task)
        journal = path.with_name("attempt.json")
        if journal.exists():
            record = load_artifact(journal)
            if (any(record.get(key) != value for key, value in asdict(task).items())
                    or record.get("task_id") != task.task_id
                    or record.get("status") not in ("in_progress", "complete", "failed")):
                raise ValueError(f"attempt journal differs from the frozen task: {journal}")
        elif path.exists() or any(path.parent.glob("luna-usage-agent-*.json")):
            raise ValueError(f"game or API receipts exist without an attempt journal: {path.parent}")
    for receipt in args.output_dir.glob("games/**/luna-usage-agent-*.json"):
        if receipt.parent not in expected:
            raise ValueError("unexpected Luna receipt outside the frozen schedule")


def check_api_connectivity(*, attempts: int = 1) -> tuple[bool, str]:
    """Check unauthenticated HTTPS reachability without creating an API response."""
    detail = "no connection attempt"
    for attempt in range(attempts):
        try:
            request = urllib.request.Request("https://api.openai.com/v1/models", method="GET")
            with urllib.request.urlopen(request, timeout=15) as response:
                if response.status == 200:
                    return True, "HTTP 200"
                detail = f"HTTP {response.status}"
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                return True, "HTTP 401 (reachable, unauthenticated probe)"
            detail = f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            detail = type(exc).__name__
        if attempt + 1 < attempts:
            time.sleep(0.5)
    return False, detail


def credentials_root() -> Path:
    """Reuse the same repository's primary-checkout credentials without copies."""
    if (REPOSITORY_ROOT / ".env").exists() or (REPOSITORY_ROOT / ".env").is_symlink():
        return REPOSITORY_ROOT
    common = Path(subprocess.check_output(
        ["git", "rev-parse", "--git-common-dir"], cwd=REPOSITORY_ROOT, text=True,
    ).strip())
    if not common.is_absolute():
        common = REPOSITORY_ROOT / common
    return common.resolve().parent


def live_access_preflight() -> None:
    root = credentials_root()
    secure_ignored_env_file(root / ".env", root)
    load_env_file(root / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is missing from the protected repository .env")
    healthy, detail = check_api_connectivity()
    if not healthy:
        raise ValueError(f"compute-node API connectivity preflight failed: {detail}")


class AuditedLunaClient(StaySwitchResponsesClient):
    """A private agent chain with durable usage receipts, including parse failures."""

    def __init__(self, api_key: str, *, task: design.Task, agent: int,
                 path: Path, definition: dict[str, Any]) -> None:
        super().__init__(api_key, model=design.LUNA_MODEL, timeout_seconds=600,
                         max_retries=0, reasoning_summary="auto",
                         max_output_tokens=design.MAX_OUTPUT_TOKENS)
        if path.exists():
            raise CampaignError("Luna receipts already exist; an attempted game cannot be resent")
        self.path = path
        self.record = {
            "task_id": task.task_id, "agent": agent, "model": design.LUNA_MODEL,
            "definition_sha256": fingerprint(definition), "requests": [],
        }
        self.previous: str | None = None
        self.response_ids: set[str] = set()

    def _send_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        receipt: dict[str, Any] = {
            "request": len(self.record["requests"]) + 1, "started_at": utc_now(),
            "initial": payload.get("previous_response_id") is None, "status": "started",
        }
        self.record["requests"].append(receipt)
        atomic_json(self.path, self.record)
        try:
            raw = super()._send_payload(payload)
            usage = _parse_usage(raw)
        except Exception as exc:
            receipt.update(status="unaccounted", error_type=type(exc).__name__, finished_at=utc_now())
            atomic_json(self.path, self.record)
            raise
        receipt.update(
            status="received", finished_at=utc_now(), usage=asdict(usage),
            estimated_cost_usd=usage.cost_usd_for(pricing_for_model(
                design.LUNA_MODEL, LUNA_EXTENSION_CURRENT_PRICING_PROFILE)),
        )
        atomic_json(self.path, self.record)
        return raw

    def create_action(self, *, instructions: str, prompt: str,
                      previous_response_id: str | None, round_number: int | None = None):
        if previous_response_id != self.previous:
            raise CampaignError("Luna response chain crossed agent or game boundaries")
        response = super().create_action(
            instructions=instructions, prompt=prompt,
            previous_response_id=previous_response_id, round_number=round_number,
        )
        if response.response_id in self.response_ids:
            raise CampaignError("Luna returned a repeated response ID")
        self.response_ids.add(response.response_id)
        self.previous = response.response_id
        return response


def usage_cost(path: Path, task: design.Task, definition: dict[str, Any]) -> tuple[float, bool]:
    """Read known API cost; unknown usage consumes a full game reservation."""
    design = registered_design(definition["campaign_design"])
    known = 0.0
    complete = True
    _, _, luna = design.agent_groups(task)
    receipts_count = 0
    for agent in luna:
        receipt_path = path.with_name(f"luna-usage-agent-{agent:02d}.json")
        if not receipt_path.exists():
            continue
        record = load_artifact(receipt_path)
        if any(record.get(key) != value for key, value in {
            "task_id": task.task_id, "agent": agent, "model": design.LUNA_MODEL,
            "definition_sha256": fingerprint(definition),
        }.items()):
            raise CampaignError("Luna usage receipt identity mismatch")
        requests = record.get("requests")
        if (not isinstance(requests, list) or len(requests) > 14
                or [row.get("request") for row in requests] != list(range(1, len(requests) + 1))):
            raise CampaignError("Luna receipt request schedule mismatch")
        for request in requests:
            receipts_count += 1
            if request.get("status") != "received":
                complete = False
                continue
            usage = Usage(**request["usage"])
            if (any(type(value) is not int or value < 0 for value in asdict(usage).values())
                    or usage.cached_input_tokens > usage.input_tokens
                    or usage.cache_write_tokens > usage.input_tokens
                    or usage.output_tokens > design.MAX_OUTPUT_TOKENS):
                raise CampaignError("Luna receipt contains invalid token usage")
            price = usage.cost_usd_for(pricing_for_model(
                design.LUNA_MODEL, LUNA_EXTENSION_CURRENT_PRICING_PROFILE))
            if not math.isclose(price, request["estimated_cost_usd"], abs_tol=1e-12):
                raise CampaignError("Luna receipt cost mismatch")
            known += price
    if path.exists():
        artifact = load_artifact(path)
        calls = [call for row in artifact.get("rounds", []) for call in row.get("calls", [])]
        calls.extend((artifact.get("pending_round") or {}).get("calls", []))
        if sum(call.get("model") == design.LUNA_MODEL for call in calls) > receipts_count:
            complete = False
    return known, complete


def validate_game(path: Path, task: design.Task, definition: dict[str, Any], *,
                  result: dict[str, Any] | None = None) -> dict[str, Any]:
    design = registered_design(definition["campaign_design"])
    result = load_artifact(path) if result is None else result
    validate_artifact(result, label=str(path))
    config = result["config"]
    source, gemma, luna = design.agent_groups(task)
    models, caps, summaries = design.agent_settings(task)
    metadata = config.get("execution_metadata", {})
    checks = {
        "model": config["model"] == VLLM_MODEL_SPECS[design.MODEL_KEY].served_model,
        "seed": result["seed"] == task.seed,
        "protocol": result["protocol"] == design.protocol_id(task.objective),
        "source": result["source_index"] == source,
        "models": config["agent_models"] == {str(i): value for i, value in models.items()},
        "caps": config.get("agent_max_output_tokens") == {str(i): value for i, value in caps.items()},
        "summaries": config.get("agent_reasoning_summaries") == {str(i): value for i, value in summaries.items()},
        "support": config["initial_correct_support"] == task.initial_correct_support,
        "initialization": config["initialization"] == INITIALIZATION_EXACT_CORRECT_SUPPORT
                          and config.get("correct_bit_condition") is None,
        "prompts": config.get("prompt_version") == "v2"
                   and config.get("prompt_condition") is None
                   and config.get("memory_condition") is None
                   and config.get("protocol_variant") is None
                   and config.get("information_variant") == "baseline"
                   and config.get("instruction_variant") == (
                       "individual_goal" if task.objective == "individual" else "baseline"),
        "horizon": config["num_rounds"] == 15 and config["post_consensus_rounds"] is None,
        "rounds": [row["round"] for row in result["rounds"]] == list(range(15)),
        "scripted": not config.get("majority_follower_indices") and not config.get("random_agent_indices"),
        "pricing": config.get("pricing_profile") == LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
        "task": metadata.get("mixture_task") == asdict(task),
        "definition": metadata.get("mixture_definition_sha256") == fingerprint(definition),
        "gemma": metadata.get("gemma_agent_indices") == list(gemma),
        "luna": metadata.get("luna_agent_indices") == list(luna),
        "serving": metadata.get("serving_config") == asdict(design.serving_config()),
        "serving_metadata": metadata.get("serving_profile") == definition["serving_profile"],
        "luna_serving": metadata.get("luna_serving_profile") == design.luna_serving_metadata(),
        "revision": metadata.get("model_revision") == definition["checkpoint_revision"],
        "cost_cap": config["max_cost_usd"] == definition["cost_limits"]["per_game_usd"],
    }
    if not all(checks.values()):
        raise ValidationError(f"{path}: hybrid task mismatch: {[key for key, ok in checks.items() if not ok]}")
    for agent in luna:
        receipt = load_artifact(path.with_name(f"luna-usage-agent-{agent:02d}.json"))
        requests = receipt["requests"]
        if (len(requests) != 14
                or [row.get("request") for row in requests] != list(range(1, 15))
                or [row.get("initial") for row in requests] != [True] + [False] * 13
                or any(row.get("status") != "received" for row in requests)):
            raise ValidationError(f"{path}: incomplete Luna chain audit for agent {agent}")
        artifact_usage = [row["usage"] for round_row in result["rounds"][1:]
                          for row in round_row["calls"] if row["agent"] == agent]
        if [row["usage"] for row in requests] != artifact_usage:
            raise ValidationError(f"{path}: Luna receipts differ from saved game usage")
    cost, accounted = usage_cost(path, task, definition)
    if not accounted or not math.isclose(cost, result["summary"]["total_estimated_cost_usd"], abs_tol=1e-9):
        raise ValidationError(f"{path}: API cost accounting is incomplete or inconsistent")
    return result


def execution_metadata(args: argparse.Namespace, task: design.Task,
                       definition: dict[str, Any]) -> dict[str, Any]:
    design = registered_design(definition["campaign_design"])
    args.instruction_variant = "individual_goal" if task.objective == "individual" else "baseline"
    args.experiment_spec_override = ExperimentSpec(
        model=VLLM_MODEL_SPECS[design.MODEL_KEY].served_model,
        objective=task.objective, protocol=design.protocol_id(task.objective),
        prompt_version="v2", initialization=INITIALIZATION_EXACT_CORRECT_SUPPORT,
        initial_conditions=design.SUPPORTS, seeds=design.SEEDS, treatment=design.CAMPAIGN_DESIGN,
        sampling_mode="model_recommended", campaign_id=args.campaign_id,
        provenance=(("luna_model", design.LUNA_MODEL), ("n_luna", task.n_luna),
                    ("n_gemma", task.n_gemma), ("model_assignment_scheme", design.MODEL_ASSIGNMENT_SCHEME)),
    )
    args.serving_config_override = design.serving_config()
    args.serving_metadata_override = design.serving_metadata()
    metadata = shared_runner().execution_metadata(args)
    _, gemma, luna = design.agent_groups(task)
    metadata.update({
        "inference_backend": "hybrid_vllm_and_openai_responses",
        "mixture_task": asdict(task), "mixture_definition_sha256": fingerprint(definition),
        "gemma_agent_indices": list(gemma), "luna_agent_indices": list(luna),
        "luna_serving_profile": design.luna_serving_metadata(),
        "luna_previous_response_linkage": {"calls": 14 * task.n_luna,
                                           "initial_calls": task.n_luna, "linked_calls": 13 * task.n_luna},
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, text=True).strip(),
    })
    return metadata


def play_game(args: argparse.Namespace, task: design.Task, path: Path,
              definition: dict[str, Any]) -> None:
    design = registered_design(definition["campaign_design"])
    spec = VLLM_MODEL_SPECS[design.MODEL_KEY]
    _, _, luna = design.agent_groups(task)
    sampling = resolve_sampling(design.MODEL_KEY, "model_recommended")
    clients = {
        index: AuditedLunaClient(
            os.environ["OPENAI_API_KEY"], task=task, agent=index,
            path=path.with_name(f"luna-usage-agent-{index:02d}.json"), definition=definition,
        ) if index in luna else VLLMStaySwitchClient(
            base_url=args.base_url, model=spec.served_model, sampling_seed=task.seed,
            agent_index=index, **sampling.parameters.request_parameters(),
            max_output_tokens=spec.max_output_tokens, thinking=spec.thinking,
            thinking_interface=spec.thinking_interface, preserve_reasoning_history=True,
            thinking_token_budget=spec.thinking_token_budget, reasoning_effort=spec.reasoning_effort,
            instruction_transport=spec.instruction_transport,
        ) for index in range(10)
    }
    models, caps, summaries = design.agent_settings(task)
    try:
        run_stay_switch_experiment(
            clients[0], seed=task.seed, output_path=path, model=spec.served_model,
            max_cost_usd=args.max_cost_per_game_usd, num_rounds=15, reasoning_summary=None,
            post_consensus_rounds=None, initialization=INITIALIZATION_EXACT_CORRECT_SUPPORT,
            initial_correct_support=task.initial_correct_support,
            instruction_variant="individual_goal" if task.objective == "individual" else "baseline",
            prompt_version="v2", agent_clients=clients, agent_models=models,
            agent_max_output_tokens=caps, agent_reasoning_summaries=summaries,
            max_output_tokens=spec.max_output_tokens,
            pricing_profile=LUNA_EXTENSION_CURRENT_PRICING_PROFILE,
            execution_metadata=execution_metadata(args, task, definition),
        )
    except ExperimentError as exc:
        # The engine preserves per-agent errors in its partial-round checkpoint.
        # Escalate campaign faults that its aggregate ExperimentError wraps.
        if path.exists():
            errors = (load_artifact(path).get("pending_round") or {}).get("errors", [])
            if any(row.get("error_type") == "CampaignError"
                   or any(token in row.get("message", "") for token in (
                       "OpenAI API HTTP 401", "OpenAI API HTTP 403", "insufficient_quota",
                   )) for row in errors):
                raise CampaignError("Luna chain, authorization, or quota failure; inspect the saved game") from exc
        raise
    validate_game(path, task, definition)


def run_campaign(args: argparse.Namespace, definition: dict[str, Any], *,
                 play=play_game, health=None, now=time.time) -> dict[str, Any]:
    design = registered_design(definition["campaign_design"])
    health = health or shared_runner().check_vllm_server_health
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A new lock file is the only permissible entry before initialization.
        if not (root / "definition.json").exists():
            if not only_startup_metadata(root):
                raise CampaignError("campaign root changed after preflight")
        else:
            preflight(args, definition)
        atomic_json(root / "definition.json", definition)
        manifest_path = root / "jobs" / f"{args.job_id}.json"
        if manifest_path.exists():
            raise CampaignError("job id already has a campaign manifest")
        selection = design.tasks(tuple(definition["objectives"]))
        manifest: dict[str, Any] = {
            "job_id": args.job_id, "started_at": utc_now(), "status": "running",
            "definition_sha256": fingerprint(definition), "outcomes": [], "unattempted_cells": [],
            "estimated_api_cost_usd": 0.0, "budget_consumed_usd": 0.0,
            "cost_accounting_complete": True,
        }
        # Account for all previous attempts before scheduling any continuation.
        for task in selection:
            path = game_path(root, task)
            if path.with_name("attempt.json").exists():
                cost, complete = usage_cost(path, task, definition)
                manifest["estimated_api_cost_usd"] += cost
                manifest["budget_consumed_usd"] += cost if complete else max(cost, args.max_cost_per_game_usd)
                manifest["cost_accounting_complete"] &= complete
        stop_requested = False

        def request_stop(signum, frame):
            nonlocal stop_requested
            stop_requested = True

        previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGUSR1)}
        longest_game = 0.0
        atomic_json(manifest_path, manifest)
        try:
            for task in selection:
                path = game_path(root, task)
                journal = path.with_name("attempt.json")
                outcome = {**asdict(task), "task_id": task.task_id}
                if path.exists() or journal.exists():
                    try:
                        validate_game(path, task, definition)
                        outcome["status"] = "already_complete"
                    except (ValidationError, ValueError, KeyError, TypeError, FileNotFoundError):
                        outcome["status"] = "previously_failed_or_interrupted"
                    manifest["outcomes"].append(outcome)
                    atomic_json(manifest_path, manifest)
                    continue
                reserve = max(args.deadline_reserve_seconds, 1.5 * longest_game)
                if not stop_requested and manifest["budget_consumed_usd"] + args.max_cost_per_game_usd > args.max_cost_usd + 1e-12:
                    stop_requested = True
                    manifest["status"] = "budget_exhausted"
                if stop_requested or (args.job_deadline_unix is not None
                                      and args.job_deadline_unix - now() <= reserve):
                    manifest["unattempted_cells"].append(outcome)
                    if manifest["status"] == "running":
                        manifest["status"] = "needs_continuation"
                    continue
                started = now()
                atomic_json(journal, {**outcome, "job_id": args.job_id,
                                     "status": "in_progress", "started_at": utc_now()})
                print(f"start {task.task_id} G={task.n_gemma} L={task.n_luna} seed={task.seed}", flush=True)
                try:
                    play(args, task, path, definition)
                except ExperimentError as exc:
                    outcome.update(status="failed", error_type=type(exc).__name__, error=str(exc))
                    healthy, detail = health(args.base_url)
                    outcome.update(server_healthy=healthy, server_health_detail=detail)
                    if not healthy:
                        stop_requested = True
                        manifest["status"] = "server_outage"
                    elif "OpenAI API" in str(exc):
                        api_healthy, api_detail = check_api_connectivity(attempts=3)
                        outcome.update(api_reachable=api_healthy, api_health_detail=api_detail)
                        if not api_healthy:
                            stop_requested = True
                            manifest["status"] = "api_outage"
                    print(f"failed {task.task_id}: {exc}; continuing={healthy}", flush=True)
                except Exception as exc:
                    outcome.update(status="failed", error_type=type(exc).__name__, error=str(exc))
                    stop_requested = True
                    manifest["status"] = "campaign_error"
                else:
                    outcome["status"] = "complete"
                cost, complete = usage_cost(path, task, definition)
                outcome.update(estimated_api_cost_usd=cost, cost_accounting_complete=complete,
                               elapsed_seconds=now() - started)
                manifest["estimated_api_cost_usd"] += cost
                manifest["budget_consumed_usd"] += cost if complete else max(cost, args.max_cost_per_game_usd)
                manifest["cost_accounting_complete"] &= complete
                longest_game = max(longest_game, now() - started)
                atomic_json(journal, {**outcome, "job_id": args.job_id, "finished_at": utc_now()})
                manifest["outcomes"].append(outcome)
                atomic_json(manifest_path, manifest)
            if manifest["status"] == "running":
                manifest["status"] = "complete" if all(
                    row["status"] in ("complete", "already_complete") for row in manifest["outcomes"]
                ) else "completed_with_failures"
        except Exception as exc:
            manifest.update(status="campaign_error", error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            manifest["finished_at"] = utc_now()
            atomic_json(manifest_path, manifest)
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        return manifest


def main(argv: list[str] | None = None) -> int:
    args = shared_runner().parse_args(
        sys.argv[1:] if argv is None else argv,
        additional_campaign_designs=(ORIGINAL_DESIGN.CAMPAIGN_DESIGN, remaining_seeds.CAMPAIGN_DESIGN),
        additional_serving_profiles=(ORIGINAL_DESIGN.SERVING_PROFILE,), parser_hook=parser_hook,
    )
    design = registered_design(args.campaign_design)
    validate_settings(args)
    definition = campaign_definition(args)
    preflight(args, definition)
    selection = design.tasks(objective_selection(args.objectives))
    print(json.dumps({
        "campaign_id": args.campaign_id, "games": len(selection), "objectives": args.objectives,
        "gemma_calls": sum(14 * task.n_gemma for task in selection),
        "luna_calls": sum(14 * task.n_luna for task in selection),
        "definition_sha256": fingerprint(definition), "resume": args.resume,
        "max_cost_usd": args.max_cost_usd, "max_cost_per_game_usd": args.max_cost_per_game_usd,
    }, sort_keys=True), flush=True)
    if args.check_live_access:
        if args.max_cost_usd is None:
            raise ValueError("live-access preflight requires explicit API cost ceilings")
        live_access_preflight()
    if args.dry_run or args.preflight:
        return 0
    if importlib.metadata.version("vllm") != design.serving_config().vllm_version:
        raise ValueError("hybrid campaign requires pinned vLLM 0.26.0")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=REPOSITORY_ROOT, text=True).strip():
        raise ValueError("launch requires a clean committed worktree")
    live_access_preflight()
    args.job_deadline_unix = args.job_deadline_unix or base.scheduler_deadline(args.job_id)
    manifest = run_campaign(args, definition)
    from scripts.analysis.analyze_gemma4_luna_online_mixture_v1 import analyze
    analyze(args.output_dir, REPOSITORY_ROOT / "results" / design.CAMPAIGN_DESIGN / args.campaign_tag)
    return 0 if manifest["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
