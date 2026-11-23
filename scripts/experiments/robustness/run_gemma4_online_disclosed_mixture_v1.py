"""Run one frozen serial partition of the informed Gemma role-disclosure study."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Any

from consensus_dynamics import gemma_online_disclosed_mixture as design
from consensus_dynamics.experiment import (
    INITIALIZATION_EXACT_CORRECT_SUPPORT,
    RANDOM_ACTION_SEED_SCHEME,
    RANDOM_ROLE_SEED_SCHEME,
    role_instructions,
    run_stay_switch_experiment,
)
from consensus_dynamics.experiment_config import ExperimentSpec
from consensus_dynamics.open_weight_sampling import resolve_sampling
from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics.storage import temporary_sibling
from consensus_dynamics.validation import ValidationError, load_artifact, validate_artifact
from consensus_dynamics.vllm import VLLMStaySwitchClient
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS


def shared_runner():
    """Reuse the canonical CLI, operational provenance, and health checks.

    Load the repository entry point by path: importing ``vllm`` would select
    the installed inference package rather than this repository's CLI folder.
    """
    name = "_amos_assigned_support_grid_runner"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, REPOSITORY_ROOT / "vllm/run_assigned_support_grid.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def utc_now() -> str:
    return datetime.now().astimezone().isoformat()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(path)
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def objective_selection(value: str) -> tuple[str, ...]:
    return ("individual", "collective") if value == "both" else (value,)


def parser_hook(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--objectives", choices=("individual", "collective", "both"), default="individual")
    parser.add_argument("--campaign-tag", default=design.DEFAULT_TAG)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--job-deadline-unix", type=float)
    parser.add_argument("--deadline-reserve-seconds", type=float, default=1800.0)


def validate_settings(args: argparse.Namespace) -> None:
    spec = VLLM_MODEL_SPECS[design.MODEL_KEY]
    expected = {
        "model_key": design.MODEL_KEY, "campaign_design": design.CAMPAIGN_DESIGN,
        "serving_profile": design.SERVING_PROFILE, "prompt_version": "v2",
        "replicates": 5, "max_parallel_games": 1, "vllm_max_num_seqs": 10,
        "shard_count": 2, "activation_capture_profile": "none",
        "request_retry_profile": "none", "sampling_mode": "model_recommended",
        "prefix_cache_mode": "enabled", "vllm_execution_mode": "compiled",
        "vllm_tensor_parallel_size": spec.tensor_parallel_size,
        "max_output_tokens": spec.max_output_tokens, "thinking": "native",
        "thinking_interface": spec.thinking_interface, "thinking_token_budget": 2048,
        "reasoning_effort": spec.reasoning_effort,
        "reasoning_history_mode": spec.reasoning_history_mode,
        "reasoning_history_template_override_sha256": spec.reasoning_template_output_sha256,
        "execution_profile": design.serving_config().execution_profile,
        "vllm_max_model_len": shared_runner().OPEN_WEIGHT_COMPARISON_MAX_MODEL_LEN_BY_MODEL_KEY[design.MODEL_KEY],
        "vllm_model_runner": "v2" if spec.use_v2_model_runner else "v1",
        "vllm_gpu_memory_utilization": spec.gpu_memory_utilization,
        "vllm_structured_output_backend": "xgrammar", "vllm_disable_any_whitespace": True,
    }
    for key, value in expected.items():
        if getattr(args, key) != value:
            raise ValueError(f"mixture requires {key}={value!r}")
    if args.shard_index not in (0, 1) or not math.isfinite(args.deadline_reserve_seconds) or args.deadline_reserve_seconds < 1800:
        raise ValueError("shard index must be 0 or 1 and deadline reserve at least 1800 seconds")
    if args.job_deadline_unix is not None and not math.isfinite(args.job_deadline_unix):
        raise ValueError("allocation deadline must be finite")
    if any((args.prompt_condition, args.memory_condition, args.task_cells, args.vllm_reasoning_config, args.vllm_qwen_reasoning_eos_guard)):
        raise ValueError("mixtures cannot combine other protocol or serving treatments")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", args.campaign_tag):
        raise ValueError("invalid campaign tag")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.job_id):
        raise ValueError("invalid job id")
    expected_id = f"{design.CAMPAIGN_DESIGN}-{args.campaign_tag}"
    if args.campaign_id != expected_id:
        raise ValueError(f"campaign id must be {expected_id}")


def campaign_definition(args: argparse.Namespace) -> dict[str, Any]:
    revision = shared_runner().read_model_revision(args.model_path)
    return {
        **design.descriptor(), "campaign_tag": args.campaign_tag,
        "campaign_id": args.campaign_id,
        "objectives": list(objective_selection(args.objectives)),
        "checkpoint_revision": revision,
        "checkpoint_metadata_sha256": {
            name: hashlib.sha256((args.model_path / name).read_bytes()).hexdigest()
            for name in (".download-complete", "config.json", "model.safetensors.index.json")
            if (args.model_path / name).is_file()
        },
        "random_role_seed_scheme": RANDOM_ROLE_SEED_SCHEME,
        "random_action_seed_scheme": RANDOM_ACTION_SEED_SCHEME,
        "source_sha256": {
            name: hashlib.sha256((REPOSITORY_ROOT / name).read_bytes()).hexdigest()
            for name in (
                "consensus_dynamics/experiment.py",
                "consensus_dynamics/gemma_online_disclosed_mixture.py",
                "consensus_dynamics/validation.py",
                "consensus_dynamics/vllm.py",
                "consensus_dynamics/vllm_activation.py",
                "scripts/experiments/robustness/run_gemma4_online_disclosed_mixture_v1.py",
            )
        },
        "instruction_sha256": {
            f"{role}/{objective}/k-{k:02d}": hashlib.sha256(role_instructions(
                False,
                instruction_variant="individual_goal" if objective == "individual" else "baseline",
                prompt_version="v2", protocol_variant=design.PROTOCOL_VARIANT,
                role_disclosure=role, role_disclosure_count=k,
            ).encode()).hexdigest()
            for role in design.CONDITIONS
            for objective in objective_selection(args.objectives)
            for k in range(1, 9)
        },
    }


def submission_arguments(
    *, campaign_tag: str, objectives: str, shard_index: int, model_path: Path,
    output_dir: Path, resume: bool, job_id: str = "manual",
) -> list[str]:
    """Build a write-free preflight using the same registry-derived serving flags."""
    spec = VLLM_MODEL_SPECS[design.MODEL_KEY]
    arguments = {
        "base-url": "http://127.0.0.1:8000/v1", "model-key": design.MODEL_KEY,
        "model-path": model_path, "campaign-id": f"{design.CAMPAIGN_DESIGN}-{campaign_tag}",
        "campaign-tag": campaign_tag, "objectives": objectives,
        "campaign-design": design.CAMPAIGN_DESIGN, "serving-profile": design.SERVING_PROFILE,
        "output-dir": output_dir, "job-id": job_id, "request-retry-profile": "none",
        "execution-profile": design.serving_config().execution_profile,
        "prompt-version": "v2", "replicates": 5, "shard-count": 2, "shard-index": shard_index,
        "sampling-mode": "model_recommended", "prefix-cache-mode": "enabled",
        "max-output-tokens": spec.max_output_tokens, "thinking": "native",
        "thinking-interface": spec.thinking_interface, "thinking-token-budget": spec.thinking_token_budget,
        "reasoning-effort": spec.reasoning_effort, "reasoning-history-mode": spec.reasoning_history_mode,
        "reasoning-history-template-override-sha256": spec.reasoning_template_output_sha256,
        "vllm-model-runner": "v2" if spec.use_v2_model_runner else "v1",
        "vllm-execution-mode": "compiled",
        "vllm-max-model-len": shared_runner().OPEN_WEIGHT_COMPARISON_MAX_MODEL_LEN_BY_MODEL_KEY[design.MODEL_KEY],
        "vllm-max-num-seqs": 10, "max-parallel-games": 1,
        "vllm-tensor-parallel-size": spec.tensor_parallel_size,
        "vllm-gpu-memory-utilization": spec.gpu_memory_utilization,
        "vllm-structured-output-backend": "xgrammar",
    }
    result = [part for key, value in arguments.items() for part in (f"--{key}", str(value))]
    result.append("--vllm-disable-any-whitespace")
    if resume:
        result.append("--resume")
    return result


def partition_dir(root: Path, shard_index: int) -> Path:
    return root / f"shard-{shard_index}"


def game_path(root: Path, shard_index: int, task: design.Task) -> Path:
    return partition_dir(root, shard_index) / "games" / task.task_id / "game.json"


def preflight(args: argparse.Namespace, definition: dict[str, Any]) -> None:
    for shard in range(design.SHARD_COUNT):
        directory = partition_dir(args.output_dir, shard)
        path = directory / "definition.json"
        if path.exists():
            if load_artifact(path) != definition:
                raise ValueError(f"campaign definition changed: {path}")
            if shard == args.shard_index and not args.resume:
                raise ValueError("existing campaign requires --resume")
        elif directory.exists() and (
            any(directory.glob("games/**/attempt.json")) or any(directory.glob("games/**/game.json"))
        ):
            raise ValueError(f"attempted games have no frozen definition: {directory}")


def validate_game(
    path: Path, task: design.Task, definition: dict[str, Any], *,
    result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result = load_artifact(path) if result is None else result
    validate_artifact(result, label=str(path))
    config = result["config"]
    metadata = config.get("execution_metadata", {})
    expected = {
        "seed": task.seed,
        "protocol": design.PROTOCOL_IDS[task.role][task.objective],
        "model": VLLM_MODEL_SPECS[design.MODEL_KEY].served_model,
        "initial_correct_support": task.initial_correct_support,
        "k_r": len(config.get("random_agent_indices", [])),
        "k_m": len(config.get("majority_follower_indices", [])),
        "disclosed_role": task.role,
        "disclosed_role_count": task.k,
    }
    if (
        expected["seed"] != result["seed"] or expected["protocol"] != result["protocol"]
        or config["model"] != expected["model"]
        or config["initial_correct_support"] != expected["initial_correct_support"]
        or expected["k_r"] != task.k_r or expected["k_m"] != task.k_m
        or config.get("disclosed_role") != expected["disclosed_role"]
        or config.get("disclosed_role_count") != expected["disclosed_role_count"]
        or metadata.get("mixture_task") != asdict(task)
        or metadata.get("mixture_definition_sha256") != fingerprint(definition)
        or metadata.get("serving_config") != asdict(design.serving_config())
        or metadata.get("model_revision") != definition["checkpoint_revision"]
    ):
        raise ValidationError(f"{path}: artifact does not match the registered mixture task")
    return result


def scheduler_deadline(job_id: str) -> float | None:
    value = os.environ.get("SLURM_JOB_END_TIME")
    if value:
        return float(value)
    if job_id == "manual":
        return None
    output = subprocess.check_output(["scontrol", "show", "job", job_id, "--oneliner"], text=True)
    match = re.search(r"\bEndTime=(\S+)", output)
    if match is None or match[1] in ("Unknown", "N/A"):
        raise ValueError("cannot determine the Slurm allocation deadline")
    return datetime.fromisoformat(match[1]).timestamp()


def execution_metadata(args: argparse.Namespace, task: design.Task, definition: dict[str, Any]) -> dict[str, Any]:
    args.instruction_variant = "individual_goal" if task.objective == "individual" else "baseline"
    args.experiment_spec_override = ExperimentSpec(
        model=VLLM_MODEL_SPECS[design.MODEL_KEY].served_model,
        objective=task.objective,
        protocol=design.PROTOCOL_IDS[task.role][task.objective],
        prompt_version="v2", initialization=INITIALIZATION_EXACT_CORRECT_SUPPORT,
        initial_conditions=design.SUPPORTS, seeds=design.SEEDS,
        treatment=design.CAMPAIGN_DESIGN, sampling_mode=args.sampling_mode,
        campaign_id=args.campaign_id,
        provenance=(
            ("role_disclosure", task.role),
            ("role_disclosure_count", task.k),
            ("k_r", task.k_r),
            ("k_m", task.k_m),
        ),
    )
    args.serving_config_override = design.serving_config()
    args.serving_metadata_override = design.serving_metadata()
    metadata = shared_runner().execution_metadata(args)
    metadata.update({
        "mixture_task": asdict(task), "mixture_definition_sha256": fingerprint(definition),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, text=True).strip(),
        "shard_index": args.shard_index,
    })
    return metadata


def play_game(args: argparse.Namespace, task: design.Task, path: Path, definition: dict[str, Any]) -> None:
    spec = VLLM_MODEL_SPECS[design.MODEL_KEY]
    sampling = resolve_sampling(design.MODEL_KEY, "model_recommended")
    clients = {
        index: VLLMStaySwitchClient(
            base_url=args.base_url, model=spec.served_model, sampling_seed=task.seed,
            agent_index=index, **sampling.parameters.request_parameters(),
            max_output_tokens=spec.max_output_tokens, thinking=spec.thinking,
            thinking_interface=spec.thinking_interface, preserve_reasoning_history=True,
            thinking_token_budget=2048, reasoning_effort=spec.reasoning_effort,
            instruction_transport=spec.instruction_transport,
        ) for index in range(10)
    }
    run_stay_switch_experiment(
        clients[0], seed=task.seed, output_path=path, model=spec.served_model,
        max_cost_usd=1.0, num_rounds=design.NUM_ROUNDS, reasoning_summary=None,
        post_consensus_rounds=None, initialization=INITIALIZATION_EXACT_CORRECT_SUPPORT,
        initial_correct_support=task.initial_correct_support,
        instruction_variant="individual_goal" if task.objective == "individual" else "baseline",
        prompt_version="v2", protocol_variant=design.PROTOCOL_VARIANT,
        random_agent_count=task.k_r, majority_follower_count=task.k_m,
        role_disclosure=task.role, role_disclosure_count=task.k,
        agent_clients=clients, max_output_tokens=spec.max_output_tokens,
        execution_metadata=execution_metadata(args, task, definition),
    )
    validate_game(path, task, definition)


def run_partition(
    args: argparse.Namespace, definition: dict[str, Any], *,
    play=play_game, health=None, now=time.time, selection: tuple[design.Task, ...] | None = None,
) -> dict[str, Any]:
    """Task journal is written before execution; an attempted task is never resent."""
    health = health or shared_runner().check_vllm_server_health
    directory = partition_dir(args.output_dir, args.shard_index)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight(args, definition)
        atomic_json(directory / "definition.json", definition)
        selection = selection or design.tasks(objective_selection(args.objectives), args.shard_index)
        manifest = {
            "job_id": args.job_id, "started_at": utc_now(), "shard_index": args.shard_index,
            "definition_sha256": fingerprint(definition), "outcomes": [],
            "unattempted_cells": [], "status": "running",
        }
        manifest_path = directory / "jobs" / f"{args.job_id}.json"
        if manifest_path.exists():
            raise ValueError("job id already has a manifest")
        stop_requested = False

        def request_stop(signum, frame):
            nonlocal stop_requested
            stop_requested = True

        previous_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGUSR1)}
        longest_game = 0.0
        atomic_json(manifest_path, manifest)
        try:
            for task in selection:
                path = game_path(args.output_dir, args.shard_index, task)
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
                if stop_requested or (
                    args.job_deadline_unix is not None
                    and args.job_deadline_unix - now() <= reserve
                ):
                    manifest["unattempted_cells"].append(outcome)
                    if manifest["status"] != "server_outage":
                        manifest["status"] = "needs_continuation"
                    continue
                started = now()
                atomic_json(journal, {**outcome, "job_id": args.job_id, "status": "in_progress", "started_at": utc_now()})
                print(f"start {task.task_id} seed={task.seed}", flush=True)
                try:
                    play(args, task, path, definition)
                except Exception as exc:
                    outcome.update(status="failed", error_type=type(exc).__name__, error=str(exc))
                    healthy, detail = health(args.base_url)
                    outcome["server_healthy"] = healthy
                    outcome["server_health_detail"] = detail
                    if not healthy:
                        stop_requested = True
                        manifest["status"] = "server_outage"
                    print(f"failed {task.task_id}: {type(exc).__name__}: {exc}; continuing={healthy}", flush=True)
                else:
                    outcome["status"] = "complete"
                longest_game = max(longest_game, now() - started)
                outcome["elapsed_seconds"] = now() - started
                atomic_json(journal, {**outcome, "job_id": args.job_id, "finished_at": utc_now()})
                manifest["outcomes"].append(outcome)
                atomic_json(manifest_path, manifest)
            if manifest["status"] == "running":
                manifest["status"] = "complete" if all(
                    row["status"] in ("complete", "already_complete") for row in manifest["outcomes"]
                ) else "completed_with_failures"
        finally:
            manifest["finished_at"] = utc_now()
            atomic_json(manifest_path, manifest)
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
        return manifest


def main(argv: list[str] | None = None) -> int:
    args = shared_runner().parse_args(
        sys.argv[1:] if argv is None else argv,
        additional_campaign_designs=(design.CAMPAIGN_DESIGN,),
        additional_serving_profiles=(design.SERVING_PROFILE,), parser_hook=parser_hook,
    )
    validate_settings(args)
    definition = campaign_definition(args)
    preflight(args, definition)
    selection = design.tasks(objective_selection(args.objectives), args.shard_index)
    print(json.dumps({
        "campaign_id": args.campaign_id, "shard_index": args.shard_index,
        "games": len(selection), "objectives": list(objective_selection(args.objectives)),
        "seed_source": definition["seed_source"], "definition_sha256": fingerprint(definition),
        "resume": args.resume,
        "role_conditions": {
            role: sum(task.role == role for task in selection)
            for role in design.CONDITIONS
        },
    }, sort_keys=True), flush=True)
    if args.dry_run or args.preflight:
        return 0
    import importlib.metadata
    if importlib.metadata.version("vllm") != design.serving_config().vllm_version:
        raise ValueError("mixture requires pinned vLLM 0.26.0")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=REPOSITORY_ROOT, text=True).strip():
        raise ValueError("launch requires a clean committed worktree")
    args.job_deadline_unix = args.job_deadline_unix or scheduler_deadline(args.job_id)
    manifest = run_partition(args, definition)
    from scripts.analysis.analyze_gemma4_online_disclosed_mixture_v1 import analyze
    analyze(
        args.output_dir, REPOSITORY_ROOT / "results" / design.CAMPAIGN_DESIGN / args.campaign_tag,
        baseline_raw_root=(
            REPOSITORY_ROOT / "vllm-results" / "gemma4_online_policy_mixture_v1" / "v1-h100-r1"
        ),
    )
    return 0 if manifest["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
