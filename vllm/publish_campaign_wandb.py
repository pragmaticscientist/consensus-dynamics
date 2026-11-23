#!/usr/bin/env python3
"""Publish validated open-weight game results to Weights & Biases."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPOSITORY_ROOT))

from consensus_dynamics.credentials import secure_ignored_env_file  # noqa: E402
from consensus_dynamics.open_weight_campaign import (  # noqa: E402
    OPEN_WEIGHT_COMPARISON_NUM_ROUNDS,
)
from scripts.analysis.summarize_v2_individual_rewards import (  # noqa: E402
    score_game as score_individual_game,
)
from run_assigned_support_grid import (  # noqa: E402
    ACTIVATION_CAPTURE_PROFILE_NONE,
    MAX_OUTPUT_TOKENS_BY_MODEL_KEY,
    REQUEST_RETRY_PROFILE_NONE,
    Task,
    validate_task_artifact,
)


AGENT_COUNT = 10
MODE_ENV = "AMOS_WANDB_MODE"
DEFAULT_PROJECT = "pilot-amos"
OBJECTIVE_BY_INSTRUCTION = {
    "baseline": "collective",
    "individual_goal": "individual",
}


class WandbReportingError(RuntimeError):
    """Raised when W&B reporting inputs or configuration are invalid."""


def _read_wandb_env(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise WandbReportingError("protected repository .env is missing")
    wanted = {"WANDB_API_KEY", "WANDB_PROJECT", "WANDB_ENTITY"}
    found: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in wanted:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        found[key] = value
    return found


def _wandb_configuration(project_root: Path) -> dict[str, str | None]:
    root = project_root.resolve(strict=True)
    env_path = root / ".env"
    secure_ignored_env_file(env_path, root)
    values = _read_wandb_env(env_path)
    api_key = values.get("WANDB_API_KEY", "").strip()
    if not api_key or api_key == "replace-me":
        raise WandbReportingError("WANDB_API_KEY is missing from the protected .env")
    return {
        "api_key": api_key,
        "project": os.environ.get("WANDB_PROJECT") or values.get("WANDB_PROJECT") or DEFAULT_PROJECT,
        "entity": os.environ.get("WANDB_ENTITY") or values.get("WANDB_ENTITY") or None,
    }


def preflight(project_root: Path, mode: str | None = None) -> bool:
    """Check enabled tracking configuration without contacting W&B."""

    selected_mode = mode or os.environ.get(MODE_ENV, "disabled")
    if selected_mode not in {"disabled", "online"}:
        raise WandbReportingError(f"unsupported {MODE_ENV}: {selected_mode!r}")
    if selected_mode == "disabled":
        return False
    _wandb_configuration(project_root)
    if importlib.util.find_spec("wandb") is None:
        raise WandbReportingError(
            "W&B is enabled but wandb is not installed in the inference environment"
        )
    return True


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validated_manifest_games(
    manifest_path: Path,
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], dict[str, Any], Path, str]]]:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WandbReportingError("campaign manifest cannot be read") from exc
    if type(manifest) is not dict:
        raise WandbReportingError("campaign manifest must be a JSON object")
    model_key = manifest.get("model_key")
    instruction = manifest.get("instruction_variant")
    objective = OBJECTIVE_BY_INSTRUCTION.get(instruction)
    metadata = manifest.get("execution_metadata")
    if (
        type(model_key) is not str
        or objective is None
        or type(metadata) is not dict
        or type(manifest.get("tasks")) is not list
        or type(manifest.get("outcomes")) is not list
    ):
        raise WandbReportingError("campaign manifest is missing required game identity")

    output_root = manifest_path.resolve(strict=True).parent
    prompt_version = manifest.get("prompt_version", "v1")
    retry = manifest.get("request_retry")
    retry_profile = (
        retry.get("profile", REQUEST_RETRY_PROFILE_NONE)
        if type(retry) is dict
        else REQUEST_RETRY_PROFILE_NONE
    )
    capture = metadata.get("activation_capture")
    capture_profile = (
        capture.get("profile", ACTIVATION_CAPTURE_PROFILE_NONE)
        if type(capture) is dict
        else ACTIVATION_CAPTURE_PROFILE_NONE
    )
    serving_profile = metadata.get("serving_profile")
    expected_serving_profile = (
        serving_profile.get("profile_id")
        if type(serving_profile) is dict
        else None
    )
    parallelism = metadata.get("parallelism", {})
    prefix_cache = metadata.get("vllm_prefix_cache", {})
    prefix_mode = prefix_cache.get("mode") if type(prefix_cache) is dict else None
    games: list[tuple[dict[str, Any], dict[str, Any], Path, str]] = []
    for outcome in manifest["outcomes"]:
        if type(outcome) is not dict or outcome.get("status") not in {
            "complete",
            "already_complete",
        }:
            continue
        try:
            task = Task(
                initial_correct_support=outcome["initial_correct_support"],
                replicate=outcome["replicate"],
                seed=outcome["seed"],
            )
            artifact = Path(outcome["output"])
        except (KeyError, TypeError) as exc:
            raise WandbReportingError("completed manifest outcome is malformed") from exc
        if not artifact.is_absolute():
            artifact = output_root / artifact
        try:
            artifact = artifact.resolve(strict=True)
            artifact.relative_to(output_root)
        except (OSError, ValueError) as exc:
            raise WandbReportingError("completed artifact is missing or outside its campaign") from exc
        payload = validate_task_artifact(
            artifact,
            task=task,
            model_key=model_key,
            instruction_variant=instruction,
            campaign_id=manifest["campaign_id"],
            max_output_tokens=MAX_OUTPUT_TOKENS_BY_MODEL_KEY[model_key],
            prompt_version=prompt_version,
            campaign_design=manifest["campaign_design"],
            expected_serving_profile=expected_serving_profile,
            expected_execution_profile=metadata.get("execution_profile"),
            activation_capture_profile=capture_profile,
            expected_sampling_mode=manifest["sampling_mode"],
            request_retry_profile=retry_profile,
            expected_prefix_cache_mode=prefix_mode,
            expected_max_parallel_games=parallelism.get("max_parallel_games"),
            expected_vllm_max_num_seqs=parallelism.get("vllm_max_num_seqs"),
        )
        digest = _sha256(artifact)
        games.append((outcome, payload, artifact, digest))
    return manifest, games


def _game_tables(
    games: list[tuple[dict[str, Any], dict[str, Any], Path, str]],
    *,
    objective: str,
) -> tuple[list[list[Any]], list[list[Any]], list[dict[str, Any]]]:
    trajectory_rows: list[list[Any]] = []
    reward_rows: list[list[Any]] = []
    game_summaries: list[dict[str, Any]] = []
    for outcome, payload, artifact, digest in games:
        support = outcome["initial_correct_support"]
        replicate = outcome["replicate"]
        seed = outcome["seed"]
        game_id = f"support-{support:02d}-rep-{replicate:02d}-seed-{seed}"
        correct = payload["correct_bit"]
        source = payload["source_index"]
        rounds = payload["rounds"]
        individual_score = score_individual_game(payload)
        individual_points = individual_score["reward_by_agent"]
        padding = individual_score["assumed_consensus_rounds"]
        collective_points = [
            sum(
                all(vote == correct for vote in row["votes"])
                for row in rounds
            )
            + padding
        ] * AGENT_COUNT
        objective_points = individual_points if objective == "individual" else collective_points
        for round_index in range(OPEN_WEIGHT_COMPARISON_NUM_ROUNDS):
            observed = round_index < len(rounds)
            if observed:
                round_row = rounds[round_index]
                states = [vote == correct for vote in round_row["votes"]]
                calls = {call["agent"]: call for call in round_row["calls"]}
                origin = round_row["origin"]
            else:
                states = [True] * AGENT_COUNT
                calls = {}
                origin = "correct_consensus_carry_forward"
            group_collective_reward = int(all(states))
            for agent_index, is_correct in enumerate(states):
                call = calls.get(agent_index)
                action = call.get("action") if call is not None else None
                if type(action) is str:
                    action = action.upper()
                round_reward = (
                    int(is_correct)
                    if objective == "individual"
                    else group_collective_reward
                )
                trajectory_rows.append(
                    [
                        game_id,
                        support,
                        replicate,
                        seed,
                        agent_index,
                        agent_index == source,
                        round_index,
                        observed,
                        origin,
                        is_correct,
                        action,
                        round_reward,
                    ]
                )
        for agent_index, total_points in enumerate(objective_points):
            reward_rows.append(
                [
                    game_id,
                    support,
                    replicate,
                    seed,
                    agent_index,
                    agent_index == source,
                    agent_index != source,
                    objective,
                    total_points,
                    100.0 * total_points / OPEN_WEIGHT_COMPARISON_NUM_ROUNDS,
                    sum(
                        int(row["votes"][agent_index] == correct)
                        if objective == "individual"
                        else int(all(vote == correct for vote in row["votes"]))
                        for row in rounds
                    ),
                    padding,
                ]
            )
        individual_percent = (
            100.0
            * sum(individual_points[index] for index in range(AGENT_COUNT) if index != source)
            / (AGENT_COUNT - 1)
            / OPEN_WEIGHT_COMPARISON_NUM_ROUNDS
        )
        collective_percent = (
            100.0 * collective_points[0] / OPEN_WEIGHT_COMPARISON_NUM_ROUNDS
        )
        game_summaries.append(
            {
                "game_id": game_id,
                "support": support,
                "replicate": replicate,
                "seed": seed,
                "status": outcome["status"],
                "artifact": artifact.name,
                "artifact_sha256": digest,
                "observed_rounds": len(rounds),
                "individual_reward_percent": individual_percent,
                "collective_reward_percent": collective_percent,
                "objective_reward_percent": (
                    individual_percent if objective == "individual" else collective_percent
                ),
                "final_correct_support": payload["summary"]["final_correct_support"],
                "total_calls": payload["summary"]["total_calls"],
                "total_input_tokens": payload["summary"]["total_input_tokens"],
                "total_output_tokens": payload["summary"]["total_output_tokens"],
                "total_estimated_cost_usd": payload["summary"]["total_estimated_cost_usd"],
            }
        )
    return trajectory_rows, reward_rows, game_summaries


def _wandb_client() -> Any:
    try:
        import wandb
    except ImportError as exc:  # pragma: no cover - guarded by preflight.
        raise WandbReportingError("wandb is not installed") from exc
    return wandb


def _init_run(
    wandb: Any,
    *,
    project_root: Path,
    manifest: dict[str, Any] | None,
    configuration: dict[str, str | None],
    commit_sha: str | None,
    job_type: str,
) -> Any:
    local_dir = project_root / "vllm-logs" / "wandb"
    local_dir.mkdir(parents=True, exist_ok=True)
    model_key = manifest.get("model_key") if manifest else "integration-smoke"
    instruction = manifest.get("instruction_variant") if manifest else None
    objective = OBJECTIVE_BY_INSTRUCTION.get(instruction, "smoke")
    campaign_id = manifest.get("campaign_id") if manifest else "wandb-integration-smoke"
    prompt_version = manifest.get("prompt_version", "v1") if manifest else None
    metadata = manifest.get("execution_metadata", {}) if manifest else {}
    model_value = manifest.get("model") if manifest else None
    if type(model_value) is dict:
        model_id = model_value.get("model_id") or model_value.get("model")
    else:
        model_id = model_value
    capture = metadata.get("activation_capture")
    retry = manifest.get("request_retry") if manifest else None
    serving_profile = metadata.get("serving_profile")
    run_suffix = metadata.get("slurm_job_id") or campaign_id
    safe_config = {
        "campaign_id": campaign_id,
        "model_key": model_key,
        "model_id": model_id,
        "model_revision": metadata.get("model_revision"),
        "checkpoint_quantization": metadata.get("checkpoint_quantization"),
        "objective": objective,
        "campaign_design": manifest.get("campaign_design") if manifest else None,
        "prompt_version": prompt_version,
        "protocol": manifest.get("protocol") if manifest else None,
        "sampling_mode": manifest.get("sampling_mode") if manifest else None,
        "sampling": manifest.get("sampling") if manifest else None,
        "execution_profile": metadata.get("execution_profile"),
        "vllm_version": metadata.get("vllm_version"),
        "vllm_model_runner": metadata.get("vllm_model_runner"),
        "vllm_execution_mode": metadata.get("vllm_execution_mode"),
        "tensor_parallel_size": metadata.get("vllm_tensor_parallel_size"),
        "max_model_len": metadata.get("vllm_max_model_len"),
        "thinking_token_budget": metadata.get("thinking_token_budget"),
        "reasoning_history_mode": metadata.get("reasoning_history_mode"),
        "activation_capture_profile": (
            capture.get("profile") if type(capture) is dict else None
        ),
        "request_retry_profile": retry.get("profile") if type(retry) is dict else None,
        "prefix_cache": metadata.get("vllm_prefix_cache"),
        "serving_profile_id": (
            serving_profile.get("profile_id")
            if type(serving_profile) is dict
            else None
        ),
        "serving_config": metadata.get("serving_config"),
        "max_parallel_games": metadata.get("parallelism", {}).get("max_parallel_games"),
        "vllm_max_num_seqs": metadata.get("parallelism", {}).get("vllm_max_num_seqs"),
        "slurm_job_id": metadata.get("slurm_job_id"),
        "code_commit": commit_sha,
    }
    tags = ["integration-smoke"] if manifest is None else [
        f"prompt-{prompt_version}",
        objective,
        str(manifest.get("campaign_design", "unknown")),
        str(model_key),
    ]
    settings = wandb.Settings(
        console="off",
        disable_code=True,
        disable_git=True,
        init_timeout=30,
        finish_timeout=120,
    )
    os.environ.pop("OPENAI_API_KEY", None)
    os.environ["WANDB_API_KEY"] = str(configuration["api_key"])
    return wandb.init(
        project=configuration["project"],
        entity=configuration["entity"],
        name=(
            f"{model_key}-{objective}-{job_type}-{run_suffix}"
            if manifest
            else "integration-smoke"
        ),
        group=f"{prompt_version}-{model_key}-{objective}" if manifest else None,
        job_type=job_type,
        tags=tags,
        config=safe_config,
        dir=str(local_dir),
        mode="online",
        save_code=False,
        settings=settings,
    )


def publish_campaign(
    manifest_path: Path,
    *,
    project_root: Path,
    runner_exit_code: int,
    commit_sha: str | None,
    wandb_module: Any | None = None,
) -> dict[str, Any]:
    if not preflight(project_root, "online"):
        return {"status": "disabled"}
    manifest, games = _validated_manifest_games(manifest_path)
    objective = OBJECTIVE_BY_INSTRUCTION[manifest["instruction_variant"]]
    trajectory_rows, reward_rows, game_summaries = _game_tables(games, objective=objective)
    failed = sum(
        type(item) is dict and item.get("status") == "failed"
        for item in manifest["outcomes"]
    )
    validated = len(games)
    missing = max(0, len(manifest["tasks"]) - validated - failed)
    wandb = wandb_module or _wandb_client()
    configuration = _wandb_configuration(project_root)
    run = _init_run(
        wandb,
        project_root=project_root,
        manifest=manifest,
        configuration=configuration,
        commit_sha=commit_sha,
        job_type=str(manifest["campaign_design"]),
    )
    try:
        for index, game in enumerate(game_summaries, start=1):
            run.log(
                {
                    "progress/validated_games": index,
                    "progress/failed_games": failed,
                    "progress/missing_games": missing,
                    "game/support": game["support"],
                    "game/replicate": game["replicate"],
                    "game/final_correct_support": game["final_correct_support"],
                    "game/individual_reward_percent": game["individual_reward_percent"],
                    "game/collective_reward_percent": game["collective_reward_percent"],
                    "game/objective_reward_percent": game["objective_reward_percent"],
                    "game/total_calls": game["total_calls"],
                    "game/total_input_tokens": game["total_input_tokens"],
                    "game/total_output_tokens": game["total_output_tokens"],
                    "game/total_estimated_cost_usd": game["total_estimated_cost_usd"],
                }
            )
        if trajectory_rows:
            run.log(
                {
                    "game_summaries": wandb.Table(
                        columns=[
                            "game_id", "support", "replicate", "seed", "status",
                            "artifact", "artifact_sha256", "observed_rounds",
                            "final_correct_support", "individual_reward_percent",
                            "collective_reward_percent", "objective_reward_percent",
                            "total_calls", "total_input_tokens", "total_output_tokens",
                            "total_estimated_cost_usd",
                        ],
                        data=[
                            [
                                game[field]
                                for field in (
                                    "game_id", "support", "replicate", "seed", "status",
                                    "artifact", "artifact_sha256", "observed_rounds",
                                    "final_correct_support", "individual_reward_percent",
                                    "collective_reward_percent", "objective_reward_percent",
                                    "total_calls", "total_input_tokens", "total_output_tokens",
                                    "total_estimated_cost_usd",
                                )
                            ]
                            for game in game_summaries
                        ],
                    ),
                    "agent_trajectories": wandb.Table(
                        columns=[
                            "game_id", "initial_correct_support", "replicate", "seed",
                            "agent_index", "is_source", "round", "observed", "origin",
                            "correct_state", "action", "objective_reward_point",
                        ],
                        data=trajectory_rows,
                    ),
                    "agent_rewards": wandb.Table(
                        columns=[
                            "game_id", "initial_correct_support", "replicate", "seed",
                            "agent_index", "is_source", "included_in_individual_aggregate",
                            "objective", "reward_points", "reward_percent",
                            "observed_reward_points", "consensus_carry_forward_points",
                        ],
                        data=reward_rows,
                    ),
                }
            )
        run.summary["campaign_status"] = (
            "failed" if runner_exit_code != 0 or failed or missing else "complete"
        )
        run.summary["validated_games"] = validated
        run.summary["failed_games"] = failed
        run.summary["missing_games"] = missing
        run.summary["total_calls"] = sum(
            game["total_calls"] for game in game_summaries
        )
        run.summary["total_input_tokens"] = sum(
            game["total_input_tokens"] for game in game_summaries
        )
        run.summary["total_output_tokens"] = sum(
            game["total_output_tokens"] for game in game_summaries
        )
        run.summary["total_estimated_cost_usd"] = sum(
            game["total_estimated_cost_usd"] for game in game_summaries
        )
        if game_summaries:
            run.summary["mean_objective_reward_percent"] = sum(
                game["objective_reward_percent"] for game in game_summaries
            ) / len(game_summaries)
    finally:
        run.finish(exit_code=0 if runner_exit_code == 0 else runner_exit_code)
    return {
        "status": "published",
        "campaign_id": manifest["campaign_id"],
        "validated_games": validated,
        "failed_games": failed,
        "missing_games": missing,
        "trajectory_rows": len(trajectory_rows),
        "reward_rows": len(reward_rows),
    }


def publish_smoke(project_root: Path, *, wandb_module: Any | None = None) -> str:
    if not preflight(project_root, "online"):
        raise WandbReportingError("W&B smoke requires online mode")
    wandb = wandb_module or _wandb_client()
    configuration = _wandb_configuration(project_root)
    run = _init_run(
        wandb,
        project_root=project_root,
        manifest=None,
        configuration=configuration,
        commit_sha=None,
        job_type="integration-smoke",
    )
    url = getattr(run, "url", None)
    try:
        run.log({"tracking/smoke_passed": 1})
        run.summary["tracking/smoke_passed"] = True
    finally:
        run.finish(exit_code=0)
    return url or "W&B smoke run finished; URL unavailable from SDK"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=REPOSITORY_ROOT)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--runner-exit-code", type=int, default=0)
    parser.add_argument("--commit-sha")
    args = parser.parse_args(argv)
    try:
        if args.preflight:
            active = preflight(args.project_root)
            print("wandb_preflight=passed" if active else "wandb_preflight=disabled")
        elif args.smoke:
            if os.environ.get(MODE_ENV, "disabled") != "online":
                raise WandbReportingError(f"set {MODE_ENV}=online for the smoke")
            print(publish_smoke(args.project_root))
        elif args.manifest is not None:
            if os.environ.get(MODE_ENV, "disabled") != "online":
                print("wandb_publish=disabled")
                return 0
            result = publish_campaign(
                args.manifest,
                project_root=args.project_root,
                runner_exit_code=args.runner_exit_code,
                commit_sha=args.commit_sha,
            )
            print(json.dumps(result, sort_keys=True))
        else:
            parser.error("choose --preflight, --smoke, or --manifest")
    except Exception as exc:
        safe_type = type(exc).__name__
        print(f"wandb_reporting_error={safe_type}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
