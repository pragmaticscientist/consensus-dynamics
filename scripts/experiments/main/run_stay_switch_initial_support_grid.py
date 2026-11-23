#!/usr/bin/env python3
"""Run the three-replicate main Terra stay/switch support grid.

Each run starts from an externally assigned state with exactly 1 through 10
agents holding the correct opinion. The three frozen seeds are reused across
support levels. Whole games run in a bounded outer thread pool; each game itself
retains the protocol's synchronous ten-agent action calls.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

from consensus_dynamics.core import (
    DEFAULT_MAX_COST_USD,
    MODEL_PRICING,
    NUM_AGENTS,
    load_env_file,
)
from consensus_dynamics.paths import REPOSITORY_ROOT, RESULTS_ROOT
from consensus_dynamics.storage import temporary_sibling
from consensus_dynamics.experiment import (
    DEFAULT_INFORMATION_VARIANT,
    LEGACY_INSTRUCTION_VARIANT as DEFAULT_INSTRUCTION_VARIANT,
    LEGACY_PROMPT_VERSION as DEFAULT_PROMPT_VERSION,
    DEFAULT_REASONING_SUMMARY,
    INITIALIZATION_EXACT_CORRECT_SUPPORT,
    PROTOCOL,
    StaySwitchResponsesClient,
    protocol_for_variants,
    run_stay_switch_experiment,
)
from consensus_dynamics.validation import (
    ValidationError,
    load_artifact,
    validate_artifact,
)


CAMPAIGN_ID = "stay-switch-terra-main-support-grid-v1"
NUM_ROUNDS = 15
POST_CONSENSUS_ROUNDS = 0
REPLICATE_SEEDS = (
    1861311157242295567,
    5815203405490450391,
    6605978262107002814,
)
MODELS = (
    ("terra", "gpt-5.6-terra"),
)
DEFAULT_MAX_WORKERS = 2
RESULTS_DIR = RESULTS_ROOT


@dataclasses.dataclass(frozen=True)
class GridTask:
    model_slug: str
    model: str
    initial_correct_support: int
    replicate: int
    seed: int
    output_path: Path
    information_variant: str = DEFAULT_INFORMATION_VARIANT
    instruction_variant: str = DEFAULT_INSTRUCTION_VARIANT
    prompt_version: str = DEFAULT_PROMPT_VERSION


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(path)
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def artifact_path(
    *, model_slug: str, initial_correct_support: int, replicate: int, seed: int
) -> Path:
    return RESULTS_DIR / (
        f"{CAMPAIGN_ID}-{model_slug}-support-{initial_correct_support:02d}-"
        f"rep-{replicate:02d}-seed-{seed}.json"
    )


def build_tasks(
    replicate_seeds: tuple[int, ...] = REPLICATE_SEEDS,
) -> tuple[GridTask, ...]:
    if not replicate_seeds:
        raise ValueError("at least one replicate seed is required")
    if len(set(replicate_seeds)) != len(replicate_seeds):
        raise ValueError("replicate seeds must be unique")
    tasks: list[GridTask] = []
    for initial_correct_support in range(1, NUM_AGENTS + 1):
        for replicate, seed in enumerate(replicate_seeds, 1):
            for model_slug, model in MODELS:
                tasks.append(
                    GridTask(
                        model_slug=model_slug,
                        model=model,
                        initial_correct_support=initial_correct_support,
                        replicate=replicate,
                        seed=seed,
                        output_path=artifact_path(
                            model_slug=model_slug,
                            initial_correct_support=initial_correct_support,
                            replicate=replicate,
                            seed=seed,
                        ),
                    )
                )
    return tuple(tasks)


def validate_task_artifact(task: GridTask) -> dict[str, Any]:
    result = load_artifact(task.output_path)
    validate_artifact(result, label=str(task.output_path))
    config = result["config"]
    expected = {
        "model": task.model,
        "num_rounds": NUM_ROUNDS,
        "post_consensus_rounds": None if task.prompt_version == "v7" else POST_CONSENSUS_ROUNDS,
        "initialization": INITIALIZATION_EXACT_CORRECT_SUPPORT,
        "initial_correct_support": task.initial_correct_support,
    }
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValidationError(
                f"{task.output_path}: config {field} is {config.get(field)!r}, "
                f"expected {value!r}"
            )
    if (
        result.get("protocol")
        != protocol_for_variants(
            task.information_variant,
            task.instruction_variant,
            prompt_version=task.prompt_version,
        )
        or result.get("seed") != task.seed
    ):
        raise ValidationError(f"{task.output_path}: artifact identity does not match task")
    if config.get("information_variant", DEFAULT_INFORMATION_VARIANT) != task.information_variant:
        raise ValidationError(
            f"{task.output_path}: information variant does not match task"
        )
    if (
        config.get("instruction_variant", DEFAULT_INSTRUCTION_VARIANT)
        != task.instruction_variant
    ):
        raise ValidationError(
            f"{task.output_path}: instruction variant does not match task"
        )
    if config.get("prompt_version", DEFAULT_PROMPT_VERSION) != task.prompt_version:
        raise ValidationError(f"{task.output_path}: prompt version does not match task")
    return result


def task_record(task: GridTask) -> dict[str, Any]:
    record = {
        "model_slug": task.model_slug,
        "model": task.model,
        "initial_correct_support": task.initial_correct_support,
        "replicate": task.replicate,
        "seed": task.seed,
        "output": task.output_path.as_posix(),
        "information_variant": task.information_variant,
        "instruction_variant": task.instruction_variant,
    }
    record["prompt_version"] = task.prompt_version
    return record


def run_task(task: GridTask, api_key: str, max_cost_usd: float) -> dict[str, Any]:
    if task.output_path.is_file():
        result = validate_task_artifact(task)
        return {
            **task_record(task),
            "status": "already_complete",
            "summary": result["summary"],
        }
    client = StaySwitchResponsesClient(
        api_key,
        model=task.model,
        reasoning_summary=DEFAULT_REASONING_SUMMARY,
    )
    result = run_stay_switch_experiment(
        client,
        seed=task.seed,
        output_path=task.output_path,
        model=task.model,
        max_cost_usd=max_cost_usd,
        num_rounds=NUM_ROUNDS,
        reasoning_summary=DEFAULT_REASONING_SUMMARY,
        post_consensus_rounds=None if task.prompt_version == "v7" else POST_CONSENSUS_ROUNDS,
        initialization=INITIALIZATION_EXACT_CORRECT_SUPPORT,
        initial_correct_support=task.initial_correct_support,
        information_variant=task.information_variant,
        instruction_variant=task.instruction_variant,
        prompt_version=task.prompt_version,
    )
    validate_task_artifact(task)
    return {**task_record(task), "status": "complete", "summary": result["summary"]}


def manifest_template(
    tasks: tuple[GridTask, ...],
    *,
    replicate_seeds: tuple[int, ...],
    max_workers: int,
    max_cost_usd: float,
) -> dict[str, Any]:
    return {
        "campaign_id": CAMPAIGN_ID,
        "started_at": utc_now(),
        "purpose": (
            "Three Terra runs for every possible initial correct-support level "
            "in the assigned-state stay/switch protocol."
        ),
        "protocol": PROTOCOL,
        "models": [model for _, model in MODELS],
        "initial_correct_support_levels": list(range(1, NUM_AGENTS + 1)),
        "replicate_seeds": list(replicate_seeds),
        "model_games": len(tasks),
        "config": {
            "num_agents": NUM_AGENTS,
            "num_rounds": NUM_ROUNDS,
            "post_consensus_rounds": POST_CONSENSUS_ROUNDS,
            "initialization": INITIALIZATION_EXACT_CORRECT_SUPPORT,
            "information_variant": DEFAULT_INFORMATION_VARIANT,
            "instruction_variant": DEFAULT_INSTRUCTION_VARIANT,
            "max_cost_usd_per_game": max_cost_usd,
            "outer_parallel_games": max_workers,
            "maximum_simultaneous_api_calls": max_workers * NUM_AGENTS,
        },
        "tasks": [task_record(task) for task in tasks],
        "outcomes": [],
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD)
    parser.add_argument(
        "--replicates",
        type=int,
        choices=range(1, len(REPLICATE_SEEDS) + 1),
        default=len(REPLICATE_SEEDS),
        help="number of the precommitted replicate seeds to run",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.max_workers <= 0:
        raise SystemExit("--max-workers must be positive")
    if args.max_cost_usd <= 0:
        raise SystemExit("--max-cost-usd must be positive")
    replicate_seeds = REPLICATE_SEEDS[: args.replicates]
    tasks = build_tasks(replicate_seeds)
    manifest_path = RESULTS_DIR / f"{CAMPAIGN_ID}-campaign.json"
    manifest = manifest_template(
        tasks,
        replicate_seeds=replicate_seeds,
        max_workers=args.max_workers,
        max_cost_usd=args.max_cost_usd,
    )
    print(f"campaign={CAMPAIGN_ID}")
    print(f"tasks={len(tasks)}")
    print(f"manifest={manifest_path}")
    if args.dry_run:
        print("dry_run=True; manifest not written")
        return 0
    atomic_write_json(manifest_path, manifest)

    load_env_file(REPOSITORY_ROOT / ".env")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is missing from the environment or .env")

    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(run_task, task, api_key, args.max_cost_usd): task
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
            atomic_write_json(manifest_path, manifest)
            print(
                f"{outcome['status']}: {task.model_slug} support="
                f"{task.initial_correct_support} rep={task.replicate}"
            )
    manifest["outcomes"].sort(
        key=lambda outcome: (
            outcome["initial_correct_support"],
            outcome["replicate"],
            outcome["model_slug"],
        )
    )
    manifest["finished_at"] = utc_now()
    manifest["failures"] = failures
    atomic_write_json(manifest_path, manifest)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
