#!/usr/bin/env python3
"""Run a held-out ten-trial Terra test set from 6 wrong / 4 correct at R0."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import os
import sys
from pathlib import Path

from consensus_dynamics.core import DEFAULT_MAX_COST_USD, load_env_file
from consensus_dynamics.paths import REPOSITORY_ROOT, RESULTS_ROOT
from consensus_dynamics.experiment import PROTOCOL
from scripts.experiments.main import run_stay_switch_initial_support_grid as base


CAMPAIGN_ID = "stay-switch-terra-support-04-test-set-20260820"
MODEL_SLUG = "terra"
MODEL = "gpt-5.6-terra"
INITIAL_CORRECT_SUPPORT = 4
NUM_ROUNDS = 15
POST_CONSENSUS_ROUNDS = 0
# These seeds are held out from all earlier stay/switch campaigns in this workspace.
TEST_SEEDS = (
    2498353670166955377,
    6846838996429878963,
    8129244697074781889,
    6439609146822317169,
    6728883460948605123,
    2395398345418860991,
    7200058058000281276,
    298016318659094249,
    8842976304262788939,
    152567206013833611,
)
EARLIER_STAY_SWITCH_SEEDS = {
    1861311157242295567,
    5815203405490450391,
    6605978262107002814,
}
DEFAULT_MAX_WORKERS = 2
RESULTS_DIR = RESULTS_ROOT


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def artifact_path(*, run: int, seed: int) -> Path:
    return RESULTS_DIR / f"{CAMPAIGN_ID}-terra-test-{run:02d}-seed-{seed}.json"


def build_tasks() -> tuple[base.GridTask, ...]:
    if len(TEST_SEEDS) != 10 or len(set(TEST_SEEDS)) != 10:
        raise RuntimeError("the test set must contain exactly ten unique seeds")
    if set(TEST_SEEDS) & EARLIER_STAY_SWITCH_SEEDS:
        raise RuntimeError("test-set seeds must be disjoint from earlier stay/switch runs")
    return tuple(
        base.GridTask(
            model_slug=MODEL_SLUG,
            model=MODEL,
            initial_correct_support=INITIAL_CORRECT_SUPPORT,
            replicate=run,
            seed=seed,
            output_path=artifact_path(run=run, seed=seed),
        )
        for run, seed in enumerate(TEST_SEEDS, 1)
    )


def manifest_template(
    tasks: tuple[base.GridTask, ...], *, max_workers: int, max_cost_usd: float
) -> dict[str, object]:
    return {
        "campaign_id": CAMPAIGN_ID,
        "started_at": utc_now(),
        "purpose": "Held-out Terra test set from an assigned 6-wrong/4-correct state.",
        "split": "held_out_test",
        "excluded_from_aggregate": "stay-switch-terra-support-grid-3-replicates-20260820",
        "protocol": PROTOCOL,
        "model": MODEL,
        "test_set_seeds": list(TEST_SEEDS),
        "model_games": len(tasks),
        "config": {
            "num_agents": 10,
            "num_rounds": NUM_ROUNDS,
            "post_consensus_rounds": POST_CONSENSUS_ROUNDS,
            "initial_correct_support": INITIAL_CORRECT_SUPPORT,
            "initial_wrong_support": 6,
            "max_cost_usd_per_game": max_cost_usd,
            "outer_parallel_games": max_workers,
            "maximum_simultaneous_api_calls": max_workers * 10,
        },
        "tasks": [base.task_record(task) for task in tasks],
        "outcomes": [],
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.max_workers <= 0:
        raise SystemExit("--max-workers must be positive")
    if args.max_cost_usd <= 0:
        raise SystemExit("--max-cost-usd must be positive")
    tasks = build_tasks()
    manifest_path = RESULTS_DIR / f"{CAMPAIGN_ID}-campaign.json"
    manifest = manifest_template(
        tasks, max_workers=args.max_workers, max_cost_usd=args.max_cost_usd
    )
    print(f"campaign={CAMPAIGN_ID}")
    print(f"tasks={len(tasks)}")
    print(f"manifest={manifest_path}")
    if args.dry_run:
        print("dry_run=True; manifest not written")
        return 0
    base.atomic_write_json(manifest_path, manifest)

    load_env_file(REPOSITORY_ROOT / ".env")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is missing from the environment or .env")

    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(base.run_task, task, api_key, args.max_cost_usd): task
            for task in tasks
        }
        for future in concurrent.futures.as_completed(futures):
            task = futures[future]
            try:
                outcome = future.result()
            except Exception as exc:
                failures += 1
                outcome = {
                    **base.task_record(task),
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            manifest["outcomes"].append(outcome)
            base.atomic_write_json(manifest_path, manifest)
            print(f"{outcome['status']}: Terra test run {task.replicate:02d}")
    manifest["outcomes"].sort(key=lambda outcome: outcome["replicate"])
    manifest["finished_at"] = utc_now()
    manifest["failures"] = failures
    base.atomic_write_json(manifest_path, manifest)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
