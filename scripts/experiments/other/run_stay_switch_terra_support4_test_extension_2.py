#!/usr/bin/env python3
"""Run a third held-out ten-trial Terra batch from 6 wrong / 4 correct at R0."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import os
import sys
from pathlib import Path

from consensus_dynamics.core import DEFAULT_MAX_COST_USD, load_env_file
from consensus_dynamics.paths import REPOSITORY_ROOT, RESULTS_ROOT
from consensus_dynamics.experiment import PROTOCOL
from scripts.experiments.main import run_stay_switch_initial_support_grid as base
from scripts.experiments.other import (
    run_stay_switch_terra_support4_test_extension as second_test_set,
)


CAMPAIGN_ID = "stay-switch-terra-support-04-test-extension-2-20260820"
MODEL_SLUG = "terra"
MODEL = "gpt-5.6-terra"
INITIAL_CORRECT_SUPPORT = 4
NUM_ROUNDS = 15
POST_CONSENSUS_ROUNDS = 0
SEED_NAMESPACE = "stay-switch-terra-support-04-held-out-test-batch-3-v1"


def derive_seed(run: int) -> int:
    digest = hashlib.sha256(f"{SEED_NAMESPACE}:{run}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


TEST_EXTENSION_SEEDS = tuple(derive_seed(run) for run in range(21, 31))
EARLIER_STAY_SWITCH_SEEDS = set(second_test_set.EARLIER_STAY_SWITCH_SEEDS) | set(
    second_test_set.TEST_EXTENSION_SEEDS
)
DEFAULT_MAX_WORKERS = 2
RESULTS_DIR = RESULTS_ROOT


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def artifact_path(*, run: int, seed: int) -> Path:
    return RESULTS_DIR / f"{CAMPAIGN_ID}-terra-test-{run:02d}-seed-{seed}.json"


def build_tasks() -> tuple[base.GridTask, ...]:
    if len(TEST_EXTENSION_SEEDS) != 10 or len(set(TEST_EXTENSION_SEEDS)) != 10:
        raise RuntimeError("the test extension must contain exactly ten unique seeds")
    if 0 in TEST_EXTENSION_SEEDS or set(TEST_EXTENSION_SEEDS) & EARLIER_STAY_SWITCH_SEEDS:
        raise RuntimeError("test-extension seeds must be disjoint from all prior runs")
    return tuple(
        base.GridTask(
            model_slug=MODEL_SLUG,
            model=MODEL,
            initial_correct_support=INITIAL_CORRECT_SUPPORT,
            replicate=run,
            seed=seed,
            output_path=artifact_path(run=run, seed=seed),
        )
        for run, seed in zip(range(21, 31), TEST_EXTENSION_SEEDS, strict=True)
    )


def manifest_template(
    tasks: tuple[base.GridTask, ...], *, max_workers: int, max_cost_usd: float
) -> dict[str, object]:
    return {
        "campaign_id": CAMPAIGN_ID,
        "started_at": utc_now(),
        "purpose": "Third held-out Terra test batch from an assigned 6-wrong/4-correct state.",
        "split": "held_out_test_extension",
        "extends_test_set": second_test_set.CAMPAIGN_ID,
        "excluded_from_aggregate": "stay-switch-terra-support-grid-3-replicates-20260820",
        "protocol": PROTOCOL,
        "model": MODEL,
        "seed_generation": {
            "method": "sha256 first eight bytes, masked to 63 bits",
            "namespace": SEED_NAMESPACE,
            "runs": list(range(21, 31)),
        },
        "test_extension_seeds": list(TEST_EXTENSION_SEEDS),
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
