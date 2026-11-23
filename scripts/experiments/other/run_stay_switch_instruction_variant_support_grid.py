#!/usr/bin/env python3
"""Run a paired registered-instruction campaign for a model and design."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import os
import sys
from pathlib import Path

from consensus_dynamics.core import DEFAULT_MAX_COST_USD, NUM_AGENTS, load_env_file
from consensus_dynamics.experiment import (
    DEFAULT_PROMPT_VERSION,
    INFORMATION_VARIANT_BASELINE,
    INITIALIZATION_EXACT_CORRECT_SUPPORT,
    INSTRUCTION_VARIANT_BASELINE,
    INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
    PROMPT_VERSION_V1,
    PROMPT_VERSION_V2,
    PROMPT_VERSION_V2_SUBSAMPLE,
    PROMPT_VERSION_V3,
    PROMPT_VERSION_V4,
    PROMPT_VERSION_V5,
    PROMPT_VERSION_V7,
    PROMPT_VERSIONS,
    V2_SUBSAMPLE_SEED_SCHEME,
    V2_SUBSAMPLE_SIZE,
    protocol_for_variants,
)
from consensus_dynamics.paths import REPOSITORY_ROOT, RESULTS_ROOT
from scripts.experiments.main import run_stay_switch_initial_support_grid as base
from scripts.experiments.other import (
    run_stay_switch_terra_support4_test_extension as support4_batch_2,
    run_stay_switch_terra_support4_test_extension_2 as support4_batch_3,
    run_stay_switch_terra_support4_test_extension_3 as support4_batch_4,
    run_stay_switch_terra_support4_test_set as support4_batch_1,
)


MODEL_BY_SLUG = {
    "terra": "gpt-5.6-terra",
    "luna": "gpt-5.6-luna",
    "sol": "gpt-5.6-sol",
}
CAMPAIGN_VERSION_BY_INSTRUCTION_VARIANT = {
    INSTRUCTION_VARIANT_BASELINE: "v1",
    INSTRUCTION_VARIANT_INDIVIDUAL_GOAL: "v1",
}
CAMPAIGN_DESIGN_SUPPORT_GRID = "support_grid"
CAMPAIGN_DESIGN_WRONG_MAJORITY_HELDOUT = "wrong_majority_heldout"
CAMPAIGN_DESIGN_WRONG_MAJORITY_7_3 = "wrong_majority_7_3"
CAMPAIGN_DESIGN_WRONG_MAJORITY_8_2 = "wrong_majority_8_2"
CAMPAIGN_DESIGN_WRONG_MAJORITY_9_1 = "wrong_majority_9_1"
CAMPAIGN_DESIGN_WRONG_MAJORITY_SWEEP = "wrong_majority_sweep"
CAMPAIGN_DESIGNS = (
    CAMPAIGN_DESIGN_SUPPORT_GRID,
    CAMPAIGN_DESIGN_WRONG_MAJORITY_HELDOUT,
    CAMPAIGN_DESIGN_WRONG_MAJORITY_7_3,
    CAMPAIGN_DESIGN_WRONG_MAJORITY_8_2,
    CAMPAIGN_DESIGN_WRONG_MAJORITY_9_1,
)
REGISTERED_CAMPAIGN_DESIGNS = (
    *CAMPAIGN_DESIGNS,
    CAMPAIGN_DESIGN_WRONG_MAJORITY_SWEEP,
)
SEED_SET_PRIMARY = "primary"
SEED_SET_PRIMARY_REPS_06_10 = "primary_reps_06_10"
SEED_SET_BASELINE_EXTENSION_4 = "baseline_extension_4"
SEED_SET_SUPPORT_GRID_EXTENSION_REPS_04_12 = (
    "support_grid_extension_reps_04_12"
)
SEED_SETS = (
    SEED_SET_PRIMARY,
    SEED_SET_PRIMARY_REPS_06_10,
    SEED_SET_BASELINE_EXTENSION_4,
    SEED_SET_SUPPORT_GRID_EXTENSION_REPS_04_12,
)
NUM_ROUNDS = 15
POST_CONSENSUS_ROUNDS = 0
# Reuse the main grid's frozen seeds so every registered treatment is paired by
# source identity and initial assignment across models and instruction variants.
REPLICATE_SEEDS = base.REPLICATE_SEEDS
# Six new seeds frozen before collection for a balanced extension of the
# individual-goal support grid. Reusing each seed across all ten support levels
# preserves the paired-assignment structure of the original grid.
SUPPORT_GRID_EXTENSION_REPS_04_12_SEEDS = (
    489271635104827364,
    7381064927350182641,
    2150948763214509876,
    846205173649028517,
    6027834916502748392,
    3749162850473619285,
    907261438520617394,
    4518372061947358206,
    6793041857261940385,
)
# The active baseline comparison uses these three prespecified held-out batches.
# Reusing their seeds pairs source identity and the exact assigned R0 state while
# keeping every instruction treatment in a separate campaign and artifact path.
WRONG_MAJORITY_HELDOUT_SEEDS = (
    support4_batch_1.TEST_SEEDS
    + support4_batch_2.TEST_EXTENSION_SEEDS
    + support4_batch_3.TEST_EXTENSION_SEEDS
)
WRONG_MAJORITY_PRIMARY_REPS_06_10_SEEDS = WRONG_MAJORITY_HELDOUT_SEEDS[5:10]
WRONG_MAJORITY_BASELINE_CAMPAIGN_IDS = (
    support4_batch_1.CAMPAIGN_ID,
    support4_batch_2.CAMPAIGN_ID,
    support4_batch_3.CAMPAIGN_ID,
)
WRONG_MAJORITY_EXTENSION_4_SEEDS = support4_batch_4.TEST_EXTENSION_SEEDS
WRONG_MAJORITY_EXTENSION_4_BASELINE_CAMPAIGN_IDS = (support4_batch_4.CAMPAIGN_ID,)
WRONG_MAJORITY_INITIAL_CORRECT_SUPPORT = 4
# Reuse the first held-out batch's frozen seeds for the registered 8-wrong/2-correct
# design. This pairs seed, source identity, and correct state with the first ten
# support-4 runs while intentionally assigning a different exact R0 state.
WRONG_MAJORITY_8_2_SEEDS = WRONG_MAJORITY_HELDOUT_SEEDS[:10]
WRONG_MAJORITY_8_2_INITIAL_CORRECT_SUPPORT = 2
WRONG_MAJORITY_7_3_INITIAL_CORRECT_SUPPORT = 3
WRONG_MAJORITY_9_1_INITIAL_CORRECT_SUPPORT = 1
FIXED_WRONG_MAJORITY_SUPPORT_BY_DESIGN = {
    CAMPAIGN_DESIGN_WRONG_MAJORITY_HELDOUT: WRONG_MAJORITY_INITIAL_CORRECT_SUPPORT,
    CAMPAIGN_DESIGN_WRONG_MAJORITY_7_3: WRONG_MAJORITY_7_3_INITIAL_CORRECT_SUPPORT,
    CAMPAIGN_DESIGN_WRONG_MAJORITY_8_2: WRONG_MAJORITY_8_2_INITIAL_CORRECT_SUPPORT,
    CAMPAIGN_DESIGN_WRONG_MAJORITY_9_1: WRONG_MAJORITY_9_1_INITIAL_CORRECT_SUPPORT,
}
DEFAULT_MAX_WORKERS = 2
RESULTS_DIR = RESULTS_ROOT


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def validate_selection(
    model_slug: str,
    instruction_variant: str,
    campaign_design: str = CAMPAIGN_DESIGN_SUPPORT_GRID,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> None:
    if model_slug not in MODEL_BY_SLUG:
        raise ValueError(f"unsupported model slug: {model_slug!r}")
    if instruction_variant not in CAMPAIGN_VERSION_BY_INSTRUCTION_VARIANT:
        raise ValueError(
            f"unregistered campaign instruction variant: {instruction_variant!r}"
        )
    if campaign_design not in REGISTERED_CAMPAIGN_DESIGNS:
        raise ValueError(f"unsupported campaign design: {campaign_design!r}")
    if prompt_version == PROMPT_VERSION_V2_SUBSAMPLE:
        if campaign_design not in {
            CAMPAIGN_DESIGN_SUPPORT_GRID,
            CAMPAIGN_DESIGN_WRONG_MAJORITY_SWEEP,
        }:
            raise ValueError(
                "v2-subsample campaigns require support_grid or "
                "wrong_majority_sweep"
            )
    elif campaign_design == CAMPAIGN_DESIGN_WRONG_MAJORITY_SWEEP:
        raise ValueError("wrong_majority_sweep is registered only for v2-subsample")
    if (
        campaign_design == CAMPAIGN_DESIGN_SUPPORT_GRID
        and instruction_variant == INSTRUCTION_VARIANT_BASELINE
        and prompt_version == PROMPT_VERSION_V1
    ):
        raise ValueError(
            "the baseline support grid is canonical; use "
            "scripts.experiments.main.run_stay_switch_initial_support_grid"
        )
    protocol_for_variants(
        INFORMATION_VARIANT_BASELINE,
        instruction_variant,
        prompt_version=prompt_version,
    )


def validate_campaign_repetition(campaign_design: str, campaign_repetition: int) -> None:
    if campaign_repetition <= 0:
        raise ValueError("campaign repetition must be positive")
    if (
        campaign_design not in FIXED_WRONG_MAJORITY_SUPPORT_BY_DESIGN
        and campaign_repetition != 1
    ):
        raise ValueError(
            "campaign repetitions are only registered for fixed wrong-majority designs"
        )


def validate_seed_set(
    campaign_design: str, seed_set: str, campaign_repetition: int
) -> None:
    if seed_set not in SEED_SETS:
        raise ValueError(f"unsupported seed set: {seed_set!r}")
    if seed_set == SEED_SET_SUPPORT_GRID_EXTENSION_REPS_04_12:
        if campaign_design != CAMPAIGN_DESIGN_SUPPORT_GRID:
            raise ValueError("support-grid extension seeds require support_grid")
        return
    if campaign_design != CAMPAIGN_DESIGN_WRONG_MAJORITY_HELDOUT:
        if seed_set != SEED_SET_PRIMARY:
            raise ValueError("alternate seed sets require wrong_majority_heldout")
        return
    if seed_set != SEED_SET_PRIMARY and campaign_repetition != 1:
        raise ValueError("alternate seed sets cannot also be campaign repetitions")


def seeds_for_design(campaign_design: str, seed_set: str) -> tuple[int, ...]:
    if (
        campaign_design == CAMPAIGN_DESIGN_SUPPORT_GRID
        and seed_set == SEED_SET_SUPPORT_GRID_EXTENSION_REPS_04_12
    ):
        return SUPPORT_GRID_EXTENSION_REPS_04_12_SEEDS
    if campaign_design == CAMPAIGN_DESIGN_WRONG_MAJORITY_HELDOUT:
        if seed_set == SEED_SET_PRIMARY_REPS_06_10:
            return WRONG_MAJORITY_PRIMARY_REPS_06_10_SEEDS
        if seed_set == SEED_SET_BASELINE_EXTENSION_4:
            return WRONG_MAJORITY_EXTENSION_4_SEEDS
        return WRONG_MAJORITY_HELDOUT_SEEDS
    if campaign_design in {
        CAMPAIGN_DESIGN_WRONG_MAJORITY_7_3,
        CAMPAIGN_DESIGN_WRONG_MAJORITY_8_2,
        CAMPAIGN_DESIGN_WRONG_MAJORITY_9_1,
        CAMPAIGN_DESIGN_WRONG_MAJORITY_SWEEP,
    }:
        return WRONG_MAJORITY_8_2_SEEDS
    return REPLICATE_SEEDS


def baseline_campaign_ids_for_seed_set(seed_set: str) -> tuple[str, ...]:
    if seed_set == SEED_SET_PRIMARY_REPS_06_10:
        return (support4_batch_1.CAMPAIGN_ID,)
    if seed_set == SEED_SET_BASELINE_EXTENSION_4:
        return WRONG_MAJORITY_EXTENSION_4_BASELINE_CAMPAIGN_IDS
    return WRONG_MAJORITY_BASELINE_CAMPAIGN_IDS


def campaign_id(
    *,
    model_slug: str,
    instruction_variant: str,
    campaign_design: str = CAMPAIGN_DESIGN_SUPPORT_GRID,
    campaign_repetition: int = 1,
    seed_set: str = SEED_SET_PRIMARY,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> str:
    validate_selection(
        model_slug, instruction_variant, campaign_design, prompt_version
    )
    validate_campaign_repetition(campaign_design, campaign_repetition)
    validate_seed_set(campaign_design, seed_set, campaign_repetition)
    instruction_slug = instruction_variant.replace("_", "-")
    if prompt_version in (
        PROMPT_VERSION_V2,
        PROMPT_VERSION_V2_SUBSAMPLE,
        PROMPT_VERSION_V3,
        PROMPT_VERSION_V4,
        PROMPT_VERSION_V5,
        PROMPT_VERSION_V7,
    ):
        objective = (
            "collective"
            if instruction_variant == INSTRUCTION_VARIANT_BASELINE
            else "individual"
        )
        if campaign_design == CAMPAIGN_DESIGN_SUPPORT_GRID:
            stem = f"stay-switch-{model_slug}-{objective}-objective-support-grid"
        elif campaign_design == CAMPAIGN_DESIGN_WRONG_MAJORITY_SWEEP:
            stem = (
                f"stay-switch-{model_slug}-{objective}-objective-"
                "wrong-majority-sweep"
            )
        else:
            support = FIXED_WRONG_MAJORITY_SUPPORT_BY_DESIGN[campaign_design]
            stem = (
                f"stay-switch-{model_slug}-{objective}-objective-support-"
                f"{support:02d}-wrong-majority"
            )
        # Retain all historical v2 IDs. New v3/v4/v5 treatments distinguish
        # repetitions and alternate seed schedules from their primary campaign.
        if prompt_version in (PROMPT_VERSION_V3, PROMPT_VERSION_V4, PROMPT_VERSION_V5, PROMPT_VERSION_V7):
            if seed_set != SEED_SET_PRIMARY:
                stem += f"-{seed_set.replace('_', '-')}"
            if campaign_repetition > 1:
                stem += f"-repeat-{campaign_repetition:02d}"
        return f"{stem}-{prompt_version}"
    version = CAMPAIGN_VERSION_BY_INSTRUCTION_VARIANT[instruction_variant]
    if campaign_design in FIXED_WRONG_MAJORITY_SUPPORT_BY_DESIGN:
        initial_correct_support = FIXED_WRONG_MAJORITY_SUPPORT_BY_DESIGN[
            campaign_design
        ]
        stem = (
            f"stay-switch-{model_slug}-{instruction_slug}-"
            f"support-{initial_correct_support:02d}-heldout"
        )
        if seed_set == SEED_SET_PRIMARY_REPS_06_10:
            return f"{stem}-extension-reps-06-10-{version}"
        if seed_set == SEED_SET_BASELINE_EXTENSION_4:
            return f"{stem}-extension-04-{version}"
        if campaign_repetition > 1:
            return f"{stem}-repeat-{campaign_repetition:02d}-{version}"
        return f"{stem}-{version}"
    stem = f"stay-switch-{model_slug}-{instruction_slug}-support-grid"
    if seed_set == SEED_SET_SUPPORT_GRID_EXTENSION_REPS_04_12:
        return f"{stem}-extension-reps-04-12-{version}"
    return f"{stem}-{version}"


def artifact_path(
    *,
    model_slug: str,
    instruction_variant: str,
    initial_correct_support: int,
    replicate: int,
    seed: int,
    campaign_design: str = CAMPAIGN_DESIGN_SUPPORT_GRID,
    campaign_repetition: int = 1,
    seed_set: str = SEED_SET_PRIMARY,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> Path:
    selected_campaign = campaign_id(
        model_slug=model_slug,
        instruction_variant=instruction_variant,
        campaign_design=campaign_design,
        campaign_repetition=campaign_repetition,
        seed_set=seed_set,
        prompt_version=prompt_version,
    )
    return RESULTS_DIR / (
        f"{selected_campaign}-{model_slug}-support-{initial_correct_support:02d}-"
        f"rep-{replicate:02d}-seed-{seed}.json"
    )


def build_tasks(
    *,
    model_slug: str,
    instruction_variant: str,
    campaign_design: str = CAMPAIGN_DESIGN_SUPPORT_GRID,
    campaign_repetition: int = 1,
    seed_set: str = SEED_SET_PRIMARY,
    replicate_seeds: tuple[int, ...] | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> tuple[base.GridTask, ...]:
    validate_selection(
        model_slug, instruction_variant, campaign_design, prompt_version
    )
    validate_campaign_repetition(campaign_design, campaign_repetition)
    validate_seed_set(campaign_design, seed_set, campaign_repetition)
    available_seeds = seeds_for_design(campaign_design, seed_set)
    if replicate_seeds is None:
        replicate_seeds = available_seeds
    if not replicate_seeds:
        raise ValueError("at least one replicate seed is required")
    if len(set(replicate_seeds)) != len(replicate_seeds):
        raise ValueError("replicate seeds must be unique")
    if replicate_seeds != available_seeds[: len(replicate_seeds)]:
        raise ValueError(
            f"replicate seeds must be a prefix of the paired {campaign_design} design"
        )
    model = MODEL_BY_SLUG[model_slug]
    if campaign_design == CAMPAIGN_DESIGN_WRONG_MAJORITY_SWEEP:
        initial_support_levels = range(1, 5)
    elif campaign_design in FIXED_WRONG_MAJORITY_SUPPORT_BY_DESIGN:
        initial_support_levels = (
            FIXED_WRONG_MAJORITY_SUPPORT_BY_DESIGN[campaign_design],
        )
    else:
        initial_support_levels = range(1, NUM_AGENTS + 1)
    first_replicate = {
        SEED_SET_PRIMARY: 1,
        SEED_SET_PRIMARY_REPS_06_10: 6,
        SEED_SET_BASELINE_EXTENSION_4: 31,
        SEED_SET_SUPPORT_GRID_EXTENSION_REPS_04_12: 4,
    }[seed_set]
    return tuple(
        base.GridTask(
            model_slug=model_slug,
            model=model,
            initial_correct_support=initial_correct_support,
            replicate=replicate,
            seed=seed,
            output_path=artifact_path(
                model_slug=model_slug,
                instruction_variant=instruction_variant,
                initial_correct_support=initial_correct_support,
                replicate=replicate,
                seed=seed,
                campaign_design=campaign_design,
                campaign_repetition=campaign_repetition,
                seed_set=seed_set,
                prompt_version=prompt_version,
            ),
            information_variant=INFORMATION_VARIANT_BASELINE,
            instruction_variant=instruction_variant,
            prompt_version=prompt_version,
        )
        for initial_correct_support in initial_support_levels
        for replicate, seed in enumerate(replicate_seeds, first_replicate)
    )


def manifest_template(
    tasks: tuple[base.GridTask, ...],
    *,
    model_slug: str,
    instruction_variant: str,
    replicate_seeds: tuple[int, ...],
    max_workers: int,
    max_cost_usd: float,
    campaign_design: str = CAMPAIGN_DESIGN_SUPPORT_GRID,
    campaign_repetition: int = 1,
    seed_set: str = SEED_SET_PRIMARY,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> dict[str, object]:
    validate_selection(
        model_slug, instruction_variant, campaign_design, prompt_version
    )
    validate_campaign_repetition(campaign_design, campaign_repetition)
    validate_seed_set(campaign_design, seed_set, campaign_repetition)
    model = MODEL_BY_SLUG[model_slug]
    selected_campaign = campaign_id(
        model_slug=model_slug,
        instruction_variant=instruction_variant,
        campaign_design=campaign_design,
        campaign_repetition=campaign_repetition,
        seed_set=seed_set,
        prompt_version=prompt_version,
    )
    initial_support_levels = sorted(
        {task.initial_correct_support for task in tasks}
    )
    manifest: dict[str, object] = {
        "campaign_id": selected_campaign,
        "started_at": utc_now(),
        "purpose": (
            f"Paired {model} {campaign_design} runs using the registered "
            f"{instruction_variant} instructions."
        ),
        "protocol": protocol_for_variants(
            INFORMATION_VARIANT_BASELINE,
            instruction_variant,
            prompt_version=prompt_version,
        ),
        "baseline_protocol_for_pairing": protocol_for_variants(
            INFORMATION_VARIANT_BASELINE,
            INSTRUCTION_VARIANT_INDIVIDUAL_GOAL if prompt_version == "v7" else INSTRUCTION_VARIANT_BASELINE,
            prompt_version=prompt_version,
        ),
        "information_variant": INFORMATION_VARIANT_BASELINE,
        "instruction_variant": instruction_variant,
        "campaign_design": campaign_design,
        "campaign_repetition": campaign_repetition,
        "seed_set": seed_set,
        "model_slug": model_slug,
        "model": model,
        "initial_correct_support_levels": initial_support_levels,
        "replicate_seeds": list(replicate_seeds),
        "model_games": len(tasks),
        "config": {
            "num_agents": NUM_AGENTS,
            "num_rounds": NUM_ROUNDS,
            "post_consensus_rounds": None if prompt_version == "v7" else POST_CONSENSUS_ROUNDS,
            "initialization": INITIALIZATION_EXACT_CORRECT_SUPPORT,
            "information_variant": INFORMATION_VARIANT_BASELINE,
            "instruction_variant": instruction_variant,
            "prompt_version": prompt_version,
            "max_cost_usd_per_game": max_cost_usd,
            "outer_parallel_games": max_workers,
            "maximum_simultaneous_api_calls": max_workers * NUM_AGENTS,
        },
        "tasks": [base.task_record(task) for task in tasks],
        "outcomes": [],
    }
    manifest["prompt_version"] = prompt_version
    if prompt_version == PROMPT_VERSION_V2_SUBSAMPLE:
        manifest["config"].update(
            {
                "observation_sample_size": V2_SUBSAMPLE_SIZE,
                "observation_sampling": (
                    "uniform_without_replacement_per_agent_per_round"
                ),
                "observation_sampling_seed_scheme": V2_SUBSAMPLE_SEED_SCHEME,
            }
        )
    if campaign_design in FIXED_WRONG_MAJORITY_SUPPORT_BY_DESIGN:
        initial_correct_support = FIXED_WRONG_MAJORITY_SUPPORT_BY_DESIGN[
            campaign_design
        ]
        manifest["config"]["initial_correct_support"] = initial_correct_support
        manifest["config"]["initial_wrong_support"] = (
            NUM_AGENTS - initial_correct_support
        )
        if (
            campaign_design == CAMPAIGN_DESIGN_WRONG_MAJORITY_HELDOUT
            and prompt_version == PROMPT_VERSION_V1
        ):
            manifest["paired_baseline_campaign_ids"] = list(
                baseline_campaign_ids_for_seed_set(seed_set)
            )
        elif prompt_version == PROMPT_VERSION_V1:
            manifest["seed_provenance"] = {
                "source_campaign_ids": [support4_batch_1.CAMPAIGN_ID],
                "selection": "first ten frozen support-04 held-out seeds",
                "pairing": (
                    "seed, source identity, and correct state match the support-04 "
                    "design; exact assigned R0 support intentionally differs"
                ),
            }
        if campaign_repetition > 1 and prompt_version in (
            PROMPT_VERSION_V1,
            PROMPT_VERSION_V3,
            PROMPT_VERSION_V4,
            PROMPT_VERSION_V5,
        ):
            manifest["repeats_campaign_id"] = campaign_id(
                model_slug=model_slug,
                instruction_variant=instruction_variant,
                campaign_design=campaign_design,
                seed_set=seed_set,
                prompt_version=prompt_version,
            )
    elif seed_set == SEED_SET_SUPPORT_GRID_EXTENSION_REPS_04_12:
        manifest["extends_campaign_id"] = campaign_id(
            model_slug=model_slug,
            instruction_variant=instruction_variant,
            prompt_version=prompt_version,
        )
        manifest["seed_provenance"] = {
            "selection": "nine new seeds frozen before the extension campaign",
            "replicate_ids": list(range(4, 13)),
            "pairing": "each seed is reused across all ten exact support levels",
        }
    if campaign_design == CAMPAIGN_DESIGN_WRONG_MAJORITY_SWEEP:
        manifest["seed_provenance"] = {
            "selection": "registered ten-seed wrong-majority schedule",
            "initial_correct_support_levels": [1, 2, 3, 4],
            "pairing": (
                "the same ten seeds are reused across all four wrong-majority "
                "initial configurations"
            ),
        }
    if (
        prompt_version in (
            PROMPT_VERSION_V2,
            PROMPT_VERSION_V3,
            PROMPT_VERSION_V4,
            PROMPT_VERSION_V5,
        )
        and (prompt_version == PROMPT_VERSION_V2 or seed_set == SEED_SET_PRIMARY)
        and campaign_design in FIXED_WRONG_MAJORITY_SUPPORT_BY_DESIGN
    ):
        manifest["seed_provenance"] = {
            "selection": "registered ten-seed wrong-majority schedule",
            "pairing": (
                "the same ten seeds are used for 6-4, 7-3, 8-2, and 9-1 "
                f"within this {prompt_version} objective cohort"
            ),
        }
    return manifest


def refuse_existing_outputs(
    manifest_path: Path, tasks: tuple[base.GridTask, ...]
) -> None:
    candidate_paths = (manifest_path, *(task.output_path for task in tasks))
    existing = [path for path in candidate_paths if path.exists()]
    if existing:
        preview = ", ".join(str(path) for path in existing[:3])
        remainder = len(existing) - min(len(existing), 3)
        if remainder:
            preview += f", and {remainder} more"
        raise SystemExit(f"refusing to overwrite existing campaign artifacts: {preview}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_BY_SLUG), required=True)
    parser.add_argument(
        "--instruction-variant",
        choices=tuple(CAMPAIGN_VERSION_BY_INSTRUCTION_VARIANT),
        default=INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
    )
    parser.add_argument(
        "--prompt-version",
        choices=PROMPT_VERSIONS,
        default=DEFAULT_PROMPT_VERSION,
    )
    parser.add_argument(
        "--design",
        choices=REGISTERED_CAMPAIGN_DESIGNS,
        default=CAMPAIGN_DESIGN_SUPPORT_GRID,
    )
    parser.add_argument(
        "--campaign-repetition",
        type=int,
        default=1,
        help="independent API sampling pass for the selected frozen design",
    )
    parser.add_argument(
        "--seed-set",
        choices=SEED_SETS,
        default=SEED_SET_PRIMARY,
        help="frozen seed set within the selected campaign design",
    )
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD)
    parser.add_argument(
        "--replicates",
        type=int,
        help="number of paired replicate seeds; defaults to the full selected design",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.max_workers <= 0:
        raise SystemExit("--max-workers must be positive")
    if args.max_cost_usd <= 0:
        raise SystemExit("--max-cost-usd must be positive")
    validate_selection(
        args.model, args.instruction_variant, args.design, args.prompt_version
    )
    validate_campaign_repetition(args.design, args.campaign_repetition)
    validate_seed_set(args.design, args.seed_set, args.campaign_repetition)
    available_seeds = seeds_for_design(args.design, args.seed_set)
    replicate_count = (
        len(available_seeds) if args.replicates is None else args.replicates
    )
    if not 1 <= replicate_count <= len(available_seeds):
        raise SystemExit(
            f"--replicates must be between 1 and {len(available_seeds)} "
            f"for design {args.design}"
        )
    replicate_seeds = available_seeds[:replicate_count]
    tasks = build_tasks(
        model_slug=args.model,
        instruction_variant=args.instruction_variant,
        campaign_design=args.design,
        campaign_repetition=args.campaign_repetition,
        seed_set=args.seed_set,
        replicate_seeds=replicate_seeds,
        prompt_version=args.prompt_version,
    )
    selected_campaign = campaign_id(
        model_slug=args.model,
        instruction_variant=args.instruction_variant,
        campaign_design=args.design,
        campaign_repetition=args.campaign_repetition,
        seed_set=args.seed_set,
        prompt_version=args.prompt_version,
    )
    manifest_path = RESULTS_DIR / f"{selected_campaign}-campaign.json"
    manifest = manifest_template(
        tasks,
        model_slug=args.model,
        instruction_variant=args.instruction_variant,
        campaign_design=args.design,
        campaign_repetition=args.campaign_repetition,
        seed_set=args.seed_set,
        replicate_seeds=replicate_seeds,
        max_workers=args.max_workers,
        max_cost_usd=args.max_cost_usd,
        prompt_version=args.prompt_version,
    )
    print(f"campaign={selected_campaign}")
    print(f"model={MODEL_BY_SLUG[args.model]}")
    print(f"instruction_variant={args.instruction_variant}")
    print(f"prompt_version={args.prompt_version}")
    print(f"design={args.design}")
    print(f"campaign_repetition={args.campaign_repetition}")
    print(f"seed_set={args.seed_set}")
    print(f"tasks={len(tasks)}")
    print(f"manifest={manifest_path}")
    if args.dry_run:
        print("dry_run=True; manifest not written")
        return 0
    refuse_existing_outputs(manifest_path, tasks)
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
            print(
                f"{outcome['status']}: {task.model_slug} "
                f"{task.instruction_variant} support="
                f"{task.initial_correct_support} rep={task.replicate}"
            )
    manifest["outcomes"].sort(
        key=lambda outcome: (outcome["initial_correct_support"], outcome["replicate"])
    )
    manifest["finished_at"] = utc_now()
    manifest["failures"] = failures
    base.atomic_write_json(manifest_path, manifest)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
