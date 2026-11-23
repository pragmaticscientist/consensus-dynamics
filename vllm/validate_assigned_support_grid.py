#!/usr/bin/env python3
"""Validate one or more local-vLLM assigned-support campaigns."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from run_assigned_support_grid import (
    ACTIVATION_CAPTURE_PROFILE_NONE,
    ACTIVATION_CAPTURE_PROFILES,
    DEFAULT_SAMPLING_MODE,
    LEGACY_MISSING_PROMPT_VERSION_FALLBACK,
    EXECUTION_PROFILE_GPT_OSS_THINKING_BUDGET_2048_V1,
    EXECUTION_PROFILE_QWEN38_THINKING_HISTORY_EOS_GUARD_2048_V1,
    EXECUTION_PROFILE_QWEN36_27B_COMPAT_2048_V1,
    EXECUTION_PROFILE_QWEN_THINKING_HISTORY_2048_V1,
    EXECUTION_PROFILE_QWEN_THINKING_HISTORY_EOS_GUARD_2048_V1,
    EXECUTION_PROFILE_NEMOTRON_TEXT_BOUNDARY_COMPAT_2048_V1,
    NEMOTRON_TEXT_BOUNDARY_COMPAT_MODEL_KEYS,
    EXECUTION_PROFILE_NEMOTRON_SUPER_STRUCTURED_OUTPUT_2048_V1,
    NEMOTRON_SUPER_STRUCTURED_OUTPUT_MODEL_KEYS,
    NEMOTRON_THINKING_COMPAT_EXECUTION_PROFILE,
    NEMOTRON_THINKING_COMPAT_MODEL_KEYS,
    NEMOTRON_THINKING_EOS_GUARD_EXECUTION_PROFILE,
    EXECUTION_PROFILES,
    EXECUTION_PROFILE_STANDARD,
    INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
    INSTRUCTION_VARIANTS,
    MODEL_BY_KEY,
    MODEL_KEYS,
    MAX_OUTPUT_TOKENS_BY_MODEL_KEY,
    PROMPT_VERSIONS,
    PREFIX_CACHE_CAMPAIGN_MARKER,
    PREFIX_CACHE_MODE_ENABLED,
    PREFIX_CACHE_MODES,
    REASONING_HISTORY_MODE_BY_MODEL_KEY,
    SAMPLING_MODE_MODEL_RECOMMENDED,
    SAMPLING_MODES,
    REQUEST_RETRY_PROFILE_NONE,
    REQUEST_RETRY_PROFILES,
    Task,
    CAMPAIGN_DESIGNS,
    CAMPAIGN_DESIGN_SUPPORT_GRID,
    PNAS_V7_BASELINE_DESIGNS,
    pnas_v7,
    positive_int,
    build_tasks,
    find_valid_artifact,
    normalized_parallelism_metadata,
    select_task_cells,
    validate_prompt_campaign_id,
)




@dataclass(frozen=True)
class ModelSource:
    """One model's exact campaign location and execution profile."""

    model_key: str
    execution_profile: str
    campaign_id: str
    output_root: Path


def validate_model_execution_profile(
    model_key: str,
    execution_profile: str,
) -> None:
    """Reject execution-profile/model combinations the runner cannot produce."""

    if model_key not in MODEL_BY_KEY:
        raise ValueError(f"unknown model key: {model_key}")
    if execution_profile not in EXECUTION_PROFILES:
        raise ValueError(f"unknown execution profile: {execution_profile}")
    if (execution_profile in {
            NEMOTRON_THINKING_COMPAT_EXECUTION_PROFILE,
            NEMOTRON_THINKING_EOS_GUARD_EXECUTION_PROFILE,
        }
            and model_key not in NEMOTRON_THINKING_COMPAT_MODEL_KEYS):
        raise ValueError("Nemotron thinking compatibility must validate only Nano and Super")
    if (
        execution_profile == EXECUTION_PROFILE_GPT_OSS_THINKING_BUDGET_2048_V1
        and model_key not in {"gpt-oss-20b", "gpt-oss-120b"}
    ):
        raise ValueError(
            "GPT-OSS thinking-budget profile must validate only a registered GPT-OSS model"
        )
    if (
        execution_profile == EXECUTION_PROFILE_QWEN_THINKING_HISTORY_2048_V1
        and model_key
        not in {
            "qwen3.5-4b",
            "qwen3.6-27b",
            "qwen3.6-35b-a3b",
            "qwen3.8-27b",
        }
    ):
        raise ValueError(
            "Qwen thinking-history profile must validate only a registered Qwen model"
        )
    if (
        execution_profile
        == EXECUTION_PROFILE_QWEN_THINKING_HISTORY_EOS_GUARD_2048_V1
        and model_key not in {"qwen3.5-4b", "qwen3.6-27b", "qwen3.6-35b-a3b"}
    ):
        raise ValueError(
            "Qwen EOS-guard profile must validate only a registered Qwen model"
        )
    if (
        execution_profile
        == EXECUTION_PROFILE_QWEN38_THINKING_HISTORY_EOS_GUARD_2048_V1
        and model_key != "qwen3.8-27b"
    ):
        raise ValueError(
            "Qwen3.8 EOS-guard profile must validate only qwen3.8-27b"
        )
    if (
        execution_profile == EXECUTION_PROFILE_QWEN36_27B_COMPAT_2048_V1
        and model_key != "qwen3.6-27b"
    ):
        raise ValueError(
            "Qwen3.6-27B compatibility profile must validate only qwen3.6-27b"
        )
    if (
        execution_profile == EXECUTION_PROFILE_NEMOTRON_TEXT_BOUNDARY_COMPAT_2048_V1
        and model_key not in NEMOTRON_TEXT_BOUNDARY_COMPAT_MODEL_KEYS
    ):
        raise ValueError(
            "Nemotron text-boundary compatibility profile must validate only Nano v2 and Super v1.5"
        )
    if (
        execution_profile
        == EXECUTION_PROFILE_NEMOTRON_SUPER_STRUCTURED_OUTPUT_2048_V1
        and model_key not in NEMOTRON_SUPER_STRUCTURED_OUTPUT_MODEL_KEYS
    ):
        raise ValueError(
            "Nemotron structured-output-in-reasoning profile must validate only Super v1.5"
        )


def model_sources(args: argparse.Namespace) -> tuple[ModelSource, ...]:
    """Expand the legacy group plus any cross-profile model sources."""

    sources = [
        ModelSource(
            model_key=model_key,
            execution_profile=args.execution_profile,
            campaign_id=args.campaign_id,
            output_root=args.output_root,
        )
        for model_key in args.models
    ]
    sources.extend(
        ModelSource(
            model_key=model_key,
            execution_profile=execution_profile,
            campaign_id=campaign_id,
            output_root=Path(output_root),
        )
        for model_key, execution_profile, campaign_id, output_root in (
            args.additional_model_source
        )
    )
    seen_models: set[str] = set()
    for source in sources:
        validate_model_execution_profile(
            source.model_key,
            source.execution_profile,
        )
        if not source.campaign_id:
            raise ValueError(f"campaign id is empty for {source.model_key}")
        if source.model_key in seen_models:
            raise ValueError(f"duplicate model source: {source.model_key}")
        seen_models.add(source.model_key)
    return tuple(sources)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument(
        "--request-retry-profile",
        choices=REQUEST_RETRY_PROFILES,
        default=REQUEST_RETRY_PROFILE_NONE,
    )
    parser.add_argument(
        "--prefix-cache-mode",
        choices=PREFIX_CACHE_MODES,
        default=None,
        help=(
            "require an explicit cache condition; omitted historical artifacts "
            "without cache metadata remain valid"
        ),
    )
    parser.add_argument(
        "--execution-profile",
        choices=EXECUTION_PROFILES,
        default=EXECUTION_PROFILE_STANDARD,
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--instruction-variant",
        choices=INSTRUCTION_VARIANTS,
        default=INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
    )
    parser.add_argument(
        "--prompt-version",
        choices=PROMPT_VERSIONS,
        default=LEGACY_MISSING_PROMPT_VERSION_FALLBACK,
    )
    parser.add_argument(
        "--activation-capture-profile",
        choices=ACTIVATION_CAPTURE_PROFILES,
        default=ACTIVATION_CAPTURE_PROFILE_NONE,
    )
    parser.add_argument(
        "--campaign-design",
        choices=CAMPAIGN_DESIGNS,
        default=CAMPAIGN_DESIGN_SUPPORT_GRID,
    )
    parser.add_argument("--replicates", type=int)
    parser.add_argument(
        "--task-cells",
        help=(
            "validate only registered support:replicate cells; omitted cells "
            "remain intentionally unvalidated for partial smoke/recovery jobs"
        ),
    )
    parser.add_argument(
        "--sampling-mode",
        choices=SAMPLING_MODES,
        default=DEFAULT_SAMPLING_MODE,
    )
    parser.add_argument("--max-parallel-games", type=positive_int)
    parser.add_argument("--vllm-max-num-seqs", type=positive_int)
    parser.add_argument("--models", nargs="+", choices=MODEL_KEYS, default=MODEL_KEYS)
    parser.add_argument(
        "--additional-model-source",
        action="append",
        nargs=4,
        default=[],
        metavar=("MODEL_KEY", "EXECUTION_PROFILE", "CAMPAIGN_ID", "OUTPUT_ROOT"),
        help=(
            "add one model from a different execution-profile campaign while "
            "retaining a single cross-model matched-design audit"
        ),
    )
    return parser.parse_args(argv)


def expected_tasks(args: argparse.Namespace) -> tuple[Task, ...]:
    """Build the frozen task schedule, optionally restricted to selected cells."""

    tasks = build_tasks(args.replicates, campaign_design=args.campaign_design)
    if args.task_cells is not None:
        return select_task_cells(tasks, args.task_cells)
    return tasks


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.campaign_design in PNAS_V7_BASELINE_DESIGNS and (
        args.instruction_variant != INSTRUCTION_VARIANT_INDIVIDUAL_GOAL
        or args.prompt_version != pnas_v7.PROMPT_VERSION
        or args.activation_capture_profile != ACTIVATION_CAPTURE_PROFILE_NONE
        or args.replicates not in (None, len(pnas_v7.SEEDS))
    ):
        raise SystemExit(
            "PNAS V7 baseline validation requires its individual-goal V7 design, "
            "the complete ten-seed schedule, and no activations"
        )
    if (
        args.activation_capture_profile != ACTIVATION_CAPTURE_PROFILE_NONE
        and args.prompt_version not in ("v2", "v3", "v4", "v5")
    ):
        raise SystemExit("activation capture is supported only for prompt v2, v3, v4, and v5")
    try:
        sources = model_sources(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    for source in sources:
        try:
            validate_prompt_campaign_id(
                source.campaign_id, args.instruction_variant, args.prompt_version
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        marker_present = "-sampling-model-recommended" in source.campaign_id
        if marker_present != (
            args.sampling_mode == SAMPLING_MODE_MODEL_RECOMMENDED
        ):
            raise SystemExit(
                "campaign id sampling marker does not match --sampling-mode: "
                f"{source.campaign_id}"
            )
        prefix_marker_present = (
            f"-{PREFIX_CACHE_CAMPAIGN_MARKER}-" in f"-{source.campaign_id}-"
        )
        if args.prefix_cache_mode is not None and prefix_marker_present != (
            args.prefix_cache_mode == PREFIX_CACHE_MODE_ENABLED
        ):
            raise SystemExit(
                "campaign id prefix-cache marker does not match "
                f"--prefix-cache-mode: {source.campaign_id}"
            )
    try:
        tasks = expected_tasks(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    matched_designs: dict[tuple[int, int], dict[str, object]] = {}
    total_artifacts = 0
    total_calls = 0
    total_traces = 0
    for source in sources:
        model_key = source.model_key
        output_dir = source.output_root / model_key
        source_prefix_cache_mode = args.prefix_cache_mode
        if source_prefix_cache_mode is None and (
            f"-{PREFIX_CACHE_CAMPAIGN_MARKER}-" in f"-{source.campaign_id}-"
        ):
            source_prefix_cache_mode = PREFIX_CACHE_MODE_ENABLED
        model_calls = 0
        model_traces = 0
        source_parallelism: dict[str, int] | None = None
        for task in tasks:
            selected = find_valid_artifact(
                output_dir,
                task=task,
                model_key=model_key,
                instruction_variant=args.instruction_variant,
                campaign_id=source.campaign_id,
                max_output_tokens=MAX_OUTPUT_TOKENS_BY_MODEL_KEY[model_key],
                prompt_version=args.prompt_version,
                activation_capture_profile=args.activation_capture_profile,
                expected_execution_profile=source.execution_profile,
                expected_sampling_mode=args.sampling_mode,
                request_retry_profile=args.request_retry_profile,
                expected_prefix_cache_mode=source_prefix_cache_mode,
                expected_max_parallel_games=args.max_parallel_games,
                expected_vllm_max_num_seqs=args.vllm_max_num_seqs,
                campaign_design=args.campaign_design,
            )
            if selected is None:
                raise SystemExit(
                    "missing valid artifact: "
                    f"model={model_key} support={task.initial_correct_support} "
                    f"rep={task.replicate} seed={task.seed}"
                )
            _, result = selected
            recorded_parallelism = normalized_parallelism_metadata(
                result.get("config", {}).get("execution_metadata", {})
            )
            if source_parallelism is None:
                source_parallelism = recorded_parallelism
            elif recorded_parallelism != source_parallelism:
                raise SystemExit(
                    f"mixed parallelism metadata for model={model_key}: "
                    f"{source_parallelism!r} != {recorded_parallelism!r}"
                )
            round_zero = result["rounds"][0]
            design = {
                "seed": task.seed,
                "source_index": result["source_index"],
                "correct_bit": result["correct_bit"],
                "initial_votes": round_zero["votes"],
                "initial_correct_support": round_zero["correct_support"],
            }
            design_key = (task.initial_correct_support, task.replicate)
            previous = matched_designs.setdefault(design_key, design)
            if previous != design:
                raise SystemExit(
                    f"matched-design mismatch for support={task.initial_correct_support} "
                    f"rep={task.replicate} model={model_key}"
                )
            model_calls += result["summary"]["total_calls"]
            model_traces += result["summary"]["calls_with_reasoning_summary"]
            total_artifacts += 1
        total_calls += model_calls
        total_traces += model_traces
        if REASONING_HISTORY_MODE_BY_MODEL_KEY[model_key] != "all_turns" and model_traces != 0:
            raise SystemExit(
                f"unexpected reasoning trace: model={model_key} "
                f"traces={model_traces}"
            )
        print(
            f"pass model={model_key} id={MODEL_BY_KEY[model_key]} "
            f"sampling_mode={args.sampling_mode} artifacts={len(tasks)} "
            f"calls={model_calls} traces={model_traces}"
        )
    campaign_ids = tuple(dict.fromkeys(source.campaign_id for source in sources))
    if len(campaign_ids) == 1:
        campaign_label = f"campaign={campaign_ids[0]}"
    else:
        campaign_label = f"campaigns={','.join(campaign_ids)}"
    print(
        f"pass {campaign_label} artifacts={total_artifacts} "
        f"matched_designs={len(matched_designs)} calls={total_calls} "
        f"traces={total_traces}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
