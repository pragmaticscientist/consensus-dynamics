#!/usr/bin/env python3
"""Validate and aggregate one prompt-v2 live campaign from raw artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Sequence

from consensus_dynamics.core import NUM_AGENTS
from consensus_dynamics.experiment import (
    INFORMATION_VARIANT_BASELINE,
    INSTRUCTION_VARIANT_BASELINE,
    INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
    PROMPT_VERSION_V2,
    protocol_for_variants,
)
from consensus_dynamics.open_weight_sampling import (
    DEFAULT_SAMPLING_MODE,
    OPEN_WEIGHT_MODEL_ID_BY_KEY,
    SAMPLING_MODES,
    metadata_matches_sampling,
    resolve_sampling,
)
from consensus_dynamics.validation import ValidationError, load_artifact, validate_artifact


MODEL_BY_KEY = {
    "terra": "gpt-5.6-terra",
    "sol": "gpt-5.6-sol",
    "gemma4-31b": "google/gemma-4-31B-it",
    "qwen3.5-4b": "Qwen/Qwen3.5-4B",
    "qwen3.6-27b": "Qwen/Qwen3.6-27B",
    "llama3.1-70b": "meta-llama/Llama-3.1-70B-Instruct",
    "qwen3.6-35b-a3b": "Qwen/Qwen3.6-35B-A3B",
    "gpt-oss-120b": "openai/gpt-oss-120b",
    "qwen3.8-27b": "Qwen/Qwen3.8-27B",
    "luna": "gpt-5.6-luna",
}
INSTRUCTION_BY_OBJECTIVE = {
    "collective": INSTRUCTION_VARIANT_BASELINE,
    "individual": INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
}
SUPPORT_BY_DESIGN = {
    "support_grid": None,
    "wrong_majority_6_4": 4,
    "wrong_majority_heldout": 4,
    "wrong_majority_7_3": 3,
    "wrong_majority_8_2": 2,
    "wrong_majority_9_1": 1,
}
ARTIFACT_IDENTITY_PATTERN = re.compile(
    r"-support-(?P<support>[0-9]{2})-rep-(?P<replicate>[0-9]{2})-"
    r"seed-[0-9]+(?:-job-(?:[0-9]+|manual|sha256-[0-9a-f]{64}))?\.json$"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_identities(design: str) -> set[tuple[int, int]]:
    support = SUPPORT_BY_DESIGN[design]
    if support is None:
        return {
            (initial_support, replicate)
            for initial_support in range(1, NUM_AGENTS + 1)
            for replicate in range(1, 4)
        }
    return {(support, replicate) for replicate in range(1, 11)}


def stable_correct_rounds_by_uninformed_agent(
    payload: dict[str, Any],
) -> list[int | None]:
    """Return each non-source agent's first round correct through observation."""

    source = int(payload["source_index"])
    correct = int(payload["correct_bit"])
    rounds = payload["rounds"]
    stable_rounds: list[int | None] = []
    for agent in range(NUM_AGENTS):
        if agent == source:
            continue
        votes = [int(round_result["votes"][agent]) for round_result in rounds]
        if votes[-1] != correct:
            stable_rounds.append(None)
            continue
        wrong_rounds = [round_index for round_index, vote in enumerate(votes) if vote != correct]
        stable_rounds.append(0 if not wrong_rounds else max(wrong_rounds) + 1)
    return stable_rounds


def aggregate(
    *,
    input_dir: Path,
    campaign_id: str,
    model_key: str,
    objective: str,
    design: str,
    sampling_mode: str | None = None,
) -> dict[str, Any]:
    if not input_dir.is_dir():
        raise ValidationError(f"input directory does not exist: {input_dir}")
    model = MODEL_BY_KEY[model_key]
    resolved_sampling = None
    if model_key in OPEN_WEIGHT_MODEL_ID_BY_KEY:
        resolved_sampling = resolve_sampling(
            model_key, sampling_mode or DEFAULT_SAMPLING_MODE
        )
    elif sampling_mode is not None:
        raise ValidationError("--sampling-mode applies only to open-weight models")
    instruction_variant = INSTRUCTION_BY_OBJECTIVE[objective]
    protocol = protocol_for_variants(
        INFORMATION_VARIANT_BASELINE,
        instruction_variant,
        prompt_version=PROMPT_VERSION_V2,
    )
    expected = expected_identities(design)
    selected: dict[tuple[int, int], tuple[Path, dict[str, Any]]] = {}
    for path in sorted(input_dir.glob("*.json")):
        identity_match = ARTIFACT_IDENTITY_PATTERN.search(path.name)
        if identity_match is None:
            continue
        try:
            payload = load_artifact(path)
            validate_artifact(payload, label=str(path))
        except (ValidationError, OSError, json.JSONDecodeError) as exc:
            raise ValidationError(f"{path}: invalid candidate artifact: {exc}") from exc
        config = payload["config"]
        execution_metadata = config.get("execution_metadata")
        recorded_campaign_id = (
            execution_metadata.get("campaign_id")
            if isinstance(execution_metadata, dict)
            else None
        )
        if recorded_campaign_id is None:
            if not path.name.startswith(f"{campaign_id}-"):
                continue
        elif recorded_campaign_id != campaign_id:
            continue
        if (
            config.get("model") != model
            or config.get("prompt_version") != PROMPT_VERSION_V2
            or config.get("information_variant") != INFORMATION_VARIANT_BASELINE
            or config.get("instruction_variant") != instruction_variant
            or payload.get("protocol") != protocol
            or int(config.get("num_rounds", -1)) != 15
            or int(config.get("post_consensus_rounds", -1)) != 0
        ):
            continue
        if resolved_sampling is not None and not metadata_matches_sampling(
            execution_metadata.get("sampling")
            if isinstance(execution_metadata, dict)
            else None,
            model_key=model_key,
            expected_mode=resolved_sampling.mode,
        ):
            raise ValidationError(
                f"{path}: sampling configuration does not match "
                f"{resolved_sampling.mode!r}"
            )
        support = int(config.get("initial_correct_support", -1))
        identity = (
            int(identity_match["support"]),
            int(identity_match["replicate"]),
        )
        if identity not in expected or identity[0] != support:
            raise ValidationError(f"{path}: artifact identity is outside the design")
        if identity in selected:
            raise ValidationError(f"duplicate validated artifact for {identity}")
        selected[identity] = (path, payload)
    missing = sorted(expected - set(selected))
    if missing:
        raise ValidationError(f"missing validated v2 artifacts: {missing}")

    conditions: list[dict[str, Any]] = []
    for support in sorted({identity[0] for identity in expected}):
        records: list[dict[str, Any]] = []
        identities = sorted(identity for identity in expected if identity[0] == support)
        for _, replicate in identities:
            path, payload = selected[(support, replicate)]
            summary = payload["summary"]
            records.append(
                {
                    "replicate": replicate,
                    "seed": int(payload["seed"]),
                    "artifact": str(path.resolve()),
                    "sha256": sha256(path),
                    "trajectory_correct_support": [
                        int(row["correct_support"]) for row in payload["rounds"]
                    ],
                    "final_correct_support": int(summary["final_correct_support"]),
                    "first_correct_consensus_round": summary[
                        "first_correct_consensus_round"
                    ],
                    "stable_correct_rounds_by_uninformed_agent": (
                        stable_correct_rounds_by_uninformed_agent(payload)
                    ),
                    "correct_consensus_at_final_round": bool(
                        summary["correct_consensus_at_final_round"]
                    ),
                    "estimated_cost_usd": float(
                        summary.get("total_estimated_cost_usd", 0.0)
                    ),
                }
            )
        successes = sum(row["correct_consensus_at_final_round"] for row in records)
        conditions.append(
            {
                "initial_correct_support": support,
                "replicates": records,
                "correct_consensus_runs": successes,
                "correct_consensus_rate": successes / len(records),
                "mean_final_correct_support": sum(
                    row["final_correct_support"] for row in records
                )
                / len(records),
            }
        )
    result = {
        "analysis_version": "validated-v2-objective-campaign-aggregate-v1",
        "campaign_id": campaign_id,
        "model_key": model_key,
        "model": model,
        "objective": objective,
        "prompt_version": PROMPT_VERSION_V2,
        "protocol": protocol,
        "information_variant": INFORMATION_VARIANT_BASELINE,
        "instruction_variant": instruction_variant,
        "campaign_design": design,
        "num_agents": NUM_AGENTS,
        "num_rounds": 15,
        "post_consensus_rounds": 0,
        "conditions": conditions,
        "total_estimated_cost_usd": sum(
            row["estimated_cost_usd"]
            for condition in conditions
            for row in condition["replicates"]
        ),
    }
    if resolved_sampling is not None:
        result["sampling"] = resolved_sampling.metadata()
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument("--model-key", choices=tuple(MODEL_BY_KEY), required=True)
    parser.add_argument("--objective", choices=tuple(INSTRUCTION_BY_OBJECTIVE), required=True)
    parser.add_argument("--design", choices=tuple(SUPPORT_BY_DESIGN), required=True)
    parser.add_argument(
        "--sampling-mode", choices=SAMPLING_MODES, default=DEFAULT_SAMPLING_MODE
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = aggregate(
        input_dir=args.input_dir,
        campaign_id=args.campaign_id,
        model_key=args.model_key,
        objective=args.objective,
        design=args.design,
        sampling_mode=(
            args.sampling_mode
            if args.model_key in OPEN_WEIGHT_MODEL_ID_BY_KEY
            else None
        ),
    )
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
