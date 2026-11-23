"""Select only the original v2 offline-elicitation truncations for recovery."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

from . import pseudocode as design
from . import pseudocode_campaign as campaign
from .paths import REPOSITORY_ROOT


ORIGINAL_INVENTORY_ROOT = (
    REPOSITORY_ROOT / "vllm-results/v2-offline-controls-h100-v1"
)
EXPECTED_TRUNCATIONS_PER_CONDITION = {
    "increased_budget": 16,
    "objective_review": 18,
    "mental_scenarios": 22,
}
EXPECTED_TRUNCATED_MODELS = frozenset({
    "gemma4-31b",
    "nemotron-cascade-2-30b-a3b",
    "nemotron-super-49b-v1-5-fp8",
    "qwen3-8b",
    "qwen3.5-27b",
    "qwen3.6-27b",
    "qwen3.8-27b",
})


def recovery_selections(
    inventory_root: Path = ORIGINAL_INVENTORY_ROOT,
) -> dict[str, list[dict[str, Any]]]:
    """Return condition/objective/attempt selections after strict inventory checks."""
    grouped: dict[tuple[str, str, str], list[int]] = collections.defaultdict(list)
    condition_counts: collections.Counter[str] = collections.Counter()
    seen: set[tuple[str, str, str, int]] = set()
    allowed_models = set(design.OPEN_WEIGHT_V2_ABLATION_MODEL_KEYS)

    for condition in design.ORIGINAL_ELICITATION_CONDITIONS:
        for inventory_path in sorted((inventory_root / condition).glob("*/inventory.json")):
            model = inventory_path.parent.name
            if model not in allowed_models or model in design.API_MODELS:
                raise ValueError(f"unexpected model in local recovery inventories: {model}")
            validated_source = campaign.validate_recovery_source_inventory(inventory_path)
            inventory = validated_source["inventory"]
            if inventory.get("counts", {}).get("truncated", 0) != sum(
                row.get("status") == "truncated" for row in inventory.get("rows", [])
            ):
                raise ValueError(f"truncation count mismatch in {inventory_path}")
            for row in inventory.get("rows", []):
                if row.get("status") != "truncated":
                    continue
                key = (condition, model, row.get("objective"), row.get("attempt"))
                if key in seen:
                    raise ValueError(f"duplicate truncated task in recovery inventories: {key}")
                seen.add(key)
                expected_seed = design.sampling_seed(
                    model, row["objective"], row["attempt"], prompt_version="v2",
                )
                if (
                    row.get("condition") != condition
                    or row.get("model") != model
                    or row.get("provider_status") != "length"
                    or row.get("output_tokens") != design.ELICITATION_TOTAL_COMPLETION_CAP
                    or row.get("seed") != expected_seed
                    or not row.get("artifact")
                    or not row.get("artifact_sha256")
                ):
                    raise ValueError(f"truncated task does not match the frozen cap/seed in {inventory_path}")
                grouped[(condition, model, row["objective"])].append(row["attempt"])
                condition_counts[condition] += 1

    if dict(condition_counts) != EXPECTED_TRUNCATIONS_PER_CONDITION:
        raise ValueError(
            "original truncation inventory changed: expected "
            f"{EXPECTED_TRUNCATIONS_PER_CONDITION}, found {dict(condition_counts)}"
        )
    models = {model for _, model, _ in grouped}
    if models != EXPECTED_TRUNCATED_MODELS:
        raise ValueError(
            "original truncated-model set changed: expected "
            f"{sorted(EXPECTED_TRUNCATED_MODELS)}, found {sorted(models)}"
        )

    result: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for (condition, model, objective), attempts in sorted(grouped.items()):
        result[model].append({
            "condition": condition,
            "objective": objective,
            "attempts": sorted(attempts),
        })
    return dict(result)


def selection_environment(selections: list[dict[str, Any]]) -> str:
    """Serialize exact slices for the one-model Slurm job environment."""
    return ";".join(
        f"{item['condition']}:{item['objective']}:"
        + ",".join(str(attempt) for attempt in item["attempts"])
        for item in selections
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-root", type=Path, default=ORIGINAL_INVENTORY_ROOT)
    parser.add_argument("--format", choices=("json", "tsv"), default="json")
    args = parser.parse_args()
    selected = recovery_selections(args.inventory_root)
    if args.format == "json":
        print(json.dumps(selected, indent=2, sort_keys=True))
    else:
        for model, selections in selected.items():
            print(f"{model}\t{selection_environment(selections)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
