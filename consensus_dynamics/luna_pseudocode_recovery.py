"""Select only the original cap-truncated Luna V2 control requests."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

from . import pseudocode as design
from . import pseudocode_campaign as campaign
from .paths import REPOSITORY_ROOT


ORIGINAL_ROOT = REPOSITORY_ROOT / "results/v2-offline-elicitation-controls-v1"
RECOVERY_ROOT = Path("results/v2-offline-elicitation-controls-cap16384-recovery-v1")
EXPECTED_TRUNCATIONS = {
    "luna": {
        "increased_budget": 5, "objective_review": 11, "mental_scenarios": 7,
        "shared_protocol": 4,
    },
    "gpt-6-luna": {
        "increased_budget": 1, "objective_review": 6, "mental_scenarios": 7,
        "shared_protocol": 3,
    },
}
RECOVERABLE_CONDITIONS = (*design.ORIGINAL_ELICITATION_CONDITIONS, "shared_protocol")
EXPECTED_SHARED_PROTOCOL_ATTEMPTS = {
    ("luna", "collective"): (1, 6),
    ("luna", "individual"): (2, 9),
    ("gpt-6-luna", "collective"): (5, 9),
    ("gpt-6-luna", "individual"): (1,),
}


def recovery_selections(
    inventory_root: Path = ORIGINAL_ROOT,
    conditions: tuple[str, ...] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Validate source bytes and return exact condition/objective/attempt slices."""
    selected_conditions = (
        tuple(design.ORIGINAL_ELICITATION_CONDITIONS)
        if conditions is None else tuple(conditions)
    )
    if (
        not selected_conditions
        or len(set(selected_conditions)) != len(selected_conditions)
        or any(condition not in RECOVERABLE_CONDITIONS for condition in selected_conditions)
    ):
        raise ValueError(f"invalid Luna recovery conditions: {selected_conditions}")
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    counts: collections.Counter[tuple[str, str]] = collections.Counter()
    for model in ("luna", "gpt-6-luna"):
        for condition in selected_conditions:
            source_path = inventory_root / condition / model / "inventory.json"
            validated = campaign.validate_recovery_source_inventory(
                source_path, allow_api=True,
            )
            for task_id, row in validated["truncated_rows"].items():
                task = next(
                    item for item in validated["definition"]["tasks"]
                    if item["id"] == task_id
                )
                if (
                    task["seed"] is not None
                    or row.get("condition") != condition
                    or row.get("model") != model
                    or row.get("provider_status") != "incomplete"
                    or row.get("output_tokens") != design.ELICITATION_TOTAL_COMPLETION_CAP
                ):
                    raise ValueError(f"unexpected Luna source truncation: {task_id}")
                request = dict(task["request"])
                request["max_output_tokens"] = design.ELICITATION_RECOVERY_TOTAL_COMPLETION_CAP
                grouped[(model, condition, task["objective"])].append({
                    "attempt": task["attempt"],
                    "reserved_cost_usd": design.cost_reservation(model, request),
                })
                counts[(model, condition)] += 1

    expected = {
        (model, condition): number
        for model, conditions in EXPECTED_TRUNCATIONS.items()
        for condition, number in conditions.items()
        if condition in selected_conditions
    }
    if dict(counts) != expected:
        raise ValueError(f"Luna source truncation inventory changed: expected {expected}, found {dict(counts)}")
    if "shared_protocol" in selected_conditions:
        actual_shared = {
            (model, objective): tuple(sorted(item["attempt"] for item in items))
            for (model, condition, objective), items in grouped.items()
            if condition == "shared_protocol"
        }
        if actual_shared != EXPECTED_SHARED_PROTOCOL_ATTEMPTS:
            raise ValueError(
                "shared-protocol Luna recovery cells changed: "
                f"expected {EXPECTED_SHARED_PROTOCOL_ATTEMPTS}, found {actual_shared}"
            )

    result: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for (model, condition, objective), items in sorted(grouped.items()):
        attempts = sorted(item["attempt"] for item in items)
        reserved = sum(item["reserved_cost_usd"] for item in items)
        result[model].append({
            "condition": condition,
            "objective": objective,
            "attempts": attempts,
            "reserved_cost_usd": reserved,
            "source_inventory": str(
                inventory_root / condition / model / "inventory.json"
            ),
            "output_dir": str(
                RECOVERY_ROOT / condition / model / objective
            ),
        })

    for model in result:
        for condition in selected_conditions:
            condition_reserve = sum(
                item["reserved_cost_usd"] for item in result[model]
                if item["condition"] == condition
            )
            if condition_reserve > 1.0:
                raise ValueError(
                    f"16k recovery reservation exceeds the approved $1 ceiling: "
                    f"{model}/{condition}=${condition_reserve:.8f}"
                )
    return dict(result)


def selection_rows(
    inventory_root: Path = ORIGINAL_ROOT,
    conditions: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    return [
        {"model": model, **item}
        for model, items in recovery_selections(inventory_root, conditions).items()
        for item in items
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-root", type=Path, default=ORIGINAL_ROOT)
    parser.add_argument(
        "--condition", action="append", choices=RECOVERABLE_CONDITIONS,
        help="limit recovery to selected V2 conditions; defaults to the original three",
    )
    parser.add_argument("--format", choices=("json", "tsv"), default="json")
    args = parser.parse_args()
    rows = selection_rows(args.inventory_root, tuple(args.condition) if args.condition else None)
    if args.format == "json":
        print(json.dumps(rows, indent=2, sort_keys=True))
    else:
        for row in rows:
            print("\t".join((
                row["model"], row["condition"], row["objective"],
                ",".join(str(attempt) for attempt in row["attempts"]),
                f"{row['reserved_cost_usd']:.12f}",
                row["source_inventory"], row["output_dir"],
            )))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
