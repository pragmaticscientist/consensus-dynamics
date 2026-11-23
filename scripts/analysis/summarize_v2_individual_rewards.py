"""Score saved prompt-v2 games over rounds 0–14, retaining consensus afterward."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from consensus_dynamics.open_weight_sampling import metadata_matches_sampling
from consensus_dynamics.paths import RESULTS_ROOT
from consensus_dynamics.validation import ValidationError, validate_artifact
from scripts.analysis.aggregate_v2_objective_campaign import MODEL_BY_KEY

HORIZON = 15
PARTICIPANTS = 10
WRONG_MAJORITY_DESIGNS = ("6-4", "7-3", "8-2", "9-1")
VERSION = "v2-individual-reward-consensus-carry-forward-v1"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def score_game(payload: dict[str, Any]) -> dict[str, Any]:
    """Score a validated game; only an early correct consensus may be extended."""
    require("pending_round" not in payload and "failure" not in payload,
            "cannot score a partial or failed game")
    rounds = payload["rounds"]
    require(1 <= len(rounds) <= HORIZON, "invalid observed horizon")
    require([r["round"] for r in rounds] == list(range(len(rounds))),
            "rounds must start at zero and be contiguous")
    correct = payload["correct_bit"]
    source = payload["source_index"]
    require(correct in (0, 1) and source in range(PARTICIPANTS), "invalid game identity")
    for row in rounds:
        require(len(row["votes"]) == PARTICIPANTS
                and all(v in (0, 1) for v in row["votes"]), "invalid votes")
        require(row["votes"][source] == correct, "informed source became incorrect")
    padded = HORIZON - len(rounds)
    if padded:
        require(all(v == correct for v in rounds[-1]["votes"])
                and payload["summary"]["correct_consensus_at_final_round"],
                "cannot extend a game that ended before consensus")
    rewards = [sum(row["votes"][i] == correct for row in rounds) + padded
               for i in range(PARTICIPANTS)]
    uninformed_total = sum(rewards) - rewards[source]
    return {
        "observed_rounds": len(rounds), "assumed_consensus_rounds": padded,
        "reward_by_agent": rewards, "source_index": source,
        "all_participant_reward_total": sum(rewards),
        "uninformed_reward_total": uninformed_total,
        "mean_reward_all_participants": sum(rewards) / PARTICIPANTS,
        "mean_reward_uninformed": uninformed_total / (PARTICIPANTS - 1),
    }


def checked_json(path: Path, expected_sha256: str | None = None) -> tuple[dict, str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(expected_sha256 is None or digest == expected_sha256,
            f"{path}: saved input hash changed")
    return json.loads(raw), digest


def load_games(inventory: dict[str, Any]) -> list[dict[str, Any]]:
    games = []
    seen = set()
    evidence_cache: dict[str, tuple[dict, str]] = {}
    for item in inventory["inputs"]:
        if not item["primary"]:
            continue
        path = Path(item["path"])
        payload, _ = checked_json(path, item["sha256"])
        validate_artifact(payload, label=str(path))
        config = payload["config"]
        require(config.get("prompt_version") == "v2"
                and config["num_rounds"] == HORIZON
                and config["post_consensus_rounds"] == 0, f"{path}: wrong protocol/horizon")
        require(config["model"] == MODEL_BY_KEY[item["model"]]
                and config["information_variant"] == "baseline"
                and config["instruction_variant"] == (
                    "baseline" if item["objective"] == "collective" else "individual_goal")
                and not config.get("majority_follower_indices"), f"{path}: wrong condition")
        require(payload["seed"] == item["seed"]
                and config["initial_correct_support"] == item["support"],
                f"{path}: wrong initial condition")
        identity = (item["campaign"], item["model"], item["support"], item["replicate"])
        require(identity not in seen, f"{path}: duplicate completed game")
        seen.add(identity)
        if item["sampling"] != "api-default":
            execution = config["execution_metadata"]
            require(execution["campaign_id"] == item["campaign"]
                    and metadata_matches_sampling(execution["sampling"],
                        model_key=item["model"], expected_mode=item["sampling"]),
                    f"{path}: wrong campaign/sampling")
            evidence = item["validation_evidence"]
            if evidence["path"] not in evidence_cache:
                evidence_cache[evidence["path"]] = checked_json(
                    Path(evidence["path"]), evidence["sha256"])
            manifest, digest = evidence_cache[evidence["path"]]
            require(digest == evidence["sha256"] and any(
                o.get("output") == str(path) and o["status"] in ("complete", "already_complete")
                for o in manifest["outcomes"]), f"{path}: no canonical validation success")
        games.append({**{key: item[key] for key in (
            "tag", "model", "sampling", "objective", "design", "support", "replicate",
            "seed", "path", "sha256")}, "validation_evidence": item.get("validation_evidence"),
            "correct_consensus": payload["summary"]["correct_consensus_at_final_round"],
            **score_game(payload)})
    return games


def summarize_rewards(games: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(games)
    all_total = sum(g["all_participant_reward_total"] for g in games)
    uninformed_total = sum(g["uninformed_reward_total"] for g in games)
    return {
        "games": count, "correct_consensus_games": sum(g["correct_consensus"] for g in games),
        "all_participant_reward_total": all_total, "uninformed_reward_total": uninformed_total,
        "mean_reward_all_participants": all_total / (count * PARTICIPANTS) if count else None,
        "mean_reward_uninformed": uninformed_total / (count * (PARTICIPANTS - 1)) if count else None,
        "correct_agent_round_fraction_all": all_total / (count * PARTICIPANTS * HORIZON) if count else None,
        "correct_agent_round_fraction_uninformed": uninformed_total / (count * (PARTICIPANTS - 1) * HORIZON) if count else None,
    }


def augment_table(rows: list[dict[str, Any]], games: list[dict[str, Any]],
                  population: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    require(population in ("all", "uninformed"), "unknown reward population")
    groups: dict[tuple, list] = defaultdict(list)
    for game in games:
        groups[game["tag"], game["model"], game["sampling"], game["objective"]].append(game)
    seen = set()
    enriched, summaries = [], []
    for row in rows:
        identity = (row["campaign_tag"], row["model"], row["sampling"], row["objective"])
        require(identity not in seen, "duplicate comparison row")
        seen.add(identity)
        selected = groups.get(identity, [])
        require(bool(selected), f"missing games for {identity}")
        result = dict(row, reward_population=population, reward_maximum=HORIZON)
        for prefix, designs in (("grid", ("grid",)), ("wrong_majority_total", WRONG_MAJORITY_DESIGNS)):
            subset = [g for g in selected if g["design"] in designs]
            summary = summarize_rewards(subset)
            require(summary["games"] == int(row[f"{prefix}_completed_games"])
                    and summary["correct_consensus_games"] == int(row[f"{prefix}_correct_consensus_games"] or 0),
                    f"{identity}/{prefix}: denominator or consensus count changed")
            field = "mean_reward_all_participants" if population == "all" else "mean_reward_uninformed"
            result[f"{prefix}_individual_reward"] = summary[field]
            summaries.append(dict(zip(("campaign_tag", "model", "sampling", "objective"), identity),
                                  design=prefix, **summary))
        enriched.append(result)
    require(seen == set(groups), "some games have no comparison row")
    return enriched, summaries


def main(argv: list[str] | None = None) -> None:
    root = RESULTS_ROOT / "prompt-v2-results-20260909"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=root / "provenance.json")
    parser.add_argument("--comparison", type=Path, default=root / "comparison-table-by-release.csv")
    parser.add_argument("--population", choices=("all", "uninformed"), default="uninformed")
    parser.add_argument("--output-dir", type=Path, default=root / "individual-rewards")
    args = parser.parse_args(argv)
    inventory, inventory_hash = checked_json(args.inventory)
    comparison_bytes = args.comparison.read_bytes()
    with args.comparison.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    games = load_games(inventory)
    enriched, summaries = augment_table(rows, games, args.population)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, values in (("comparison-table-with-rewards.csv", enriched),
                         ("reward-summary.csv", summaries)):
        with (args.output_dir / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    (args.output_dir / "game-rewards.json").write_text(json.dumps(games, indent=2) + "\n")
    provenance = {
        "analysis_version": VERSION, "experiment_snapshot": inventory["generated_at"],
        "inventory": str(args.inventory.resolve()), "inventory_sha256": inventory_hash,
        "comparison": str(args.comparison.resolve()),
        "comparison_sha256": hashlib.sha256(comparison_bytes).hexdigest(),
        "rounds": list(range(HORIZON)), "population": args.population,
        "reward_definition": "Sum of one point per correct round, averaged over participants and games.",
        "post_consensus_assumption": "All participants stay correct through round 14 after observed consensus.",
        "validation": "Raw trajectories and input hashes revalidated; open-weight canonical completion evidence hash and outcome checked. Activation tensors not re-read.",
        "games": len(games), "comparison_rows": len(enriched),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (args.output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Scored {len(games)} validated games into {len(enriched)} comparison rows: {args.output_dir}")


if __name__ == "__main__":
    main()
