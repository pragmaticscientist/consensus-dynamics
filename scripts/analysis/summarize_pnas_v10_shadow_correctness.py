"""Summarize cumulative correctness for the V10 batch-invariant shadow table."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from scripts.analysis.audit_pnas_v10_multi_focal_shadow import (
    correct_decisions,
    load_reference,
    read_pinned,
    validate_pair,
)


def score_by_seed(games):
    per_seed = defaultdict(dict)
    for (seed, support), scores in games.items():
        per_seed[seed][support] = mean(scores)
    if len(per_seed) != 10 or any(set(scores) != {1, 2, 3, 4} for scores in per_seed.values()):
        raise ValueError("expected initial supports 1–4 for each of ten design seeds")
    seed_means = [mean(scores.values()) for scores in per_seed.values()]
    return {
        "mean_percent": mean(seed_means),
        "sem_percentage_points": stdev(seed_means) / sqrt(len(seed_means)),
    }


def summarize(report):
    if (not report["native_validation"] or report["decision_rounds"] != [1, 15]
            or report["expected"] != 720 or report["valid"] != 720
            or any(report[key] for key in ("failed", "missing", "unexpected"))):
        raise ValueError("expected a complete native audit of the two- and three-shadow games")

    reference = report["reference"]
    baseline = load_reference(reference["unmasked"], 40)
    single_shadow = load_reference(reference["single_focal"], 360)
    scores = defaultdict(lambda: defaultdict(list))
    seen_anchors = defaultdict(set)
    focal_sets = {}
    mismatches = defaultdict(int)

    def record(shadows, game, seats, name):
        task = game["task"]
        start = (task["seed"], game["rounds"][0]["correct_support"])
        percentage = 100 * correct_decisions(game, seats) / (15 * len(seats))
        scores[shadows, name][start].append(percentage)

    for game in baseline.values():
        uninformed = set(range(10)) - {game["source_index"]}
        record(0, game, uninformed, "all_uninformed")

    def score_shadow(shadows, game, anchor, focal):
        parent = game["task"]["parent_task_id"]
        unmasked = baseline[parent, None]
        uninformed = set(range(10)) - {game["source_index"]}
        if len(focal) != shadows or not focal < uninformed:
            raise ValueError(f"incorrect focal roster for {game['task']['id']}")
        if anchor in seen_anchors[shadows, parent]:
            raise ValueError(f"duplicate focal assignment for {game['task']['id']}")
        seen_anchors[shadows, parent].add(anchor)
        focal_sets[shadows, parent, anchor] = focal
        if not validate_pair(unmasked, game, anchor, focal):
            mismatches[shadows] += 1
        record(shadows, game, focal, "focals")
        record(shadows, game, uninformed - focal, "other_uninformed")
        record(shadows, game, uninformed, "all_uninformed")

    for (_, focal), game in single_shadow.items():
        score_shadow(1, game, focal, {focal})

    for name, cohort in report["cohorts"].items():
        if any(cohort.get(key) for key in ("failed", "missing", "unexpected", "runtime_errors")):
            raise ValueError(f"incomplete cohort {name}")
        for row in cohort["valid"]:
            game = read_pinned(row["path"], row["sha256"])
            task = game["task"]
            focal = set(task["focal_agents"])
            if row["id"] != task["id"] or game["status"] != "complete" or len(focal) not in (2, 3):
                raise ValueError(f"invalid multi-focal game {row['id']}")
            score_shadow(len(focal), game, task["anchor"], focal)

    for parent, _ in baseline:
        uninformed = set(range(10)) - {baseline[parent, None]["source_index"]}
        if any(seen_anchors[n, parent] != uninformed for n in range(1, 4)):
            raise ValueError(f"missing one or more focal assignments for {parent}")
        if any(not focal_sets[1, parent, anchor] < focal_sets[2, parent, anchor]
                   < focal_sets[3, parent, anchor] for anchor in uninformed):
            raise ValueError(f"focal groups are not nested across conditions for {parent}")

    return {
        "scored_rounds": [1, 15],
        "seed_blocks": 10,
        "games_per_condition": {0: 40, 1: 360, 2: 360, 3: 360},
        "pairs_diverging_before_mask": {n: mismatches[n] for n in range(1, 4)},
        "correctness": {
            n: {name: score_by_seed(games) for (shadows, name), games in scores.items() if shadows == n}
            for n in range(4)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True, help="native multi-focal shadow audit JSON")
    args = parser.parse_args()
    report = json.loads(args.audit.read_bytes())
    print(json.dumps(summarize(report), indent=2))


if __name__ == "__main__":
    main()
