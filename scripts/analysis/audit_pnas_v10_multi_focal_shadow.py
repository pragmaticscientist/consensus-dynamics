"""Native audit and matched correctness comparison for the V10 multi-focal shadow."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.experiments.control.probes import run_pnas_v10_controls as controls
from scripts.experiments.control.probes.pnas_v10_batch_invariant import read_runtime
from scripts.experiments.pipelines import pnas_v10_controller as scheduler
from scripts.experiments.pipelines import run_pnas_individual_v10_local as local


def load(path):
    return json.loads(Path(path).read_bytes())


def read_pinned(path, sha256):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"saved artifact differs from its approved hash: {path}")
    return json.loads(raw)


def load_reference(binding, expected):
    report = read_pinned(binding["path"], binding["sha256"])
    if (not report["native_validation"] or not report["terminal_inputs"]
            or not report["scientific_complete"] or report["expected"] != expected
            or len(report["valid"]) != expected or any(report[k] for k in ("failed", "missing", "unexpected"))):
        raise ValueError("the existing comparison cohort lacks complete native validation")
    games = {}
    for row in report["valid"]:
        value = read_pinned(row["path"], row["sha256"])
        task = value["task"]
        index = (task["parent_task_id"], task.get("focal"))
        if index in games or row["id"] != task["id"] or value["status"] != "complete":
            raise ValueError("the existing comparison cohort contains duplicate or incomplete games")
        games[index] = value
    return games


def validate_pair(base, shadow, anchor, focal_agents):
    if (base["task"]["parent_task_id"] != shadow["task"]["parent_task_id"]
            or base["task"]["seed"] != shadow["task"]["seed"]
            or base["rounds"][0]["votes"] != shadow["rounds"][0]["votes"]
            or base["source_index"] != shadow["source_index"]
            or base["correct_bit"] != shadow["correct_bit"]
            or base["source_index"] in focal_agents or anchor not in focal_agents
            or len(base["rounds"]) != 16 or len(shadow["rounds"]) != 16):
        raise ValueError("focal shadow and matched unmasked game differ at assignment")
    initial = shadow["rounds"][0]["votes"]
    for r in range(1, 16):
        previous = shadow["rounds"][r - 1]["votes"]
        if any(previous[agent] != initial[agent] for agent in focal_agents):
            break
        if shadow["rounds"][r]["votes"] != base["rounds"][r]["votes"]:
            return False
    return True


def correct_decisions(game, agents):
    return sum(row["votes"][agent] == game["correct_bit"]
               for row in game["rounds"][1:] for agent in agents)


def compare(cells, reference, rosters):
    counted = defaultdict(Counter)
    paired = Counter()
    for (parent, anchor), triple in rosters[3].items():
        baseline = reference[0][parent, None]
        if (parent, anchor) not in reference[1] or any((parent, anchor) not in cells[k] for k in (2, 3)):
            continue
        uninformed = set(range(10)) - {baseline["source_index"]}
        targets = {"anchor": {anchor}, "common_unmasked_peers": uninformed - set(triple),
                   "all_uninformed": uninformed}
        runs = {0: baseline, 1: reference[1][parent, anchor],
                2: cells[2][parent, anchor], 3: cells[3][parent, anchor]}
        support = baseline["rounds"][0]["correct_support"]
        for stratum in (str(support), "pooled"):
            paired[stratum] += 1
            for k, game in runs.items():
                group = counted[stratum, k]
                for label, seats in targets.items():
                    group[label] += correct_decisions(game, seats)
                    group[f"{label}_total"] += 15 * len(seats)
    return {
        label: {
            "matched_games": paired[label],
            "correctness_percent": {
                str(k): {
                    role: (100 * counted[label, k][role] / counted[label, k][f"{role}_total"]
                           if counted[label, k][f"{role}_total"] else None)
                    for role in ("anchor", "common_unmasked_peers", "all_uninformed")
                }
                for k in range(4)
            },
        }
        for label in ("pooled", "1", "2", "3", "4")
    }


def audit(plan, receipt, output):
    proof = read_pinned(plan["ready_proof"]["path"], plan["ready_proof"]["sha256"])
    references = {
        0: load_reference(plan["reference"]["unmasked"], 40),
        1: load_reference(plan["reference"]["single_focal"], 360),
    }
    cells, rosters = {2: {}, 3: {}}, {2: {}, 3: {}}
    totals, premask, reports = Counter(), Counter(), {}
    for job in plan["jobs"]:
        key, k = job["key"], job["focal_count"]
        job_id = receipt["jobs"][key]
        args = SimpleNamespace(
            campaign_tag=plan["campaign"], family="fixed-shadow", model=controls.MODEL,
            condition=job["condition"], checkpoint=Path(plan["checkpoint"]),
            parent_manifest=Path(plan["parent_manifest"]), base_url="http://127.0.0.1:8000/v1",
            shard_index=job["shard"], shard_count=job.get("shard_count", 4), recover_baseline=False,
        )
        terminal = scheduler.terminal_job(job_id)
        definition, parents = controls.plan(args)
        root = Path(job["output"])
        if "definition_commit" in job:
            definition["code_commit"] = job["definition_commit"]
        binding = proof["definitions"][job.get("ready_key", key)]
        if local.sha256_json(definition) != binding["sha256"] or str(root) != binding["outputs"]:
            raise ValueError("native audit definition differs from the frozen dry run")
        tasks = {task["id"]: task for task in definition["tasks"]}
        for task in tasks.values():
            coord = (task["parent_task_id"], task["anchor"])
            if coord in rosters[k]:
                raise ValueError("duplicated shadow group across shards")
            rosters[k][coord] = task["focal_agents"]
        native_report = controls.audit(args, definition, parents, root)
        runtime_errors = []
        try:
            path = Path(job.get("runtime_ops", plan["ops"])) / f"batch-invariant-{job_id}.json"
            if read_runtime(path, job_id) != proof["batch_invariant_runtime"]:
                raise ValueError("runtime differs from the matched batch-invariant arms")
        except (OSError, KeyError, ValueError) as exc:
            runtime_errors.append(str(exc))
        accepted = []
        for row in native_report["valid"]:
            game = read_pinned(row["path"], row["sha256"])
            if runtime_errors or game["job_id"] != job_id:
                native_report["failed"].append({"id": row["id"], "error": "job or serving runtime unverified"})
                continue
            task = tasks[row["id"]]
            parent, anchor = task["parent_task_id"], task["anchor"]
            if not validate_pair(references[0][parent, None], game, anchor, task["focal_agents"]):
                premask[k] += 1
            accepted.append(row)
            cells[k][parent, anchor] = game
        native_report.update(valid=accepted, terminal_slurm=terminal, runtime_errors=runtime_errors)
        reports[key] = native_report
        totals["expected"] += native_report["expected"]
        totals.update({k:len(native_report[k]) for k in ("valid", "failed", "missing", "unexpected")})

    if (len(rosters[2]) != 360 or rosters[2].keys() != rosters[3].keys()
            or rosters[2].keys() != references[1].keys()
            or any(not set(pair) < set(rosters[3][coord]) for coord, pair in rosters[2].items())):
        raise ValueError("balanced focal sets do not match across treatments")
    results = compare(cells, references, rosters)
    complete = (totals["expected"] == totals["valid"] == 720 and not totals["unexpected"]
                and not sum(premask.values()) and results["pooled"]["matched_games"] == 360)
    report = {
        "native_validation": True, "scientific_complete": complete, **dict(totals),
        "pairs_diverging_before_mask": {str(k): premask[k] for k in (2, 3)},
        "known_api_cost_usd": 0, "estimated_api_cost_usd": 0, "reference": plan["reference"],
        "decision_rounds": [1, 15], "matched_by_initial_support": results, "cohorts": reports,
    }
    local.atomic_json(output, report, exclusive=True)
    print(json.dumps({key: report[key] for key in ("expected", "valid", "failed", "missing",
                     "pairs_diverging_before_mask", "scientific_complete")}))
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return audit(load(args.plan), load(args.submission), args.output)


if __name__ == "__main__":
    raise SystemExit(main())
