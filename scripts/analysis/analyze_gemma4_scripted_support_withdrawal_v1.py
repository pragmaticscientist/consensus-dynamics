"""Validate withdrawal games and estimate paired, seed-clustered persistence."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
from statistics import stdev

from consensus_dynamics import gemma_scripted_support_withdrawal as design
from scripts.analysis.analyze_gemma4_scripted_explorer_v1 import csv_write, weighted_value
from scripts.experiments.control.probes.run_gemma4_scripted_support_withdrawal_v1 import Inventory, any_attempt, candidate_paths


def outcomes(game, entry):
    a, correct = game["config"]["focal_agent"], game["correct_bit"]
    returned = next((r for r in range(entry+1, 15) if game["rounds"][r]["votes"][a] != correct), None)
    result = {"next_stay": int(game["rounds"][entry+1]["calls"][a]["action"] == "stay"),
        "retention_two": int(returned is None or returned > entry+2),
        "first_return_round": returned, "return_elapsed": None if returned is None else returned-entry,
        "observation_horizon": 14-entry, "censored_at_R14": returned is None}
    result.update({f"retention_lag_{lag}": int(returned is None or returned > entry+lag)
                   for lag in range(15-entry)})
    return result


def estimate(rows, field):
    point = weighted_value(rows, field, design.SUPPORTS)
    n = len(design.SEEDS)
    deleted = [weighted_value([r for r in rows if r["seed"] != seed], field, design.SUPPORTS) for seed in design.SEEDS]
    valid = point is not None and all(value is not None for value in deleted)
    pseudo = [n*point-(n-1)*value for value in deleted] if valid else [None]*n
    se = stdev(pseudo)/math.sqrt(n) if valid else None
    blocks = []
    for seed, value, pv in zip(design.SEEDS, deleted, pseudo):
        seed_rows = [r for r in rows if r["seed"] == seed]
        seed_mean = weighted_value(seed_rows, field, design.SUPPORTS)
        blocks.append({"seed": seed,
            "delete_one_mean_percent": None if value is None else 100*value,
            "jackknife_pseudovalue_percent": None if pv is None else 100*pv,
            "seed_mean_percent": None if seed_mean is None else 100*seed_mean,
            "seed_histories": len(seed_rows), "seed_original_games": len({r["parent_id"] for r in seed_rows}),
            "histories_by_support": json.dumps({s: sum(r["support"] == s for r in seed_rows) for s in design.SUPPORTS}),
            "mean_percent_by_support": json.dumps({s: None if (m := weighted_value(seed_rows, field, (s,))) is None else 100*m for s in design.SUPPORTS}),
            "uncertainty_status": "estimable" if valid else "missing_support_or_delete_one_stratum"})
    return point, se, blocks


def summarize(rows, *, family, left, right, metric, cohort):
    meta = {"source_family": family, "left_arm": left, "right_arm": right, "metric": metric,
        "cohort": cohort, "histories": len(rows), "original_baseline_games": len({r["parent_id"] for r in rows}),
        "observed_seed_blocks": len({r["seed"] for r in rows}), "design_seed_blocks": 50,
        "supports": "1,2,3,4", "uncertainty": "delete-one-shared-seed jackknife SE",
        "cohort_histories_by_support": json.dumps({s: sum(r["support"] == s for r in rows) for s in design.SUPPORTS}),
        "cohort_games_by_support": json.dumps({s: len({r["parent_id"] for r in rows if r["support"] == s}) for s in design.SUPPORTS}),
        "weighting": "equal supports; equal original baseline games per support; equal entry histories per baseline game"}
    result, seed_rows = dict(meta), []
    paired = [{**r, "difference": r["right"]-r["left"]} for r in rows]
    for name in ("left", "right", "difference"):
        point, se, blocks = estimate(paired, name)
        result[f"{name}_mean"] = None if point is None else 100*point
        result[f"{name}_se"] = None if se is None else 100*se
        result[f"{name}_lower_1se"] = None if se is None else 100*(point-se)
        result[f"{name}_upper_1se"] = None if se is None else 100*(point+se)
        seed_rows.extend({**meta, "quantity": name, **b} for b in blocks)
    return result, seed_rows


def analyze(raw_root, output_dir):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("run saved-data analysis on a CPU/allocated Slurm node")
    if output_dir.exists():
        raise ValueError("use a fresh analysis directory to preserve previous snapshots")
    definition_path = raw_root/"definition.json"
    definition = json.loads(definition_path.read_text())
    if any(definition.get(k) != v for k, v in design.descriptor(definition["parent_manifest"]).items()):
        raise ValueError("withdrawal scientific/serving definition changed")
    design.validate_manifest(definition["parent_manifest"])
    inventory = Inventory(raw_root, definition)
    inputs = {str(definition_path.resolve()): design.file_sha256(definition_path)}
    coverage, records, values = [], [], {}
    for parent in definition["parent_manifest"]["parents"]:
        path, game = inventory.source(parent["entry_id"])
        inputs[str(path)] = design.file_sha256(path)
        value = outcomes(game, parent["entry_round"])
        values[parent["entry_id"], "keep"] = value
        records.append({"entry_id": parent["entry_id"], "arm": "keep", "source_family": parent["source_family"],
            "parent_id": parent["original_baseline_id"], "support": parent["support"], "seed": parent["seed"],
            "entry_round": parent["entry_round"], "reused_control": True, **value})
    for task in design.tasks(definition["parent_manifest"]):
        found, errors = inventory.lookup(task)
        parent = inventory.parents[task.parent_id]
        status = "unattempted"
        row = {"task_id": task.task_id, "entry_id": task.parent_id, "arm": task.arm,
            "source_family": parent["source_family"], "support": parent["support"], "replicate": parent["replicate"],
            "entry_round": parent["entry_round"], "artifact_path": "", "artifact_sha256": "",
            "attempt_paths": json.dumps([str(p) for p in candidate_paths(raw_root, task) if p.exists() or p.with_name("attempt.json").exists()]),
            "errors": json.dumps([str(e) for _, e in errors])}
        if found:
            path, game = found
            status = "valid"
            row.update(artifact_path=str(path), artifact_sha256=design.file_sha256(path))
            inputs[str(path)] = row["artifact_sha256"]
            value = outcomes(game, parent["entry_round"])
            values[task.parent_id, task.arm] = value
            records.append({"entry_id": task.parent_id, "arm": task.arm, "source_family": parent["source_family"],
                "parent_id": parent["original_baseline_id"], "support": parent["support"], "seed": parent["seed"],
                "entry_round": parent["entry_round"], "reused_control": False,
                "generated_llm_calls": game["summary"]["generated_llm_calls"], **value})
        elif any_attempt(raw_root, task):
            status = "attempted_incomplete_or_invalid"
        elif task.dependency() and inventory.lookup(task.dependency())[0] is None:
            status = "blocked_by_parent"
        coverage.append({**row, "status": status})
    summaries, seeds, paired_rows, complete = [], [], [], {}
    for family in design.FAMILIES:
        parents = [p for p in definition["parent_manifest"]["parents"] if p["source_family"] == family]
        arms = ("withdraw_one",) if family == "one" else design.ARMS
        common = {p["entry_id"] for p in parents if all((p["entry_id"], arm) in values for arm in arms)}
        complete[family] = {"eligible": len(parents), "complete_all_arms": len(common)}
        conditions = ("keep", *arms)
        for left_index, left in enumerate(conditions):
            for right in conditions[left_index+1:]:
                for cohort in ("complete_all_arms_primary", "available_pair_secondary"):
                    selected = [p for p in parents if (p["entry_id"], left) in values and (p["entry_id"], right) in values
                                and (cohort != "complete_all_arms_primary" or p["entry_id"] in common)]
                    for metric in ("next_stay", "retention_two", *(f"retention_lag_{lag}" for lag in range(13))):
                        rows = []
                        for parent in selected:
                            x, y = values[parent["entry_id"], left], values[parent["entry_id"], right]
                            if metric not in x or metric not in y:
                                continue  # administrative horizon, shared by all arms for this entry
                            rows.append({"entry_id": parent["entry_id"], "parent_id": parent["original_baseline_id"],
                                "support": parent["support"], "seed": parent["seed"], "entry_round": parent["entry_round"],
                                "left": x[metric], "right": y[metric]})
                        result, blocks = summarize(rows, family=family, left=left, right=right, metric=metric, cohort=cohort)
                        summaries.append(result); seeds.extend(blocks)
                        if metric in ("next_stay", "retention_two"):
                            paired_rows.extend({"source_family": family, "left_arm": left, "right_arm": right,
                                "metric": metric, "cohort": cohort, **r, "difference": r["right"]-r["left"]} for r in rows)
    output_dir.mkdir(parents=True)
    for name, data in (("coverage.csv", coverage), ("history-outcomes.csv", records),
                       ("paired-outcomes.csv", paired_rows), ("summary.csv", summaries), ("seed-blocks.csv", seeds)):
        csv_write(output_dir/name, data)
    counts = dict(Counter(r["status"] for r in coverage))
    lines = ["# Gemma persistence after scripted support withdrawal", "",
        f"Valid new continuations: {counts.get('valid', 0)}/2228. Coverage: {counts}.", "",
        f"Complete paired cohorts by original arrival treatment: {complete}.", "",
        "Primary estimates use the identical completed entry histories across all withdrawal arms within each arrival treatment. Available-pair secondary estimates expose partial collection without imputing failures as zero. Entry histories come from the saved individual V2 arrival experiments; the original keep-support suffix is reused.", "",
        "Whisker quantities are one delete-one-shared-seed jackknife SE. Start supports are weighted equally, then original baseline parents within support, then eligible entry histories within baseline. All 50 design seed blocks are deleted jointly across supports. Missing strata or insufficient effective data yield missing uncertainty, never zero imputation.", "",
        "Immediate STAY is evaluated at entry+1. Continuous retention through entry+2 counts any earlier return as a failure, even if Gemma re-enters. Later retention uses only histories with the required administratively observed follow-up. The second consecutive withdrawal is executed even if Gemma returns after the first. Withdraw-one and consecutive-withdrawal arms share the same genuine first response; their entry+1 equality is by design.", "",
        "Cross-arrival cohorts contain different entrants. Causal comparisons pair withdrawal arms within a shared entry history; cross-arrival differences are descriptive. Scripted withdrawals jointly alter support size and its time course; the source always stays correct.", "",
        "| Arrival | Comparison | Outcome | Histories | Left (%) | Right (%) | Difference (pp) | SE |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    fmt = lambda v: "NA" if v is None else f"{v:.3f}"
    for row in summaries:
        if row["cohort"] == "complete_all_arms_primary" and row["metric"] in ("next_stay", "retention_two"):
            lines.append(f"| {row['source_family']} | {row['right_arm']} minus {row['left_arm']} | {row['metric']} | {row['histories']} | {fmt(row['left_mean'])} | {fmt(row['right_mean'])} | {fmt(row['difference_mean'])} | {fmt(row['difference_se'])} |")
    (output_dir/"REPORT.md").write_text("\n".join(lines)+"\n")
    report = {"experiment_id": design.EXPERIMENT_ID, "job_id": os.environ["SLURM_JOB_ID"],
        "definition_sha256": design.fingerprint(definition), "coverage": counts, "complete_cohorts": complete,
        "inputs": inputs, "analysis_source_sha256": design.file_sha256(Path(__file__)),
        "validator_source_sha256": {str(p): design.file_sha256(p) for p in (
            Path(design.__file__), Path(__file__).resolve().parents[2]/"consensus_dynamics/gemma_scripted_support_withdrawal_engine.py",
            Path(__file__).resolve().parents[2]/"scripts/experiments/control/probes/run_gemma4_scripted_support_withdrawal_v1.py")},
        "outputs": {p.name: design.file_sha256(p) for p in sorted(output_dir.iterdir()) if p.is_file()}}
    design.atomic_json(output_dir/"provenance.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, default=design.RAW_ROOT/design.DEFAULT_TAG)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(analyze(args.raw_root, args.output_dir)["coverage"]))


if __name__ == "__main__":
    main()
