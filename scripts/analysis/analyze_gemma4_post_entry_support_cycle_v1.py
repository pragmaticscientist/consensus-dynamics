"""Hash-bound paired support-cycle outcomes; saved artifacts only."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from consensus_dynamics import gemma_post_entry_support_cycle as design
from scripts.analysis.analyze_gemma4_scripted_explorer_v1 import csv_write
from scripts.analysis.analyze_gemma4_scripted_support_withdrawal_v1 import summarize


def outcomes(game, entry, checkpoint=None):
    a, correct = game["config"]["focal_agent"], game["correct_bit"]
    returns = [r for r in range(entry+1, 15)
        if game["rounds"][r-1]["votes"].count(game["rounds"][r-1]["votes"][a]) < 5
        and game["rounds"][r]["calls"][a]["action"] == "switch"]
    first = returns[0] if returns else None
    q = entry if checkpoint is None else checkpoint
    return {"persistent_through_R14": int(first is None), "first_return_round": first,
        "return_elapsed_since_entry": None if first is None else first-entry,
        "return_first": int(first is not None and first <= q+1),
        "return_by_two": int(first is not None and first <= q+2),
        "return_elapsed_since_withdrawal": None if first is None or checkpoint is None else first-q,
        "final_correct_support": game["rounds"][14]["correct_support"]}


def analyze(raw_root, output):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("run analysis on an allocated Slurm node")
    if output.exists():
        raise ValueError("preserve previous snapshots; use a fresh output root")
    from scripts.experiments.control.probes.run_gemma4_post_entry_support_cycle_v1 import Inventory, any_attempt
    definition_path = raw_root / "definition.json"
    definition = json.loads(definition_path.read_text())
    manifest = definition["parent_manifest"]
    if any(definition.get(k) != v for k, v in design.descriptor(manifest).items()):
        raise ValueError("support-cycle scientific/serving definition changed")
    design.validate_manifest(manifest, verify_inputs=True)
    inventory = Inventory(raw_root, definition)
    inputs = {str(definition_path.resolve()): design.file_sha256(definition_path), **manifest["inputs"]}
    coverage, records, paired, summaries, seed_rows, risks = [], [], [], [], [], []
    values = {}
    parents = inventory.parents
    for parent_id, p in parents.items():
        path, game = inventory.baseline_source(parent_id)
        value = outcomes(game, p["entry_round"])
        values[(parent_id, "baseline")] = value
        records.append(dict(parent_id=parent_id, task_id=parent_id, arrival="none", departure="none",
                            support=p["support"], seed=p["seed"], entry_round=p["entry_round"], **value))
    for task in design.tasks(manifest):
        p = parents[task.parent_id]
        found, errors = inventory.lookup(task)
        ready, reason = inventory.readiness(task)
        status = "valid" if found else "attempted_incomplete_or_invalid" if any_attempt(raw_root, task) else (
            "unattempted" if ready else "blocked_by_parent" if reason == "blocked_by_parent" else "ineligible")
        coverage.append(dict(task_id=task.task_id, parent_id=task.parent_id, arrival=task.arrival,
            departure=task.departure, checkpoint=task.checkpoint, status=status, eligibility_reason=reason,
            artifact_path=str(found[0]) if found else "", errors=json.dumps([str(e) for _, e in errors])))
        if not found:
            continue
        path, game = found
        inputs[str(path)] = design.file_sha256(path)
        value = outcomes(game, p["entry_round"], task.checkpoint)
        values[task.task_id] = value
        meta = dict(parent_id=task.parent_id, task_id=task.task_id, arrival=task.arrival,
                    departure=task.departure or "keep", checkpoint=task.checkpoint,
                    support=p["support"], seed=p["seed"], entry_round=p["entry_round"])
        records.append({**meta, **value})
        a = game["config"]["focal_agent"]
        for r in range((task.checkpoint or p["entry_round"])+1, 15):
            votes = game["rounds"][r-1]["votes"]
            minority = votes.count(votes[a]) < 5
            risks.append({**meta, "round": r, "at_risk": int(minority),
                          "no_previous_return": int(value["first_return_round"] is None or value["first_return_round"] >= r),
                          "return": int(minority and game["rounds"][r]["calls"][a]["action"] == "switch")})
    def add_comparison(rows, family, left, right, metric, cohort, q=None):
        if not rows:
            return
        result, blocks = summarize(rows, family=family, left=left, right=right, metric=metric, cohort=cohort)
        result["checkpoint"] = q
        summaries.append(result)
        seed_rows.extend({**b, "checkpoint": q} for b in blocks)
    for arrival in design.ARRIVALS:
        arrival_pairs = []
        for parent_id, p in parents.items():
            t = design.Task(parent_id, arrival)
            if t.task_id in values:
                arrival_pairs.append(dict(parent_id=parent_id, support=p["support"], seed=p["seed"],
                    left=values[(parent_id, "baseline")]["persistent_through_R14"],
                    right=values[t.task_id]["persistent_through_R14"]))
        add_comparison(arrival_pairs, arrival, "no_arrival", "keep", "persistent_through_R14", "available_arrival_pairs")
        for q in range(1, 13):
            for departure in design.DEPARTURES:
                for metric in ("return_first", "return_by_two", "persistent_through_R14"):
                    rows = []
                    for parent_id, p in parents.items():
                        tasks = [design.Task(parent_id, arrival, q, d) for d in design.DEPARTURES]
                        if any(t.task_id not in values for t in tasks):
                            continue
                        source_task = design.Task(parent_id, arrival)
                        control = inventory.lookup(source_task)[0][1]
                        left = outcomes(control, p["entry_round"], q)[metric]
                        right = values[design.Task(parent_id, arrival, q, departure).task_id][metric]
                        row = dict(parent_id=parent_id, support=p["support"], seed=p["seed"], left=left, right=right)
                        rows.append(row)
                        paired.append({**row, "arrival": arrival, "departure": departure, "checkpoint": q, "metric": metric})
                    add_comparison(rows, arrival, "keep", departure, metric, "complete_checkpoint_arms", q)
    for metric in ("return_first", "return_by_two", "persistent_through_R14"):
        rows = []
        for p in manifest["single_mover_pairs"]:
            keep = json.loads(Path(p["keep_path"]).read_text())
            withdraw = json.loads(Path(p["withdraw_path"]).read_text())
            left, right = outcomes(keep, p["entry_round"])[metric], outcomes(withdraw, p["entry_round"])[metric]
            rows.append(dict(parent_id=p["parent_id"], support=p["support"], seed=p["seed"], left=left, right=right))
        add_comparison(rows, "single_mover_existing", "keep", "withdraw_one", metric, "53_validated_existing_pairs")
    output.mkdir(parents=True)
    for name, rows in (("coverage.csv", coverage), ("history-outcomes.csv", records), ("paired-outcomes.csv", paired),
                       ("summary.csv", summaries), ("seed-blocks.csv", seed_rows), ("per-decision-risks.csv", risks)):
        csv_write(output/name, rows)
    result = dict(experiment_id=design.EXPERIMENT_ID, coverage=dict(Counter(r["status"] for r in coverage)),
                  reused_single_mover_pairs=53, input_artifacts=len(inputs))
    (output/"REPORT.md").write_text("# Post-entry support cycle\n\n" + json.dumps(result, indent=2) +
        "\n\nPaired estimates use identical checkpoint histories and complete departure arms. "
        "Checkpoints are averaged within original baseline game and the four starting supports equally. "
        "Uncertainty is one delete-one-shared-seed jackknife SE over the original 50 seeds. "
        "Unestimable strata remain missing. Arrival-pattern comparisons condition on different histories. "
        "Withdrawals jointly change current support and its trajectory. Full-game persistence never resets after re-entry.\n")
    design.atomic_json(output/"provenance.json", {**result, "definition_sha256": design.fingerprint(definition),
        "inputs": inputs, "outputs": {p.name: design.file_sha256(p) for p in output.iterdir()}})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(analyze(args.raw_root, args.output_dir)))
