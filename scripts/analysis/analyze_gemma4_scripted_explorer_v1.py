"""Validate explorer artifacts and estimate parent-paired, support-balanced effects."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import json
import os
from pathlib import Path
from statistics import mean, stdev

from consensus_dynamics import gemma_scripted_explorer as design
from consensus_dynamics.storage import temporary_sibling
from scripts.experiments.control.probes.run_gemma4_scripted_explorer_v1 import (
    Inventory, any_attempt, candidate_paths,
)


def csv_write(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row)) or ["status"]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    tmp = temporary_sibling(path)
    try:
        tmp.write_text(buffer.getvalue())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def focal_call(game, r):
    return game["rounds"][r]["calls"][game["config"]["focal_agent"]]


def departures(game):
    a = game["config"]["focal_agent"]
    result = []
    for before, after in zip(game["rounds"], game["rounds"][1:]):
        if (sum(v == before["votes"][a] for v in before["votes"]) > 5
            and focal_call(game, after["round"])["action"] == "switch"
            and sum(v == after["votes"][a] for v in after["votes"]) < 5):
            result.append(after["round"])
    return result


def baseline_row(task, game):
    events = departures(game)
    source_only = [r["round"] for r in game["rounds"] if r["correct_support"] == 1]
    trigger = min(source_only) if source_only else None
    post_trigger = [r for r in events if trigger is not None and r > trigger]
    return {"task_id": task.task_id, "parent_id": task.task_id, "support": task.support,
            "replicate": task.replicate, "seed": task.seed,
            "first_departure": events[0] if events else None,
            "departure_observed": bool(events), "departure_rounds": json.dumps(events),
            "first_wrong_9_1_state": trigger,
            "first_departure_after_9_1": post_trigger[0] if post_trigger else None,
            "observation_end": 14,
            "reward_percent": 100*mean(r["votes"][game["config"]["focal_agent"]] == game["correct_bit"]
                                       for r in game["rounds"])}


def event_outcomes(game, fork, starts_correct):
    a, correct = game["config"]["focal_agent"], game["correct_bit"]
    future = game["rounds"][fork+1:]
    event = next((r["round"]-fork for r in future
                  if (r["votes"][a] == correct) != starts_correct), None)
    return {"event_observed": int(event is not None), "event_elapsed": event,
            "event_round": fork+event if event is not None else None,
            "censored": event is None, "observation_horizon": 14-fork,
            "restricted_run_length": event-1 if event is not None else 14-fork,
            "postfork_correct_percent": 100*mean(r["votes"][a] == correct for r in future),
            "reward_percent": 100*mean(r["votes"][a] == correct for r in game["rounds"]),
            "switch": int(focal_call(game, fork+1)["action"] == "switch"),
            "stay": int(focal_call(game, fork+1)["action"] == "stay")}


def paired_row(task, baseline, explorer):
    a, fork = baseline["config"]["focal_agent"], task.fork_round
    starts_correct = baseline["rounds"][fork]["votes"][a] == baseline["correct_bit"]
    events = departures(baseline)
    return {"task_id": task.task_id, "parent_id": task.baseline().task_id,
            "support": task.support, "replicate": task.replicate, "seed": task.seed,
            "fork_round": fork, "first_response_round": fork+1,
            "previous_correct_support": baseline["rounds"][fork-1]["correct_support"],
            "control_correct_support_at_fork": baseline["rounds"][fork]["correct_support"],
            "explorer_correct_support_at_fork": explorer["rounds"][fork]["correct_support"],
            "control_first_agree_count": focal_call(baseline, fork+1)["agree_count"],
            "explorer_first_agree_count": focal_call(explorer, fork+1)["agree_count"],
            "phase": "persistence" if starts_correct else "recruitment",
            "first_natural_departure": bool(events and events[0] == fork),
            **{f"{condition}_{k}": v for condition, game in (("control", baseline), ("explorer", explorer))
               for k, v in event_outcomes(game, fork, starts_correct).items()}}


def weighted_value(rows, field, supports):
    by_support = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["support"] in supports:
            by_support[row["support"]][row["parent_id"]].append(row[field])
    if any(not by_support[s] for s in supports):
        return None
    return mean(mean(mean(values) for values in by_support[s].values()) for s in supports)


def estimate(rows, field, supports, *, baseline=False):
    point = weighted_value(rows, field, supports)
    blocks = sorted({r["seed"] for r in rows if r["support"] in supports})
    if point is None or len(blocks) < 2:
        return point, None
    if baseline:
        values = [weighted_value([r for r in rows if r["seed"] == b], field, supports) for b in blocks]
        return point, stdev(values)/len(values)**.5 if all(v is not None for v in values) else None
    deleted = [weighted_value([r for r in rows if r["seed"] != b], field, supports) for b in blocks]
    if any(v is None for v in deleted):
        return point, None
    pseudo = [len(blocks)*point-(len(blocks)-1)*v for v in deleted]
    return point, stdev(pseudo)/len(pseudo)**.5


def summarize(rows, *, group, metric, supports, control, explorer=None, scale=1., unit="percent",
              fork_round=None, baseline=False):
    rows = [r for r in rows if r["support"] in supports]
    result = {"group": group, "metric": metric, "supports": ",".join(map(str, supports)),
              "fork_round": fork_round, "unit": unit, "histories": len(rows),
              "parent_games": len({r["parent_id"] for r in rows}),
              "seed_blocks": len({r["seed"] for r in rows}),
              "uncertainty": "seed-block SEM" if baseline else "delete-one-seed jackknife SE",
              "support_weighting": "equal supports; equal eligible parent games; equal eligible forks per parent"}
    for name, field in (("control", control), ("explorer", explorer)):
        point, se = estimate(rows, field, supports, baseline=baseline) if field else (None, None)
        result[f"{name}_mean"] = point*scale if point is not None else None
        result[f"{name}_se"] = se*scale if se is not None else None
        result[f"{name}_lower_1se"] = (point-se)*scale if point is not None and se is not None else None
        result[f"{name}_upper_1se"] = (point+se)*scale if point is not None and se is not None else None
    if explorer:
        paired = [{**r, "_difference": r[explorer]-r[control]} for r in rows]
        point, se = estimate(paired, "_difference", supports)
        result.update(difference=point*scale if point is not None else None,
                      difference_se=se*scale if se is not None else None,
                      difference_lower_1se=(point-se)*scale if point is not None and se is not None else None,
                      difference_upper_1se=(point+se)*scale if point is not None and se is not None else None)
    else:
        result.update(difference=None, difference_se=None)
    return result


def build_summaries(baselines, pairs):
    summaries = []
    support_sets = (design.SUPPORTS, *((s,) for s in design.SUPPORTS))
    for supports in support_sets:
        for r in range(1, 15):
            cumulative = [{**b, "outcome": int(b["first_departure"] is not None and b["first_departure"] <= r)}
                          for b in baselines]
            summaries.append(summarize(cumulative, group="baseline", metric=f"first_departure_by_R{r}",
                                       supports=supports, control="outcome", scale=100, baseline=True))
            risk = [{**b, "outcome": int(b["first_departure"] == r)} for b in baselines
                    if b["first_departure"] is None or b["first_departure"] >= r]
            summaries.append(summarize(risk, group="baseline_hazard", metric=f"departure_at_R{r}",
                                       supports=supports, control="outcome", scale=100))
        for elapsed in range(1, 15):
            risk = [{**b, "outcome": int(b["first_departure_after_9_1"] == b["first_wrong_9_1_state"]+elapsed)}
                    for b in baselines if b["first_wrong_9_1_state"] is not None
                    and b["first_wrong_9_1_state"]+elapsed <= 14
                    and (b["first_departure_after_9_1"] is None
                         or b["first_departure_after_9_1"] >= b["first_wrong_9_1_state"]+elapsed)]
            summaries.append(summarize(risk, group="baseline_after_9_1", metric=f"departure_at_lag_{elapsed}",
                                       supports=supports, control="outcome", scale=100))
        summaries.append(summarize(baselines, group="baseline", metric="reward", supports=supports,
                                   control="reward_percent", baseline=True))
    groups = {
        "recruitment": [r for r in pairs if r["phase"] == "recruitment"],
        "persistence_first_departure": [r for r in pairs if r["phase"] == "persistence" and r["first_natural_departure"]],
        "persistence_all_histories_secondary": [r for r in pairs if r["phase"] == "persistence"],
    }
    for group, selected in groups.items():
        action = "switch" if group == "recruitment" else "stay"
        for fork in (None, *design.FORK_ROUNDS):
            rows = selected if fork is None else [r for r in selected if r["fork_round"] == fork]
            metrics = [(f"next_{action}", action, 100, "percent"),
                       ("event_by_R14", "event_observed", 100, "percent"),
                       ("postfork_correctness", "postfork_correct_percent", 1, "percent"),
                       ("reward", "reward_percent", 1, "percent")]
            if fork is not None:
                metrics.append(("restricted_run_length", "restricted_run_length", 1, "rounds"))
            for supports in support_sets:
                for metric, suffix, scale, unit in metrics:
                    summaries.append(summarize(rows, group=group, metric=metric, supports=supports,
                        control=f"control_{suffix}", explorer=f"explorer_{suffix}",
                        scale=scale, unit=unit, fork_round=fork))
    return summaries


def collect(raw_root):
    definition_path = raw_root/"definition.json"
    definition = json.loads(definition_path.read_text())
    if any(definition.get(k) != v for k, v in design.descriptor().items()):
        raise ValueError("saved scientific or serving contract differs from the registered campaign")
    inventory = Inventory(raw_root, definition)
    coverage, baselines, pairs = [], [], []
    inputs = [{"path": str(definition_path.resolve()), "sha256": design.file_sha256(definition_path)}]
    for task in design.tasks():
        found, errors = inventory.lookup(task)
        row = {**as_task(task), "status": "unattempted", "artifact_path": "", "artifact_sha256": "",
               "errors": json.dumps([str(e) for _, e in errors])}
        for path in candidate_paths(raw_root, task):
            for item in (path, path.with_name("attempt.json")):
                if item.exists():
                    inputs.append({"path": str(item.resolve()), "sha256": design.file_sha256(item)})
        if found:
            path, game = found
            row.update(status="valid", artifact_path=str(path.resolve()), artifact_sha256=design.file_sha256(path))
            if task.stage == "baseline":
                baselines.append(baseline_row(task, game))
            else:
                parent = inventory.lookup(task.baseline())[0][1]
                pairs.append(paired_row(task, parent, game))
        elif any_attempt(raw_root, task):
            row["status"] = "attempted_incomplete_or_invalid"
        elif task.stage == "explorer" and inventory.lookup(task.baseline())[0] is None:
            row["status"] = "blocked_by_parent"
        coverage.append(row)
    # Parent artifacts can be referenced by many forks; retain one input hash each.
    unique = {r["path"]: r for r in inputs}
    return definition, coverage, baselines, pairs, list(unique.values())


def as_task(task):
    return {"task_id": task.task_id, "stage": task.stage, "support": task.support,
            "replicate": task.replicate, "seed": task.seed, "fork_round": task.fork_round}


def analyze(raw_root, output_dir):
    definition, coverage, baselines, pairs, inputs = collect(raw_root)
    summaries = build_summaries(baselines, pairs)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir/".lock").open("a") as lock:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        outputs = {"coverage.csv": coverage, "baseline-events.csv": baselines,
                   "paired-histories.csv": pairs, "summary.csv": summaries}
        for name, rows in outputs.items():
            csv_write(output_dir/name, rows)
        counts = {stage: {"expected": sum(r["stage"] == stage for r in coverage),
                          "valid": sum(r["stage"] == stage and r["status"] == "valid" for r in coverage)}
                  for stage in ("baseline", "explorer")}
        report = ["# One-Gemma scripted-explorer experiment", "",
                  f"Coverage: {counts['baseline']['valid']}/200 baselines; {counts['explorer']['valid']}/2600 explorer continuations.", "",
                  "Means weight eligible forks within parent game, games within start, and the four starts equally. "
                  "Conditional estimates use a delete-one-seed jackknife; complete baseline means use seed-block SEM. "
                  "All intervals are one SE. Empty support strata or insufficient blocks yield missing estimates/uncertainty.", "",
                  "Recruitment changes both current minority size and the recent count trajectory. "
                  "Persistence contrasts condition on a natural baseline departure, shared by both continuations. "
                  "Recorded controls are reused; shared seeds do not guarantee identical GPU samples after a fork. "
                  "Event times remain censored at R14, and duration comparisons are stratified by fork round.", "",
                  "At intervention R1, other scripted agents may simultaneously leave the initially correct side. "
                  "The explorer therefore need not produce net minority growth relative to R0; its contribution "
                  "is one additional correct participant relative to the paired control.", "",
                  "| Outcome | Control (%) | Explorer (%) | Paired difference (pp), SE | Parents |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        def fmt(value):
            return "NA" if value is None else f"{value:.3f}"
        for r in summaries:
            if (r["supports"] == "1,2,3,4" and r["fork_round"] is None
                and r["group"] in ("recruitment", "persistence_first_departure")
                and r["metric"].startswith("next_")):
                report.append(f"| {r['group']} / {r['metric']} | {fmt(r['control_mean'])} | "
                              f"{fmt(r['explorer_mean'])} | {fmt(r['difference'])}, {fmt(r['difference_se'])} | {r['parent_games']} |")
        report += ["", "See paired-histories.csv for per-history event times, censoring, first responses and rewards; "
                   "baseline-events.csv for natural departures; summary.csv for risk sets and support/round strata.", ""]
        tmp = temporary_sibling(output_dir/"REPORT.md")
        tmp.write_text("\n".join(report))
        tmp.replace(output_dir/"REPORT.md")
        names = (*outputs, "REPORT.md")
        provenance = {"experiment_id": design.EXPERIMENT_ID, "definition_sha256": design.fingerprint(definition),
            "contract_sha256": design.CONTRACT_SHA256, "coverage": counts, "inputs": inputs,
            "analysis_source_sha256": design.file_sha256(Path(__file__)),
            "replication_unit": "shared seed block; all forks grouped by parent game",
            "outputs": {n: design.file_sha256(output_dir/n) for n in names}}
        design.atomic_json(output_dir/"provenance.json", provenance)
    return provenance


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign-tag", default=design.DEFAULT_TAG)
    p.add_argument("--raw-root", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--run", action="store_true")
    args = p.parse_args(argv)
    root = args.raw_root or design.RAW_ROOT/args.campaign_tag
    if not args.run:
        _, coverage, _, _, _ = collect(root)
        print(json.dumps({"expected_tasks": len(coverage), "valid_tasks": sum(r["status"] == "valid" for r in coverage),
                          "mode": "read-only"}))
        return 0
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("saved-data analysis must run on a Slurm node")
    result = analyze(root, args.output_dir or design.RESULTS_ROOT/args.campaign_tag)
    print(json.dumps(result["coverage"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
