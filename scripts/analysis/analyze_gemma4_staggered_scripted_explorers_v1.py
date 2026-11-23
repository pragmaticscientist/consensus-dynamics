"""Validate staggered departures and distinguish the two signal response times."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from consensus_dynamics.gemma_scripted_fork_selection import EXCLUDED_STATUS

from consensus_dynamics import gemma_staggered_scripted_explorers as design
from scripts.analysis.analyze_gemma4_scripted_explorer_v1 import (
    as_task, baseline_row, build_summaries, csv_write, paired_row, summarize,
)
from scripts.experiments.control.probes.run_gemma4_staggered_scripted_explorers_v1 import (
    Inventory, any_attempt, candidate_paths,
)


def collect(raw_root):
    definition_path = raw_root/"definition.json"
    definition = json.loads(definition_path.read_text())
    if any(definition.get(k) != v for k,v in design.descriptor(definition["baseline_manifest"].get("fork_selection")).items()):
        raise ValueError("saved staggered-explorer scientific or serving contract changed")
    inventory = Inventory(raw_root,definition)
    coverage,baselines,pairs = [],[],[]
    inputs = {str(definition_path.resolve()): design.file_sha256(definition_path)}
    for task in design.tasks():
        if task.stage == "explorer" and task.task_id not in inventory.selected_ids:
            coverage.append({**as_task(task), "status": EXCLUDED_STATUS, "eligible": False,
                "artifact_path": "", "artifact_sha256": "", "reused_baseline": False, "errors": "[]"})
            continue
        found,errors = inventory.lookup(task)
        row = {**as_task(task), "status": "unattempted", "eligible": True, "artifact_path": "", "artifact_sha256": "",
               "reused_baseline": task.stage == "baseline", "errors": json.dumps([str(e) for _,e in errors])}
        paths = [found[0]] if task.stage == "baseline" and found else candidate_paths(raw_root,task)
        for path in paths:
            for item in (path,path.with_name("attempt.json")):
                if item.exists():
                    inputs[str(item.resolve())] = design.file_sha256(item)
        if found:
            path,game = found
            row.update(status="valid",artifact_path=str(path.resolve()),artifact_sha256=design.file_sha256(path))
            if task.stage == "baseline":
                baselines.append(baseline_row(task,game))
            else:
                parent = inventory.lookup(task.baseline())[0][1]
                pair = paired_row(task,parent,game)
                second = task.fork_round+2
                pair.update(second_scripted_departure_round=task.fork_round+1,
                    second_visible_decision=second if second <= 14 else None,
                    second_response_censored=second > 14)
                for label,trajectory in (("control",parent),("explorer",game)):
                    a = trajectory["config"]["focal_agent"]
                    pair[f"{label}_correct_at_second_response"] = (int(trajectory["rounds"][second]["votes"][a] == trajectory["correct_bit"]) if second <= 14 else None)
                    pair[f"{label}_switch_at_second_response"] = (int(trajectory["rounds"][second]["calls"][a]["action"] == "switch") if second <= 14 else None)
                pairs.append(pair)
        elif task.stage == "baseline":
            row["status"] = "invalid_reused_baseline"
        elif any_attempt(raw_root,task):
            row["status"] = "attempted_incomplete_or_invalid"
        elif task.stage == "explorer" and inventory.lookup(task.baseline())[0] is None:
            row["status"] = "blocked_by_parent"
        coverage.append(row)
    return definition,coverage,baselines,pairs,inputs


def analyze(raw_root,output_dir):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("saved-data analysis must run on a Slurm node")
    import fcntl
    definition,coverage,baselines,pairs,inputs = collect(raw_root)
    selection = Inventory(raw_root, definition).selection
    summary = build_summaries(baselines,pairs)
    if selection["mode"] == "focal-incorrect":
        summary = [row for row in summary if not row["group"].startswith("persistence")]
    # Select on the shared initial phase, never on a treatment-affected first response.
    for group,selected in (("recruitment_second_signal",[r for r in pairs if r["phase"]=="recruitment"]),
                           ("persistence_first_departure_second_signal",[r for r in pairs if r["phase"]=="persistence" and r["first_natural_departure"]])):
        if selection["mode"] == "focal-incorrect" and group.startswith("persistence"):
            continue
        for fork in range(1,13):
            rows = [r for r in selected if r["fork_round"]==fork]
            for supports in (design.SUPPORTS,*((s,) for s in design.SUPPORTS)):
                for metric in ("correct_at_second_response","switch_at_second_response"):
                    summary.append(summarize(rows,group=group,metric=metric,supports=supports,
                        control=f"control_{metric}",explorer=f"explorer_{metric}",scale=100,
                        unit="percent",fork_round=fork))
    output_dir.mkdir(parents=True,exist_ok=True)
    with (output_dir/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        outputs = {"coverage.csv":coverage,"baseline-events.csv":baselines,
                   "paired-histories.csv":pairs,"summary.csv":summary}
        for name,rows in outputs.items():
            csv_write(output_dir/name,rows)
        counts = {stage:{"candidate":sum(r["stage"]==stage for r in coverage),
                         "expected":sum(r["stage"]==stage and r["eligible"] for r in coverage),
                         "excluded":sum(r["stage"]==stage and not r["eligible"] for r in coverage),
                         "valid":sum(r["stage"]==stage and r["status"]=="valid" for r in coverage)}
                  for stage in ("baseline","explorer")}
        lines = ["# Two consecutive persistent scripted departures", "",
            f"Coverage: {counts['baseline']['valid']}/200 reused baselines; {counts['explorer']['valid']}/{counts['explorer']['expected']} new staggered continuations.", "",
            "The CSV prefix 'explorer' denotes consecutive scripted departures at fork and fork+1. The second selected follower follows the normal majority rule until its scheduled departure. Each scripted explorer remains correct thereafter through R14. Gemma's fork-round action/reasoning is shared. It observes the first departure at fork+1 and the second at fork+2. Its decision at fork+1 precedes the simultaneous second scripted departure. Reward counts only focal Gemma correctness at R0--R14, divided by 15.", "",
            "Use fixed-fork-round recruitment comparisons as the intervention headline. The legacy equal-parent pool of eligible recruitment forks has weights that depend on the parent's later baseline departure, so its causal interpretation is limited. All approved pooled rows are retained descriptively. Current minority size and trajectory change together; this does not identify a pure trend coefficient.", "",
            ("Only recruitment forks are eligible. If Gemma stays incorrect, correct support grows from one in control to two after the first scripted departure and three after the second. Subsequent Gemma choices remain free and may alter these counts. At R1, initially correct scripted followers can leave the minority synchronously." if selection["mode"] == "focal-incorrect" else "While Gemma remains incorrect, correct support grows from one in control to two after the first scripted departure and three after the second. If Gemma remains correct following its first natural departure, the analogous sizes are two, three and four. At R1, initially correct scripted followers can leave the minority synchronously."), "",
            "The next_switch/next_stay metrics assess only the first visible signal. For forks 1--12, separate *_second_signal groups compare correctness/action at fork+2, selected by the shared initial phase without conditioning on Gemma's treatment-affected first response. For fork 13 the second scripted departure occurs at R14; its later response is unobserved/censored, not scored as a zero response. All eligible such cells remain in overall coverage and reward summaries.", "",
            f"Fork eligibility: {selection['mode']}; {selection['excluded_count']} of {selection['candidate_count']} candidate forks deliberately excluded. Selection checks Gemma after its saved fork-round action, before its first altered observation. Future treatment decisions never determine eligibility.", "",
            "Means balance starting supports equally. Forks belong to parents and shared seed blocks; conditional errors are delete-one-seed jackknife SE, never independent-round errors. Time-to-event observations are censored at R14. Missing strata remain missing.", "",
            "| Fork | Parents | Control next SWITCH (%) | Staggered: first signal (%) | Paired difference (pp) | SE |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
        fmt = lambda x: "NA" if x is None else f"{x:.3f}"
        for row in summary:
            if row["group"]=="recruitment" and row["metric"]=="next_switch" and row["supports"]=="1,2,3,4" and row["fork_round"] is not None:
                lines.append(f"| {row['fork_round']} | {row['parent_games']} | {fmt(row['control_mean'])} | {fmt(row['explorer_mean'])} | {fmt(row['difference'])} | {fmt(row['difference_se'])} |")
        lines += ["", "Persistence is not evaluated in this wrong-side-only cohort." if selection["mode"] == "focal-incorrect" else "Primary persistence:", ""]
        for row in summary:
            if row["group"]=="persistence_first_departure" and row["supports"]=="1,2,3,4" and row["fork_round"] is None:
                lines.append(f"- {row['metric']}: control {fmt(row['control_mean'])}; staggered {fmt(row['explorer_mean'])}; paired difference {fmt(row['difference'])} (SE {fmt(row['difference_se'])}), {row['parent_games']} parents.")
        lines += ["", f"Second-response horizon: {definition['second_response_observed_continuations']} eligible forks observable, {definition['second_response_censored_continuations']} censored.", ""]
        lines += ["", "Correctness at the first decision that can observe the SECOND departure:", "",
            "| Initial phase | Fork | Parents | Control (%) | Staggered (%) | Paired difference (pp) | SE |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for row in summary:
            if row["group"].endswith("_second_signal") and row["metric"]=="correct_at_second_response" and row["supports"]=="1,2,3,4":
                lines.append(f"| {row['group']} | {row['fork_round']} | {row['parent_games']} | {fmt(row['control_mean'])} | {fmt(row['explorer_mean'])} | {fmt(row['difference'])} | {fmt(row['difference_se'])} |")
        (output_dir/"REPORT.md").write_text("\n".join(lines)+"\n")
        result = {"experiment_id":design.EXPERIMENT_ID,"contract_sha256":design.CONTRACT_SHA256,
            "coverage":counts,"baseline_games_reused":True,"scripted_explorer_count":2,
            "fork_selection":selection,
            "scripted_departure_offsets":[0,1],"second_response_censored_fork_rounds":[13],
            "definition_sha256":design.fingerprint(definition),
            "inputs":[{"path":p,"sha256":s} for p,s in sorted(inputs.items())],
            "analysis_source_sha256":design.file_sha256(Path(__file__)),
            "uncertainty":"shared seed blocks; conditional delete-one-seed jackknife SE",
            "outputs":{n:design.file_sha256(output_dir/n) for n in (*outputs,"REPORT.md")}}
        design.atomic_json(output_dir/"provenance.json",result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign-tag",default=design.DEFAULT_TAG)
    p.add_argument("--raw-root",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--run",action="store_true")
    args = p.parse_args()
    root = args.raw_root or design.RAW_ROOT/args.campaign_tag
    if args.run:
        print(json.dumps(analyze(root,args.output_dir or design.RESULTS_ROOT/args.campaign_tag)["coverage"]))
    else:
        _,coverage,_,_,_ = collect(root)
        print(json.dumps({"candidate_tasks":len(coverage),"expected_tasks":sum(r["eligible"] for r in coverage),"excluded_tasks":sum(not r["eligible"] for r in coverage),"valid_tasks":sum(r["status"]=="valid" for r in coverage),"mode":"read-only"}))


if __name__ == "__main__":
    main()
