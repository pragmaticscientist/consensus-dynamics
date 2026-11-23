"""Freeze Figure 5 definitions, historical timing evidence and dry runs on CPU Slurm.

This preparer never submits experiments, starts a server, loads credentials, or
sends API calls. The shared V7 planner/runners remain the scientific authority.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

from consensus_dynamics import pnas_individual_v7 as design
from consensus_dynamics.experiment import role_instructions, rules_for_instruction_variant
from scripts.experiments.pipelines import run_pnas_individual_v7_hybrid as hybrid
from scripts.experiments.pipelines import run_pnas_individual_v7_local as local
from scripts.experiments.pipelines import submit_pnas_individual_v7 as planner

FAMILIES = ("scripted-mixtures", "disclosed-mixtures", "gemma-luna-mixtures")
DEFAULT_TAG = "pnas-v7-figure5-mixtures-r1"
HISTORICAL_ROOTS = {
    "scripted-mixtures": (
        "vllm-results/gemma4_online_policy_mixture_v1/v1-h100-r1",
        "vllm-results/gemma4_online_policy_mixture_v1/v1-h100-r1-failed-recovery"),
    "disclosed-mixtures": (
        "vllm-results/gemma4_online_policy_mixture_disclosed_v1/v1-informed-h100-r1",),
    "gemma-luna-mixtures": (
        "vllm-results/gemma4_gpt6_luna_online_mixture_v1/v1-h100-r1",
        "vllm-results/gemma4_gpt6_luna_online_mixture_seeds6to10_v1/seeds6to10-h100-r1"),
}
BASELINE_INPUTS = (
    ("gemma4-31b", "gemma-baseline40-complete-20261101-r1", "d62a1f3b2d06f7e033f735d9339e8c61da67846ca61a9bd3779a53462612355e"),
    ("gpt-6-luna", "pnas-v7-baseline-wrong-majority-r2-gpt-6-luna-20261030", "a18dfb6607032994deffb0ff5e2e3258d422f2967587070b7a18fee9404cb843"),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def size_walltime(work_seconds, overhead_seconds):
    """Retain overhead once, add forty minutes and include five-minute rounding."""
    if work_seconds <= 0 or overhead_seconds < 0:
        raise ValueError("runtime work must be positive and retained overhead nonnegative")
    raw = work_seconds + overhead_seconds
    expected_minutes = math.ceil(raw / 60)
    walltime_minutes = math.ceil((expected_minutes + 40) / 5) * 5
    margin = walltime_minutes * 60 - raw
    if not 2400 <= margin <= 3600:
        raise ValueError("runtime padding including rounding exceeds the one-hour bound")
    return dict(raw_expected_seconds=raw, expected_runtime_minutes=expected_minutes,
                walltime_margin_minutes=walltime_minutes-expected_minutes,
                walltime_seconds=walltime_minutes*60, total_margin_seconds=margin)


def selected_tasks(family, condition, shard):
    if family == "gemma-luna-mixtures":
        return hybrid.build_tasks()
    all_tasks = local._all_tasks(family, "gemma4-31b", condition, DEFAULT_TAG)
    return local._selected_tasks(family, all_tasks, shard, 2)


def task_key(family, task):
    support = getattr(task, "support", getattr(task, "initial_correct_support", None))
    if family == "gemma-luna-mixtures":
        return task.n_luna, support, task.replicate, task.seed
    return (task.random_agent_count, task.majority_follower_count,
            support, task.replicate, task.seed)


def historical_key(family, row):
    if family == "gemma-luna-mixtures":
        return row["n_luna"], row["initial_correct_support"], row["replicate"], row["seed"]
    if family == "disclosed-mixtures":
        kr, km = (row["k"], 0) if row["role"] == "random" else (0, row["k"])
    else:
        kr, km = row["k_r"], row["k_m"]
    return kr, km, row["initial_correct_support"], row["replicate"], row["seed"]


def request_bounds(family, tasks):
    luna_calls = sum(t.n_luna * 14 for t in tasks) if family == "gemma-luna-mixtures" else 0
    if family == "gemma-luna-mixtures":
        gemma_calls = sum(t.n_gemma * 14 for t in tasks)
    else:
        gemma_calls = sum((9-t.random_agent_count-t.majority_follower_count)*14 for t in tasks)
    return dict(games=len(tasks), local_gemma_calls=gemma_calls, luna_api_calls=luna_calls,
                maximum_retries_per_call=0, source_calls=0,
                full_success_only=True)


def historical_inventory(root, family):
    """Validate complete old-prompt tasks; retain every allocation's non-game time."""
    from scripts.experiments.robustness import run_gemma4_online_mixture_v1 as scripted
    from scripts.experiments.robustness import run_gemma4_online_disclosed_mixture_v1 as disclosed
    from scripts.experiments.robustness import run_gemma4_luna_online_mixture_v1 as live
    runner = {"scripted-mixtures": scripted, "disclosed-mixtures": disclosed,
              "gemma-luna-mixtures": live}[family]
    valid, invalid, manifests = {}, [], []
    by_allocation = defaultdict(lambda: dict(timed_seconds=0.0, manifests=[]))
    for relative in HISTORICAL_ROOTS[family]:
        for path in sorted((root / relative).glob("**/jobs/*.json")):
            if "old" in path.parts:
                raise ValueError("archived files cannot be timing inputs")
            saved = json.loads(path.read_text())
            definition_path = path.parent.parent / "definition.json"
            definition = json.loads(definition_path.read_text())
            if (definition["serving_profile"] != scripted.design.serving_metadata()
                    or definition["num_rounds"] != 15 or definition["population_size"] != 10
                    or definition["objectives"] != ["individual"]
                    or definition["prompt_version"] != "v2"):
                raise ValueError(f"historical profile/schedule mismatch: {definition_path}")
            if family == "gemma-luna-mixtures":
                old_design = live.registered_design(definition["campaign_design"])
                tasks = old_design.tasks(("individual",))
                luna_profile = definition["luna_serving_profile"]
                if (luna_profile["reasoning_effort"] != "medium"
                        or luna_profile["max_output_tokens"] != 2048
                        or luna_profile["automatic_retries_per_call"] != 0):
                    raise ValueError("historical hybrid Luna serving mismatch")
            else:
                old_design = scripted.registered_design(definition["campaign_design"]) if family == "scripted-mixtures" else disclosed.design
                tasks = old_design.tasks(("individual",), int(path.parent.parent.name.split("-")[-1]))
            tasks_by_id = {t.task_id: t for t in tasks}
            record = dict(path=str(path), sha256=sha(path), job_id=saved["job_id"],
                          definition_path=str(definition_path), definition_sha256=sha(definition_path),
                          selected_outcomes=len(saved["outcomes"]),
                          outcome_counts=dict(Counter(r["status"] for r in saved["outcomes"])),
                          campaign_started_at=saved["started_at"], campaign_finished_at=saved["finished_at"])
            manifests.append(record)
            allocation = by_allocation[saved["job_id"]]
            allocation["manifests"].append(str(path))
            allocation["timed_seconds"] += sum(float(r["elapsed_seconds"]) for r in saved["outcomes"] if "elapsed_seconds" in r)
            for row in saved["outcomes"]:
                if row["status"] != "complete" or "elapsed_seconds" not in row:
                    continue
                task = tasks_by_id[row["task_id"]]
                game_path = path.parent.parent / "games" / task.task_id / "game.json"
                try:
                    game = runner.validate_game(game_path, task, definition)
                except Exception as exc:
                    invalid.append(dict(path=str(game_path), error=str(exc)))
                    continue
                if (game["rounds"][0]["origin"] != "external_assignment"
                        or len(game["rounds"]) != 15
                        or task.seed != design.SEEDS[task.replicate-1]):
                    raise ValueError("historical assigned start, horizon or original seed mismatch")
                key = historical_key(family, row)
                if key in valid:
                    raise ValueError(f"duplicate complete historical timing cell: {key}")
                valid[key] = dict(path=str(game_path), sha256=sha(game_path), job_id=saved["job_id"],
                                  task_id=task.task_id, key=list(key), elapsed_seconds=row["elapsed_seconds"],
                                  checkpoint_revision=definition["checkpoint_revision"])
    for job_id, allocation in by_allocation.items():
        output = subprocess.check_output(["sacct", "-X", "-j", job_id,
            "--format=JobID,State,ElapsedRaw,Start,End,AllocTRES", "-Pn"], text=True).strip()
        if len(output.splitlines()) != 1:
            raise ValueError("timing reference must select exactly one allocation")
        job, state, elapsed, start, end, tres, *_ = output.split("|")
        if (job != job_id or state not in ("COMPLETED", "FAILED")
                or "gres/gpu:h100=1" not in tres):
            raise ValueError("timing reference must be a terminal one-H100 allocation")
        overhead = int(elapsed) - allocation["timed_seconds"]
        if overhead < -1:
            raise ValueError("game timings exceed serial allocation runtime")
        allocation.update(job_id=job_id, state=state, elapsed_seconds=int(elapsed),
                          retained_overhead_seconds=max(0.0, overhead), slurm_accounting=output)
    if not valid or not by_allocation:
        raise ValueError("no valid historical timing inputs")
    return dict(valid=valid, invalid_complete_artifacts=invalid, manifests=manifests,
                allocations=list(by_allocation.values()))


def estimate_selection(family, tasks, inventory):
    rows, replacements = [], []
    for task in tasks:
        key = task_key(family, task)
        if key in inventory["valid"]:
            rows.append(dict(selected_task_id=task.task_id, **inventory["valid"][key]))
        else:
            # A failed old-prompt game is never called complete or dropped from
            # the new grid. Bound its timing by the slowest valid same-composition,
            # same-support game; this is a runtime estimate, never an outcome.
            peers = [row for other, row in inventory["valid"].items() if other[:-2] == key[:-2]]
            if not peers:
                raise ValueError(f"no matching composition/support timing for {key}; calibration required")
            peer = max(peers, key=lambda row: row["elapsed_seconds"])
            row = dict(selected_task_id=task.task_id, missing_exact_key=list(key),
                       estimate_only=True, method="maximum complete same-composition/support replicate", **peer)
            rows.append(row)
            replacements.append(row)
    overhead = max(r["retained_overhead_seconds"] for r in inventory["allocations"])
    work = sum(row["elapsed_seconds"] for row in rows)
    return dict(**size_walltime(work, overhead), selected_games=len(tasks),
                selected_work_seconds=work, retained_overhead_seconds=overhead,
                exact_complete_timing_cells=len(rows)-len(replacements), bounded_timing_cells=replacements,
                selected_game_timings=rows, reference_jobs=[r["job_id"] for r in inventory["allocations"]],
                method="sum selected serial old-prompt game work; retain maximum measured allocation overhead once; add forty minutes and round up to five minutes")


def freeze_prompts():
    records = {}
    for family in FAMILIES:
        conditions = ("random", "majority") if family == "disclosed-mixtures" else (None,)
        for condition in conditions:
            for task in selected_tasks(family, condition, 0) + (() if family == "gemma-luna-mixtures" else selected_tasks(family, condition, 1)):
                disclosure = getattr(task, "role_disclosure", None)
                count = getattr(task, "role_disclosure_count", None)
                key = f"{family}/{disclosure or 'baseline'}/{count or 0}"
                if key in records:
                    continue
                variant = {"scripted-mixtures": design.MIXTURE_DESIGN, "disclosed-mixtures": design.DISCLOSED_DESIGN,
                           "gemma-luna-mixtures": design.HYBRID_DESIGN}[family]
                common = dict(prompt_version="v7", instruction_variant="individual_goal", information_variant="baseline",
                              protocol_variant=variant, role_disclosure=disclosure, role_disclosure_count=count, population_size=10)
                texts = dict(rules=rules_for_instruction_variant("individual_goal", prompt_version="v7"),
                             source_instruction=role_instructions(True, **common), uninformed_instruction=role_instructions(False, **common))
                records[key] = dict(texts=texts, sha256={k: design.fingerprint(v) for k,v in texts.items()},
                                    protocol=design.protocol_id(family=variant, role_disclosure=disclosure))
    return records


def baseline_dependencies(root):
    from consensus_dynamics.pnas_v7_controls import read_parent_manifest
    from scripts.experiments.pipelines import run_pnas_individual_v7_luna as luna
    records = []
    for model, relative, expected_hash in BASELINE_INPUTS:
        directory = root / "results/pnas_individual_v7_v1/analysis" / relative
        path = directory / "cohort-manifest.json"
        if sha(path) != expected_hash:
            raise ValueError("pinned V7 baseline comparator manifest changed")
        if model == luna.MODEL_ID:
            inputs = json.loads(path.read_text())["inputs"]
            task_root = Path(inputs[0]["path"]).parent.parent
            tasks = luna.build_tasks("baseline", "pnas-v7-baseline-wrong-majority-r2", output_root=task_root)
            by_path = {str(task.output_path.resolve()): task for task in tasks}
            if {str(Path(row["path"]).resolve()) for row in inputs} != set(by_path):
                raise ValueError("Luna baseline manifest differs from native forty-task grid")
            for row in inputs:
                artifact = Path(row["path"])
                if sha(artifact) != row["sha256"]:
                    raise ValueError("pinned Luna baseline artifact changed")
                luna.validate_task_artifact(by_path[str(artifact.resolve())])
            metadata = inputs
        else:
            _, parents = read_parent_manifest(path, expected_kind="baseline",
                expected_design=design.BASELINE_DESIGN, expected_models=(model,))
            metadata = [row["meta"] for row in parents.values()]
        cells = {(row["support"], row["replicate"], row["seed"]) for row in metadata}
        expected = {(support, replicate, seed) for support in design.SUPPORTS
                    for replicate, seed in enumerate(design.SEEDS, 1)}
        if len(metadata) != 40 or cells != expected:
            raise ValueError("Figure 5 comparator requires all forty validated original baseline cells")
        records.append(dict(model=model, manifest=str(path), manifest_sha256=expected_hash,
                            coverage_path=str(directory/"coverage.json"), coverage_sha256=sha(directory/"coverage.json"),
                            validated_games=40, rerun=False))
    return records


def prepare(args):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("run validation, tests and preflights on CPU Slurm")
    if args.output_root.exists():
        raise ValueError("preparation output must be a fresh directory")
    design.validate_tag(args.campaign_tag)
    design.check_prompt_contract()
    status = subprocess.check_output(["git", "-C", str(args.project_dir), "status", "--porcelain"], text=True)
    if status:
        raise ValueError("project-dir must be a clean committed inference checkout")
    imports_root = Path(__file__).resolve().parents[3]
    sources = set((*local.SOURCE_FILES, *hybrid.SOURCE_PATHS,
                   "scripts/experiments/pipelines/submit_pnas_individual_v7.py", "vllm/run_pnas_individual_v7_local.sbatch",
                   "vllm/assigned_support_grid_campaign.sbatch"))
    for relative in sources:
        if sha(imports_root / relative) != sha(args.project_dir / relative):
            raise ValueError(f"preparation imports differ from inference checkout: {relative}")
    revision, checkpoint_hashes = local._validate_snapshot(args.model_root / local.VLLM_MODEL_SPECS["gemma4-31b"].model_dir)
    baselines = baseline_dependencies(args.historical_root)
    inventories = {family: historical_inventory(args.historical_root, family) for family in FAMILIES}
    args.output_root.mkdir(parents=True, exist_ok=False)
    runtime_evidence = {}
    for family, inventory in inventories.items():
        # JSON has string keys; exact task keys remain visible in each row.
        runtime_evidence[family] = {**inventory, "valid": list(inventory["valid"].values())}
    write_json(args.output_root / "historical-inputs.json", runtime_evidence)
    write_json(args.output_root / "rendered-prompts.json", freeze_prompts())
    write_json(args.output_root / "baseline-comparators.json", {"baselines": baselines, "baseline_reruns": 0})
    jobs, timing_entries = [], []
    for family in FAMILIES:
        conditions = ("random", "majority") if family == "disclosed-mixtures" else (None,)
        for condition in conditions:
            for shard in range(1 if family == "gemma-luna-mixtures" else 2):
                tasks = selected_tasks(family, condition, shard)
                timing = estimate_selection(family, tasks, inventories[family])
                if timing["walltime_seconds"] > 36*3600:
                    raise ValueError(f"{family}/{condition}/{shard} exceeds the measured 36h partition limit; prepare explicit continuation before launch")
                if any(r["checkpoint_revision"] != revision for r in timing["selected_game_timings"]):
                    raise ValueError("historical and current checkpoint revisions differ")
                label = f"{family}-{condition or 'baseline'}-s{shard}"
                evidence_path = args.output_root / f"{label}.runtime.json"
                write_json(evidence_path, timing)
                entry = dict(family=family, model="gemma4-31b", condition=condition, shard_index=shard,
                             expected_runtime_minutes=timing["expected_runtime_minutes"], runtime_reference=str(evidence_path),
                             walltime_margin_minutes=timing["walltime_margin_minutes"])
                timing_entries.append(entry)
                options = SimpleNamespace(**vars(args), stage="main", family=family, models=["gemma4-31b"],
                    condition=condition, shard_index=shard, initial_baseline_tag="pnas-v7-baseline-wrong-majority-r2",
                    baseline_ledger_root=None, parent_manifest=None, max_cost_usd=80.0 if family=="gemma-luna-mixtures" else None,
                    max_cost_per_game_usd=.25, estimated_runtime_minutes=entry["expected_runtime_minutes"],
                    runtime_reference=str(evidence_path), walltime_margin_minutes=entry["walltime_margin_minutes"])
                job, = planner.build_plan(options)
                if job.requires or job.games != len(tasks) or Path(job.output).exists():
                    raise ValueError(f"expected fresh exact Figure 5 plan: {label}")
                preview = [str(args.runner_python), "-m", "scripts.experiments.pipelines.submit_pnas_individual_v7", "--stage", "main",
                    "--family", family, "--models", "gemma4-31b", "--campaign-tag", args.campaign_tag,
                    "--shard-index", str(shard), "--project-dir", str(args.project_dir), "--artifact-root", str(args.artifact_root),
                    "--inference-env", str(args.inference_env), "--model-root", str(args.model_root), "--runner-python", str(args.runner_python),
                    "--estimated-runtime-minutes", str(entry["expected_runtime_minutes"]), "--walltime-margin-minutes", str(entry["walltime_margin_minutes"]),
                    "--runtime-reference", str(evidence_path), "--dry-run"]
                if condition:
                    preview += ["--condition", condition]
                if family == "gemma-luna-mixtures":
                    preview += ["--max-cost-usd", "80", "--max-cost-per-game-usd", ".25"]
                result = subprocess.run(preview, cwd=args.project_dir, text=True, capture_output=True)
                (args.output_root / f"{label}.dry-run.stdout").write_text(result.stdout)
                (args.output_root / f"{label}.dry-run.stderr").write_text(result.stderr)
                if result.returncode:
                    raise ValueError(f"coordinator dry run failed: {result.stderr}")
                output = planner.preflight_job(job, options)
                (args.output_root / f"{label}.preflight.stdout").write_text(output)
                if family == "gemma-luna-mixtures":
                    native = hybrid._build_parser().parse_args(job.preflight_argv[3:])
                    definition = hybrid.campaign_definition(native)
                    selected_rows = definition["tasks"]
                    selected_hash = definition["schedule"]["selected_task_sha256"]
                else:
                    native = local._parser().parse_args(job.preflight_argv[3:])
                    native.model_path = args.model_root / local.VLLM_MODEL_SPECS["gemma4-31b"].model_dir
                    definition, selected, _, _ = local.build_plan(native)
                    if {t.task_id for t in tasks} != {t.task_id for t in selected}:
                        raise ValueError("native preflight schedule differs from selected grid")
                    task_ids = {t.task_id for t in selected}
                    selected_rows = [row for row in definition["tasks"] if row["task_id"] in task_ids]
                    selected_hash = design.fingerprint(selected_rows)
                write_json(args.output_root / f"{label}.definition.json", definition)
                jobs.append(dict(**asdict(job), label=label, shard_index=shard, preview_argv=preview,
                    preview_command=shlex.join(preview), selected_tasks=selected_rows, selected_tasks_sha256=selected_hash,
                    definition_sha256=definition["definition_sha256"], preflight_status="passed", submission_executed=False,
                    request_bounds=request_bounds(family,tasks)))
                if Path(job.output).exists():
                    raise ValueError("preflight wrote an experiment output root")
    write_json(args.output_root / "runtime-estimates.json", {"entries": timing_entries})
    manifest = dict(schema="pnas_v7_figure5_preparation_v1", mode="preparation_only", approved=False,
        prepared_at_utc=datetime.now(timezone.utc).isoformat(), cpu_slurm_job_id=os.environ["SLURM_JOB_ID"],
        campaign_tag=args.campaign_tag, inference_source=str(args.project_dir),
        inference_source_commit=subprocess.check_output(["git","-C",str(args.project_dir),"rev-parse","HEAD"],text=True).strip(),
        inference_source_sha256={p:sha(args.project_dir/p) for p in sorted(sources)}, preparation_source_sha256=sha(Path(__file__)),
        checkpoint_revision=revision, checkpoint_metadata_sha256=checkpoint_hashes,
        schedule_sha256=design.fingerprint(design.schedule()), jobs=jobs, total_games=sum(j["games"] for j in jobs),
        baseline_reruns=0, proposed_hybrid_ceiling_usd=80.0, per_game_ceiling_usd=.25,
        budget_description="Proposed maximum ceiling only; not approved, reserved or forecast spend. No credentials inspected.",
        main_baseline_family_reruns=0, registered_zero_scripted_composition_games=20,
        hybrid_admission_deadline="remaining Slurm allocation by default; explicit CLI limit remains bounded by allocation; unchanged >=1800s drain",
        scoring_contract="CIC includes R0; source excluded; supports1–4 equally weighted; Gemma and Luna groups reported separately; no seed exclusion inferred from old failures.",
        downstream_dependencies=["V7 Gemma fitted policy must be fit/reviewed before panel A-right and fitted B simulations; live collection is independent."],
        blockers=["Owner response plan and explicit experiment launch authorization required."],
        submission_executed=False, api_calls_sent=False, model_started=False)
    write_json(args.output_root / "preparation.json", manifest)
    write_json(args.output_root / "SHA256SUMS.json", {p.name:sha(p) for p in args.output_root.iterdir() if p.is_file()})
    print(json.dumps(dict(jobs=len(jobs),games=manifest["total_games"],output_root=str(args.output_root),preflights="all_passed",submission_executed=False),indent=2))
    return 0


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("project-dir", "artifact-root", "historical-root", "output-root", "inference-env", "model-root"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--runner-python",type=Path,default=Path(sys.executable))
    parser.add_argument("--campaign-tag",default=DEFAULT_TAG)
    args=parser.parse_args(argv)
    for name in ("project_dir", "artifact_root", "historical_root", "output_root", "inference_env", "model_root"):
        setattr(args,name,getattr(args,name).resolve())
    args.runner_python=args.runner_python.absolute()
    return prepare(args)

if __name__=="__main__":
    raise SystemExit(main())
