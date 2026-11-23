"""Prepare Figure 4 clue jobs and audit old-prompt timing; never submit experiments.

Run on CPU Slurm. The shared V7 planner and runners own schedules, model settings,
protocols and preflights. This command only records their six concrete jobs,
freezes rendered instructions, and sizes work from hash-pinned historical games.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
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
from consensus_dynamics.open_weight_campaign import serving_config_for_model
from consensus_dynamics.validation import validate_artifact
from scripts.experiments.pipelines import run_pnas_individual_v7_local as local
from scripts.experiments.pipelines import run_pnas_individual_v7_luna as luna
from scripts.experiments.pipelines import submit_pnas_individual_v7 as planner


OLD_PROMPTS = {"v7_same_model": "v3", "v7_coord": "v5", "v7_coord_plus": "v4"}
DEFAULT_TAG = "pnas-v7-figure4-clues-r1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seconds(start, end):
    value = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
    if value <= 0:
        raise ValueError("historical timestamps must have positive elapsed time")
    return value


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def size_walltime(work_seconds, retained_seconds):
    """Retain overhead, add forty minutes, then round up to five minutes."""
    raw = work_seconds + retained_seconds
    expected_minutes = math.ceil(raw / 60)
    walltime_minutes = math.ceil((expected_minutes + 40) / 5) * 5
    if not 2400 <= walltime_minutes * 60 - raw <= 3600:
        raise ValueError("rounding and padding must stay within one hour")
    return raw, expected_minutes, walltime_minutes - expected_minutes


def historical_inputs(root, model, version):
    if version == "v5":
        path = root / "results/prompt-v2-v5-paper-summary-v1/online-paired-cells.csv"
        with path.open(newline="") as stream:
            rows = [dict(model=row["model"], objective=row["objective"],
                         support=int(row["support"]), replicate=int(row["replicate"]),
                         seed=int(row["seed"]), path=row["v5_artifact_path"],
                         sha256=row["v5_artifact_sha256"])
                    for row in csv.DictReader(stream)
                    if row["model"] == model and row["objective"] == "individual"
                    and int(row["support"]) in design.SUPPORTS]
    else:
        path = root / "results/prompt-v2-v3-v4-online-matched-v1/cohort-manifest.json"
        rows = []
        for key, value in json.loads(path.read_text())["selected_games"][version].items():
            m, objective, support, replicate, seed = key.split("/")
            if m == model and objective == "individual" and int(support) in design.SUPPORTS:
                rows.append(dict(model=m, objective=objective, support=int(support),
                                 replicate=int(replicate), seed=int(seed), **value))
    return path, sorted(rows, key=lambda row: (row["support"], row["replicate"]))


def timed_game(path, *, model, version, seed, support):
    if "old" in path.parts:
        raise ValueError("archived artifacts are not active runtime inputs")
    game = json.loads(path.read_text())
    validate_artifact(game, label=str(path))
    config = game["config"]
    expected_model = model if model == luna.MODEL_ID else local.VLLM_MODEL_SPECS[model].served_model
    if (config["model"] != expected_model
            or config["prompt_version"] != version
            or config["instruction_variant"] != "individual_goal"
            or game["seed"] != seed
            or len(game["rounds"]) != 15
            or game["summary"]["total_calls"] != 126
            or game["summary"]["termination_reason"] != "max_rounds"
            or game["rounds"][0]["origin"] != "external_assignment"
            or sum(v == game["correct_bit"] for v in game["rounds"][0]["votes"]) != support):
        raise ValueError(f"historical game identity mismatch: {path}")
    if model == luna.MODEL_ID:
        if config["reasoning_effort"] != "medium":
            raise ValueError("historical Luna reasoning is not medium")
    else:
        metadata = config["execution_metadata"]
        serving = metadata["serving_config"]
        expected = asdict(serving_config_for_model(model))
        if serving != expected:
            raise ValueError(f"historical serving profile mismatch: {path}")
    return seconds(game["started_at"], game["finished_at"])


def runtime_entry(args, reference):
    model, condition = reference["model"], reference["condition"]
    version = OLD_PROMPTS[condition]
    index_path, inputs = historical_inputs(args.historical_root, model, version)
    expected_cells = {(s, r) for s in design.SUPPORTS for r in range(1, 11)}
    found = {(row["support"], row["replicate"]) for row in inputs}
    if len(found) != len(inputs) or found != expected_cells:
        raise ValueError(f"historical {model}/{version} requires all forty pinned wrong-majority cells; missing {sorted(expected_cells-found)}")
    durations = []
    for row in inputs:
        path = args.historical_root / row["path"]
        if sha(path) != row["sha256"]:
            raise ValueError(f"historical artifact hash changed: {path}")
        if row["seed"] != design.SEEDS[row["replicate"]-1]:
            raise ValueError("historical seed differs from registered original seed")
        duration = timed_game(path, model=model, version=version,
                              seed=row["seed"], support=row["support"])
        durations.append(dict(**row, elapsed_seconds=duration))
    manifest_path = args.historical_root / reference["manifest"]
    manifest = json.loads(manifest_path.read_text())
    outcomes = manifest["outcomes"]
    counts = dict(Counter(row["status"] for row in outcomes))
    if (manifest["prompt_version"] != version
            or manifest.get("model_key", manifest["model"]) != model
            or manifest.get("instruction_variant", manifest.get("objective")) not in ("individual", "individual_goal")
            or manifest["model_games"] != len(manifest["tasks"])
            or len(outcomes) != len(manifest["tasks"])
            or manifest["failures"] != counts.get("failed", 0)):
        raise ValueError("historical allocation manifest identity/count mismatch")
    if model == luna.MODEL_ID:
        config = manifest["config"]
        if (config["maximum_parallel_games"] != 2 or config["reasoning_effort"] != "medium"
                or config["automatic_retries_per_call"] != 0):
            raise ValueError("historical Luna profile mismatch")
    elif manifest["execution_metadata"]["serving_config"] != asdict(serving_config_for_model(model)):
        raise ValueError("historical Gemma allocation profile mismatch")
    completed_work = 0.0
    reference_game_timings = []
    for row in outcomes:
        if row["status"] == "complete":
            game_path = Path(row["output"])
            duration = timed_game(game_path, model=model, version=version,
                seed=row["seed"], support=row["initial_correct_support"])
            completed_work += duration
            reference_game_timings.append(dict(path=str(game_path), sha256=sha(game_path),
                support=row["initial_correct_support"], replicate=row["replicate"],
                seed=row["seed"], elapsed_seconds=duration))
    campaign_span = seconds(manifest["started_at"], manifest["finished_at"])
    accounting = subprocess.check_output(["sacct", "-X", "-j", reference["job_id"],
        "--format=JobID,State,ElapsedRaw,Start,End,AllocTRES", "-Pn"], text=True).strip()
    lines = accounting.splitlines()
    if len(lines) != 1:
        raise ValueError("runtime reference must identify exactly one Slurm allocation")
    job, state, elapsed, start, end, tres, *_ = lines[0].split("|")
    elapsed = int(elapsed)
    if job != reference["job_id"] or state not in ("COMPLETED", "FAILED"):
        raise ValueError("runtime reference allocation is not terminal")
    if model != luna.MODEL_ID and "gres/gpu:h100=1" not in tres:
        raise ValueError("local timing reference is not a one-H100 allocation")
    startup_finalization = elapsed - campaign_span
    residual = campaign_span - completed_work / 2
    if startup_finalization < -1 or residual < -1:
        raise ValueError("reference durations are incompatible with two parallel games")
    startup_finalization = max(0.0, startup_finalization)
    residual = max(0.0, residual)
    selected_work = sum(row["elapsed_seconds"] for row in durations) / 2
    raw, expected_minutes, margin_minutes = size_walltime(selected_work, startup_finalization + residual)
    evidence = dict(reference, reference_prompt=version, manifest_sha256=sha(manifest_path),
        pinned_cohort_index=str(index_path), pinned_cohort_index_sha256=sha(index_path),
        selected_valid_games=len(inputs), selected_game_timings=durations,
        reference_selected_tasks=len(manifest["tasks"]), reference_outcome_counts=counts,
        slurm_accounting=accounting, reference_elapsed_seconds=elapsed,
        reference_campaign_span_seconds=campaign_span,
        reference_completed_game_seconds=completed_work,
        reference_completed_game_timings=reference_game_timings,
        retained_startup_finalization_seconds=startup_finalization,
        retained_campaign_residual_seconds=residual,
        residual_description="tail/idle/validation and any failed-attempt work retained in full; never divided by 50",
        selected_work_seconds=selected_work, raw_expected_seconds=raw,
        padding_minutes=40, rounded_walltime_seconds=(expected_minutes+margin_minutes)*60,
        total_margin_seconds=(expected_minutes+margin_minutes)*60-raw,
        method="sum exact forty complete selected game elapsed times / 2; retain allocation startup/finalization and campaign residual; add forty minutes then round up to five minutes")
    return dict(family="clues", model=model, condition=condition, shard_index=0,
        expected_runtime_minutes=expected_minutes, walltime_margin_minutes=margin_minutes,
        runtime_reference=str(args.output_root / "runtime-evidence.json")), evidence


def freeze_prompts():
    records = {}
    for condition in design.family("clues").conditions:
        common = dict(prompt_version="v7", prompt_condition=condition,
                      protocol_variant=design.BASELINE_DESIGN,
                      instruction_variant="individual_goal", information_variant="baseline",
                      population_size=10)
        texts = dict(rules=rules_for_instruction_variant("individual_goal", prompt_version="v7", prompt_condition=condition),
                     source_instruction=role_instructions(True, **common),
                     uninformed_instruction=role_instructions(False, **common))
        records[condition] = dict(protocol_id=design.protocol_id(condition, design.BASELINE_DESIGN),
            texts=texts, sha256={key: design.fingerprint(value) for key, value in texts.items()})
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--historical-root", type=Path, required=True)
    parser.add_argument("--runtime-references", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--inference-env", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--runner-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--campaign-tag", default=DEFAULT_TAG)
    args = parser.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("run historical validation and preflights on CPU Slurm")
    for key in ("project_dir", "artifact_root", "historical_root", "runtime_references",
                "output_root", "inference_env", "model_root"):
        setattr(args, key, getattr(args, key).resolve())
    # Following a venv interpreter's symlink changes Python's environment.
    args.runner_python = args.runner_python.absolute()
    if args.output_root.exists():
        parser.error("preparation output must be fresh")
    design.validate_tag(args.campaign_tag)
    design.check_prompt_contract()
    status = subprocess.check_output(["git", "-C", str(args.project_dir), "status", "--porcelain"], text=True)
    if status:
        parser.error("project-dir must be a clean committed inference checkout")
    commit = subprocess.check_output(["git", "-C", str(args.project_dir), "rev-parse", "HEAD"], text=True).strip()
    for relative in (*local.SOURCE_FILES, "scripts/experiments/pipelines/submit_pnas_individual_v7.py",
                     "scripts/experiments/pipelines/run_pnas_individual_v7_luna.py"):
        if sha(Path(__file__).resolve().parents[3] / relative) != sha(args.project_dir / relative):
            parser.error(f"preparation imports differ from clean inference checkout: {relative}")
    references = json.loads(args.runtime_references.read_text())["entries"]
    registered = {(m, c) for m in design.family("clues").models for c in design.family("clues").conditions}
    if {(r["model"], r["condition"]) for r in references} != registered or len(references) != 6:
        parser.error("runtime references must cover exactly the registered six clue jobs")
    # Finish read-only validation before creating the preparation directory.
    runtime_rows, evidence = zip(*(runtime_entry(args, reference) for reference in references))
    args.output_root.mkdir(parents=True, exist_ok=False)
    write_json(args.output_root / "runtime-evidence.json", {"entries": evidence})
    write_json(args.output_root / "runtime-estimates.json", {"entries": runtime_rows})
    write_json(args.output_root / "runtime-references.json", {
        "path": str(args.runtime_references), "sha256": sha(args.runtime_references), "entries": references})
    prompts = freeze_prompts()
    write_json(args.output_root / "rendered-prompts.json", prompts)
    jobs = []
    for timing in runtime_rows:
        model, condition = timing["model"], timing["condition"]
        options = SimpleNamespace(**vars(args), stage="main", family="clues", models=[model],
            condition=condition, shard_index=None, initial_baseline_tag="pnas-v7-baseline-wrong-majority-r2",
            baseline_ledger_root=None, parent_manifest=None,
            max_cost_usd=10.0 if model == luna.MODEL_ID else None, max_cost_per_game_usd=.25,
            estimated_runtime_minutes=timing["expected_runtime_minutes"],
            walltime_margin_minutes=timing["walltime_margin_minutes"],
            runtime_reference=timing["runtime_reference"])
        job, = planner.build_plan(options)
        if job.requires or job.games != 40 or Path(job.output).exists():
            raise ValueError(f"expected fresh complete forty-game plan: {model}/{condition}")
        prefix = args.output_root / f"{model}-{condition}"
        preview = [str(args.runner_python), "-m", "scripts.experiments.pipelines.submit_pnas_individual_v7",
            "--stage", "main", "--family", "clues", "--models", model, "--condition", condition,
            "--campaign-tag", args.campaign_tag, "--project-dir", str(args.project_dir),
            "--artifact-root", str(args.artifact_root), "--inference-env", str(args.inference_env),
            "--model-root", str(args.model_root), "--runner-python", str(args.runner_python),
            "--estimated-runtime-minutes", str(timing["expected_runtime_minutes"]),
            "--walltime-margin-minutes", str(timing["walltime_margin_minutes"]),
            "--runtime-reference", timing["runtime_reference"], "--dry-run"]
        if model == luna.MODEL_ID:
            preview += ["--max-cost-usd", "10", "--max-cost-per-game-usd", ".25"]
        result = subprocess.run(preview, cwd=args.project_dir, text=True, capture_output=True)
        prefix.with_suffix(".dry-run.stdout").write_text(result.stdout)
        prefix.with_suffix(".dry-run.stderr").write_text(result.stderr)
        if result.returncode:
            raise ValueError(f"coordinator dry run failed: {result.stderr}")
        stdout = planner.preflight_job(job, options)
        prefix.with_suffix(".preflight.stdout").write_text(stdout)
        if model == luna.MODEL_ID:
            tasks = luna.build_tasks("baseline", args.campaign_tag, condition=condition, output_root=Path(job.output))
            definition = luna.campaign_definition("baseline", args.campaign_tag, tasks,
                condition=condition, memory_condition=None, output_root=Path(job.output),
                max_cost_usd=10.0, max_cost_per_game_usd=.25)
            task_rows = [luna.task_record(task) for task in tasks]
            fingerprints = definition["prompt_fingerprints"]
        else:
            local_options = local._parser().parse_args(job.preflight_argv[3:])
            local_options.model_path = args.model_root / local.VLLM_MODEL_SPECS[model].model_dir
            definition, tasks, _, _ = local.build_plan(local_options)
            task_rows = definition["tasks"]
            fingerprints = dict(rules=definition["prompt_rules_sha256"],
                source_instruction=definition["source_instruction_sha256"],
                uninformed_instruction=definition["uninformed_instruction_sha256"])
        if fingerprints != prompts[condition]["sha256"]:
            raise ValueError("rendered prompt hashes differ between preparation and runner")
        if {(t.support, t.replicate, t.seed) for t in tasks} != {(s, r, seed) for s in design.SUPPORTS for r, seed in enumerate(design.SEEDS, 1)}:
            raise ValueError("runner task grid differs from the exact original forty cells")
        write_json(prefix.with_suffix(".definition.json"), definition)
        jobs.append(dict(**asdict(job), preview_argv=preview, preview_command=shlex.join(preview),
            preflight_status="passed", tasks=task_rows, definition_sha256=definition["definition_sha256"],
            prompt_fingerprints=fingerprints, dry_run_executed=True, submission_executed=False))
        if Path(job.output).exists():
            raise ValueError("write-free preflight created a game output root")
    manifest = dict(schema="pnas_v7_figure4_preparation_v1", prepared_at_utc=datetime.now(timezone.utc).isoformat(),
        cpu_slurm_job_id=os.environ["SLURM_JOB_ID"], mode="preparation_only", approved=False,
        inference_source_commit=commit, inference_source=str(args.project_dir), preparation_source_sha256=sha(Path(__file__)),
        campaign_tag=args.campaign_tag, family="clues", jobs=jobs, total_games=sum(j["games"] for j in jobs),
        schedule_sha256=design.fingerprint(design.schedule()), baseline_reruns=0,
        proposed_luna_ceiling_usd=30.0, per_condition_ceiling_usd=10.0, per_game_ceiling_usd=.25,
        cost_description="Proposed maximum ceilings only; no forecast spend or actual API reservation; no credentials inspected.",
        submission_executed=False, api_calls_sent=False, model_started=False,
        blockers=["Owner experiment response plan and explicit launch authorization remain required."])
    write_json(args.output_root / "preparation.json", manifest)
    write_json(args.output_root / "SHA256SUMS.json", {p.name: sha(p) for p in args.output_root.iterdir() if p.is_file()})
    print(json.dumps(dict(output_root=str(args.output_root), jobs=len(jobs), games=manifest["total_games"],
        preflight_status="all_six_passed", submission_executed=False), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
