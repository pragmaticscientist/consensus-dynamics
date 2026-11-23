"""Dry-run-first prioritized PNAS V7 campaign planner and Slurm submitter."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import fcntl
import getpass
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

from consensus_dynamics import pnas_individual_v7 as design
from consensus_dynamics.open_weight_campaign import (
    OPEN_WEIGHT_COMPARISON_HOST_MEMORY_GB_BY_MODEL_KEY, serving_config_for_model,
)
from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS


STAGES = {"baseline": ("baseline",), "main": tuple(f.key for f in design.FAMILIES if f.priority == 1),
          "ablations": ("ablations", "baseline-repeat"), "other-models": ("other-models",),
          "baseline-remaining": ("baseline-remaining",), "population": ("population-20", "population-30"),
          "all": tuple(f.key for f in design.FAMILIES)}
CONTROLS = {"scripted-parents": (None,), "fixed-shadow": (None,),
            "arrivals": ("single", "simultaneous", "consecutive"),
            "withdrawals": ("sweep", "support-cycle", "withdraw-one"),
            "belief-probes": ("departure", "supported")}
TASK_CELL_FAMILIES = frozenset({"baseline", "baseline-remaining", "memory", "caution-punishment", "clues"})


def primary_checkout(project: Path) -> Path:
    # A launch checkout can be nested in an owner's worktree whose common Git
    # directory belongs to a different checkout. Keep outputs with the owner.
    project=project.resolve()
    return next((parent for parent in project.parents if (parent/".git").exists()),project)


def export_values(values: dict[str, Any], *, inherited: tuple[str, ...] = ()) -> str:
    if any("," in str(value) or "\n" in str(value) for value in values.values()):
        raise ValueError("Slurm environment values cannot contain commas or newlines")
    if len(set(inherited)) != len(inherited) or any(
        not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or key in values
        for key in inherited
    ):
        raise ValueError("inherited Slurm environment names must be unique allowlisted identifiers")
    exported = ["NONE", *(f"{key}={value}" for key, value in values.items()), *inherited]
    return ",".join(exported)


@dataclass
class Job:
    family: str
    model: str
    condition: str | None
    priority: int
    games: int | None
    gpu_count: int
    walltime_hours: float | None
    name: str
    output: str
    argv: list[str]
    preflight_argv: list[str]
    preflight_environment: dict[str, str]
    manifest: str
    reservation_usd: float
    requires: list[str]
    runtime_estimate: dict[str, Any]
    submission_environment: dict[str, str] = field(default_factory=dict)


def runtime_plan(
    args, key: str, model: str, games: int | None, *, selected_subset: bool = False,
) -> dict[str, Any]:
    estimate = getattr(args,"estimated_runtime_minutes",None)
    reference = getattr(args,"runtime_reference",None)
    margin = getattr(args,"walltime_margin_minutes",60)
    if not 0 <= margin <= 60:
        raise ValueError("walltime safety margin must be between zero and sixty minutes")
    if (estimate is None) != (reference is None):
        raise ValueError("provide both --estimated-runtime-minutes and --runtime-reference")
    if estimate is not None:
        if estimate <= 0 or not reference.strip():
            raise ValueError("runtime estimate and measured reference must be nonempty and positive")
        expected = estimate * 60
        return dict(expected_seconds=expected,safety_margin_seconds=margin*60,
            walltime_seconds=expected+margin*60,reference=reference,
            method="explicit measured estimate, including startup and final validation")
    if selected_subset:
        return dict(expected_seconds=None,safety_margin_seconds=None,walltime_seconds=None,
                    reference=None,method="selected task-cell subset requires explicit measured runtime")
    if key in ("baseline","baseline-remaining") and model=="gemma4-31b":
        # Full, successful 50-game individual runs with the same H100/TP1,
        # compiled profile, two parallel games, checkpoint, horizon and caps.
        elapsed=13588
        game_span=13308.833657
        overhead=elapsed-game_span
        expected=math.ceil(overhead+game_span*games/50)
        walltime=14400 if games==40 else 17100  # 4h / 4h45m; rounding is inside the margin.
        return dict(expected_seconds=expected,safety_margin_seconds=walltime-expected,
            walltime_seconds=walltime,reference_jobs=["11621590","11696247","11701853"],
            slowest_reference_job="11696247",reference_prompt="v4",reference_games=50,
            reference_elapsed_seconds=elapsed,reference_game_span_seconds=game_span,
            selected_games=games,method="retain measured overhead; scale execution by selected game count")
    if key in ("baseline","baseline-remaining") and model=="gpt-6-luna":
        # Complete old-prompt V5 individual campaign: 50/50, medium, 2 games.
        game_span=2036.062306
        expected=math.ceil(60+game_span*games/50)
        walltime=4500  # 75 min also leaves the existing 30-min drain reserve.
        return dict(expected_seconds=expected,safety_margin_seconds=walltime-expected,
            walltime_seconds=walltime,reference="luna6-v5-full-r1/individual/campaign.json",
            reference_prompt="v5",reference_games=50,reference_game_span_seconds=game_span,
            startup_validation_allowance_seconds=60,selected_games=games,
            method="scale complete old-prompt campaign; retain startup/validation allowance")
    return dict(expected_seconds=None,safety_margin_seconds=None,walltime_seconds=None,
                reference=None,method="measured runtime estimate required before launch")


def slurm_duration(seconds: int) -> str:
    hours,remainder=divmod(seconds,3600)
    minutes,seconds=divmod(remainder,60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def campaign_id(stage: str, tag: str) -> str:
    count = "wrong-majority-40" if stage == "baseline" else "remaining-50"
    return f"pnas-v7-baseline-{count}-individual-objective-v7-sampling-model-recommended-prefix-cache-{tag}"


def registered_task_cell_selection(task_cells: str | None, key: str, condition: str | None = None) -> str | None:
    """Validate and canonicalize cells against the shared assigned-grid schedule."""
    if task_cells is None:
        return None
    if key not in TASK_CELL_FAMILIES:
        raise ValueError("--task-cells is only supported for baseline, baseline-remaining, memory, caution-punishment and Luna clues")
    if key == "clues":
        if condition not in ("v7_same_model", "v7_coord", "v7_coord_plus"):
            raise ValueError("clue recovery requires an explicit registered condition")
        from .run_pnas_individual_v7_luna import build_tasks, select_clue_task_cells
        tasks = build_tasks("baseline", "pnas-v7-selection-check", condition=condition)
        return ",".join(f"{task.support}:{task.replicate}" for task in select_clue_task_cells(tasks, task_cells))
    if key in ("memory", "caution-punishment"):
        allowed = design.V7_MEMORY_CONDITIONS if key == "memory" else ("v7_caution", "v7_punishment")
        if condition not in allowed:
            raise ValueError(f"{key} recovery requires an explicit registered condition")
        from .run_pnas_individual_v7_local import _all_tasks, select_memory_task_cells
        tasks = _all_tasks(key, "gemma4-31b", condition, "pnas-v7-selection-check")
        return ",".join(f"{task.support}:{task.replicate}" for task in select_memory_task_cells(tasks, task_cells))
    from scripts.experiments.pipelines.run_pnas_individual_v7_local import shared_runner
    runner = shared_runner()
    campaign_design = (
        design.BASELINE_DESIGN if key == "baseline" else design.REMAINING_BASELINE_DESIGN
    )
    full_schedule = runner.build_tasks(campaign_design=campaign_design)
    selected = runner.select_task_cells(full_schedule, task_cells)
    return ",".join(
        f"{task.initial_correct_support}:{task.replicate}" for task in selected
    )


def plan_job(args, key: str, model: str, condition: str | None = None,
             shard: int = 0, shards: int = 1) -> Job:
    family = design.family(key)
    baseline = key in ("baseline", "baseline-remaining")
    submission_environment: dict[str, str] = {}
    api = model == "gpt-6-luna"
    controls = key in CONTROLS
    hybrid = key == "gemma-luna-mixtures"
    fork_eligibility = getattr(args, "fork_eligibility", "all")
    collection_window = getattr(args, "collection_window", "full")
    serial = key in ("scripted-mixtures", "disclosed-mixtures", "risk-random-mixtures", "gemma-luna-mixtures", "fixed-shadow", "belief-probes")
    suffix = condition or "baseline"
    task_cells = registered_task_cell_selection(getattr(args, "task_cells", None), key, condition)
    task_ids_file = getattr(args, "task_ids_file", None)
    if task_ids_file is not None:
        from consensus_dynamics.pnas_v7_controls import read_task_ids_file
        task_ids_file = task_ids_file.resolve()
        task_selection = read_task_ids_file(task_ids_file)
    if task_cells is not None and model != "gemma4-31b" and not (key == "clues" and api):
        raise ValueError("--task-cells is supported only for the Gemma4-31B local campaigns")
    if task_cells is not None and key == "clues" and not api:
        raise ValueError("selected clue recovery is supported only for GPT-6 Luna")
    name = f"amos-v7-{model.replace('.', '-')}-{key}-{suffix}-s{shard}-{args.campaign_tag}"
    if task_cells is not None:
        name += "-cells-" + design.fingerprint(task_cells)[:10]
    if task_ids_file is not None:
        name += "-tasks-" + task_selection["sha256"][:10]
    if len(name) > 95:
        name = name[:78] + "-" + design.fingerprint(name)[:12]
    logs = args.artifact_root / "vllm-logs" / "pnas-v7"
    target = args.artifact_root / ("results" if api else "vllm-results") / design.CAMPAIGN_FAMILY / args.campaign_tag / key
    if not baseline:
        target /= suffix
    if shards > 1:
        target /= f"shard-{shard}"
    output = target / model
    resources = ["sbatch", "--parsable", f"--job-name={name}", "--nodes=1",
                 f"--output={logs}/%x-%j.out", f"--error={logs}/%x-%j.err"]
    requires = []
    if family.depends_on and not args.parent_manifest:
        requires.append("--parent-manifest with validated V7 " + ", ".join(family.depends_on) + " inputs")
    games = None if family.dynamic else len(family.supports) * family.replicates * family.compositions
    if key == "disclosed-mixtures":games //= 2
    if task_cells is not None:
        games = len(task_cells.split(","))
    if task_ids_file is not None:
        games = len(task_selection["task_ids"])
    if key in ("scripted-mixtures", "disclosed-mixtures"):
        from .run_pnas_individual_v7_local import _all_tasks, _selected_tasks
        tasks = _all_tasks(key, model, condition, args.campaign_tag)
        games = len(_selected_tasks(key, tasks, shard, shards))
    elif shards > 1 and games is not None:
        games = sum(1 for ordinal in range(games) if ordinal % shards == shard)
    timing=runtime_plan(args,key,model,games,selected_subset=task_cells is not None or task_ids_file is not None)
    seconds=timing["walltime_seconds"]
    hours=seconds/3600 if seconds is not None else None
    if seconds is None:
        requires.append("measured --estimated-runtime-minutes and --runtime-reference")
    else:
        if not 0 <= timing["safety_margin_seconds"] <= 3600:
            raise ValueError("computed walltime margin exceeds one hour")
        resources.append("--time="+slurm_duration(seconds))
    reservation = 0.0
    if api:
        stage = key if baseline else "population" if key.startswith("population-") else "baseline"
        population = family.population_size
        ledger = args.baseline_ledger_root or args.artifact_root / "results" / design.CAMPAIGN_FAMILY / "baseline-ledgers" / "gpt-6-luna" / args.initial_baseline_tag
        reserve = (games or 0) * args.max_cost_per_game_usd
        if not baseline and args.max_cost_usd is None:
            requires.append("explicit --max-cost-usd for this API treatment")
        stage_cap = reserve if baseline else args.max_cost_usd or reserve
        runner = [str(args.runner_python), "-m", "scripts.experiments.pipelines.run_pnas_individual_v7_luna",
                  "--stage", stage, "--campaign-tag", args.campaign_tag,
                  "--max-cost-usd", str(stage_cap), "--max-cost-per-game-usd", str(args.max_cost_per_game_usd),
                  "--output-root", str(output)]
        if baseline:runner += ["--baseline-ledger-root", str(ledger)]
        if condition:runner += ["--condition", condition]
        if task_cells is not None:runner += ["--task-cells", task_cells]
        if population != 10:runner += ["--population-size", str(population)]
        environment = {"AMOS_PROJECT_DIR": str(args.project_dir), "AMOS_RUNNER_PYTHON": str(args.runner_python)}
        # Explicit argv forwarding preserves optional treatment/population selectors.
        command = resources + ["--partition=cpucourt", "--cpus-per-task=8", "--mem=16G",
            "--export=" + export_values(environment), str(args.project_dir / "scripts/experiments/pipelines/pnas_v7_api_job.sbatch"), *runner[3:]]
        return Job(key,model,condition,family.priority,games,0,hours,name,str(output),command,
                   runner+["--preflight"],{},str(output/"campaign.json"),reserve,requires,timing)

    spec = VLLM_MODEL_SPECS[model]
    serving = serving_config_for_model(model)
    environment = {"AMOS_PROJECT_DIR":str(args.project_dir), "AMOS_INFERENCE_ENV":str(args.inference_env),
        "AMOS_RUNNER_PYTHON":str(args.inference_env/"bin/python"), "AMOS_SERVING_PROFILE":serving.profile_id,
        "AMOS_VLLM_EXECUTION_MODE":"compiled", "AMOS_WANDB_MODE":"disabled", "USER":getpass.getuser(),
        "MAX_PARALLEL_GAMES":1 if serial else 20 if controls else 2, "MAX_NUM_SEQS":10,
        "AMOS_PNAS_V7_OUTPUT_ROOT":str(target)}
    resources += ["--partition=gpu", f"--gpus=h100:{spec.tensor_parallel_size}", "--cpus-per-task=16",
                  f"--mem={OPEN_WEIGHT_COMPARISON_HOST_MEMORY_GB_BY_MODEL_KEY[model]}G"]
    if baseline:
        script = args.project_dir / "vllm/assigned_support_grid_campaign.sbatch"
        selected_design = design.BASELINE_DESIGN if key == "baseline" else design.REMAINING_BASELINE_DESIGN
        runner = ["bash", str(script), model, "individual_goal", serving.execution_profile,
                  selected_design, "v7", "none", "10", args.campaign_tag, "none", "none",
                  serving.sampling_mode, serving.prefix_cache_mode]
        inherited_names: tuple[str, ...] = ()
        if task_cells is not None:
            # Slurm's --export list is comma-delimited. Inherit only this
            # explicitly allowlisted variable so commas remain in its value.
            submission_environment["AMOS_TASK_CELLS"] = task_cells
            inherited_names = ("AMOS_TASK_CELLS",)
        command = resources + ["--export="+export_values(environment, inherited=inherited_names), *runner[1:]]
        preview_env = {**{k:str(v) for k,v in environment.items()},
                       "AMOS_ABLATION_DRY_RUN":"true", "SLURM_JOB_ID":"0"}
        if task_cells is not None:
            preview_env["AMOS_TASK_CELLS"] = task_cells
        manifest = str(output/"run-campaign-job-{job_id}.json")
    else:
        driver = "controls" if controls else "hybrid" if hybrid else "local"
        environment["AMOS_PNAS_V7_DRIVER"] = driver
        driver_root = output if controls or hybrid else target
        runner_args = ["--family",key,"--model",model,"--campaign-tag",args.campaign_tag,
                       "--output-root",str(driver_root)]
        if condition:runner_args += ["--condition",condition]
        if controls or key == "memory":
            if args.parent_manifest:runner_args += ["--parent-manifest",str(args.parent_manifest)]
        if controls:
            runner_args += ["--checkpoint",str(args.model_root/spec.model_dir)]
            if key == "belief-probes":
                probe_version = getattr(args, "probe_version", "v1")
                runner_args += ["--probe-version", probe_version]
                environment["AMOS_PNAS_V7_PROBE_VERSION"] = probe_version
            if task_ids_file is not None:
                runner_args += ["--task-ids-file", str(task_ids_file)]
                environment["AMOS_PNAS_V7_TASK_IDS_FILE"] = str(task_ids_file)
            if collection_window != "full":
                runner_args += ["--collection-window", collection_window]
            if key == "arrivals":
                runner_args += ["--fork-eligibility", fork_eligibility]
            if key == "fixed-shadow":
                runner_args += ["--shard-index",str(shard),"--shard-count",str(shards)]
        else:
            runner_args += ["--shard-index",str(shard),"--shard-count",str(shards)]
        inherited_names: tuple[str, ...] = ()
        if task_cells is not None:
            runner_args += ["--task-cells", task_cells]
            submission_environment["AMOS_PNAS_V7_TASK_CELLS"] = task_cells
            inherited_names = ("AMOS_PNAS_V7_TASK_CELLS",)
        if hybrid:
            if args.max_cost_usd is None:requires.append("explicit --max-cost-usd for hybrid API usage")
            runner_args += ["--max-cost-usd",str(args.max_cost_usd or 0),"--max-cost-per-game-usd",str(args.max_cost_per_game_usd)]
            environment["AMOS_PNAS_V7_MAX_COST_USD"] = str(args.max_cost_usd or 0)
            environment["AMOS_PNAS_V7_MAX_COST_PER_GAME_USD"] = str(args.max_cost_per_game_usd)
            reservation = (games or 0)*args.max_cost_per_game_usd
        if args.parent_manifest and (controls or key == "memory"):
            environment["AMOS_PNAS_V7_PARENT_MANIFEST"] = str(args.parent_manifest)
        if controls and key == "arrivals":
            environment["AMOS_PNAS_V7_FORK_ELIGIBILITY"] = fork_eligibility
        if controls and collection_window != "full":
            environment["AMOS_PNAS_V7_COLLECTION_WINDOW"] = collection_window
        script = args.project_dir / "vllm/run_pnas_individual_v7_local.sbatch"
        command = resources + ["--export="+export_values(environment, inherited=inherited_names),str(script),key,model,
                               condition or "none",args.campaign_tag,str(driver_root),str(shard),str(shards)]
        module = "scripts.experiments.control.probes.run_pnas_v7_controls" if controls else "scripts.experiments.pipelines.run_pnas_individual_v7_"+driver
        if hybrid or not controls:runner_args += ["--base-url","http://127.0.0.1:8000/v1"]
        runner = [str(args.runner_python),"-m",module,*runner_args,"--preflight"]
        preview_env = {}
        if args.parent_manifest and (controls or key == "memory"):
            preview_env["AMOS_PNAS_V7_PARENT_MANIFEST"] = str(args.parent_manifest)
        if controls and key == "arrivals":
            preview_env["AMOS_PNAS_V7_FORK_ELIGIBILITY"] = fork_eligibility
        if controls and collection_window != "full":
            preview_env["AMOS_PNAS_V7_COLLECTION_WINDOW"] = collection_window
        manifest = str(output/"campaign.json") if hybrid else str(output/"jobs/{job_id}.json")
    return Job(key,model,condition,family.priority,games,spec.tensor_parallel_size,hours,name,str(output),
               command,runner,preview_env,manifest,reservation,requires,timing,
               submission_environment)


def build_plan(args) -> list[Job]:
    condition_filter=getattr(args,"condition",None)
    shard_filter=getattr(args,"shard_index",None)
    if (condition_filter is not None or shard_filter is not None) and not args.family:
        raise ValueError("--condition and --shard-index require --family")
    if shard_filter is not None and shard_filter < 0:
        raise ValueError("--shard-index must be nonnegative")
    fork_eligibility = getattr(args, "fork_eligibility", "all")
    if fork_eligibility not in ("all", "focal-incorrect"):
        raise ValueError("--fork-eligibility must be all or focal-incorrect")
    if fork_eligibility != "all" and args.family != "arrivals":
        raise ValueError("--fork-eligibility focal-incorrect is only supported for --family arrivals")
    collection_window = getattr(args, "collection_window", "full")
    if (collection_window not in ("full", "figure2") or (collection_window != "full"
            and (args.family not in ("arrivals", "withdrawals")
                 or (args.family == "arrivals" and fork_eligibility != "focal-incorrect")
                 or (args.family == "withdrawals" and args.condition not in ("support-cycle", "sweep"))))):
        raise ValueError("Figure 2 collection windows require selected arrivals or support-cycle/sweep withdrawals")
    task_cells = getattr(args, "task_cells", None)
    task_ids_file = getattr(args, "task_ids_file", None)
    if task_ids_file is not None:
        if (args.family not in ("fixed-shadow", "belief-probes") or args.stage != "main"
                or args.models != ["gemma4-31b"] or task_cells is not None or shard_filter is not None):
            raise ValueError("--task-ids-file requires one unsharded main fixed-shadow or belief-probes Gemma campaign")
        if args.family == "belief-probes" and condition_filter not in ("departure", "supported"):
            raise ValueError("probe task IDs selection requires an explicit registered condition")
        from consensus_dynamics.pnas_v7_controls import read_task_ids_file
        read_task_ids_file(task_ids_file)
    if task_cells is not None:
        if args.family not in TASK_CELL_FAMILIES:
            raise ValueError("--task-cells requires a supported registered recovery family")
        if args.stage != ("main" if args.family in ("memory", "caution-punishment", "clues") else args.family):
            raise ValueError("--task-cells requires --stage to match the selected baseline family")
        if args.models != ["gemma4-31b"] and not (args.family == "clues" and args.models == ["gpt-6-luna"]):
            raise ValueError("--task-cells requires --models gemma4-31b; API cells are unsupported")
        registered_task_cell_selection(task_cells, args.family, getattr(args, "condition", None))
    requested_condition = None if condition_filter == "none" else condition_filter
    jobs=[]
    keys = (args.family,) if args.family else STAGES[args.stage]
    for key in keys:
        family=design.family(key)
        models=[model for model in family.models if not args.models or model in args.models]
        for model in models:
            conditions = CONTROLS.get(key, ("random","majority") if key=="disclosed-mixtures" else family.conditions)
            if condition_filter is not None and requested_condition not in conditions:
                raise ValueError(f"condition {condition_filter!r} is not registered for family {key}; choose from {conditions}")
            for condition in conditions:
                if condition_filter is not None and condition != requested_condition:
                    continue
                shards=2 if key in ("scripted-mixtures","disclosed-mixtures","fixed-shadow") and task_ids_file is None else 1
                if shard_filter is not None and shard_filter >= shards:
                    continue
                for shard in range(shards):
                    if shard_filter is not None and shard != shard_filter:
                        continue
                    jobs.append(plan_job(args,key,model,condition,shard,shards))
    if args.models and not jobs:raise ValueError("selected model has no cells in this stage")
    if (condition_filter is not None or shard_filter is not None) and not jobs:
        raise ValueError("selected family/condition/shard has no registered jobs")
    return sorted(jobs,key=lambda j:(j.priority, list(design.FAMILY_BY_KEY).index(j.family)))


def preflight_job(job: Job, args) -> str:
    if job.requires:
        raise ValueError(f"{job.family}: prerequisites required: {', '.join(job.requires)}")
    if job.family=="memory":
        from consensus_dynamics import pnas_v7_controls as controls
        _,parents=controls.read_parent_manifest(args.parent_manifest,expected_kind="baseline",
            expected_design=design.BASELINE_DESIGN,expected_models=("gemma4-31b",))
        cells={(row["meta"]["support"],row["meta"]["replicate"]) for row in parents.values()}
        if len(parents)!=40 or cells!={(support,rep) for support in design.SUPPORTS for rep in range(1,11)}:
            raise ValueError("memory comparison requires the validated forty-cell Gemma V7 baseline")
    env={**os.environ,**job.preflight_environment}
    result=subprocess.run(job.preflight_argv,cwd=args.project_dir,env=env,text=True,
                          stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
    if result.returncode:
        raise ValueError(f"{job.model}/{job.family} preflight failed ({result.returncode}): {result.stderr.strip()}")
    return result.stdout


def _scontrol_job_details(job_id: str) -> str:
    return subprocess.check_output(
        ["scontrol", "show", "job", job_id], text=True
    )


def _h100_count_from_tres_per_job(details: str, *, job_id: str) -> int:
    match = re.search(r"(?:^|\s)TresPerJob=([^\s]+)", details)
    if not match:
        raise ValueError(f"cannot determine TresPerJob for active V7 GPU job {job_id}")
    entries = match.group(1).split(",")
    counts = []
    for entry in entries:
        resource = entry.removeprefix("gres/")
        h100 = re.fullmatch(r"gpu:h100[:=](\d+)", resource)
        if h100:
            counts.append(int(h100.group(1)))
    if not counts:
        raise ValueError(f"active V7 GPU job {job_id} has no parseable H100 request in TresPerJob")
    return sum(counts)


def active_v7_gpus(
    queue_rows: list[str],
    *,
    user: str,
    scontrol_show_job=_scontrol_job_details,
) -> int:
    """Count active V7 H100 requests from scontrol's per-job TRES field.

    Queue rows contain job ID, job name, and user. TresPerNode can be N/A for
    --gpus=h100:N submissions, so each V7 GPU job is checked using TresPerJob.
    Unknown local V7 requests fail closed before submission.
    """
    total = 0
    for row in queue_rows:
        fields = row.strip().split("|")
        if len(fields) != 3:
            raise ValueError(f"malformed squeue row while checking active V7 GPU requests: {row!r}")
        job_id, name, job_user = fields
        if not name.startswith("amos-v7-"):
            continue
        if job_user != user:
            raise ValueError(f"V7 queue row owner mismatch for job {job_id}")
        if name.startswith("amos-v7-gpt-6-luna-"):
            continue  # Registered API jobs request no GPU resources.
        if not job_id.isdigit():
            raise ValueError(f"cannot identify active V7 GPU job ID: {job_id!r}")
        details = scontrol_show_job(job_id)
        total += _h100_count_from_tres_per_job(details, job_id=job_id)
    return total


def main(argv: list[str] | None=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=tuple(STAGES),default="baseline")
    parser.add_argument("--family",choices=tuple(design.FAMILY_BY_KEY))
    parser.add_argument("--condition",help="select one registered family condition; use 'none' for an unconditioned family")
    parser.add_argument("--shard-index",type=int,help="select one existing zero-based composition/shadow shard")
    parser.add_argument("--models",nargs="+")
    parser.add_argument("--campaign-tag",default="pnas-v7-baseline-wrong-majority-r1")
    parser.add_argument("--initial-baseline-tag",default="pnas-v7-baseline-wrong-majority-r1")
    parser.add_argument("--project-dir",type=Path,default=REPOSITORY_ROOT)
    parser.add_argument("--artifact-root",type=Path)
    parser.add_argument("--inference-env",type=Path,default=Path(f"/workspace/{getpass.getuser()}/vll-serving/.venv"))
    parser.add_argument("--model-root",type=Path,default=Path(f"/workspace/{getpass.getuser()}/models"))
    parser.add_argument("--runner-python",type=Path,default=Path(sys.executable))
    parser.add_argument("--baseline-ledger-root",type=Path)
    parser.add_argument("--parent-manifest",type=Path)
    parser.add_argument("--fork-eligibility",choices=("all","focal-incorrect"),default="all",
        help="for arrivals only, keep forks whose focal agent is incorrect at the parent fork round")
    parser.add_argument("--collection-window",choices=("full","figure2"),default="full",
        help="collect only Figure 2 response windows and necessary Return histories")
    parser.add_argument("--task-cells",
        help="select registered support:replicate cells for Gemma recovery or Luna clue recovery")
    parser.add_argument("--task-ids-file", type=Path,
        help="JSON array of exact fixed-shadow or probe question task IDs for one recovery job")
    parser.add_argument("--probe-version", choices=("v1", "v2"), default="v1",
        help="explicitly select corrected V2 belief-probe definitions")
    parser.add_argument("--max-cost-usd",type=float)
    parser.add_argument("--max-cost-per-game-usd",type=float,default=.25)
    parser.add_argument("--estimated-runtime-minutes",type=int,
        help="measured expected runtime including startup and final validation")
    parser.add_argument("--runtime-reference",help="reference job ID or manifest supporting the runtime estimate")
    parser.add_argument("--walltime-margin-minutes",type=int,default=60,
        help="safety margin for an explicit estimate, including rounding; maximum 60")
    modes=parser.add_mutually_exclusive_group();modes.add_argument("--dry-run",action="store_true")
    modes.add_argument("--preflight",action="store_true");modes.add_argument("--launch",action="store_true")
    args=parser.parse_args(argv)
    args.project_dir=args.project_dir.resolve()
    args.artifact_root=(args.artifact_root or primary_checkout(args.project_dir)).resolve()
    design.validate_tag(args.campaign_tag);design.check_prompt_contract()
    if args.models:
        args.models=[m for value in args.models for m in value.split(",")]
        if len(set(args.models))!=len(args.models) or any(m not in design.MODEL_KEYS for m in args.models):
            parser.error("models must be unique registered PNAS model keys")
    if (args.condition is not None or args.shard_index is not None) and args.family is None:
        parser.error("--condition and --shard-index require --family")
    if args.max_cost_per_game_usd<=0:parser.error("positive per-game API ceiling required")
    if not 0 <= args.walltime_margin_minutes <= 60:parser.error("walltime margin must be between 0 and 60 minutes")
    try:
        jobs=build_plan(args)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.launch and not args.preflight:
        print(json.dumps({"prompt_version":"v7","objective":"individual","maximum_h100s":None,
                          "jobs":[asdict(job) for job in jobs]},indent=2))
        return 0
    if args.launch:
        if subprocess.check_output(["git","-C",str(args.project_dir),"status","--porcelain"],text=True):
            parser.error("live launch requires a clean committed source checkout")
        # Prevent admission of an unbounded all-suite GPU grab.
        if args.stage=="all" and args.family is None:parser.error("launch one priority stage or family at a time")
    for job in jobs:
        output=preflight_job(job,args)
        if args.preflight:print(output)
    if args.preflight:return 0
    if any(job.model=="gpt-6-luna" or job.family=="gemma-luna-mixtures" for job in jobs):
        from consensus_dynamics.credentials import preflight_credentials_file
        preflight_credentials_file(args.project_dir)
    logs=args.artifact_root/"vllm-logs"/"pnas-v7"
    logs.mkdir(parents=True,exist_ok=True)
    records=[]
    with (logs/"submission.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        queue_rows=subprocess.check_output(
            ["squeue", "-u", getpass.getuser(), "-h", "-o", "%i|%j|%u"],
            text=True,
        ).splitlines()
        existing = {
            fields[1]
            for row in queue_rows
            if len(fields := row.strip().split("|")) == 3
        }
        for job in jobs:
            if job.name in existing:parser.error(f"duplicate active job: {job.name}")
        active_gpus = active_v7_gpus(queue_rows, user=getpass.getuser())
        for job in jobs:
            Path(job.output).parent.mkdir(parents=True,exist_ok=True)
            # Each approved job is submitted once. Uncertain responses are not retried.
            submit_environment = {**os.environ, **job.submission_environment}
            job_id=subprocess.check_output(job.argv,cwd=args.project_dir,text=True,
                                           env=submit_environment).strip().split(";")[0]
            if not job_id.isdigit():raise RuntimeError("uncertain sbatch response; investigate without resubmitting")
            record={**asdict(job),"job_id":job_id,"manifest":job.manifest.format(job_id=job_id),
                    "stdout":str(logs/(job.name+"-"+job_id+".out"))}
            records.append(record)
            (logs/("submission-"+job_id+".json")).write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"submitted":records,"active_h100s_before_submission":active_gpus},indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
