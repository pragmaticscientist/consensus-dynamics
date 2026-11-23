"""Dry-run-first prioritized PNAS V8 campaign planner and Slurm submitter."""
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

from consensus_dynamics import pnas_individual_v8 as design
from consensus_dynamics.open_weight_campaign import (
    OPEN_WEIGHT_COMPARISON_HOST_MEMORY_GB_BY_MODEL_KEY, serving_config_for_model,
)
from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS


PAPER_FAMILY_ORDER = ("baseline", "baseline-remaining", "scripted-parents", "arrivals",
    "withdrawals", "memory", "fixed-shadow", "caution-punishment", "belief-probes", "rationale-probes",
    "clues", "gemma-luna-mixtures", "scripted-mixtures", "disclosed-mixtures",
    "risk-random-mixtures", "ablations", "other-models",
    *design.POPULATION_FAMILIES.values())
STAGES = {"initial": ("baseline", "scripted-parents"), "baseline": ("baseline",), "main": tuple(f.key for f in design.FAMILIES if f.priority == 1),
          "ablations": ("ablations",), "other-models": ("other-models",),
          "baseline-remaining": ("baseline-remaining",),
          "scaling": tuple(design.POPULATION_FAMILIES.values()),
          "all": tuple(f.key for f in (*design.FAMILIES, *design.POPULATION_CAMPAIGNS))}
CONTROLS = {"scripted-parents": (None,), "fixed-shadow": (None,),
            "arrivals": ("single", "simultaneous", "consecutive"),
            "withdrawals": ("sweep", "support-cycle"),
            "belief-probes": ("departure", "supported"),
            "rationale-probes": ("departure", "supported")}
TASK_CELL_FAMILIES = frozenset({"baseline", "baseline-remaining", "memory", "caution-punishment", "clues", "other-models"})


def primary_checkout(project: Path) -> Path:
    # A launch checkout can be nested in an owner's worktree whose common Git
    # directory belongs to a different checkout. Keep outputs with the owner.
    project=project.resolve()
    return project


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


def initial_probe_selection(args, model: str, condition: str, output: Path) -> dict[str, Any]:
    """Derive original probe requests through the unchanged native V8 builder."""
    from scripts.experiments.control.probes import run_pnas_v8_controls as native
    if getattr(args, "probe_version", "v2") != "v2":
        raise ValueError("initial V8 belief probes require the registered v2 questions and selection")
    options = native.arguments([
        "--family", "belief-probes", "--model", model, "--condition", condition,
        "--probe-version", "v2", "--campaign-tag", args.campaign_tag,
        "--output-root", str(output), "--parent-manifest", str(args.parent_manifest),
        "--checkpoint", str(args.model_root / VLLM_MODEL_SPECS[model].model_dir),
        "--preflight",
    ])
    plan = native.preflight(options)
    task_ids = plan["shard"]["task_ids"]
    if (plan["parent_count"] != 40 or plan["task_count"] != plan["generated_calls"]
            or plan["task_count"] != 3 * plan["histories"]
            or plan["task_count"] != len(set(task_ids))):
        raise ValueError("native initial probe selection must bind forty parents and three questions per history")
    source = plan["definition"]["source_manifest"]
    return dict(family="belief-probes", model=model, condition=condition, probe_version="v2",
        native_definition_sha256=plan["definition_sha256"], parent_count=plan["parent_count"],
        parent_manifest={"path": source["path"], "sha256": source["sha256"]},
        task_count=plan["task_count"], histories=plan["histories"],
        generated_calls=plan["generated_calls"], task_ids=task_ids)


def initial_rationale_selection(args, model, condition, output):
    """Bind two formats to the unchanged native V2 event selection."""
    from scripts.experiments.control.probes import run_pnas_v8_controls as native
    options = native.arguments(["--family", "rationale-probes", "--model", model,
        "--condition", condition, "--campaign-tag", args.campaign_tag,
        "--output-root", str(output), "--parent-manifest", str(args.parent_manifest),
        "--checkpoint", str(args.model_root / VLLM_MODEL_SPECS[model].model_dir), "--preflight"])
    plan = native.preflight(options)
    task_ids = plan["shard"]["task_ids"]
    if (plan["parent_count"] != 40 or plan["task_count"] != 2 * plan["histories"]
            or plan["generated_calls"] != len(task_ids) or len(set(task_ids)) != len(task_ids)):
        raise ValueError("rationale selection must bind forty parents and two independent formats per V2 event")
    source = plan["definition"]["source_manifest"]
    return dict(family="rationale-probes", model=model, condition=condition,
        native_definition_sha256=plan["definition_sha256"], parent_count=plan["parent_count"],
        parent_manifest={"path": source["path"], "sha256": source["sha256"]},
        task_count=plan["task_count"], histories=plan["histories"],
        generated_calls=plan["generated_calls"], task_ids=task_ids,
        counterbalance=plan["counterbalance"])


def initial_figure2_selection(args, key: str, model: str, condition: str,
                              output: Path) -> dict[str, Any]:
    """Count original Figure 2 controls through their native window preflight."""
    from scripts.experiments.control.probes import run_pnas_v8_controls as native
    argv = ["--family", key, "--model", model, "--condition", condition,
        "--campaign-tag", args.campaign_tag, "--output-root", str(output),
        "--parent-manifest", str(args.parent_manifest), "--collection-window", "figure2",
        "--checkpoint", str(args.model_root / VLLM_MODEL_SPECS[model].model_dir), "--preflight"]
    if key == "arrivals":
        argv += ["--fork-eligibility", "focal-incorrect"]
    elif key != "withdrawals" or condition not in ("support-cycle", "sweep"):
        raise ValueError("initial Figure 2 planning requires arrivals or support-cycle/sweep withdrawals")
    plan = native.preflight(native.arguments(argv))
    task_ids = plan["shard"]["task_ids"]
    if plan["task_count"] != len(task_ids) or len(task_ids) != len(set(task_ids)):
        raise ValueError("native initial Figure 2 selection must bind unique exact tasks")
    definition = plan["definition"]
    source = definition["source_manifest"]
    return dict(family=key, model=model, condition=condition, collection_window="figure2",
        fork_eligibility=definition.get("fork_eligibility", "all"),
        native_definition_sha256=plan["definition_sha256"], parent_count=plan["parent_count"],
        parent_manifest={"path": source["path"], "sha256": source["sha256"]},
        task_count=plan["task_count"], schedule_task_count=plan["schedule_task_count"],
        generated_calls=plan["generated_calls"], task_ids=task_ids,
        censored_count=plan["censored_count"],
        censored_candidates_sha256=design.fingerprint(definition["censored_candidates"]),
        **({"selection_audit": definition["selection_audit"]} if "selection_audit" in definition else {}))


def runtime_plan(args, key: str, model: str, games: int | None, *, selected_subset=False, condition=None, shard_index=0):
    walltime = getattr(args, "walltime_minutes", None)
    if walltime is not None:
        if walltime < 1:
            raise ValueError("walltime must be positive")
        return dict(expected_seconds=None, safety_margin_seconds=0,
                    walltime_seconds=walltime*60, reference=None,
                    method="operator-specified scheduler allocation")
    evidence_path=getattr(args,"runtime_evidence",None)
    margin=getattr(args,"walltime_margin_minutes",40)*60
    if not 0 <= margin <= 3600:
        raise ValueError("walltime safety margin must be between zero and sixty minutes")
    if evidence_path is not None:
        if key == "rationale-probes":
            raise ValueError("rationale timing requires explicit native post-SWITCH request evidence; no 15/14 game multiplier")
        evidence=json.loads(Path(evidence_path).read_text())
        entries=evidence.get("entries",[evidence])
        matches=[row for row in entries if row.get("family")==key and row.get("model")==model
                 and row.get("condition")==condition and row.get("shard_index",0)==shard_index]
        if len(matches)!=1 or games is None:
            return dict(expected_seconds=None,safety_margin_seconds=None,walltime_seconds=None,
                reference=str(evidence_path),method="exact measured model/condition/shard/workload evidence required")
        row=matches[0]
        if row.get("reference_decision_rounds")!=14 or row.get("source_prompt_version")!="v7":
            raise ValueError("V8 timing requires measured V7 fourteen-decision evidence")
        expected_workers=20 if key in ("scripted-parents","arrivals","withdrawals") else 1 if key in ("scripted-mixtures","disclosed-mixtures","risk-random-mixtures","gemma-luna-mixtures","fixed-shadow","belief-probes","rationale-probes") else 2
        if row.get("reference_parallel_games")!=expected_workers:
            raise ValueError("timing evidence must use the unchanged registered worker count")
        if selected_subset and row.get("reference_longest_game_seconds") is not None:
            work=math.ceil(games/expected_workers)*float(row["reference_longest_game_seconds"])*15/14
        else:
            occupancy=expected_workers/min(games,expected_workers)
            work=float(row["reference_work_seconds"])*games/row["reference_games"]*occupancy*15/14
        fixed=sum(float(row.get(k,0)) for k in ("retained_startup_seconds","retained_finalization_seconds","retained_drain_seconds"))
        expected=math.ceil(work+fixed)
        return dict(expected_seconds=expected,safety_margin_seconds=margin,walltime_seconds=expected+margin,
            reference=str(Path(evidence_path).resolve()),reference_sha256=__import__('hashlib').sha256(Path(evidence_path).read_bytes()).hexdigest(),
            reference_entry=row,selected_games=games,decision_workload_multiplier=15/14,
            method="scale measured V7 work only; retain startup, finalization and drain once")
    estimate=getattr(args,"estimated_runtime_minutes",None)
    reference=getattr(args,"runtime_reference",None)
    if (estimate is None)!=(reference is None):
        raise ValueError("provide both measured runtime estimate and its exact reference")
    if estimate is not None:
        if estimate<=0 or not Path(reference).is_file():
            raise ValueError("positive runtime and existing measured reference file required")
        measured=json.loads(Path(reference).read_text())
        workers=20 if key in ("scripted-parents","arrivals","withdrawals") else 1 if key in ("scripted-mixtures","disclosed-mixtures","risk-random-mixtures","gemma-luna-mixtures","fixed-shadow","belief-probes","rationale-probes") else 2
        if (measured.get("schema_version")!="pnas_v8_runtime_estimate_v1" or measured.get("family")!=key
                or measured.get("model")!=model or measured.get("condition")!=condition
                or measured.get("shard_index",0)!=shard_index or measured.get("selected_games")!=games
                or measured.get("parallel_games")!=workers or measured.get("num_rounds")!=16
                or measured.get("expected_seconds")!=estimate*60
                or measured.get("supports")!=list(design.family(key).supports)
                or measured.get("seed_values")!=list(design.seeds_for_family(key))):
            raise ValueError("explicit V8 timing must bind the exact registered model/condition/shard/support/seed/worker workload")
        if key == "rationale-probes":
            from consensus_dynamics.pnas_v8_controls import file_sha256
            ref = measured.get("historical_post_reference", {})
            path = Path(ref.get("path", ""))
            if not path.is_file() or file_sha256(path) != ref.get("sha256"):
                raise ValueError("rationale timing requires its hash-pinned native historical post diagnostic audit")
            post = json.loads(path.read_text())
            work = float(post.get("maximum_observed_request_seconds", 0)) * games
            fixed = sum(float(post.get(k, 0)) for k in ("measured_startup_seconds", "measured_finalization_seconds"))
            if (post.get("schema_version") != "pnas_v8_rationale_historical_post_timing_v1"
                    or post.get("native_valid_requests") != 324 or post.get("reference_parallel_requests") != 1
                    or work <= 0 or fixed < 0 or measured.get("decision_workload_multiplier") != 1
                    or measured.get("workload_unit") != "one post-SWITCH diagnostic request"
                    or math.ceil((work + fixed) / 60) * 60 != estimate * 60):
                raise ValueError("rationale timing must scale measured post diagnostics by request count and retain startup/finalization once")
        definition_hash=measured.get("native_definition_sha256")
        if not isinstance(definition_hash,str) or not re.fullmatch(r"[0-9a-f]{64}",definition_hash):
            raise ValueError("explicit V8 timing must bind its exact native preflight definition")
        return dict(expected_seconds=estimate*60,safety_margin_seconds=margin,
            walltime_seconds=estimate*60+margin,reference=reference,native_definition_sha256=definition_hash,
            reference_sha256=__import__('hashlib').sha256(Path(reference).read_bytes()).hexdigest(),
            method="explicit audited V8 estimate bound to exact native definition and unchanged worker count")
    return dict(expected_seconds=None,safety_margin_seconds=None,walltime_seconds=None,
        reference=None,method="hash-bound V7 timing evidence required before launch")


def slurm_duration(seconds: int) -> str:
    hours,remainder=divmod(seconds,3600)
    minutes,seconds=divmod(remainder,60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def campaign_id(stage: str, tag: str) -> str:
    count = "wrong-majority-40" if stage == "baseline" else "remaining-50"
    return f"pnas-v8-baseline-{count}-individual-objective-v8-sampling-model-recommended-prefix-cache-{tag}"


def registered_task_cell_selection(task_cells: str | None, key: str, condition: str | None = None) -> str | None:
    """Validate and canonicalize cells against the shared assigned-grid schedule."""
    if task_cells is None:
        return None
    if key not in TASK_CELL_FAMILIES:
        raise ValueError("--task-cells is only supported for baseline, baseline-remaining, memory, caution-punishment and Luna clues")
    if key == "clues":
        if condition not in ("v8_same_model", "v8_coord", "v8_coord_plus", "v8_no_coord", "v8_no_coord_plus"):
            raise ValueError("clue recovery requires an explicit registered condition")
        from .run_pnas_individual_v8_luna import build_tasks, select_clue_task_cells
        tasks = build_tasks("baseline", "pnas-v8-selection-check", condition=condition)
        return ",".join(f"{task.support}:{task.replicate}" for task in select_clue_task_cells(tasks, task_cells))
    if key in ("memory", "caution-punishment", "other-models"):
        allowed = design.V8_MEMORY_CONDITIONS if key == "memory" else ("v8_caution", "v8_punishment")
        if key != "other-models" and condition not in allowed:
            raise ValueError(f"{key} recovery requires an explicit registered condition")
        from .run_pnas_individual_v8_local import _all_tasks, select_memory_task_cells
        tasks = _all_tasks(key, design.family(key).models[0], condition, "pnas-v8-selection-check")
        return ",".join(f"{task.support}:{task.replicate}" for task in select_memory_task_cells(tasks, task_cells))
    from scripts.experiments.pipelines.run_pnas_individual_v8_local import shared_runner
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
             shard: int = 0, shards: int = 1) -> Job | None:
    family = design.family(key)
    baseline = key in ("baseline", "baseline-remaining")
    population = key in design.POPULATION_FAMILIES.values()
    extension_path = getattr(args, "extension_plan", None)
    extension_exports = {}
    if extension_path is not None:
        from consensus_dynamics.pnas_v8_figure5_extension import read_plan
        from .pnas_v8_policy import sha256
        extension = read_plan(extension_path)
        if (extension["family"], extension["condition"], extension["tag"], model) != (key, condition, args.campaign_tag, "gemma4-31b"):
            raise ValueError("extension plan differs from family, condition, tag or model")
        extension_exports = {"AMOS_V8_EXTENSION_PLAN": str(extension_path.resolve()),
                             "AMOS_V8_EXTENSION_SHA256": sha256(extension_path)}
    submission_environment: dict[str, str] = {}
    api = model == "gpt-6-luna"
    controls = key in CONTROLS
    hybrid = key == "gemma-luna-mixtures"
    fork_eligibility = getattr(args, "fork_eligibility", "all")
    collection_window = getattr(args, "collection_window", "full")
    serial = key in ("scripted-mixtures", "disclosed-mixtures", "risk-random-mixtures", "risk-majority-mixtures", "gemma-luna-mixtures", "fixed-shadow", "belief-probes", "rationale-probes")
    suffix = condition or "baseline"
    task_cells = registered_task_cell_selection(getattr(args, "task_cells", None), key, condition)
    task_ids_file = getattr(args, "task_ids_file", None)
    if task_ids_file is not None:
        from consensus_dynamics.pnas_v8_controls import read_task_ids_file
        task_ids_file = task_ids_file.resolve()
        task_selection = read_task_ids_file(task_ids_file)
    if task_cells is not None and model != "gemma4-31b" and not (api and key in ("clues","baseline","baseline-remaining")) and key != "other-models":
        raise ValueError("--task-cells is supported only for the Gemma4-31B local campaigns")
    if task_cells is not None and key == "clues" and not api:
        raise ValueError("selected clue recovery is supported only for GPT-6 Luna")
    name = f"amos-v8-{model.replace('.', '-')}-{key}-{suffix}-s{shard}-{args.campaign_tag}"
    if task_cells is not None:
        name += "-cells-" + design.fingerprint(task_cells)[:10]
    if task_ids_file is not None:
        name += "-tasks-" + task_selection["sha256"][:10]
    if len(name) > 95:
        name = name[:78] + "-" + design.fingerprint(name)[:12]
    logs = args.artifact_root / "vllm-logs" / "pnas-v8"
    target = args.artifact_root / ("results" if api else "vllm-results") / design.CAMPAIGN_FAMILY / args.campaign_tag / key
    if not baseline:
        target /= suffix
    if shards > 1:
        target /= f"shard-{shard}"
    output = target / model
    resources = ["sbatch", "--parsable", f"--job-name={name}", "--nodes=1",
                 f"--output={logs}/%x-%j.out", f"--error={logs}/%x-%j.err"]
    account = os.environ.get("SLURM_ACCOUNT")
    if account:
        resources.append(f"--account={account}")
    if condition in design.NEGATIVE_CLUE_CONDITIONS:
        resources.append("--no-requeue")
    requires = []
    if getattr(family,"held_for_review",False):
        requires.append("held_pending_frozen_wording_review: separate owner wording review required")
    if key == "other-models" and not getattr(args,"smoke",False) and not getattr(args,"smoke_evidence",None):
        requires.append("native-valid V8 end-to-end smoke evidence required before production")
    if family.depends_on and not args.parent_manifest:
        requires.append("--parent-manifest with validated V8 " + ", ".join(family.depends_on) + " inputs")
    games = None if family.dynamic else len(family.supports) * family.replicates * family.compositions
    if key == "disclosed-mixtures":games //= 2
    if key == "risk-majority-mixtures" and extension_path is None:
        raise ValueError("risk-majority-mixtures requires --extension-plan")
    if task_cells is not None:
        games = len(task_cells.split(","))
    if task_ids_file is not None:
        games = len(task_selection["task_ids"])
    if extension_path is not None:
        games = len(extension["tasks"])
    elif key in ("scripted-mixtures", "disclosed-mixtures") and task_ids_file is None:
        from .run_pnas_individual_v8_local import _all_tasks, _selected_tasks
        tasks = _all_tasks(key, model, condition, args.campaign_tag)
        games = len(_selected_tasks(key, tasks, shard, shards))
    elif shards > 1 and games is not None:
        games = sum(1 for ordinal in range(games) if ordinal % shards == shard)
    initial_selection = None
    if key == "belief-probes" and args.parent_manifest and task_ids_file is None:
        initial_selection = initial_probe_selection(args, model, condition, output)
    elif key == "rationale-probes" and args.parent_manifest and task_ids_file is None:
        initial_selection = initial_rationale_selection(args, model, condition, output)
    elif (key in ("arrivals", "withdrawals") and collection_window == "figure2"
            and args.parent_manifest and task_ids_file is None):
        initial_selection = initial_figure2_selection(args, key, model, condition, output)
    if initial_selection is not None:
        games = initial_selection["task_count"]
        if games == 0:
            args.no_jobs.append({**initial_selection,
                "reason": "zero eligible native V8 tasks; no Slurm job is needed"})
            return None
    timing=runtime_plan(args,key,model,games,selected_subset=task_cells is not None or task_ids_file is not None,condition=condition,shard_index=shard)
    if initial_selection is not None:
        expected_definition = timing.get("native_definition_sha256")
        if expected_definition is not None and expected_definition != initial_selection["native_definition_sha256"]:
            label = "probe" if key in ("belief-probes", "rationale-probes") else "Figure 2"
            raise ValueError(f"explicit {label} timing differs from the native initial definition")
        timing["native_definition_sha256"] = initial_selection["native_definition_sha256"]
        timing["native_initial_selection"] = initial_selection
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
        from .run_pnas_individual_v8_luna import DEFAULT_TIMEOUT_SECONDS, api_transport
        timeout_seconds = getattr(args, "api_timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
        transport = api_transport(timeout_seconds)
        if seconds is not None and seconds <= timeout_seconds:
            raise ValueError("CPU Luna walltime must exceed its bounded socket timeout")
        timing["api_transport"] = transport
        stage = key if baseline or population else "baseline"
        ledger = args.baseline_ledger_root or args.artifact_root / "results" / design.CAMPAIGN_FAMILY / "baseline-ledgers" / "gpt-6-luna" / args.initial_baseline_tag
        reserve = (games or 0) * args.max_cost_per_game_usd
        if not (baseline or population) and args.max_cost_usd is None:
            requires.append("explicit --max-cost-usd for this API treatment")
        stage_cap = reserve if baseline or population else args.max_cost_usd or reserve
        runner = [str(args.runner_python), "-m", "scripts.experiments.pipelines.run_pnas_individual_v8_luna",
                  "--stage", stage, "--campaign-tag", args.campaign_tag,
                  "--max-cost-usd", str(stage_cap), "--max-cost-per-game-usd", str(args.max_cost_per_game_usd),
                  "--output-root", str(output), "--timeout-seconds", str(timeout_seconds)]
        if baseline and task_cells is None:runner += ["--baseline-ledger-root", str(ledger)]
        if condition:runner += ["--condition", condition]
        if task_cells is not None:runner += ["--task-cells", task_cells]
        environment = {"AMOS_PROJECT_DIR": str(args.project_dir), "AMOS_RUNNER_PYTHON": str(args.runner_python)}
        if getattr(args,"wave_ledger",None):environment["AMOS_PNAS_V8_WAVE_LEDGER"]=str(args.wave_ledger.resolve())
        if getattr(args,"recovery_receipt",None):environment["AMOS_PNAS_V8_RECOVERY_RECEIPT"]=str(args.recovery_receipt.resolve())
        # Explicit argv forwarding preserves optional registered treatment selectors.
        command = resources + [f"--partition={os.environ.get('V8_CPU_PARTITION', 'cpucourt')}", "--cpus-per-task=8", "--mem=16G",
            "--export=" + export_values(environment), str(args.project_dir / "scripts/experiments/pipelines/pnas_v8_api_job.sbatch"), *runner[3:]]
        return Job(key,model,condition,family.priority,games,0,hours,name,str(output),command,
                   runner+["--preflight"],{},str(output/"campaign.json"),reserve,requires,timing)

    spec = VLLM_MODEL_SPECS[model]
    serving = serving_config_for_model(model)
    environment = {"AMOS_PROJECT_DIR":str(args.project_dir), "AMOS_INFERENCE_ENV":str(args.inference_env),
        "AMOS_RUNNER_PYTHON":str(args.inference_env/"bin/python"), "AMOS_SERVING_PROFILE":serving.profile_id,
        "AMOS_VLLM_EXECUTION_MODE":"compiled", "AMOS_WANDB_MODE":"disabled", "USER":getpass.getuser(),
        "MAX_PARALLEL_GAMES":1 if serial else 20 if controls else 2, "MAX_NUM_SEQS":10,
        "AMOS_PNAS_V8_OUTPUT_ROOT":str(target), "AMOS_MODEL_ROOT":str(args.model_root),
        "AMOS_LOG_DIR":str(logs), **extension_exports}
    cuda_module = os.environ.get("AMOS_CUDA_MODULE")
    if cuda_module:
        environment["AMOS_CUDA_MODULE"] = cuda_module
    if getattr(args,"recovery_receipt",None):environment["AMOS_PNAS_V8_RECOVERY_RECEIPT"]=str(args.recovery_receipt.resolve())
    if getattr(args,"wave_ledger",None):environment["AMOS_PNAS_V8_WAVE_LEDGER"]=str(args.wave_ledger.resolve())
    resources += [f"--partition={os.environ.get('V8_GPU_PARTITION', 'gpu')}", f"--gpus=h100:{spec.tensor_parallel_size}", "--cpus-per-task=16",
                  f"--mem={OPEN_WEIGHT_COMPARISON_HOST_MEMORY_GB_BY_MODEL_KEY[model]}G"]
    if getattr(args,"hold_for_startup_admission",False):
        if not (getattr(args,"figure5_startup_recovery",False) or getattr(args,"ablation_startup_admission",False)):
            raise ValueError("held startup admission requires an explicit scoped startup path")
        resources += ["--hold"]
    if getattr(args,"ablation_startup_admission",False):
        if (key!="ablations" or model!="gemma4-31b" or condition not in design.ABLATIONS
                or task_cells is not None or task_ids_file is not None or shards!=1
                or getattr(args,"figure5_startup_recovery",False)):
            raise ValueError("ablation startup admission requires one full initial registered Gemma V8 ablation")
        environment["AMOS_PNAS_V8_ABLATION_STARTUP"]="20261109"
        environment["AMOS_PNAS_V8_ABLATION_READY_DIR"]=str(args.artifact_root/"vllm-logs/pnas-v8-implementation/ablations-launch-20261109/startup-ready")
    if getattr(args,"figure5_startup_recovery",False):
        if key not in ("scripted-mixtures","disclosed-mixtures") or model!="gemma4-31b":
            raise ValueError("Figure5 startup recovery is restricted to registered Gemma mixture campaigns")
        environment["AMOS_FIGURE5_STARTUP_RECOVERY"]="20261109"
        environment["AMOS_FIGURE5_STARTUP_READY_DIR"]=str(args.artifact_root/"vllm-logs/pnas-v8-implementation/figure5-recovery-20261109/startup-ready")
    if baseline:
        script = args.project_dir / "vllm/assigned_support_grid_campaign.sbatch"
        selected_design = design.BASELINE_DESIGN if key == "baseline" else design.REMAINING_BASELINE_DESIGN
        runner = ["bash", str(script), model, "individual_goal", serving.execution_profile,
                  selected_design, "v8", "none", "10", args.campaign_tag, "none", "none",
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
        environment["AMOS_PNAS_V8_DRIVER"] = driver
        driver_root = output if controls or hybrid else target
        runner_args = ["--family",key,"--model",model,"--campaign-tag",args.campaign_tag,
                       "--output-root",str(driver_root)]
        if condition:runner_args += ["--condition",condition]
        if controls or key == "memory":
            if args.parent_manifest:runner_args += ["--parent-manifest",str(args.parent_manifest)]
        if task_ids_file is not None and not controls:
            runner_args += ["--task-ids-file",str(task_ids_file)]
            environment["AMOS_PNAS_V8_TASK_IDS_FILE"]=str(task_ids_file)
        if controls:
            runner_args += ["--checkpoint",str(args.model_root/spec.model_dir)]
            if key == "belief-probes":
                probe_version = getattr(args, "probe_version", "v2")
                runner_args += ["--probe-version", probe_version]
                environment["AMOS_PNAS_V8_PROBE_VERSION"] = probe_version
            if task_ids_file is not None:
                runner_args += ["--task-ids-file", str(task_ids_file)]
                environment["AMOS_PNAS_V8_TASK_IDS_FILE"] = str(task_ids_file)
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
            submission_environment["AMOS_PNAS_V8_TASK_CELLS"] = task_cells
            inherited_names = ("AMOS_PNAS_V8_TASK_CELLS",)
        if hybrid:
            if getattr(args,"wave_ledger",None):environment["AMOS_PNAS_V8_WAVE_LEDGER"]=str(args.wave_ledger.resolve())
            if args.max_cost_usd is None:requires.append("explicit --max-cost-usd for hybrid API usage")
            runner_args += ["--max-cost-usd",str(args.max_cost_usd or 0),"--max-cost-per-game-usd",str(args.max_cost_per_game_usd)]
            environment["AMOS_PNAS_V8_MAX_COST_USD"] = str(args.max_cost_usd or 0)
            environment["AMOS_PNAS_V8_MAX_COST_PER_GAME_USD"] = str(args.max_cost_per_game_usd)
            reservation = (games or 0)*args.max_cost_per_game_usd
        if args.parent_manifest and (controls or key == "memory"):
            environment["AMOS_PNAS_V8_PARENT_MANIFEST"] = str(args.parent_manifest)
        if controls and key == "arrivals":
            environment["AMOS_PNAS_V8_FORK_ELIGIBILITY"] = fork_eligibility
        if controls and collection_window != "full":
            environment["AMOS_PNAS_V8_COLLECTION_WINDOW"] = collection_window
        script = args.project_dir / "vllm/run_pnas_individual_v8_local.sbatch"
        command = resources + ["--export="+export_values(environment, inherited=inherited_names),str(script),key,model,
                               condition or "none",args.campaign_tag,str(driver_root),str(shard),str(shards)]
        module = "scripts.experiments.control.probes.run_pnas_v8_controls" if controls else "scripts.experiments.pipelines.run_pnas_individual_v8_"+driver
        if hybrid or not controls:runner_args += ["--base-url","http://127.0.0.1:8000/v1"]
        runner = [str(args.runner_python),"-m",module,*runner_args,"--preflight"]
        preview_env = {**extension_exports}
        if not controls and not hybrid:
            runner += ["--checkpoint", str(args.model_root / spec.model_dir)]
        if args.parent_manifest and (controls or key == "memory"):
            preview_env["AMOS_PNAS_V8_PARENT_MANIFEST"] = str(args.parent_manifest)
        if controls and key == "arrivals":
            preview_env["AMOS_PNAS_V8_FORK_ELIGIBILITY"] = fork_eligibility
        if controls and collection_window != "full":
            preview_env["AMOS_PNAS_V8_COLLECTION_WINDOW"] = collection_window
        manifest = str(output/"campaign.json") if hybrid else str(output/"jobs/{job_id}.json")
    return Job(key,model,condition,family.priority,games,spec.tensor_parallel_size,hours,name,str(output),
               command,runner,preview_env,manifest,reservation,requires,timing,
               submission_environment)


def build_plan(args) -> list[Job]:
    args.no_jobs = []
    condition_filter=getattr(args,"condition",None)
    shard_filter=getattr(args,"shard_index",None)
    composition_shards = getattr(args, "composition_shard_count", 2)
    if (type(composition_shards) is not int or composition_shards < 2 or composition_shards % 2
            or composition_shards != 2 and args.family not in ("scripted-mixtures", "disclosed-mixtures")):
        raise ValueError("composition shard count must equally subdivide the two registered mixture shards")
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
        if (args.family in (None,"baseline","baseline-remaining") or args.models is None or len(args.models)!=1
                or task_cells is not None or shard_filter is not None):
            raise ValueError("--task-ids-file requires one exact unsharded non-baseline campaign")
        if args.family in ("belief-probes", "rationale-probes") and condition_filter not in ("departure", "supported"):
            raise ValueError("probe task IDs selection requires an explicit registered condition")
        from consensus_dynamics.pnas_v8_controls import read_task_ids_file
        read_task_ids_file(task_ids_file)
    if task_cells is not None:
        if args.family not in TASK_CELL_FAMILIES:
            raise ValueError("--task-cells requires a supported registered recovery family")
        if args.stage != ("main" if args.family in ("memory", "caution-punishment", "clues") else args.family):
            raise ValueError("--task-cells requires --stage to match the selected baseline family")
        if args.models != ["gemma4-31b"] and not (args.family in ("clues","baseline","baseline-remaining") and args.models == ["gpt-6-luna"]) and args.family != "other-models":
            raise ValueError("--task-cells requires --models gemma4-31b; API cells are unsupported")
        registered_task_cell_selection(task_cells, args.family, getattr(args, "condition", None))
    requested_condition = None if condition_filter == "none" else condition_filter
    if getattr(args, "extension_plan", None) is not None and (
        not args.family or args.models != ["gemma4-31b"] or task_ids_file is not None
        or task_cells is not None or shard_filter not in (None, 0)
    ):
        raise ValueError("select the extension family, condition and Gemma model with no extra task selection")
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
                extension = getattr(args, "extension_plan", None) is not None
                shards=2 if key in ("scripted-mixtures","disclosed-mixtures","fixed-shadow") and task_ids_file is None and not extension else 1
                if key in ("scripted-mixtures", "disclosed-mixtures") and task_ids_file is None and not extension:
                    shards = composition_shards
                if shard_filter is not None and shard_filter >= shards:
                    continue
                for shard in range(shards):
                    if shard_filter is not None and shard != shard_filter:
                        continue
                    job = plan_job(args,key,model,condition,shard,shards)
                    if job is not None:
                        jobs.append(job)
    if args.models and not jobs and not args.no_jobs:raise ValueError("selected model has no cells in this stage")
    if (condition_filter is not None or shard_filter is not None) and not jobs and not args.no_jobs:
        raise ValueError("selected family/condition/shard has no registered jobs")
    return sorted(jobs,key=lambda j:(*PAPER_FAMILY_ORDER, "risk-majority-mixtures").index(j.family))


def preflight_definition_sha256(stdout: str, *, shared_grid: bool = False,
                                luna: bool = False, hybrid: bool = False) -> str | None:
    """Read the selected runner's native, unambiguous definition hash."""
    try:
        value = json.loads(stdout).get("definition_sha256")
    except (ValueError, AttributeError):
        value = None
    if value is None and shared_grid:
        values = [line.removeprefix("native_definition_sha256=") for line in stdout.splitlines()
                  if line.startswith("native_definition_sha256=")]
        if len(values) == 1:
            value = values[0]
    if value is None and luna:
        values = re.findall(
            r"^selected_tasks_sha256=[0-9a-f]{64} definition_sha256=([0-9a-f]{64})$",
            stdout, flags=re.MULTILINE,
        )
        if len(values) == 1:
            value = values[0]
    if value is None and hybrid:
        values = re.findall(r"^selected_tasks_sha256=[0-9a-f]{64} definition_sha256=([0-9a-f]{64}) state=[^\n]+$", stdout, flags=re.MULTILINE)
        if len(values) == 1:
            value = values[0]
    return value if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) else None


def preflight_job(job: Job, args) -> str:
    if job.requires:
        raise ValueError(f"{job.family}: prerequisites required: {', '.join(job.requires)}")
    if job.family=="other-models" and not getattr(args,"smoke",False):
        from .pnas_v8_controller import verify_audit
        audit=verify_audit(args.smoke_evidence)
        if (audit.get("model")!=job.model or audit.get("family")!="other-models" or audit.get("smoke") is not True
                or len(audit["valid_task_ids"])!=1 or audit["failed_task_ids"] or audit["missing_task_ids"] or audit["unexpected_artifacts"]):
            raise ValueError("production requires this exact model's native-valid full-horizon V8 smoke")
    if job.family=="memory":
        from consensus_dynamics import pnas_v8_controls as controls
        _,parents=controls.read_parent_manifest(args.parent_manifest,expected_kind="baseline",
            expected_design=design.BASELINE_DESIGN,expected_models=("gemma4-31b",))
        cells={(row["meta"]["support"],row["meta"]["replicate"]) for row in parents.values()}
        if len(parents)!=40 or cells!={(support,rep) for support in design.SUPPORTS for rep in range(1,11)}:
            raise ValueError("memory comparison requires the validated forty-cell Gemma V8 baseline")
    env={**os.environ,**job.preflight_environment}
    result=subprocess.run(job.preflight_argv,cwd=args.project_dir,env=env,text=True,
                          stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
    if result.returncode:
        raise ValueError(f"{job.model}/{job.family} preflight failed ({result.returncode}): {result.stderr.strip()}")
    expected_definition=job.runtime_estimate.get("native_definition_sha256")
    if expected_definition is not None:
        observed=preflight_definition_sha256(result.stdout,
            shared_grid=job.family in ("baseline", "baseline-remaining") and job.model != "gpt-6-luna",
            luna=job.model == "gpt-6-luna", hybrid=job.family == "gemma-luna-mixtures")
        if observed!=expected_definition:
            raise ValueError("native preflight definition differs from the explicit timing workload")
    return result.stdout


def _scontrol_job_details(job_id: str) -> str:
    return subprocess.check_output(
        ["scontrol", "show", "job", job_id], text=True
    )


def _h100_count_from_tres_per_job(details: str, *, job_id: str) -> int:
    match = re.search(r"(?:^|\s)TresPerJob=([^\s]+)", details)
    if not match:
        requested = re.search(r"(?:^|\s)ReqTRES=([^\s]+)", details)
        if requested:
            resources = requested.group(1).split(",")
            if (any(re.fullmatch(r"cpu=[1-9]\d*", item) for item in resources)
                    and not any("gpu" in item for item in resources)):
                return 0  # Explicit CPU-only validation/submission coordinator.
        raise ValueError(f"cannot determine TresPerJob for active V8 GPU job {job_id}")
    entries = match.group(1).split(",")
    counts = []
    for entry in entries:
        resource = entry.removeprefix("gres/")
        h100 = re.fullmatch(r"gpu:h100[:=](\d+)", resource)
        if h100:
            counts.append(int(h100.group(1)))
    if not counts:
        raise ValueError(f"active V8 GPU job {job_id} has no parseable H100 request in TresPerJob")
    return sum(counts)


def active_v8_gpus(
    queue_rows: list[str],
    *,
    user: str,
    scontrol_show_job=_scontrol_job_details,
) -> int:
    """Count active V8 H100 requests from scontrol's per-job TRES field.

    Queue rows contain job ID, job name, and user. TresPerNode can be N/A for
    --gpus=h100:N submissions, so each V8 GPU job is checked using TresPerJob.
    Unknown local V8 requests fail closed before submission.
    """
    total = 0
    for row in queue_rows:
        fields = row.strip().split("|")
        if len(fields) != 3:
            raise ValueError(f"malformed squeue row while checking active V8 GPU requests: {row!r}")
        job_id, name, job_user = fields
        if not name.startswith("amos-v8-"):
            continue
        if job_user != user:
            raise ValueError(f"V8 queue row owner mismatch for job {job_id}")
        if name.startswith("amos-v8-gpt-6-luna-"):
            continue  # Registered API jobs request no GPU resources.
        if not job_id.isdigit():
            raise ValueError(f"cannot identify active V8 GPU job ID: {job_id!r}")
        details = scontrol_show_job(job_id)
        total += _h100_count_from_tres_per_job(details, job_id=job_id)
    return total


def main(argv: list[str] | None=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=tuple(STAGES),default="baseline")
    parser.add_argument("--family",choices=tuple(design.FAMILY_BY_KEY))
    parser.add_argument("--extension-plan", type=Path, help="exact V8 nine-support extension plan")
    parser.add_argument("--condition",help="select one registered family condition; use 'none' for an unconditioned family")
    parser.add_argument("--shard-index",type=int,help="select one existing zero-based composition/shadow shard")
    parser.add_argument("--composition-shard-count", type=int, default=2,
        help="initial scripted/disclosed operational shards; an even subdivision of the unchanged two-shard schedule")
    parser.add_argument("--models",nargs="+")
    parser.add_argument("--campaign-tag",default="release-v8-baseline")
    parser.add_argument("--initial-baseline-tag",default="release-v8-baseline")
    parser.add_argument("--project-dir",type=Path,default=REPOSITORY_ROOT)
    parser.add_argument("--artifact-root",type=Path)
    parser.add_argument("--inference-env",type=Path,default=Path(os.environ.get("AMOS_INFERENCE_ENV", REPOSITORY_ROOT / ".venv-vllm")))
    parser.add_argument("--model-root",type=Path,default=Path(os.environ.get("AMOS_MODEL_ROOT", REPOSITORY_ROOT / "checkpoints")))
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
    parser.add_argument("--probe-version", choices=("v1", "v2"), default="v2",
        help="explicitly select corrected V2 belief-probe definitions")
    parser.add_argument("--max-cost-usd",type=float)
    parser.add_argument("--max-cost-per-game-usd",type=float,default=.25)
    parser.add_argument("--api-timeout-seconds",type=int,default=1800,
        help="CPU Luna baseline/clue socket timeout (1--1800 seconds); hybrid retains its separate profile")
    parser.add_argument("--runtime-evidence",type=Path,help="hash-bound V7 native timing reference JSON")
    parser.add_argument("--response-plan",type=Path)
    parser.add_argument("--wave-ledger",type=Path)
    parser.add_argument("--hold-for-startup-admission",action="store_true",help="accept a scoped startup job held for CPU-gated release")
    parser.add_argument("--ablation-startup-admission",action="store_true",help="local caches, bounded diagnosed startup and health markers for initial Gemma V8 ablations")
    parser.add_argument("--figure5-startup-recovery",action="store_true",help="bounded diagnosed startup and local runtime caches for the authorized Figure5 recovery")
    parser.add_argument("--recovery-receipt",type=Path)
    parser.add_argument("--smoke-evidence",type=Path,help="native terminal V8 end-to-end smoke audit for the exact selected model")
    parser.add_argument("--smoke",action="store_true",help="one full-horizon support1/rep1 end-to-end smoke; separate smoke tag/root")
    parser.add_argument("--walltime-minutes", type=int,
        help="explicit Slurm walltime when the original timing artifacts are unavailable")
    parser.add_argument("--estimated-runtime-minutes",type=int,
        help="measured expected runtime including startup and final validation")
    parser.add_argument("--runtime-reference",help="reference job ID or manifest supporting the runtime estimate")
    parser.add_argument("--walltime-margin-minutes",type=int,default=40,
        help="safety margin for an explicit estimate, including rounding; maximum 60")
    modes=parser.add_mutually_exclusive_group();modes.add_argument("--dry-run",action="store_true")
    modes.add_argument("--preflight",action="store_true");modes.add_argument("--launch",action="store_true")
    args=parser.parse_args(argv)
    args.project_dir=args.project_dir.resolve()
    args.artifact_root=(args.artifact_root or primary_checkout(args.project_dir)).resolve()
    design.validate_tag(args.campaign_tag);design.check_prompt_contract()
    if args.smoke:
        if args.family not in ("baseline","other-models") or not args.models or len(args.models)!=1 or "smoke" not in args.campaign_tag.split("-"):
            parser.error("smoke requires one baseline or other-model and a separate smoke-bearing tag")
        args.task_cells="1:1"
    if args.models:
        args.models=[m for value in args.models for m in value.split(",")]
        if len(set(args.models))!=len(args.models) or any(m not in design.MODEL_KEYS for m in args.models):
            parser.error("models must be unique registered PNAS model keys")
    if args.ablation_startup_admission and (args.family!="ablations" or
            args.models not in (None,["gemma4-31b"]) or args.task_cells is not None or
            args.task_ids_file is not None or args.figure5_startup_recovery or args.shard_index not in (None,0)):
        parser.error("ablation startup admission is restricted to full initial Gemma V8 ablations")
    if (args.condition is not None or args.shard_index is not None) and args.family is None:
        parser.error("--condition and --shard-index require --family")
    if args.walltime_minutes is not None and (args.runtime_evidence or args.runtime_reference or args.estimated_runtime_minutes):
        parser.error("use either --walltime-minutes or measured timing evidence")
    if args.max_cost_per_game_usd<=0:parser.error("positive per-game API ceiling required")
    if not 0 <= args.walltime_margin_minutes <= 60:parser.error("walltime margin must be between 0 and 60 minutes")
    try:
        jobs=build_plan(args)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.launch and not args.preflight:
        print(json.dumps({"prompt_version":"v8","objective":"individual","maximum_h100s":None,
                          "jobs":[asdict(job) for job in jobs], "no_jobs":args.no_jobs},indent=2))
        return 0
    if args.launch:
        if args.figure5_startup_recovery and (args.task_ids_file is None or args.recovery_receipt is None or args.wave_ledger is None):
            parser.error("Figure5 startup recovery launch requires exact selected IDs and its consumed audited recovery receipt")
        from .pnas_v8_policy import validate_response_plan
        if args.response_plan is None:parser.error("launch requires the concrete approved --response-plan")
        validate_response_plan(args.response_plan)
        if subprocess.check_output(["git","-C",str(args.project_dir),"status","--porcelain"],text=True):
            parser.error("live launch requires a clean committed source checkout")
        # Prevent admission of an unbounded all-suite GPU grab.
        if args.stage=="all" and args.family is None:parser.error("launch one priority stage or family at a time")
    if args.launch and (args.task_cells is not None or args.task_ids_file is not None) and not args.smoke:
        from .pnas_v8_policy import require_recovery_selection, recovery_ids_for_root
        if len(jobs)!=1:parser.error("one audited recovery batch selects one exact logical campaign")
        if args.recovery_receipt is None or args.wave_ledger is None:parser.error("selected recovery requires --recovery-receipt and --wave-ledger")
        receipt=json.loads(args.recovery_receipt.read_text())
        selected_ids=recovery_ids_for_root(receipt,jobs[0].output)
        require_recovery_selection(args.recovery_receipt,ledger_path=args.wave_ledger,campaign_root=jobs[0].output,selected_ids=selected_ids,logical_campaign=f"{jobs[0].family}/{jobs[0].model}/{jobs[0].condition or 'baseline'}")
        if args.task_ids_file is not None:
            selection=json.loads(args.task_ids_file.read_text())
            if len(selection)!=len(set(selection)) or set(selection)!=set(selected_ids):parser.error("exact recovery task IDs differ from consumed batch")
        elif set(args.task_cells.split(","))!={f"{int(tid.split('/')[0].removeprefix('support-'))}:{int(tid.split('/')[1].removeprefix('rep-'))}" for tid in selected_ids}:
            parser.error("recovery support cells differ from consumed batch")
    for job in jobs:
        output=preflight_job(job,args)
        if args.preflight:print(output)
    if args.preflight:
        if args.no_jobs:
            print(json.dumps({"prompt_version":"v8", "no_jobs":args.no_jobs},indent=2))
        return 0
    if not jobs:
        print(json.dumps({"submitted":[], "no_jobs":args.no_jobs,
            "reason":"all native initial selections are empty"},indent=2))
        return 0
    if any(job.model=="gpt-6-luna" or job.family=="gemma-luna-mixtures" for job in jobs):
        from consensus_dynamics.credentials import preflight_credentials_file
        preflight_credentials_file(args.project_dir)
    logs=args.artifact_root/"vllm-logs"/"pnas-v8"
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
        active_gpus = active_v8_gpus(queue_rows, user=getpass.getuser())
        if any(j.model=="gpt-6-luna" or j.family=="gemma-luna-mixtures" for j in jobs) and args.wave_ledger is None:
            parser.error("API launch requires shared --wave-ledger ($25 baseline/$30 clues/$80 hybrid; cumulative $135)")
        for job in jobs:
            if Path(job.output).exists():parser.error("V8 launches require fresh output roots; use one audited recovery batch for failures")
            if job.model=="gpt-6-luna" or job.family=="gemma-luna-mixtures":
                from .pnas_v8_policy import reserve
                reserve(args.wave_ledger,campaign_root=job.output,
                    logical_campaign=f"{job.family}/{job.model}/{job.condition or 'baseline'}",
                    bucket="hybrid" if job.family=="gemma-luna-mixtures" else "clues" if job.family=="clues" else "main-baseline",
                    games=job.games,per_game_cap=args.max_cost_per_game_usd)
            Path(job.output).parent.mkdir(parents=True,exist_ok=True)
            # The exclusive receipt consumes the submission before contacting Slurm.
            # An uncertain response is investigated without invoking sbatch again.
            from .pnas_v8_policy import write_exclusive, sha256
            attempt_path=logs/"submission-attempts"/(job.name+".json")
            attempt={"schema_version":"pnas_v8_submission_attempt_v1","job_name":job.name,
                "argv":job.argv,"source_commit":subprocess.check_output(["git","-C",str(args.project_dir),"rev-parse","HEAD"],text=True).strip(),
                "source_sha256":sha256(__file__),"status":"attempted_before_sbatch","at_most_once":True}
            try:write_exclusive(attempt_path,attempt)
            except FileExistsError:parser.error(f"submission already attempted: {attempt_path}; reconcile without resend")
            submit_environment = {**os.environ, **job.submission_environment}
            try:
                job_id=subprocess.check_output(job.argv,cwd=args.project_dir,text=True,
                                               env=submit_environment).strip().split(";")[0]
            except BaseException as exc:
                attempt.update(status="submission_response_uncertain",error_type=type(exc).__name__,error=str(exc))
                attempt_path.write_text(json.dumps(attempt,indent=2)+"\n")
                raise
            if not job_id.isdigit():raise RuntimeError("uncertain sbatch response; investigate without resubmitting")
            record={**asdict(job),"source_commit":attempt["source_commit"],"job_id":job_id,"manifest":job.manifest.format(job_id=job_id),
                    "stdout":str(logs/(job.name+"-"+job_id+".out"))}
            attempt.update(status="submitted",job_id=job_id)
            attempt_path.write_text(json.dumps(attempt,indent=2)+"\n")
            records.append(record)
            (logs/("submission-"+job_id+".json")).write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"submitted":records,"no_jobs":args.no_jobs,
        "active_h100s_before_submission":active_gpus},indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
