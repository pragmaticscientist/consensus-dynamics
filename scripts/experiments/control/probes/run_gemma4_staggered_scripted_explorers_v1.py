"""Reuse 200 validated parents and run 2,600 consecutive-departure continuations."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import threading
import time

from consensus_dynamics import gemma_staggered_scripted_explorers as design
from consensus_dynamics import gemma_staggered_scripted_explorers_engine as engine
from consensus_dynamics import gemma_scripted_explorer_engine as baseline_engine
from consensus_dynamics.core import ExperimentError
from consensus_dynamics.gemma_scripted_fork_selection import (
    FORK_ELIGIBILITY_MODES, pinned_selection, require_eligible, validate_parent_selection,
)
from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics.pseudocode_transport import check_vllm_server_health
from scripts.experiments.robustness.run_gemma4_online_disclosed_mixture_v1 import scheduler_deadline

from scripts.experiments.control.probes.run_gemma4_scripted_explorer_v1 import SOURCE_FILES as BASE_SOURCE_FILES

SOURCE_FILES = (*BASE_SOURCE_FILES,
    "consensus_dynamics/gemma_scripted_fork_selection.py",
    "consensus_dynamics/gemma_staggered_scripted_explorers.py",
    "consensus_dynamics/gemma_staggered_scripted_explorers_engine.py",
    "scripts/experiments/control/probes/run_gemma4_staggered_scripted_explorers_v1.py",
    "scripts/experiments/control/probes/submit_gemma4_staggered_scripted_explorers_v1.py",
    "scripts/experiments/control/probes/gemma4_staggered_scripted_explorers_v1.sbatch",
    "scripts/analysis/analyze_gemma4_staggered_scripted_explorers_v1.py",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--serve", action="store_true")
    mode.add_argument("--prepare-baselines", action="store_true")
    p.add_argument("--campaign-tag", default=design.DEFAULT_TAG)
    p.add_argument("--stage", choices=("branches",), default="branches")
    p.add_argument("--baseline-manifest", type=Path, default=design.BASELINE_MANIFEST)
    p.add_argument("--fork-eligibility", choices=FORK_ELIGIBILITY_MODES, default="all")
    p.add_argument("--source-baseline-root", type=Path, default=design.BASELINE_ROOT)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--model-path", type=Path, default=Path.home() / "models/gemma-4-31B-it")
    p.add_argument("--inference-env", type=Path, default=Path.home() / "vll-serving/.venv")
    p.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "manual"))
    p.add_argument("--job-deadline-unix", type=float)
    p.add_argument("--deadline-reserve-seconds", type=float, default=1800.)
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--recover-task", action="append", default=[])
    p.add_argument("--attempt-tag")
    args = p.parse_args(argv)
    for label in (args.campaign_tag, args.job_id, args.attempt_tag):
        if label is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", label):
            raise ValueError("invalid tag or job ID")
    if bool(args.recover_task) != bool(args.attempt_tag) or (args.recover_task and args.resume):
        raise ValueError("recovery needs explicit tasks and a fresh tag; cannot combine with --resume")
    if not 0 <= args.port < 65536 or not 1800 <= args.deadline_reserve_seconds < float("inf"):
        raise ValueError("invalid port or deadline reserve")
    if args.job_deadline_unix is not None and not 0 < args.job_deadline_unix < float("inf"):
        raise ValueError("invalid allocation deadline")
    args.output_dir = (args.output_dir or design.RAW_ROOT/args.campaign_tag).resolve()
    return args


def definition_for(args):
    baseline_manifest = json.loads(args.baseline_manifest.read_text())
    if (baseline_manifest.get("experiment_id") != design.EXPERIMENT_ID
        or baseline_manifest.get("parent_count") != 200
        or {r["task_id"] for r in baseline_manifest["parents"]} != {t.task_id for t in design.tasks("baseline")}
        or len(baseline_manifest["parents"]) != 200):
        raise ValueError("baseline manifest differs from the registered 200-parent cohort")
    pinned_selection(baseline_manifest, design.tasks("branches"), design.fingerprint,
                     mode=args.fork_eligibility)
    baseline_path = Path(baseline_manifest["source_definition_path"])
    if design.file_sha256(baseline_path) != baseline_manifest["source_definition_sha256"]:
        raise ValueError("baseline source definition changed")
    baseline_definition = json.loads(baseline_path.read_text())
    from consensus_dynamics import gemma_scripted_explorer as baseline_design
    if any(baseline_definition.get(k) != v for k,v in baseline_design.descriptor().items()):
        raise ValueError("baseline protocol, seeds, serving, or schedule changed")
    model = args.model_path
    revision_path = model/".cache/huggingface/download/config.json.metadata"
    revisions = revision_path.read_text().splitlines() if revision_path.exists() else []
    if not revisions or revisions[0].strip() != design.MODEL_REVISION:
        raise ValueError("checkpoint revision differs from pinned Gemma V2")
    if not (model/".download-complete").is_file() or not (model/"config.json").is_file():
        raise ValueError("checkpoint staging is incomplete")
    if not ((model/"model.safetensors.index.json").is_file() or (model/"model.safetensors").is_file()):
        raise ValueError("checkpoint has no complete safetensors layout")
    if any(model.rglob("*.incomplete")):
        raise ValueError("checkpoint contains incomplete downloads")
    names = (".download-complete", "config.json", "model.safetensors.index.json", "chat_template.jinja",
             ".cache/huggingface/download/config.json.metadata")
    return {**design.descriptor(baseline_manifest.get("fork_selection")), "campaign_tag": args.campaign_tag,
            "baseline_manifest": baseline_manifest, "baseline_manifest_sha256": design.file_sha256(args.baseline_manifest),
            "baseline_source_definition": baseline_definition,
            "checkpoint_metadata_sha256": {n: design.file_sha256(model/n) for n in names if (model/n).is_file()},
            "source_sha256": {n: design.file_sha256(REPOSITORY_ROOT/n) for n in SOURCE_FILES}}


def game_path(root, task, attempt_tag=None):
    base = root if attempt_tag is None else root/"recoveries"/attempt_tag
    return base/"games"/task.task_id/"game.json"


def candidate_paths(root, task):
    return [game_path(root, task), *sorted(root.glob(f"recoveries/*/games/{task.task_id}/game.json"))]


class Inventory:
    """Validate immutable snapshots; retain only the small parent cohort in memory."""
    def __init__(self, root, definition):
        self.root, self.definition, self.parents = root, definition, {}
        self.parent_inputs = {r["task_id"]: r for r in definition["baseline_manifest"]["parents"]}
        self.selection = pinned_selection(definition["baseline_manifest"], design.tasks("branches"), design.fingerprint)
        self.selected_ids = frozenset(self.selection["selected_task_ids"])

    def lookup(self, task):
        if task.stage == "baseline" and task.task_id in self.parents:
            return self.parents[task.task_id], []
        if task.stage == "baseline":
            entry = self.parent_inputs[task.task_id]
            path = Path(entry["path"])
            try:
                if design.file_sha256(path) != entry["sha256"]:
                    raise ValueError("pinned baseline artifact bytes changed")
                game = baseline_engine.validate_game(path, task, self.definition["baseline_source_definition"])
                validate_parent_selection(task, game, self.selection, design.tasks("branches"))
            except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
                return None, [(path,str(exc))]
            self.parents[task.task_id] = (path,game)
            return (path,game), []
        baseline, parent_path = None, None
        if task.stage == "explorer":
            if task.task_id not in self.selected_ids:
                raise ValueError("task is excluded by the pinned fork eligibility selection")
            parent, _ = self.lookup(task.baseline())
            if parent is None:
                return None, [(None, "missing_valid_parent")]
            parent_path, baseline = parent
        valid, errors = [], []
        for path in candidate_paths(self.root, task):
            if not path.exists():
                continue
            try:
                value = json.loads(path.read_text())
                ref = engine.parent_reference(parent_path, baseline, task) if baseline else None
                engine.validate_game(value, task, self.definition, baseline=baseline, parent_ref=ref)
            except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
                errors.append((path, str(exc)))
            else:
                valid.append((path, value))
        if len(valid) > 1:
            raise ValueError(f"duplicate valid completions: {task.task_id}")
        found = valid[0] if valid else None
        if found and task.stage == "baseline":
            self.parents[task.task_id] = found
        return found, errors


def selected_tasks(args, definition):
    selection = pinned_selection(definition["baseline_manifest"], design.tasks("branches"),
                                 design.fingerprint, mode=args.fork_eligibility)
    selected_ids = set(selection["selected_task_ids"])
    schedule = tuple(t for t in design.tasks(args.stage) if t.task_id in selected_ids)
    if not args.recover_task:
        return schedule
    if len(set(args.recover_task)) != len(args.recover_task):
        raise ValueError("duplicate recovery task")
    selected = tuple(t for t in schedule if t.task_id in args.recover_task)
    if len(selected) != len(args.recover_task):
        raise ValueError("recovery task is outside selected stage/schedule")
    return selected


def any_attempt(root, task):
    return any(p.exists() or p.with_name("attempt.json").exists() for p in candidate_paths(root, task))


def preflight(args, definition):
    frozen = args.output_dir/"definition.json"
    if frozen.exists():
        if json.loads(frozen.read_text()) != definition:
            raise ValueError("campaign source, checkpoint, prompts, schedule, or serving definition changed")
        if not args.resume and not args.recover_task:
            raise ValueError("existing campaign requires --resume or explicit recovery")
    elif args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("nonempty output root lacks a frozen definition")
    inventory = Inventory(args.output_dir, definition)
    selected = selected_tasks(args, definition)
    if args.recover_task:
        if not frozen.exists():
            raise ValueError("recovery requires an existing campaign")
        for task in selected:
            found, _ = inventory.lookup(task)
            target = game_path(args.output_dir, task, args.attempt_tag)
            if found or not any_attempt(args.output_dir, task):
                raise ValueError("recovery must select an attempted task without a valid completion")
            if target.exists() or target.with_name("attempt.json").exists():
                raise ValueError("recovery tag/task already journaled")
            if task.stage == "explorer" and inventory.lookup(task.baseline())[0] is None:
                raise ValueError("recover the baseline before selecting its continuations")
    return inventory


def committed_sources():
    """Unrelated chat edits are allowed; every executable dependency must be committed."""
    result = subprocess.run(["git", "ls-files", "--error-unmatch", "--", *SOURCE_FILES],
                            cwd=REPOSITORY_ROOT, capture_output=True, text=True)
    if result.returncode:
        raise ValueError("commit the new experiment sources before launching")
    changed = subprocess.check_output(["git", "diff", "HEAD", "--name-only", "--", *SOURCE_FILES],
                                      cwd=REPOSITORY_ROOT, text=True).strip()
    if changed:
        raise ValueError(f"experiment dependencies differ from committed source: {changed}")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, text=True).strip()


def audit_existing_selection(args, inventory):
    """Full saved-data audit on the allocated node, before starting vLLM."""
    counts = {"valid": 0, "attempted_incomplete": 0, "blocked_by_parent": 0, "runnable": 0,
              "audited_staggered_departure_plans": 0}
    counts["validated_parents"] = 0
    for task in design.tasks("baseline"):
        parent, errors = inventory.lookup(task)
        if parent is None:
            raise ValueError(f"missing or incompatible pinned baseline {task.task_id}: {errors}")
        counts["validated_parents"] += 1
    for task in selected_tasks(args, inventory.definition):
        found, _ = inventory.lookup(task)
        if found:
            counts["valid"] += 1
        elif task.stage == "explorer" and inventory.lookup(task.baseline())[0] is None:
            counts["blocked_by_parent"] += 1
        elif not args.recover_task and any_attempt(args.output_dir, task):
            counts["attempted_incomplete"] += 1
        else:
            if task.stage == "explorer":
                parent = inventory.lookup(task.baseline())[0][1]
                require_eligible(task, parent, inventory.definition, design.tasks("branches"), design.fingerprint)
                explorers = engine.explorer_for(task,parent)
                if len(explorers) != 2 or explorers[0] == explorers[1]:
                    raise ValueError("invalid scripted pair in the scheduled parent history")
                focal = parent["config"]["focal_agent"]
                first = engine.make_round(parent["rounds"][task.fork_round-1]["votes"],task,
                    task.fork_round,parent["rounds"][task.fork_round]["calls"][focal],explorers)
                if (first["correct_support"] != parent["rounds"][task.fork_round]["correct_support"]+1
                    or first["votes"][explorers[0]] != parent["correct_bit"]
                    or first["votes"][explorers[1]] == parent["correct_bit"]):
                    raise ValueError("first staggered departure changed more than the scheduled first follower")
                second_calls = {c["agent"]:c for c in engine.scripted_calls(first["votes"],task,task.fork_round+1,explorers)}
                if second_calls[explorers[0]]["action"] != "stay" or second_calls[explorers[1]]["action"] != "switch":
                    raise ValueError("second staggered departure plan changed")
                counts["audited_staggered_departure_plans"] += 1
            counts["runnable"] += 1
    return counts


def run_campaign(args, definition):
    if definition_for(args) != definition:
        raise ValueError("source or checkpoint changed while the model was starting")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # .lock is permitted only inside this execution-time recheck.
        frozen = args.output_dir/"definition.json"
        if not frozen.exists():
            if any(p.name != ".lock" for p in args.output_dir.iterdir()):
                raise ValueError("campaign root changed between preflight and execution")
            design.atomic_json(frozen, definition)
            args.resume = True
        inventory = preflight(args, definition)
        job_path = args.output_dir/"jobs"/f"{args.job_id}.json"
        if job_path.exists():
            raise ValueError("this job already has a campaign manifest")
        code_commit = committed_sources()
        manifest = {"experiment_id": design.EXPERIMENT_ID, "job_id": args.job_id,
            "status": "running", "started_at": utc_now(), "code_commit": code_commit,
            "node": socket.gethostname(), "selection_task_count": len(selected_tasks(args, definition)),
            "stage": args.stage, "attempt_tag": args.attempt_tag,
            "definition_sha256": design.fingerprint(definition), "outcomes": [],
            "failed_tasks": [], "unattempted_tasks": [], "blocked_by_parent": []}
        stop_admitting, abort_active = threading.Event(), threading.Event()
        previous = {}
        def stop(signum, frame):
            stop_admitting.set()
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
            previous[sig] = signal.signal(sig, stop)
        longest = 0.
        def checkpoint():
            design.atomic_json(job_path, manifest)
        def execute(task, path, parent):
            baseline, ref = None, None
            if parent:
                parent_path, baseline = parent
                ref = engine.parent_reference(parent_path, baseline, task)
            return engine.play(task, path, definition, client=engine.client_for(task, args.base_url),
                job_id=args.job_id, code_commit=code_commit, attempt_tag=args.attempt_tag,
                baseline=baseline, parent_ref=ref, should_abort=abort_active.is_set)
        checkpoint()
        try:
            schedule = selected_tasks(args, definition)
            with ThreadPoolExecutor(max_workers=20) as pool:
                for stage in ("baseline", "explorer"):
                    queue = iter(t for t in schedule if t.stage == stage)
                    active, exhausted = {}, False
                    while active or not exhausted:
                        while len(active) < 20 and not exhausted:
                            try:
                                task = next(queue)
                            except StopIteration:
                                exhausted = True
                                break
                            try:
                                found, errors = inventory.lookup(task)
                            except Exception:
                                stop_admitting.set()
                                abort_active.set()
                                raise
                            outcome = {"task_id": task.task_id, "stage": task.stage}
                            if found:
                                outcome.update(status="already_complete", path=str(found[0]))
                            elif task.stage == "explorer" and inventory.lookup(task.baseline())[0] is None:
                                outcome["status"] = "blocked_by_parent"
                                manifest["blocked_by_parent"].append(task.task_id)
                            elif (not args.recover_task and any_attempt(args.output_dir, task)):
                                outcome.update(status="previously_failed_or_interrupted",
                                               errors=[str(e) for _, e in errors])
                                manifest["failed_tasks"].append(task.task_id)
                            elif stop_admitting.is_set() or (args.job_deadline_unix and
                                args.job_deadline_unix-time.time() <= max(args.deadline_reserve_seconds, 1.5*longest)):
                                stop_admitting.set()
                                outcome["status"] = "unattempted"
                                manifest["unattempted_tasks"].append(task.task_id)
                            else:
                                path = game_path(args.output_dir, task, args.attempt_tag)
                                parent = inventory.lookup(task.baseline())[0] if stage == "explorer" else None
                                outcome.update(status="in_progress", path=str(path), started_at=utc_now(),
                                               task=asdict(task), job_id=args.job_id)
                                design.atomic_json(path.with_name("attempt.json"), outcome)
                                print(f"start {task.task_id}", flush=True)
                                future = pool.submit(execute, task, path, parent)
                                active[future] = (task, path, outcome, time.monotonic())
                                continue
                            manifest["outcomes"].append(outcome)
                        manifest["active_tasks"] = [entry[0].task_id for entry in active.values()]
                        checkpoint()
                        if not active:
                            continue
                        finished, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
                        for future in finished:
                            task, path, outcome, started = active.pop(future)
                            try:
                                future.result()
                                if inventory.lookup(task)[0] is None:
                                    raise ValueError("completed task failed saved-artifact validation")
                            except engine.CampaignHalted as exc:
                                outcome.update(status="interrupted", error=str(exc))
                                manifest["failed_tasks"].append(task.task_id)
                            except ExperimentError as exc:
                                healthy, detail = check_vllm_server_health(args.base_url)
                                outcome.update(status="failed", error=str(exc), server_healthy=healthy,
                                               health_detail=detail)
                                if hasattr(exc, "evidence"):
                                    outcome["failure_evidence"] = exc.evidence
                                manifest["failed_tasks"].append(task.task_id)
                                if not healthy:
                                    manifest["status"] = "server_outage"
                                    stop_admitting.set()
                                    abort_active.set()
                            except Exception as exc:
                                outcome.update(status="failed", error=str(exc), error_type=type(exc).__name__)
                                manifest["failed_tasks"].append(task.task_id)
                                manifest["status"] = "campaign_error"
                                stop_admitting.set()
                                abort_active.set()
                            else:
                                outcome["status"] = "complete"
                            elapsed = time.monotonic()-started
                            longest = max(longest, elapsed)
                            outcome.update(elapsed_seconds=elapsed, finished_at=utc_now())
                            design.atomic_json(path.with_name("attempt.json"), outcome)
                            manifest["outcomes"].append(outcome)
                            manifest["active_tasks"] = [entry[0].task_id for entry in active.values()]
                            print(f"{outcome['status']} {task.task_id}", flush=True)
                            checkpoint()
            if manifest["status"] == "running":
                missing = manifest["failed_tasks"] or manifest["unattempted_tasks"] or manifest["blocked_by_parent"]
                manifest["status"] = "incomplete" if missing else "complete"
        except BaseException as exc:
            stop_admitting.set()
            abort_active.set()
            manifest.update(status="campaign_error", error=str(exc), error_type=type(exc).__name__)
            recorded = {o["task_id"] for o in manifest["outcomes"]}
            manifest["unattempted_tasks"] = [t.task_id for t in selected_tasks(args, definition)
                if t.task_id not in recorded and not any_attempt(args.output_dir, t)]
            raise
        finally:
            manifest["finished_at"] = utc_now()
            checkpoint()
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        return manifest


def main(argv=None):
    args = arguments(argv)
    if args.prepare_baselines:
        print(json.dumps(design.prepare_baselines(args.baseline_manifest, args.source_baseline_root,
                                                 args.fork_eligibility)))
        return 0
    if args.serve and not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("live collection must run inside a Slurm allocation")
    schedule_audit = design.audit_schedule()
    definition = definition_for(args)
    inventory = preflight(args, definition)
    selected = selected_tasks(args, definition)
    print(json.dumps({"experiment_id": design.EXPERIMENT_ID, "stage": args.stage,
        "baseline_games": sum(t.stage == "baseline" for t in selected),
        "explorer_continuations": sum(t.stage == "explorer" for t in selected),
        "generated_llm_calls": sum(14 if t.stage == "baseline" else 14-t.fork_round for t in selected),
        "active_games": 20, "max_num_seqs": 10, "output_dir": str(args.output_dir),
        "candidate_schedule_audit": schedule_audit,
        "fork_eligibility": args.fork_eligibility,
        "excluded_continuations": inventory.selection["excluded_count"],
        "selection_sha256": inventory.selection["sha256"],
        "contract_sha256": design.CONTRACT_SHA256, "definition_sha256": design.fingerprint(definition)}), flush=True)
    if not args.serve:
        if args.preflight and os.environ.get("SLURM_JOB_ID"):
            print(json.dumps({"existing_selection": audit_existing_selection(args, inventory)}), flush=True)
        return 0
    committed_sources()
    existing = audit_existing_selection(args, inventory)
    print(json.dumps({"existing_selection": existing}), flush=True)
    if not existing["runnable"]:
        if (args.output_dir/"definition.json").exists():
            from scripts.analysis.analyze_gemma4_staggered_scripted_explorers_v1 import analyze
            analyze(args.output_dir, design.RESULTS_ROOT/args.campaign_tag)
        return 0 if not existing["attempted_incomplete"] and not existing["blocked_by_parent"] else 1
    args.job_deadline_unix = args.job_deadline_unix or scheduler_deadline(args.job_id)
    def execute():
        manifest = run_campaign(args, definition)
        from scripts.analysis.analyze_gemma4_staggered_scripted_explorers_v1 import analyze
        result = analyze(args.output_dir, design.RESULTS_ROOT/args.campaign_tag)
        print(json.dumps({"job_status": manifest["status"], "coverage": result["coverage"]}), flush=True)
        return 0 if manifest["status"] == "complete" else 1
    from consensus_dynamics.gemma_scripted_explorer_serving import serve
    return serve(args, execute)


if __name__ == "__main__":
    raise SystemExit(main())
