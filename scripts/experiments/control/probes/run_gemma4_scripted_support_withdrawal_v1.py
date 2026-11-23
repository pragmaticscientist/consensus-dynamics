"""Preflight and run the unified 2,228-continuation support-withdrawal campaign."""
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

from consensus_dynamics import gemma_scripted_support_withdrawal as design
from consensus_dynamics import gemma_scripted_support_withdrawal_engine as engine
from consensus_dynamics.core import ExperimentError
from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics.pseudocode_transport import check_vllm_server_health
from scripts.experiments.control.probes import run_gemma4_scripted_explorer_v1 as original
from scripts.experiments.control.probes.run_gemma4_two_scripted_explorers_v1 import SOURCE_FILES as TWO_SOURCES
from scripts.experiments.control.probes.run_gemma4_staggered_scripted_explorers_v1 import SOURCE_FILES as STAGGERED_SOURCES
from scripts.experiments.robustness.run_gemma4_online_disclosed_mixture_v1 import scheduler_deadline

SOURCE_FILES = tuple(dict.fromkeys((*TWO_SOURCES, *STAGGERED_SOURCES,
    "consensus_dynamics/gemma_scripted_support_withdrawal.py",
    "consensus_dynamics/gemma_scripted_support_withdrawal_engine.py",
    "scripts/experiments/control/probes/run_gemma4_scripted_support_withdrawal_v1.py",
    "scripts/experiments/control/probes/submit_gemma4_scripted_support_withdrawal_v1.py",
    "scripts/experiments/control/probes/gemma4_scripted_support_withdrawal_v1.sbatch",
    "scripts/analysis/analyze_gemma4_scripted_support_withdrawal_v1.py")))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--serve", action="store_true")
    mode.add_argument("--prepare-parents", action="store_true")
    parser.add_argument("--comparison-dir", type=Path, default=design.COMPARISON_ROOT)
    parser.add_argument("--parent-manifest", type=Path, default=design.PARENT_MANIFEST)
    parser.add_argument("--campaign-tag", default=design.DEFAULT_TAG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-path", type=Path, default=Path.home() / "models/gemma-4-31B-it")
    parser.add_argument("--inference-env", type=Path, default=Path.home() / "vll-serving/.venv")
    parser.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "manual"))
    parser.add_argument("--job-deadline-unix", type=float)
    parser.add_argument("--deadline-reserve-seconds", type=float, default=1800.)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--recover-task", action="append", default=[])
    parser.add_argument("--attempt-tag")
    args = parser.parse_args(argv)
    for value in (args.campaign_tag, args.job_id, args.attempt_tag):
        if value is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value):
            raise ValueError("invalid campaign/job/attempt tag")
    if bool(args.recover_task) != bool(args.attempt_tag) or (args.recover_task and args.resume):
        raise ValueError("recovery requires exact tasks and a fresh tag, separately from resume")
    if not 0 <= args.port < 65536 or not 1800 <= args.deadline_reserve_seconds < float("inf"):
        raise ValueError("invalid port or deadline reserve")
    if args.job_deadline_unix is not None and not 0 < args.job_deadline_unix < float("inf"):
        raise ValueError("invalid job deadline")
    args.output_dir = (args.output_dir or design.RAW_ROOT/args.campaign_tag).resolve()
    return args


def definition_for(args):
    manifest = json.loads(args.parent_manifest.read_text())
    design.validate_manifest(manifest)
    # Reuse the established registry/checkpoint guard, without its scientific identity.
    checkpoint = original.definition_for(args)["checkpoint_metadata_sha256"]
    return {**design.descriptor(manifest), "campaign_tag": args.campaign_tag,
        "parent_manifest_sha256": design.file_sha256(args.parent_manifest),
        "checkpoint_metadata_sha256": checkpoint,
        "source_sha256": {name: design.file_sha256(REPOSITORY_ROOT/name) for name in SOURCE_FILES}}


def game_path(root, task, attempt_tag=None):
    return (root if attempt_tag is None else root/"recoveries"/attempt_tag)/"games"/task.task_id/"game.json"


def candidate_paths(root, task):
    recoveries = set(root.glob(f"recoveries/*/games/{task.task_id}/game.json"))
    recoveries.update(p.with_name("game.json") for p in root.glob(f"recoveries/*/games/{task.task_id}/attempt.json"))
    return [game_path(root, task), *sorted(recoveries)]


def any_attempt(root, task):
    return any(path.exists() or path.with_name("attempt.json").exists() for path in candidate_paths(root, task))


class Inventory:
    def __init__(self, root, definition):
        self.root, self.definition = root, definition
        self.parents = {p["entry_id"]: p for p in definition["parent_manifest"]["parents"]}
        self.source_cache, self.valid_cache, self.upstream = {}, {}, {}
        for family, item in definition["parent_manifest"]["sources"].items():
            path = Path(item["definition_path"])
            if design.file_sha256(path) != item["sha256"]:
                raise ValueError("upstream definition bytes changed")
            source_definition = json.loads(path.read_text())
            module = design.source_readers()[family]
            expected = module.design.descriptor() if family == "one" else module.design.descriptor(source_definition["baseline_manifest"].get("fork_selection"))
            if any(source_definition.get(k) != v for k, v in expected.items()):
                raise ValueError("upstream contract/serving identity changed")
            self.upstream[family] = module.Inventory(Path(item["root"]), source_definition)

    def source(self, entry_id):
        if entry_id not in self.source_cache:
            parent = self.parents[entry_id]
            path = Path(parent["source_path"])
            if design.file_sha256(path) != parent["source_sha256"]:
                raise ValueError("source arrival artifact changed")
            found, errors = self.upstream[parent["source_family"]].lookup(design.original_task(parent))
            if not found or found[0] != path:
                raise ValueError(f"source arrival artifact failed existing validation: {errors}")
            if design.file_sha256(path) != parent["source_sha256"]:
                raise ValueError("source arrival artifact changed during validation")
            design.validate_entry(parent, found[1])
            self.source_cache[entry_id] = found
        return self.source_cache[entry_id]

    def lookup(self, task):
        if task.task_id in self.valid_cache:
            return self.valid_cache[task.task_id], []
        paths = [p for p in candidate_paths(self.root, task) if p.exists()]
        if not paths:
            return None, []
        source = self.source(task.parent_id)[1]
        dependency = self.lookup(task.dependency())[0] if task.dependency() else None
        if task.dependency() and dependency is None:
            return None, [(None, "missing_valid_shared_response_parent")]
        found, errors = [], []
        for path in paths:
            try:
                game = engine.validate_game(path, task, self.definition, source=source, dependency=dependency)
            except (ValueError, KeyError, TypeError, OSError, StopIteration) as exc:
                errors.append((path, str(exc)))
            else:
                found.append((path, game))
        if len(found) > 1:
            raise ValueError(f"duplicate valid completions: {task.task_id}")
        if found:
            self.valid_cache[task.task_id] = found[0]
        return (found[0] if found else None), errors


def selected_tasks(args, definition):
    schedule = design.tasks(definition["parent_manifest"])
    if not args.recover_task:
        return schedule
    if len(set(args.recover_task)) != len(args.recover_task):
        raise ValueError("duplicate recovery task")
    selected = tuple(t for t in schedule if t.task_id in args.recover_task)
    if len(selected) != len(args.recover_task):
        raise ValueError("recovery task is outside the frozen schedule")
    return selected


def preflight(args, definition):
    path = args.output_dir/"definition.json"
    if path.exists():
        if json.loads(path.read_text()) != definition:
            raise ValueError("campaign source, checkpoint, manifest, or contract changed")
        if not args.resume and not args.recover_task:
            raise ValueError("existing campaign requires resume or explicit recovery")
    elif args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("nonempty campaign root lacks a definition")
    inventory = Inventory(args.output_dir, definition)
    if args.recover_task:
        if not path.exists():
            raise ValueError("recovery requires an existing campaign")
        for task in selected_tasks(args, definition):
            found, _ = inventory.lookup(task)
            target = game_path(args.output_dir, task, args.attempt_tag)
            if found or not any_attempt(args.output_dir, task):
                raise ValueError("recovery requires a previously attempted task without valid completion")
            if target.exists() or target.with_name("attempt.json").exists():
                raise ValueError("recovery tag/task already journaled")
            if task.dependency() and inventory.lookup(task.dependency())[0] is None:
                raise ValueError("recover the shared-response parent first")
    return inventory


def committed_sources():
    result = subprocess.run(["git", "ls-files", "--error-unmatch", "--", *SOURCE_FILES],
        cwd=REPOSITORY_ROOT, capture_output=True, text=True)
    changed = subprocess.check_output(["git", "diff", "HEAD", "--name-only", "--", *SOURCE_FILES],
        cwd=REPOSITORY_ROOT, text=True).strip()
    if result.returncode or changed:
        raise ValueError("commit all withdrawal executable dependencies before live submission")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, text=True).strip()


def audit_existing(args, definition, inventory):
    schedule = selected_tasks(args, definition)
    for entry_id in {t.parent_id for t in schedule}:
        inventory.source(entry_id)
    counts = {"validated_source_histories": len({t.parent_id for t in schedule}),
              "valid": 0, "attempted_incomplete": 0, "runnable": 0, "dependent_continuations": 0,
              "blocked_by_parent": 0}
    for task in schedule:
        if inventory.lookup(task)[0]:
            counts["valid"] += 1
        elif not args.recover_task and any_attempt(args.output_dir, task):
            counts["attempted_incomplete"] += 1
        elif task.dependency() and inventory.lookup(task.dependency())[0] is None and any_attempt(args.output_dir, task.dependency()):
            counts["blocked_by_parent"] += 1
        else:
            counts["runnable"] += 1
            counts["dependent_continuations"] += task.dependency() is not None
    return counts


def run_campaign(args, definition):
    if definition_for(args) != definition:
        raise ValueError("campaign sources changed during model startup")
    code_commit = committed_sources()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = args.output_dir/"definition.json"
        if not frozen.exists():
            if any(p.name != ".lock" for p in args.output_dir.iterdir()):
                raise ValueError("campaign root changed after preflight")
            design.atomic_json(frozen, definition)
            args.resume = True
        inventory = preflight(args, definition)
        audit_existing(args, definition, inventory)
        schedule = selected_tasks(args, definition)
        manifest_path = args.output_dir/"jobs"/f"{args.job_id}.json"
        if manifest_path.exists():
            raise ValueError("job already has an execution manifest")
        manifest = {"experiment_id": design.EXPERIMENT_ID, "job_id": args.job_id,
            "code_commit": code_commit, "node": socket.gethostname(), "started_at": utc_now(),
            "status": "running", "attempt_tag": args.attempt_tag, "selection_task_count": len(schedule),
            "definition_sha256": design.fingerprint(definition), "outcomes": [], "active_tasks": [],
            "failed_tasks": [], "unattempted_tasks": [], "blocked_by_parent": []}
        stop_admitting, abort_active = threading.Event(), threading.Event()
        handlers = {}
        def stop(signum, frame):
            stop_admitting.set()
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
            handlers[sig] = signal.signal(sig, stop)
        def checkpoint():
            design.atomic_json(manifest_path, manifest)
        def execute(task, path):
            return engine.play(task, path, definition, source=inventory.source(task.parent_id)[1],
                dependency=inventory.lookup(task.dependency())[0] if task.dependency() else None,
                client=engine.client_for(task, definition, args.base_url), job_id=args.job_id,
                code_commit=code_commit, attempt_tag=args.attempt_tag, should_abort=abort_active.is_set)
        longest = 0.
        checkpoint()
        try:
            with ThreadPoolExecutor(max_workers=20) as pool:
                for dependent in (False, True):
                    queue = iter(t for t in schedule if bool(t.dependency()) == dependent)
                    active, exhausted = {}, False
                    while active or not exhausted:
                        while len(active) < 20 and not exhausted:
                            try:
                                task = next(queue)
                            except StopIteration:
                                exhausted = True
                                break
                            found, errors = inventory.lookup(task)
                            outcome = {"task_id": task.task_id}
                            if found:
                                outcome.update(status="already_complete", path=str(found[0]))
                            elif not args.recover_task and any_attempt(args.output_dir, task):
                                outcome.update(status="previously_failed_or_interrupted", errors=[str(e) for _, e in errors])
                                manifest["failed_tasks"].append(task.task_id)
                            elif stop_admitting.is_set() or (args.job_deadline_unix and args.job_deadline_unix-time.time() <=
                                    max(args.deadline_reserve_seconds, 1.5*longest)):
                                stop_admitting.set()
                                outcome["status"] = "unattempted"
                                manifest["unattempted_tasks"].append(task.task_id)
                            elif task.dependency() and inventory.lookup(task.dependency())[0] is None:
                                outcome["status"] = "blocked_by_parent"
                                manifest["blocked_by_parent"].append(task.task_id)
                            else:
                                path = game_path(args.output_dir, task, args.attempt_tag)
                                outcome.update(status="in_progress", path=str(path), started_at=utc_now(),
                                               task=asdict(task), job_id=args.job_id)
                                design.atomic_json(path.with_name("attempt.json"), outcome)
                                print(f"start {task.task_id}", flush=True)
                                active[pool.submit(execute, task, path)] = (task, path, outcome, time.monotonic())
                                continue
                            manifest["outcomes"].append(outcome)
                        manifest["active_tasks"] = [item[0].task_id for item in active.values()]
                        checkpoint()
                        if not active:
                            continue
                        finished, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
                        for future in finished:
                            task, path, outcome, started = active.pop(future)
                            try:
                                future.result()
                                if inventory.lookup(task)[0] is None:
                                    raise ValueError("completed game failed saved-artifact validation")
                            except engine.CampaignHalted as exc:
                                outcome.update(status="interrupted", error=str(exc))
                                manifest["failed_tasks"].append(task.task_id)
                            except ExperimentError as exc:
                                healthy, detail = check_vllm_server_health(args.base_url)
                                outcome.update(status="failed", error=str(exc), server_healthy=healthy, health_detail=detail)
                                if hasattr(exc, "evidence"):
                                    outcome["failure_evidence"] = exc.evidence
                                manifest["failed_tasks"].append(task.task_id)
                                if not healthy:
                                    manifest["status"] = "server_outage"
                                    stop_admitting.set(); abort_active.set()
                            except Exception as exc:
                                outcome.update(status="failed", error=str(exc), error_type=type(exc).__name__)
                                manifest["failed_tasks"].append(task.task_id)
                                manifest["status"] = "campaign_error"
                                stop_admitting.set(); abort_active.set()
                            else:
                                outcome["status"] = "complete"
                            elapsed = time.monotonic()-started
                            longest = max(longest, elapsed)
                            outcome.update(elapsed_seconds=elapsed, finished_at=utc_now())
                            design.atomic_json(path.with_name("attempt.json"), outcome)
                            manifest["outcomes"].append(outcome)
                            manifest["active_tasks"] = [item[0].task_id for item in active.values()]
                            print(f"{outcome['status']} {task.task_id}", flush=True)
                            checkpoint()
            if manifest["status"] == "running":
                manifest["status"] = "incomplete" if any(manifest[k] for k in
                    ("failed_tasks", "unattempted_tasks", "blocked_by_parent")) else "complete"
        except BaseException as exc:
            stop_admitting.set(); abort_active.set()
            manifest.update(status="campaign_error", error=str(exc), error_type=type(exc).__name__)
            recorded = {o["task_id"] for o in manifest["outcomes"]}
            manifest["unattempted_tasks"] = [t.task_id for t in schedule
                if t.task_id not in recorded and not any_attempt(args.output_dir, t)]
            raise
        finally:
            manifest["finished_at"] = utc_now()
            checkpoint()
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
        return manifest


def main(argv=None):
    args = arguments(argv)
    if args.prepare_parents:
        print(json.dumps(design.prepare_parents(args.comparison_dir, args.parent_manifest)), flush=True)
        return 0
    if args.serve and not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("live games must run in Slurm")
    definition = definition_for(args)
    inventory = preflight(args, definition)
    selected = selected_tasks(args, definition)
    print(json.dumps({**definition["schedule_audit"], "selected_continuations": len(selected),
        "selected_generated_llm_calls": sum(design.generated_calls(t, inventory.parents[t.parent_id]) for t in selected),
        "active_games": 20, "max_num_seqs": 10, "output_dir": str(args.output_dir),
        "contract_sha256": design.CONTRACT_SHA256, "definition_sha256": design.fingerprint(definition)}), flush=True)
    if not args.serve:
        if args.preflight and os.environ.get("SLURM_JOB_ID"):
            print(json.dumps({"existing_selection": audit_existing(args, definition, inventory)}), flush=True)
        return 0
    committed_sources()
    counts = audit_existing(args, definition, inventory)
    print(json.dumps({"existing_selection": counts}), flush=True)
    if not counts["runnable"]:
        return 1 if counts["attempted_incomplete"] or counts["blocked_by_parent"] else 0
    args.job_deadline_unix = args.job_deadline_unix or scheduler_deadline(args.job_id)
    def execute():
        manifest = run_campaign(args, definition)
        from scripts.analysis.analyze_gemma4_scripted_support_withdrawal_v1 import analyze
        report = analyze(args.output_dir, design.RESULTS_ROOT/args.campaign_tag/f"analysis-{args.job_id}")
        print(json.dumps({"job_status": manifest["status"], "coverage": report["coverage"]}), flush=True)
        return 0 if manifest["status"] == "complete" else 1
    from consensus_dynamics.gemma_scripted_explorer_serving import serve
    return serve(args, execute)


if __name__ == "__main__":
    raise SystemExit(main())
