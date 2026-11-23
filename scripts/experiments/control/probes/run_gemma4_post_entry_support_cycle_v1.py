"""Prepare, preflight and execute the post-entry support-cycle campaign."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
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

from consensus_dynamics import gemma_post_entry_support_cycle as design
from consensus_dynamics import gemma_post_entry_support_cycle_engine as engine
from consensus_dynamics.core import ExperimentError
from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics.pseudocode_transport import check_vllm_server_health
from scripts.experiments.control.probes import run_gemma4_scripted_explorer_v1 as original
from scripts.experiments.control.probes import run_gemma4_scripted_support_withdrawal_v1 as previous
from scripts.experiments.robustness.run_gemma4_online_disclosed_mixture_v1 import scheduler_deadline

SOURCE_FILES = tuple(dict.fromkeys((*previous.SOURCE_FILES,
    "consensus_dynamics/gemma_post_entry_support_cycle.py",
    "consensus_dynamics/gemma_post_entry_support_cycle_engine.py",
    "scripts/experiments/control/probes/run_gemma4_post_entry_support_cycle_v1.py",
    "scripts/experiments/control/probes/submit_gemma4_post_entry_support_cycle_v1.py",
    "scripts/experiments/control/probes/gemma4_post_entry_support_cycle_v1.sbatch",
    "scripts/analysis/analyze_gemma4_post_entry_support_cycle_v1.py")))
utc_now, game_path, candidate_paths, any_attempt = previous.utc_now, previous.game_path, previous.candidate_paths, previous.any_attempt


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare-parents", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--serve", action="store_true")
    p.add_argument("--parent-manifest", type=Path, default=design.PARENT_MANIFEST)
    p.add_argument("--campaign-tag", default=design.DEFAULT_TAG)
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
    for value in (args.campaign_tag, args.job_id, args.attempt_tag):
        if value is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value):
            raise ValueError("invalid tag")
    if bool(args.recover_task) != bool(args.attempt_tag) or (args.resume and args.recover_task):
        raise ValueError("recover exact failed tasks with a fresh tag, separately from resume")
    if not 0 <= args.port < 65536 or not 1800 <= args.deadline_reserve_seconds < float("inf"):
        raise ValueError("invalid port or drain reserve")
    args.output_dir = (args.output_dir or design.RAW_ROOT / args.campaign_tag).resolve()
    return args


def definition_for(args):
    if design.file_sha256(args.parent_manifest) != design.EXPECTED_PARENT_MANIFEST_SHA256:
        raise ValueError("frozen spontaneous/single-mover parent manifest bytes changed")
    manifest = json.loads(args.parent_manifest.read_text())
    design.validate_manifest(manifest)
    checkpoint = original.definition_for(args)["checkpoint_metadata_sha256"]
    return {**design.descriptor(manifest), "campaign_tag": args.campaign_tag,
        "parent_manifest_sha256": design.file_sha256(args.parent_manifest),
        "checkpoint_metadata_sha256": checkpoint,
        "source_sha256": {name: design.file_sha256(REPOSITORY_ROOT / name) for name in SOURCE_FILES}}


def committed_sources():
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", "--", *SOURCE_FILES],
                             cwd=REPOSITORY_ROOT, capture_output=True)
    dirty = subprocess.check_output(["git", "diff", "HEAD", "--name-only", "--", *SOURCE_FILES],
                                    cwd=REPOSITORY_ROOT, text=True).strip()
    if tracked.returncode or dirty:
        raise ValueError("commit every executable dependency before live submission")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, text=True).strip()


class Inventory:
    def __init__(self, root, definition):
        self.root, self.definition = root, definition
        self.manifest = definition["parent_manifest"]
        self.parents = {p["parent_id"]: p for p in self.manifest["parents"]}
        path = Path(self.manifest["baseline_definition_path"])
        self.baseline_inventory = original.Inventory(path.parent, json.loads(path.read_text()))
        self.source_cache, self.valid_cache = {}, {}

    def baseline_source(self, parent_id):
        if parent_id not in self.source_cache:
            parent = self.parents[parent_id]
            found, errors = self.baseline_inventory.lookup(design.original_task(parent))
            if (not found or str(found[0].resolve()) != parent["source_path"] or
                design.file_sha256(found[0]) != parent["source_sha256"] or
                design.first_entry(found[1]) != parent["entry_round"]):
                raise ValueError(f"spontaneous baseline differs: {parent_id}: {errors}")
            self.source_cache[parent_id] = found
        return self.source_cache[parent_id]

    def source(self, task):
        return self.baseline_source(task.parent_id) if task.stage == "arrival" else self.lookup(task.dependency())[0]

    def readiness(self, task):
        source = self.source(task)
        if source is None:
            return False, "blocked_by_parent"
        return engine.eligibility(task, self.parents[task.parent_id], source[1])

    def lookup(self, task):
        if task.task_id in self.valid_cache:
            return self.valid_cache[task.task_id], []
        paths = [p for p in candidate_paths(self.root, task) if p.exists()]
        if not paths:
            return None, []
        source = self.source(task)
        if source is None:
            return None, [(None, "missing_valid_arrival_parent")]
        found, errors = [], []
        for path in paths:
            try:
                game = engine.validate_game(path, task, self.parents[task.parent_id], self.definition,
                                            source=source[1], source_path=source[0])
            except (ValueError, KeyError, TypeError, OSError, StopIteration) as exc:
                errors.append((path, str(exc)))
            else:
                found.append((path, game))
        if len(found) > 1:
            raise ValueError(f"duplicate valid completion: {task.task_id}")
        if found:
            self.valid_cache[task.task_id] = found[0]
        return (found[0] if found else None), errors


def selected_tasks(args, definition):
    schedule = design.tasks(definition["parent_manifest"])
    if not args.recover_task:
        return schedule
    selected = tuple(t for t in schedule if t.task_id in args.recover_task)
    if len(set(args.recover_task)) != len(args.recover_task) or len(selected) != len(args.recover_task):
        raise ValueError("duplicate or unknown recovery task")
    return selected


def preflight(args, definition):
    frozen = args.output_dir / "definition.json"
    if frozen.exists():
        if json.loads(frozen.read_text()) != definition:
            raise ValueError("campaign source/parent/checkpoint/contract changed")
        if not (args.resume or args.recover_task):
            raise ValueError("existing campaign requires resume or explicit recovery")
    elif args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("nonempty campaign root lacks a definition")
    inventory = Inventory(args.output_dir, definition)
    if args.recover_task:
        if not frozen.exists():
            raise ValueError("recovery requires an existing campaign")
        for task in selected_tasks(args, definition):
            if inventory.lookup(task)[0] or not any_attempt(args.output_dir, task):
                raise ValueError("recover only attempted tasks without a valid completion")
            target = game_path(args.output_dir, task, args.attempt_tag)
            if target.exists() or target.with_name("attempt.json").exists():
                raise ValueError("recovery tag/task already journaled")
            if not inventory.readiness(task)[0]:
                raise ValueError("recover the arrival parent first; checkpoint must be eligible")
    return inventory


def audit_existing(args, definition, inventory):
    design.validate_manifest(definition["parent_manifest"], verify_inputs=True)
    for parent_id in inventory.parents:
        inventory.baseline_source(parent_id)
    counts = dict(valid=0, runnable=0, attempted_incomplete=0, ineligible=0, blocked_by_parent=0)
    for task in selected_tasks(args, definition):
        if inventory.lookup(task)[0]:
            key = "valid"
        elif not args.recover_task and any_attempt(args.output_dir, task):
            key = "attempted_incomplete"
        else:
            ready, reason = inventory.readiness(task)
            key = "runnable" if ready else "blocked_by_parent" if reason == "blocked_by_parent" else "ineligible"
        counts[key] += 1
    return counts


def run_campaign(args, definition):
    if definition_for(args) != definition:
        raise ValueError("source or checkpoint changed during server startup")
    code_commit = committed_sources()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = args.output_dir / "definition.json"
        if not frozen.exists():
            if any(p.name != ".lock" for p in args.output_dir.iterdir()):
                raise ValueError("campaign root changed since preflight")
            design.atomic_json(frozen, definition)
            args.resume = True
        inventory = preflight(args, definition)
        schedule = selected_tasks(args, definition)
        job_path = args.output_dir / "jobs" / f"{args.job_id}.json"
        if job_path.exists():
            raise ValueError("job manifest already exists")
        manifest = dict(experiment_id=design.EXPERIMENT_ID, job_id=args.job_id,
            code_commit=code_commit, definition_sha256=design.fingerprint(definition), node=socket.gethostname(),
            status="running", started_at=utc_now(), attempt_tag=args.attempt_tag, outcomes=[],
            failed_tasks=[], unattempted_tasks=[], blocked_by_parent=[], ineligible_tasks=[], active_tasks=[])
        stop_admitting, abort_active = threading.Event(), threading.Event()
        previous_handlers = {}
        def stop(signum, frame):
            stop_admitting.set()
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
            previous_handlers[sig] = signal.signal(sig, stop)
        def checkpoint():
            design.atomic_json(job_path, manifest)
        def execute(task, path):
            source_path, source = inventory.source(task)
            parent = inventory.parents[task.parent_id]
            return engine.play(task, path, definition, parent=parent, source=source, source_path=source_path,
                client=engine.client_for(task, parent, args.base_url), job_id=args.job_id, code_commit=code_commit,
                attempt_tag=args.attempt_tag, should_abort=abort_active.is_set)
        longest = 0.
        checkpoint()
        try:
            with ThreadPoolExecutor(max_workers=20) as pool:
                for stage in ("arrival", "withdrawal"):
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
                                ready, reason = inventory.readiness(task)
                            except Exception:
                                stop_admitting.set()
                                abort_active.set()
                                raise
                            outcome = {"task_id": task.task_id, "stage": stage}
                            if found:
                                outcome.update(status="already_complete", path=str(found[0]))
                            elif not args.recover_task and any_attempt(args.output_dir, task):
                                outcome.update(status="previously_failed_or_interrupted", errors=[str(e) for _, e in errors])
                                manifest["failed_tasks"].append(task.task_id)
                            elif not ready:
                                outcome.update(status="blocked_by_parent" if reason == "blocked_by_parent" else "ineligible", reason=reason)
                                manifest["blocked_by_parent" if reason == "blocked_by_parent" else "ineligible_tasks"].append(task.task_id)
                            elif stop_admitting.is_set() or (args.job_deadline_unix and args.job_deadline_unix-time.time() <= max(args.deadline_reserve_seconds, 1.5*longest)):
                                stop_admitting.set()
                                outcome["status"] = "unattempted"
                                manifest["unattempted_tasks"].append(task.task_id)
                            else:
                                path = game_path(args.output_dir, task, args.attempt_tag)
                                outcome.update(status="in_progress", path=str(path), started_at=utc_now(), task=asdict(task))
                                design.atomic_json(path.with_name("attempt.json"), outcome)
                                active[pool.submit(execute, task, path)] = (task, path, outcome, time.monotonic())
                                print(f"start {task.task_id}", flush=True)
                                continue
                            manifest["outcomes"].append(outcome)
                        manifest["active_tasks"] = [v[0].task_id for v in active.values()]
                        checkpoint()
                        if not active:
                            continue
                        finished, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
                        for future in finished:
                            task, path, outcome, started = active.pop(future)
                            try:
                                future.result()
                                if inventory.lookup(task)[0] is None:
                                    raise ValueError("saved completion failed validation")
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
                            longest = max(longest, time.monotonic()-started)
                            outcome.update(elapsed_seconds=time.monotonic()-started, finished_at=utc_now())
                            design.atomic_json(path.with_name("attempt.json"), outcome)
                            manifest["outcomes"].append(outcome)
                            print(f"{outcome['status']} {task.task_id}", flush=True)
                            checkpoint()
            if manifest["status"] == "running":
                manifest["status"] = "incomplete" if any(manifest[k] for k in ("failed_tasks", "unattempted_tasks", "blocked_by_parent")) else "complete"
        except BaseException as exc:
            stop_admitting.set()
            abort_active.set()
            manifest.update(status="campaign_error", error=str(exc), error_type=type(exc).__name__)
            recorded = {row["task_id"] for row in manifest["outcomes"]}
            manifest["unattempted_tasks"] = [t.task_id for t in schedule
                if t.task_id not in recorded and not any_attempt(args.output_dir, t)]
            raise
        finally:
            manifest["finished_at"] = utc_now()
            checkpoint()
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
        return manifest


def main(argv=None):
    args = arguments(argv)
    if args.prepare_parents:
        print(json.dumps(design.prepare_parents(args.parent_manifest)), flush=True)
        return 0
    if args.serve and not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("live games require Slurm")
    definition = definition_for(args)
    inventory = preflight(args, definition)
    print(json.dumps({**definition["schedule_audit"], "output_dir": str(args.output_dir),
        "selected_tasks": len(selected_tasks(args, definition)), "contract_sha256": design.CONTRACT_SHA256,
        "definition_sha256": design.fingerprint(definition)}), flush=True)
    if not args.serve:
        if os.environ.get("SLURM_JOB_ID"):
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
        from scripts.analysis.analyze_gemma4_post_entry_support_cycle_v1 import analyze
        report = analyze(args.output_dir, design.RESULTS_ROOT / args.campaign_tag / f"analysis-{args.job_id}")
        print(json.dumps({"job_status": manifest["status"], "coverage": report["coverage"]}), flush=True)
        return 0 if manifest["status"] == "complete" else 1
    from consensus_dynamics.gemma_scripted_explorer_serving import serve
    return serve(args, execute)


if __name__ == "__main__":
    raise SystemExit(main())
