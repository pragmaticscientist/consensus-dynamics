"""Sequential registered clue slices using one shared, unchanged Gemma server."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from scripts.experiments.pipelines import run_pnas_individual_v7_local as local

CONDITIONS = ("v7_same_model", "v7_coord", "v7_coord_plus")
SCHEMA = "pnas_v7_gemma_clue_retry_batch_v1"


def build_batch(options):
    if (options.family != "clues" or options.model != "gemma4-31b" or options.condition is not None
            or options.task_cells is not None or (options.shard_index, options.shard_count) != (0, 1)):
        raise ValueError("a clue batch requires one unsharded unconditioned Gemma clue dispatch")
    path = options.clue_batch_file.resolve()
    batch = json.loads(path.read_text())
    if batch.get("schema") != SCHEMA or batch.get("campaign_tag") != options.campaign_tag:
        raise ValueError("clue batch identity differs")
    for name, expected in batch.get("input_sha256", {}).items():
        if local.sha256_file(Path(name)) != expected:
            raise ValueError("clue batch source input changed: " + name)
    slices = batch.get("slices", [])
    conditions = [row.get("condition") for row in slices]
    if not conditions or conditions != [c for c in CONDITIONS if c in conditions]:
        raise ValueError("clue slices must be unique registered conditions in canonical order")
    prepared = []
    for row in slices:
        child = argparse.Namespace(**vars(options))
        child.clue_batch_file = None
        child.condition = row["condition"]
        child.task_cells = row["cells"]
        child.output_root = options.output_root / child.condition
        definition, tasks, output, revision = local.build_plan(child)
        prepared.append((child, definition, tasks, output, revision))
    definition = dict(schema=SCHEMA, campaign_tag=options.campaign_tag,
        selection_file=str(path), selection_file_sha256=local.sha256_file(path),
        batch_runner_sha256=local.sha256_file(Path(__file__)),
        slices=[dict(condition=child.condition, definition_sha256=d["definition_sha256"],
            output_root=str(output), task_ids=[t.task_id for t in tasks])
            for child, d, tasks, output, _ in prepared])
    definition["definition_sha256"] = local.sha256_json(definition)
    return definition, prepared


def slice_argv(options, child):
    argv = ["--family", "clues", "--model", "gemma4-31b", "--condition", child.condition,
        "--campaign-tag", options.campaign_tag, "--output-root", str(child.output_root),
        "--base-url", options.base_url, "--checkpoint", str(options.model_path),
        "--job-id", options.job_id, "--task-cells", child.task_cells,
        "--deadline-reserve-seconds", str(options.deadline_reserve_seconds), "--run"]
    if options.job_deadline_unix is not None:
        argv += ["--job-deadline-unix", str(options.job_deadline_unix)]
    return argv


def run_batch(options):
    definition, prepared = build_batch(options)
    print(json.dumps(dict(mode="preflight" if options.preflight else "live", schema=SCHEMA,
        selected_task_count=sum(len(tasks) for _, _, tasks, _, _ in prepared),
        slices=definition["slices"], definition_sha256=definition["definition_sha256"],
        write_free=options.preflight, shared_model_server=True), indent=2), flush=True)
    if options.preflight:
        return 0
    if not os.environ.get("SLURM_JOB_ID") or options.job_id != os.environ["SLURM_JOB_ID"]:
        raise ValueError("live clue batches require their allocated Slurm job")
    output = options.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    local._definition_on_disk(output / "batch-definition.json", definition)
    path = output / "jobs" / f"{options.job_id}.json"
    task_ids = [task.task_id for _, _, tasks, _, _ in prepared for task in tasks]
    manifest = dict(schema_version=SCHEMA, family="clues", model_key="gemma4-31b",
        campaign_tag=options.campaign_tag, job_id=options.job_id,
        definition_sha256=definition["definition_sha256"], status="running",
        started_at=local.shared_runner().utc_now(), task_ids=task_ids, outcomes=[], unattempted_cells=[])
    local.atomic_json(path, manifest, exclusive=True)
    fatal, incomplete = False, False
    try:
        for child, _, _, child_output, _ in prepared:
            status = local.main(slice_argv(options, child))
            child_manifest_path = child_output / "jobs" / f"{options.job_id}.json"
            child_manifest = json.loads(child_manifest_path.read_text())
            manifest["outcomes"].extend(child_manifest["outcomes"])
            manifest.setdefault("slice_manifests", []).append(str(child_manifest_path))
            incomplete |= status != 0
            fatal = bool(child_manifest.get("fatal_error")) or child_manifest.get("status") == "campaign_error"
            local.atomic_json(path, manifest)
            if fatal:
                break
    except BaseException as exc:
        fatal = incomplete = True
        manifest.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        observed = {row["task_id"] for row in manifest["outcomes"]}
        manifest["unattempted_cells"] = [task_id for task_id in task_ids if task_id not in observed]
        incomplete |= bool(manifest["unattempted_cells"]) or any(
            row.get("status") not in ("complete", "already_complete") for row in manifest["outcomes"])
        manifest.update(status="incomplete" if incomplete else "complete", fatal_error=fatal,
            finished_at=local.shared_runner().utc_now())
        local.atomic_json(path, manifest)
    return 1 if incomplete else 0
