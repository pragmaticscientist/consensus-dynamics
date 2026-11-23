"""Per-round, two-decision Gemma support-withdrawal sweep."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import os
from pathlib import Path

from . import gemma_scripted_support_withdrawal as entry_design

EXPERIMENT_ID = "gemma4_scripted_support_withdrawal_sweep_v1"
PROTOCOL_ID = "relative_feedback_stay_switch_individual_objective_v2_scripted_support_withdrawal_sweep_v1"
DEFAULT_TAG = "scripted-support-withdrawal-sweep-v1-h100-r1"
MODEL_KEY, MODEL_REVISION = entry_design.MODEL_KEY, entry_design.MODEL_REVISION
SUPPORTS, SEEDS = entry_design.SUPPORTS, entry_design.SEEDS
RAW_ROOT = entry_design.baseline.REPOSITORY_ROOT / "vllm-results" / EXPERIMENT_ID
RESULTS_ROOT = entry_design.baseline.REPOSITORY_ROOT / "results" / EXPERIMENT_ID
ENTRY_PARENT_MANIFEST = entry_design.PARENT_MANIFEST
CHECKPOINT_MANIFEST = RESULTS_ROOT / "checkpoints-v2.json"
FAMILIES = ("two", "staggered")
ARMS = ("withdraw_one", "withdraw_both", "withdraw_consecutive")
EXPECTED_CHECKPOINTS = {"two": 2023, "staggered": 2173}
EXPECTED_TOTAL_CHECKPOINTS = 4196
EXPECTED_TOTAL_TASKS = EXPECTED_TOTAL_CHECKPOINTS * 3
EXPECTED_RESPONSE_POSITIONS = EXPECTED_TOTAL_CHECKPOINTS * 5
EXPECTED_REUSED_ENTRY_TASKS = 2173
EXPECTED_NEW_TASKS = 10415
EXPECTED_NEW_REQUESTS = 17358

file_sha256 = entry_design.file_sha256
fingerprint = entry_design.fingerprint
atomic_json = entry_design.atomic_json
instructions, prompt = entry_design.instructions, entry_design.prompt
serving_config, serving_metadata = entry_design.serving_config, entry_design.serving_metadata


@dataclass(frozen=True)
class Task:
    checkpoint_id: str
    arm: str

    @property
    def task_id(self) -> str:
        return f"{self.checkpoint_id}/{self.arm}"

    def dependency(self):
        return Task(self.checkpoint_id, "withdraw_one") if self.arm == "withdraw_consecutive" else None


def contract():
    return {
        "experiment_id": EXPERIMENT_ID,
        "protocol": PROTOCOL_ID,
        "canonical_prompt_contract_sha256": entry_design.baseline.CONTRACT_SHA256,
        "instructions": instructions(),
        "rules": {
            "objective": "individual",
            "population_size": 10,
            "rounds": "assigned R0; canonical decisions R1--R14; each fork saves exactly two Gemma decisions",
            "source": "fixed correct",
            "source_families": list(FAMILIES),
            "checkpoint": "each post-action Rr through R12 where Gemma remains in the strict correct minority with both scripted companions in that minority",
            "arrival_visibility": "simultaneous companions: fork_round < r; staggered companions: fork_round + 2 <= r",
            "preservation": "all source history through R(r-1) and the focal Gemma action/native reasoning at Rr are preserved",
            "withdraw_one": "first original companion switches to the majority in the same synchronous update Rr as the preserved focal action",
            "withdraw_both": "both original companions switch to the majority in synchronous update Rr",
            "withdraw_consecutive": "first companion switches at Rr; second switches at R(r+1), regardless of Gemma response",
            "ordering": "original companion arrival order, with agent index breaking simultaneous-arrival ties",
            "remaining_companions": "any companion not yet withdrawn stays correct; after withdrawal it follows the majority of the other nine",
            "shared_response": "consecutive withdrawal inherits the exact focal R(r+1) action and native reasoning from withdraw_one",
            "control": "reuse the saved source continuation through R(r+2)",
            "response_repetitions": 1,
            "followup_decisions": 2,
            "early_stopping": False,
        },
    }


CONTRACT_SHA256 = fingerprint(contract())
EXPECTED_CONTRACT_SHA256 = "c921271a3fa4339ae3edd2a232e0729054c29e8871ad3e93f785a2fb3b8fa151"
if CONTRACT_SHA256 != EXPECTED_CONTRACT_SHA256:
    raise ValueError("per-round support-withdrawal scientific contract changed")


def source_readers():
    return entry_design.source_readers()


def original_task(parent):
    return entry_design.baseline.Task(**parent["source_task"])


def tasks(manifest):
    result = [Task(p["checkpoint_id"], arm) for p in manifest["checkpoints"] for arm in ARMS]
    return tuple(sorted(result, key=lambda t: hashlib.sha256(
        f"{EXPERIMENT_ID}:{t.task_id}".encode()).digest()))


def checkpoint_for(task, definition):
    return next(p for p in definition["checkpoint_manifest"]["checkpoints"]
                if p["checkpoint_id"] == task.checkpoint_id)


def entry_parent(checkpoint):
    return checkpoint["entry_parent"]


def audit(manifest):
    checkpoints = manifest["checkpoints"]
    counts = dict(Counter(p["source_family"] for p in checkpoints))
    if counts != EXPECTED_CHECKPOINTS or len(checkpoints) != EXPECTED_TOTAL_CHECKPOINTS:
        diagnostic = manifest.get("preparation_diagnostics", {})
        raise ValueError(f"per-round checkpoint cohort differs from the registered 2023/2173 selection: "
            f"{counts}, total={len(checkpoints)}, rejected={diagnostic.get('rejections', {})}")
    schedule = tasks(manifest)
    if (len(schedule) != EXPECTED_TOTAL_TASKS or len({t.task_id for t in schedule}) != EXPECTED_TOTAL_TASKS
            or any(t.arm not in ARMS for t in schedule)):
        raise ValueError("per-round withdrawal schedule differs from the registered task count")
    return {
        "checkpoints": len(checkpoints),
        "checkpoints_by_family": counts,
        "withdrawal_tasks": len(schedule),
        "maximum_unique_response_positions": EXPECTED_RESPONSE_POSITIONS,
        "followup_decisions_per_checkpoint": 2,
        "original_source_games": len({p["source_task_id"] for p in checkpoints}),
        "shared_seed_blocks": len({p["seed"] for p in checkpoints}),
    }


def validate_checkpoint(parent, game):
    task = original_task(parent)
    r = parent["checkpoint_round"]
    if game.get("task") != parent["source_task"] or game.get("task_id") != parent["source_task_id"]:
        raise ValueError("wrong saved arrival trajectory")
    if not 1 <= r <= 12 or r >= len(game.get("rounds", [])):
        raise ValueError("checkpoint round is outside the two-decision follow-up window")
    if parent["source_family"] == "two" and r <= task.fork_round:
        raise ValueError("visibility_simultaneous")
    if parent["source_family"] == "staggered" and r < task.fork_round + 2:
        raise ValueError("visibility_staggered")
    a, correct = game["config"]["focal_agent"], game["correct_bit"]
    companions = parent["companions"]
    before, after = game["rounds"][r - 1], game["rounds"][r]
    if (before["correct_support"] >= 5 or after["votes"][a] != correct
            or after["correct_support"] >= 5):
        raise ValueError("focal_or_strict_minority")
    if any(before["votes"][c] != correct or after["votes"][c] != correct for c in companions):
        raise ValueError("companions_not_present_before_after")
    if fingerprint(game["rounds"][:r]) != parent["population_prefix_sha256"]:
        raise ValueError("saved population prefix differs")
    if fingerprint(entry_design.history_for_agent(game["rounds"][:r + 1], a)) != parent["focal_history_sha256"]:
        raise ValueError("saved focal observation/action history differs")


def prepare_checkpoints(entry_manifest_path, output):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("prepare and validate saved checkpoints on a CPU Slurm allocation")
    entry_manifest_path = entry_manifest_path.resolve()
    entry_manifest = json.loads(entry_manifest_path.read_text())
    entry_design.validate_manifest(entry_manifest)
    entry_definition_path = entry_design.RAW_ROOT / entry_design.DEFAULT_TAG / "definition.json"
    if not entry_definition_path.is_file():
        raise FileNotFoundError(entry_definition_path)
    entry_definition = json.loads(entry_definition_path.read_text())
    if entry_design.file_sha256(entry_manifest_path) != entry_definition.get("parent_manifest_sha256"):
        raise ValueError("entry parent manifest differs from its pinned source definition")
    comparison = entry_design.COMPARISON_ROOT
    comparison_provenance_path = comparison / "provenance.json"
    comparison_provenance = json.loads(comparison_provenance_path.read_text())
    comparison_inputs = {str(comparison_provenance_path): file_sha256(comparison_provenance_path)}
    for name, expected in comparison_provenance["outputs"].items():
        if file_sha256(comparison / name) != expected:
            raise ValueError("pinned comparison output hash mismatch")
        comparison_inputs[str(comparison / name)] = expected
    with (comparison / "matched-histories.csv").open(newline="") as stream:
        matched = list(csv.DictReader(stream))
    with (comparison / "coverage.csv").open(newline="") as stream:
        coverage = {(r["condition"], r["task_id"]): r for r in csv.DictReader(stream) if r["status"] == "valid"}
    if len(matched) != 2182 or len({r["task_id"] for r in matched}) != 2182:
        raise ValueError("require the complete 2,182-fork source comparison")
    readers, roots, inventories, source_definitions = entry_design.source_readers(), entry_design.source_roots(), {}, {}
    for family in FAMILIES:
        source_info = entry_manifest["sources"][family]
        definition_path = Path(source_info["definition_path"])
        if file_sha256(definition_path) != source_info["sha256"]:
            raise ValueError("pinned source definition bytes changed")
        source_definition = json.loads(definition_path.read_text())
        module = readers[family]
        expected_descriptor = module.design.descriptor() if family == "one" else module.design.descriptor(
            source_definition["baseline_manifest"].get("fork_selection"))
        if any(source_definition.get(k) != v for k, v in expected_descriptor.items()):
            raise ValueError("upstream protocol or serving contract changed")
        roots[family] = Path(source_info["root"])
        inventories[family] = module.Inventory(roots[family], source_definition)
        source_definitions[family] = {"root": str(roots[family]), "definition_path": str(definition_path),
            "sha256": file_sha256(definition_path)}
    old_entry_by_task = {(p["source_family"], p["source_task_id"]): p for p in entry_manifest["parents"]
                         if p["source_family"] in FAMILIES}
    checkpoints, inputs = [], {
        str(entry_manifest_path): file_sha256(entry_manifest_path),
        str(entry_definition_path): file_sha256(entry_definition_path),
        **comparison_inputs,
    }
    inputs.update({info["definition_path"]: info["sha256"] for info in source_definitions.values()})
    eligibility_rejections = Counter()
    for row in matched:
        for family in FAMILIES:
            source_parent = old_entry_by_task.get((family, row["task_id"]))
            task = entry_design.baseline.Task("explorer", *(int(row[k]) for k in
                ("support", "replicate", "seed", "fork_round")))
            found, errors = inventories[family].lookup(task)
            if not found:
                raise ValueError(f"saved arrival game failed validation: {family}/{task.task_id}: {errors}")
            source_path, game = found
            source_row = coverage.get((family, task.task_id))
            if (source_row is None or str(source_path) != source_row["artifact_path"]
                    or file_sha256(source_path) != source_row["artifact_sha256"]):
                raise ValueError("validated trajectory differs from frozen comparison coverage")
            inputs[str(source_path.resolve())] = file_sha256(source_path)
            companions = (game["explorer_agents"] if family in ("two", "staggered") else [])
            if len(companions) != 2:
                raise ValueError("source trajectory must have exactly two scripted companions")
            earliest = task.fork_round + (1 if family == "two" else 2)
            for r in range(earliest, 13):
                source_parent_id = source_parent["entry_id"] if source_parent else None
                entry_round = source_parent["entry_round"] if source_parent else None
                candidate = {
                    "checkpoint_id": f"{family}/{task.task_id}/r{r:02d}",
                    "source_family": family,
                    "source_parent_id": source_parent_id,
                    "source_task": asdict(task),
                    "source_task_id": task.task_id,
                    "original_baseline_id": task.baseline().task_id,
                    "support": task.support, "replicate": task.replicate,
                    "seed": task.seed, "fork_round": task.fork_round,
                    "entry_round": entry_round, "checkpoint_round": r,
                    "source_path": str(source_path.resolve()), "source_sha256": file_sha256(source_path),
                    "companions": list(companions),
                }
                candidate["population_prefix_sha256"] = fingerprint(game["rounds"][:r])
                candidate["focal_history_sha256"] = fingerprint(entry_design.history_for_agent(
                    game["rounds"][:r + 1], game["config"]["focal_agent"]))
                try:
                    validate_checkpoint(candidate, game)
                except ValueError as exc:
                    eligibility_rejections[f"{family}:{exc}"] += 1
                    continue
                checkpoints.append(candidate)
    value = {
        "experiment_id": EXPERIMENT_ID,
        "contract_sha256": CONTRACT_SHA256,
        "entry_experiment_id": entry_design.EXPERIMENT_ID,
        "entry_contract_sha256": entry_design.CONTRACT_SHA256,
        "entry_parent_manifest_sha256": file_sha256(entry_manifest_path),
        "entry_parent_manifest_fingerprint": fingerprint(entry_manifest),
        "entry_source_definition_sha256": file_sha256(entry_definition_path),
        "comparison_provenance_sha256": file_sha256(comparison_provenance_path),
        "source_definitions": source_definitions,
        "source_inputs": inputs,
        "checkpoints": sorted(checkpoints, key=lambda p: p["checkpoint_id"]),
        "preparation_diagnostics": {"rejections": dict(eligibility_rejections)},
    }
    value["audit"] = audit(value)
    if output.exists() and json.loads(output.read_text()) != value:
        raise ValueError("existing checkpoint manifest differs; preserve it")
    if not output.exists():
        atomic_json(output, value)
    return {"checkpoint_manifest": str(output.resolve()), "sha256": file_sha256(output), **value["audit"]}


EXPECTED_CHECKPOINT_MANIFEST_FINGERPRINT = "4f9c5a7ea8adc9e9aee5e321e80e08c8faac087cc6204c2d2dde55a49305279a"


def validate_manifest(manifest):
    if not EXPECTED_CHECKPOINT_MANIFEST_FINGERPRINT or fingerprint(manifest) != EXPECTED_CHECKPOINT_MANIFEST_FINGERPRINT:
        raise ValueError("per-round checkpoint manifest differs from the registered cohort")
    if manifest.get("experiment_id") != EXPERIMENT_ID or manifest.get("contract_sha256") != CONTRACT_SHA256:
        raise ValueError("per-round checkpoint manifest identity changed")
    if audit(manifest) != manifest["audit"]:
        raise ValueError("per-round checkpoint schedule audit changed")
    for path, expected in manifest["source_inputs"].items():
        if file_sha256(Path(path)) != expected:
            raise ValueError("pinned per-round source artifact changed")
    entry_manifest = json.loads(ENTRY_PARENT_MANIFEST.read_text())
    if file_sha256(ENTRY_PARENT_MANIFEST) != manifest["entry_parent_manifest_sha256"]:
        raise ValueError("entry-only parent manifest changed")
    entry_design.validate_manifest(entry_manifest)


def descriptor(manifest):
    return {
        "experiment_id": EXPERIMENT_ID,
        "protocol": PROTOCOL_ID,
        "contract": contract(),
        "contract_sha256": CONTRACT_SHA256,
        "serving": serving_metadata(),
        "model_revision": MODEL_REVISION,
        "checkpoint_manifest": manifest,
        "schedule_sha256": fingerprint([asdict(t) for t in tasks(manifest)]),
        "schedule_audit": audit(manifest),
    }
