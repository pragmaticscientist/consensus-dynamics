"""Delayed loss of one explorer after genuine Gemma minority recruitment."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path

from . import gemma_scripted_support_withdrawal as entry

baseline = entry.baseline
EXPERIMENT_ID = "gemma4_single_explorer_delayed_withdrawal_v1"
PROTOCOL_ID = "relative_feedback_stay_switch_individual_v2_single_explorer_delayed_withdrawal_v1"
DEFAULT_TAG = "single-explorer-delayed-withdrawal-v1-h100-r1"
MODEL_KEY, MODEL_REVISION = entry.MODEL_KEY, entry.MODEL_REVISION
SUPPORTS, SEEDS = entry.SUPPORTS, entry.SEEDS
RAW_ROOT = baseline.REPOSITORY_ROOT / "vllm-results" / EXPERIMENT_ID
RESULTS_ROOT = baseline.REPOSITORY_ROOT / "results/gemma4-single-explorer-delayed-withdrawal-v1"
PARENT_MANIFEST = RESULTS_ROOT / "parents-v1.json"
file_sha256, fingerprint, atomic_json = entry.file_sha256, entry.fingerprint, entry.atomic_json
instructions, prompt = entry.instructions, entry.prompt
serving_config, serving_metadata = entry.serving_config, entry.serving_metadata


def contract():
    return dict(experiment_id=EXPERIMENT_ID, protocol=PROTOCOL_ID,
        canonical_prompt_contract_sha256=baseline.CONTRACT_SHA256, instructions=instructions(), rules={
            "population": "one Gemma, eight scripted followers, one fixed correct source",
            "objective": "individual; unchanged canonical V2 prompts and native reasoning replay",
            "parents": "the 53 frozen one-explorer recruitment entries through R12, including delayed entries",
            "withdrawal": "every eligible q=entry+1,...,12; original explorer SWITCHes at q then resumes majority of other nine",
            "eligibility": "Gemma continuously retains the entered opinion through q; focal and explorer remain in the strict correct minority before and after original q action",
            "preservation": "retain source population prefix before q and genuine focal action and reasoning at q; changed feedback first at q+1",
            "horizon": "assigned R0; synchronous decisions through R14; no early stopping",
            "controls": "reuse saved keep-support suffixes and 53 validated entry-time withdrawal references; no new baseline games",
            "repetitions": 1, "seeds": "unchanged original 50 scripted-explorer seed blocks",
            "persistence": "first return after original entry counts permanently even after re-entry"})


CONTRACT_SHA256 = fingerprint(contract())
EXPECTED_CONTRACT_SHA256 = "0db8983162552f3c9f2ef36dce7294811572cc42394dae3187498642598a6bcd"
EXPECTED_PARENT_MANIFEST_SHA256 = "c1995c89903389b7499f3932fbb8b6cf41282084ca7076e45467f9f5f3c31995"
if CONTRACT_SHA256 != EXPECTED_CONTRACT_SHA256:
    raise ValueError("single-explorer delayed-withdrawal contract changed")


@dataclass(frozen=True)
class Task:
    parent_id: str
    checkpoint: int

    def __post_init__(self):
        if not self.parent_id or type(self.checkpoint) is not int or not 1 <= self.checkpoint <= 12:
            raise ValueError("invalid delayed withdrawal task")

    @property
    def stage(self):
        return "withdrawal"

    @property
    def task_id(self):
        return f"{self.parent_id}/q-{self.checkpoint:02d}/withdraw_one"

    def dependency(self):
        return None


def original_task(parent):
    return entry.original_task(parent)


def generated_calls(task, parent):
    return 14-task.checkpoint


def eligibility(task, parent, source):
    e, q = parent["entry_round"], task.checkpoint
    if q not in range(e+1, 13):
        return False, "outside_delayed_two_response_window"
    a, correct = source["config"]["focal_agent"], source["correct_bit"]
    if any(row["votes"][a] != correct for row in source["rounds"][e:q+1]):
        return False, "returned_before_checkpoint"
    if any(source["rounds"][r]["votes"][a] != correct or
           source["rounds"][r]["correct_support"] >= 5 or
           source["rounds"][r]["votes"][parent["companions"][0]] != correct for r in (q-1, q)):
        return False, "not_in_retained_supported_minority"
    return True, "eligible"


def tasks(manifest):
    values = [Task(p["parent_id"], q) for p in manifest["parents"] for q in p["checkpoints"]]
    return tuple(sorted(values, key=lambda t: fingerprint({"experiment": EXPERIMENT_ID, "task": asdict(t)})))


def audit(manifest):
    parents = manifest["parents"]
    if len(parents) != 53 or len({p["parent_id"] for p in parents}) != 53:
        raise ValueError("require all 53 original one-explorer entry histories")
    schedule = tasks(manifest)
    if len({t.task_id for t in schedule}) != len(schedule):
        raise ValueError("duplicate checkpoint")
    by_id = {p["parent_id"]: p for p in parents}
    return dict(parent_histories=53, original_baseline_games=len({p["original_baseline_id"] for p in parents}),
        observed_seed_blocks=len({p["seed"] for p in parents}), reused_entry_time_pairs=53,
        new_continuations=len(schedule), new_requests=sum(generated_calls(t, by_id[t.parent_id]) for t in schedule),
        checkpoints_by_round=dict(sorted(Counter(str(t.checkpoint) for t in schedule).items())),
        checkpoints_by_delay=dict(sorted(Counter(str(t.checkpoint-by_id[t.parent_id]["entry_round"]) for t in schedule).items())),
        active_games=20, max_num_seqs=10)


def prepare_parents(output):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("prepare parents on a CPU Slurm node")
    from scripts.experiments.control.probes import run_gemma4_scripted_support_withdrawal_v1 as reader
    definition_path = entry.RAW_ROOT / entry.DEFAULT_TAG / "definition.json"
    definition = json.loads(definition_path.read_text())
    entry.validate_manifest(definition["parent_manifest"])
    inventory = reader.Inventory(definition_path.parent, definition)
    inputs = {str(definition_path): file_sha256(definition_path)}
    parents, excluded = [], []
    for p in definition["parent_manifest"]["parents"]:
        if p["source_family"] != "one":
            continue
        path, game = inventory.source(p["entry_id"])
        found, errors = inventory.lookup(entry.Task(p["entry_id"], "withdraw_one"))
        if not found:
            raise ValueError(f"missing validated entry-time reference: {errors}")
        parent = {**p, "parent_id": p["entry_id"], "checkpoints": [],
                  "withdraw_path": str(found[0]), "withdraw_sha256": file_sha256(found[0])}
        for source_path in (path, found[0]):
            inputs[str(source_path)] = file_sha256(source_path)
        for q in range(p["entry_round"]+1, 13):
            ready, reason = eligibility(Task(parent["parent_id"], q), parent, game)
            if ready:
                parent["checkpoints"].append(q)
            else:
                excluded.append(dict(parent_id=parent["parent_id"], checkpoint=q, reason=reason))
        parents.append(parent)
    result = dict(experiment_id=EXPERIMENT_ID, contract_sha256=CONTRACT_SHA256,
        entry_definition_path=str(definition_path), parents=parents, exclusions=excluded, inputs=inputs)
    result["audit"] = audit(result)
    if output.exists() and json.loads(output.read_text()) != result:
        raise ValueError("preserve the existing manifest")
    if not output.exists():
        atomic_json(output, result)
    return dict(parent_manifest=str(output), sha256=file_sha256(output), contract_sha256=CONTRACT_SHA256,
                **result["audit"])


def validate_manifest(manifest, *, verify_inputs=False):
    if manifest.get("experiment_id") != EXPERIMENT_ID or manifest.get("contract_sha256") != CONTRACT_SHA256:
        raise ValueError("delayed-withdrawal manifest identity changed")
    if audit(manifest) != manifest["audit"]:
        raise ValueError("checkpoint schedule changed")
    for p in manifest["parents"]:
        if p["source_family"] != "one" or len(p["companions"]) != 1:
            raise ValueError("incorrect parent family/companion")
        if p["checkpoints"] != sorted(set(p["checkpoints"])) or any(q not in range(p["entry_round"]+1, 13) for q in p["checkpoints"]):
            raise ValueError("invalid delayed checkpoints")
    if verify_inputs:
        for path, expected in manifest["inputs"].items():
            if file_sha256(Path(path)) != expected:
                raise ValueError(f"frozen input changed: {path}")


def descriptor(manifest):
    validate_manifest(manifest)
    return dict(experiment_id=EXPERIMENT_ID, protocol=PROTOCOL_ID, contract=contract(),
        contract_sha256=CONTRACT_SHA256, serving=serving_metadata(), model_revision=MODEL_REVISION,
        parent_manifest=manifest, schedule_sha256=fingerprint([asdict(t) for t in tasks(manifest)]),
        schedule_audit=audit(manifest))
