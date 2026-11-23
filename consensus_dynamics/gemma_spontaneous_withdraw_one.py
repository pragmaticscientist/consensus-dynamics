"""Withdraw one temporary supporter after spontaneous Gemma minority entry."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path

from . import gemma_post_entry_support_cycle as source_design
from . import gemma_post_entry_support_cycle_engine as source_engine

baseline = source_design.baseline
EXPERIMENT_ID = "gemma4_spontaneous_withdraw_one_v1"
PROTOCOL_ID = "relative_feedback_stay_switch_individual_v2_spontaneous_withdraw_one_v1"
DEFAULT_TAG = "spontaneous-withdraw-one-v1-h100-r1"
MODEL_KEY, MODEL_REVISION = source_design.MODEL_KEY, source_design.MODEL_REVISION
SUPPORTS, SEEDS = source_design.SUPPORTS, source_design.SEEDS
RAW_ROOT = baseline.REPOSITORY_ROOT / "vllm-results" / EXPERIMENT_ID
RESULTS_ROOT = baseline.REPOSITORY_ROOT / "results/gemma4-spontaneous-withdraw-one-v1"
PARENT_MANIFEST = RESULTS_ROOT / "parents-v1.json"
SOURCE_ROOT = source_design.RAW_ROOT / source_design.DEFAULT_TAG
ARRIVALS, DEPARTURES = source_design.ARRIVALS, ("one",)
file_sha256, fingerprint, atomic_json = source_design.file_sha256, source_design.fingerprint, source_design.atomic_json
instructions, prompt = source_design.instructions, source_design.prompt
serving_config, serving_metadata = source_design.serving_config, source_design.serving_metadata


def contract():
    return dict(experiment_id=EXPERIMENT_ID, protocol=PROTOCOL_ID,
        canonical_prompt_contract_sha256=baseline.CONTRACT_SHA256, instructions=instructions(), rules={
            "population": "one Gemma, eight scripted participants, one fixed correct source",
            "objective": "individual; unchanged canonical V2 prompts and native reasoning replay",
            "parents": "78 validated two-supporter arrival controls from the 39 frozen spontaneous-entry baselines",
            "arrivals": "reuse both simultaneous and consecutive post-entry arrivals; no new arrival requests",
            "checkpoints": "same eligible q through R12 as the existing post-entry support-cycle campaign",
            "eligibility": "both supporters observed and retained in strict minority; uninterrupted focal retention since spontaneous entry; no return/re-entry checkpoints",
            "withdrawal": "first original supporter SWITCHes at q then follows majority of other nine; the second supporter STAYs through R14",
            "order": "first-arriving supporter, agent-index tie break for simultaneous arrivals",
            "preservation": "source prefix before q and actual native focal q action/reasoning are unchanged; first affected feedback at q+1",
            "horizon": "assigned R0; synchronous decisions through R14; no early stopping",
            "controls": "reuse saved keep-support suffixes; original both-together/consecutive withdrawals remain separate unchanged campaigns",
            "repetitions": 1, "seeds": "unchanged original 50 scripted-explorer seed blocks",
            "persistence": "first return after original entry counts even after re-entry"})


CONTRACT_SHA256 = fingerprint(contract())
EXPECTED_CONTRACT_SHA256 = "ef1faaca1b9c748d421307378cbaf39cef235f3e936b1d803a191ae8b63b43fc"
EXPECTED_PARENT_MANIFEST_SHA256 = "9433d9c9d8b6771e6f1ce6e017179fbc4a4ee039ce157ba88a5a327d5fd7433e"
if CONTRACT_SHA256 != EXPECTED_CONTRACT_SHA256:
    raise ValueError("spontaneous withdraw-one contract changed")


@dataclass(frozen=True)
class Task:
    parent_id: str
    checkpoint: int

    def __post_init__(self):
        if self.parent_id.rsplit("/", 1)[-1] not in ARRIVALS or type(self.checkpoint) is not int or not 1 <= self.checkpoint <= 12:
            raise ValueError("invalid spontaneous withdraw-one task")

    @property
    def arrival(self):
        return self.parent_id.rsplit("/", 1)[-1]

    @property
    def departure(self):
        return "one"

    @property
    def stage(self):
        return "withdrawal"

    @property
    def task_id(self):
        return f"{self.parent_id}/q-{self.checkpoint:02d}/withdraw_one"

    def dependency(self):
        return None


def original_task(parent):
    return source_design.original_task(parent)


def generated_calls(task, parent):
    return 14-task.checkpoint


def eligibility(task, parent, source):
    old = source_design.Task(parent["baseline_parent_id"], task.arrival, task.checkpoint, "together")
    return source_engine.eligibility(old, parent, source)


def tasks(manifest):
    values = [Task(p["parent_id"], q) for p in manifest["parents"] for q in p["checkpoints"]]
    return tuple(sorted(values, key=lambda t: fingerprint({"experiment": EXPERIMENT_ID, "task": asdict(t)})))


def audit(manifest):
    parents = manifest["parents"]
    if (len(parents) != 78 or len({p["parent_id"] for p in parents}) != 78 or
        Counter(p["arrival"] for p in parents) != {"together": 39, "consecutive": 39}):
        raise ValueError("require all 78 original arrival controls")
    by_id = {p["parent_id"]: p for p in parents}
    schedule = tasks(manifest)
    calls = sum(generated_calls(t, by_id[t.parent_id]) for t in schedule)
    if len(schedule) != 579 or len({t.task_id for t in schedule}) != 579 or calls != 3050:
        raise ValueError("withdraw-one schedule differs from the 579 checkpoints / 3050 calls")
    return dict(arrival_controls=78, original_baseline_games=39, observed_seed_blocks=len({p["seed"] for p in parents}),
        new_continuations=len(schedule), new_requests=calls,
        checkpoints_by_arrival=dict(Counter(t.arrival for t in schedule)),
        checkpoints_by_round=dict(sorted(Counter(str(t.checkpoint) for t in schedule).items())),
        active_games=20, max_num_seqs=10)


def prepare_parents(output):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("prepare parents on a CPU Slurm node")
    from scripts.experiments.control.probes import run_gemma4_post_entry_support_cycle_v1 as reader
    path = SOURCE_ROOT / "definition.json"
    definition = json.loads(path.read_text())
    if any(definition.get(k) != v for k, v in source_design.descriptor(definition["parent_manifest"]).items()):
        raise ValueError("original support-cycle scientific/serving identity changed")
    source_design.validate_manifest(definition["parent_manifest"], verify_inputs=True)
    inventory = reader.Inventory(SOURCE_ROOT, definition)
    inputs = {str(path): file_sha256(path)}
    parents, exclusions = [], []
    for original in definition["parent_manifest"]["parents"]:
        for arrival in ARRIVALS:
            task = source_design.Task(original["parent_id"], arrival)
            found, errors = inventory.lookup(task)
            if not found:
                raise ValueError(f"missing valid arrival control: {task.task_id}: {errors}")
            control_path, control = found
            inputs[str(control_path)] = file_sha256(control_path)
            p = {**original, "baseline_parent_id": original["parent_id"],
                "original_baseline_id": original["parent_id"], "arrival": arrival,
                "parent_id": original["parent_id"]+"/"+arrival, "checkpoints": [],
                "source_path": str(control_path), "source_sha256": file_sha256(control_path)}
            for q in range(original["entry_round"]+(2 if arrival == "together" else 3), 13):
                ready, reason = eligibility(Task(p["parent_id"], q), p, control)
                if ready:
                    p["checkpoints"].append(q)
                else:
                    exclusions.append(dict(parent_id=p["parent_id"], checkpoint=q, reason=reason))
            parents.append(p)
    value = dict(experiment_id=EXPERIMENT_ID, contract_sha256=CONTRACT_SHA256,
        source_definition_path=str(path), parents=parents, exclusions=exclusions, inputs=inputs)
    value["audit"] = audit(value)
    if output.exists() and json.loads(output.read_text()) != value:
        raise ValueError("preserve the existing parent manifest")
    if not output.exists():
        atomic_json(output, value)
    return dict(parent_manifest=str(output), sha256=file_sha256(output), contract_sha256=CONTRACT_SHA256, **value["audit"])


def validate_manifest(manifest, *, verify_inputs=False):
    if manifest.get("experiment_id") != EXPERIMENT_ID or manifest.get("contract_sha256") != CONTRACT_SHA256:
        raise ValueError("spontaneous withdraw-one manifest identity changed")
    if audit(manifest) != manifest["audit"]:
        raise ValueError("checkpoint schedule changed")
    for p in manifest["parents"]:
        if len(p["companions"]) != 2 or p["parent_id"] != p["baseline_parent_id"]+"/"+p["arrival"]:
            raise ValueError("incorrect parent or companions")
        if p["checkpoints"] != sorted(set(p["checkpoints"])):
            raise ValueError("duplicate or unsorted checkpoints")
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
