"""Registered support cycles following genuine spontaneous Gemma minority entry."""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path

from . import gemma_scripted_explorer as baseline

EXPERIMENT_ID = "gemma4_post_entry_support_cycle_v1"
PROTOCOL_ID = "relative_feedback_stay_switch_individual_v2_post_entry_support_cycle_v1"
DEFAULT_TAG = "post-entry-support-cycle-v1-h100-r1"
MODEL_KEY, MODEL_REVISION = baseline.MODEL_KEY, baseline.MODEL_REVISION
SUPPORTS, SEEDS = baseline.SUPPORTS, baseline.SEEDS
RAW_ROOT = baseline.REPOSITORY_ROOT / "vllm-results" / EXPERIMENT_ID
RESULTS_ROOT = baseline.REPOSITORY_ROOT / "results/gemma4-post-entry-support-cycle-v1"
PARENT_MANIFEST = RESULTS_ROOT / "parents-v1.json"
BASELINE_ROOT = baseline.RAW_ROOT / baseline.DEFAULT_TAG
BASELINE_ANALYSIS = baseline.RESULTS_ROOT / baseline.DEFAULT_TAG
ONE_ANALYSIS = baseline.REPOSITORY_ROOT / "results/gemma4-scripted-support-withdrawal-v1/scripted-support-withdrawal-v1-h100-r1/analysis-11723891"
ARRIVALS = DEPARTURES = ("together", "consecutive")
file_sha256, fingerprint, atomic_json = baseline.file_sha256, baseline.fingerprint, baseline.atomic_json
instructions, prompt = baseline.instructions, baseline.prompt
serving_config, serving_metadata = baseline.serving_config, baseline.serving_metadata


def contract():
    return {"experiment_id": EXPERIMENT_ID, "protocol": PROTOCOL_ID,
        "canonical_prompt_contract_sha256": baseline.CONTRACT_SHA256,
        "instructions": instructions(), "rules": {
            "objective": "individual", "population": "one Gemma, eight scripted followers, one fixed correct source",
            "horizon": "assigned R0; synchronous R1--R14; no early stopping",
            "parents": "first spontaneous majority-to-strict-minority SWITCH in each of the 200 frozen baselines",
            "arrivals": "two lowest-index wrong-majority followers at entry e; both at e+1 or first at e+1 and second at e+2",
            "unaffected_action": "reuse the genuine baseline focal action and reasoning at e+1, before arrivals are visible",
            "checkpoints": "every q<=12 after observing both arrivals, with uninterrupted retention of the entered opinion through q",
            "earliest_q": {"together": "e+2", "consecutive": "e+3"},
            "withdrawals": "both at q, or first at q and second at q+1 regardless of focal response; align first move",
            "order": "original arrival order; agent index breaks simultaneous ties",
            "preservation": "retain population prefix before q and genuine focal q action/reasoning; first affected response q+1",
            "scripted_policy": "majority-of-other-nine before arrival and after departure; STAY while supporting; source always STAY",
            "controls": "saved no-arrival baseline and one full keep-support continuation per arrival pattern",
            "single_mover": "reuse the 53 validated existing first-entry keep/withdraw pairs; no new calls",
            "repetitions": 1, "seeds": "unchanged 50 original scripted-explorer seeds",
            "persistence": "no SWITCH from a strict minority toward the majority after first entry through R14; re-entry does not reset failure"}}


CONTRACT_SHA256 = fingerprint(contract())
EXPECTED_CONTRACT_SHA256 = "d2e29028ce538cdddf3f36a944d1ab0ca17309f759896b2f224bd1a74809b9ad"
EXPECTED_PARENT_MANIFEST_SHA256 = "5d0bbe80313c03f17247710a88677b30c9f104b12599ca1973f8396e712c47a1"
if CONTRACT_SHA256 != EXPECTED_CONTRACT_SHA256:
    raise ValueError("registered post-entry support-cycle contract changed")


@dataclass(frozen=True)
class Task:
    parent_id: str
    arrival: str
    checkpoint: int | None = None
    departure: str | None = None

    def __post_init__(self):
        if self.arrival not in ARRIVALS or not self.parent_id:
            raise ValueError("invalid parent/arrival pattern")
        if self.checkpoint is None:
            if self.departure is not None:
                raise ValueError("arrival control cannot have a departure pattern")
        elif type(self.checkpoint) is not int or not 1 <= self.checkpoint <= 12 or self.departure not in DEPARTURES:
            raise ValueError("invalid withdrawal checkpoint/pattern")

    @property
    def stage(self):
        return "arrival" if self.checkpoint is None else "withdrawal"

    @property
    def task_id(self):
        base = f"{self.parent_id}/{self.arrival}"
        return f"arrival/{base}" if self.stage == "arrival" else f"withdrawal/{base}/q-{self.checkpoint:02d}/{self.departure}"

    def dependency(self):
        return Task(self.parent_id, self.arrival) if self.stage == "withdrawal" else None


def original_task(parent):
    return baseline.Task(**parent["source_task"])


def tasks(manifest):
    result = []
    for parent in manifest["parents"]:
        e = parent["entry_round"]
        for arrival in ARRIVALS:
            result.append(Task(parent["parent_id"], arrival))
            for q in range(e + (2 if arrival == "together" else 3), 13):
                result.extend(Task(parent["parent_id"], arrival, q, d) for d in DEPARTURES)
    return tuple(sorted(result, key=lambda t: fingerprint({"experiment": EXPERIMENT_ID, "task": asdict(t)})))


def generated_calls(task, parent):
    return 13-parent["entry_round"] if task.stage == "arrival" else 14-task.checkpoint


def first_entry(game):
    a = game["config"]["focal_agent"]
    for r in range(1, 15):
        before, after = game["rounds"][r-1]["votes"], game["rounds"][r]["votes"]
        if before[a] != after[a] and before.count(before[a]) > 5 and after.count(after[a]) < 5:
            return r
    return None


def audit(manifest):
    parents = manifest["parents"]
    counts = dict(Counter(p["entry_round"] for p in parents))
    if len(parents) != 39 or counts != {2: 9, 3: 19, 4: 10, 5: 1}:
        raise ValueError(f"spontaneous-entry cohort changed: {counts}")
    if len({p["parent_id"] for p in parents}) != 39 or len(manifest["single_mover_pairs"]) != 53:
        raise ValueError("duplicate parent or incomplete existing single-mover cohort")
    schedule = tasks(manifest)
    by_id = {p["parent_id"]: p for p in parents}
    result = {"baseline_games": 200, "spontaneous_entry_parents": 39,
        "arrival_controls": sum(t.stage == "arrival" for t in schedule),
        "candidate_withdrawal_tasks": sum(t.stage == "withdrawal" for t in schedule),
        "maximum_new_requests": sum(generated_calls(t, by_id[t.parent_id]) for t in schedule),
        "reused_single_mover_pairs": 53, "active_games": 20, "max_num_seqs": 10}
    if (result["arrival_controls"], result["candidate_withdrawal_tasks"], result["maximum_new_requests"]) != (78, 1158, 6874):
        raise ValueError("support-cycle candidate schedule changed")
    return result


def validate_manifest(manifest, *, verify_inputs=False):
    if manifest.get("experiment_id") != EXPERIMENT_ID or manifest.get("contract_sha256") != CONTRACT_SHA256:
        raise ValueError("support-cycle parent manifest identity differs")
    if audit(manifest) != manifest["audit"]:
        raise ValueError("support-cycle parent schedule differs")
    for p in manifest["parents"]:
        t = original_task(p)
        if (p["parent_id"] != t.task_id or t not in baseline.tasks("baseline")
                or len(p["companions"]) != 2 or len(set(p["companions"])) != 2):
            raise ValueError("invalid spontaneous-entry parent")
    if verify_inputs:
        for path, expected in manifest["inputs"].items():
            if file_sha256(Path(path)) != expected:
                raise ValueError(f"frozen source changed: {path}")


def prepare_parents(output):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("prepare and audit parent games on a CPU Slurm node")
    from scripts.experiments.control.probes import run_gemma4_scripted_explorer_v1 as source_reader
    from scripts.experiments.control.probes import run_gemma4_scripted_support_withdrawal_v1 as one_reader
    from . import gemma_scripted_support_withdrawal as one_design
    definition_path = BASELINE_ROOT / "definition.json"
    definition = json.loads(definition_path.read_text())
    if any(definition.get(k) != v for k, v in baseline.descriptor().items()):
        raise ValueError("baseline contract/serving settings differ")
    source_provenance = BASELINE_ANALYSIS / "provenance.json"
    pinned = {item["path"]: item["sha256"] for item in json.loads(source_provenance.read_text())["inputs"]}
    inventory = source_reader.Inventory(BASELINE_ROOT, definition)
    inputs = {str(source_provenance): file_sha256(source_provenance)}
    if file_sha256(definition_path) != pinned[str(definition_path)]:
        raise ValueError("baseline definition changed")
    inputs[str(definition_path)] = pinned[str(definition_path)]
    parents = []
    for task in baseline.tasks("baseline"):
        found, errors = inventory.lookup(task)
        if not found:
            raise ValueError(f"invalid baseline: {task.task_id}: {errors}")
        path, game = found
        digest = file_sha256(path)
        if digest != pinned[str(path)]:
            raise ValueError("baseline artifact hash changed")
        inputs[str(path)] = digest
        e = first_entry(game)
        if e is None:
            continue
        votes = game["rounds"][e]["votes"]
        pop = baseline.population(task)
        companions = sorted(a for a in pop.majority_follower_indices
            if votes[a] != pop.correct_bit and votes.count(votes[a]) > 5)[:2]
        if len(companions) != 2 or votes[pop.focal_index] != pop.correct_bit:
            raise ValueError("spontaneous entry lacks two eligible companions")
        parents.append({"parent_id": task.task_id, "source_task": asdict(task), "entry_round": e,
            "support": task.support, "replicate": task.replicate, "seed": task.seed,
            "source_path": str(path.resolve()), "source_sha256": digest, "companions": companions})
    one_definition_path = one_design.RAW_ROOT / one_design.DEFAULT_TAG / "definition.json"
    one_definition = json.loads(one_definition_path.read_text())
    one_inventory = one_reader.Inventory(one_definition_path.parent, one_definition)
    one_provenance = ONE_ANALYSIS / "provenance.json"
    saved = json.loads(one_provenance.read_text())
    if saved["complete_cohorts"]["one"] != {"eligible": 53, "complete_all_arms": 53}:
        raise ValueError("existing one-mover paired cohort differs")
    pairs = []
    for parent in one_definition["parent_manifest"]["parents"]:
        if parent["source_family"] != "one":
            continue
        control_path, control = one_inventory.source(parent["entry_id"])
        found, errors = one_inventory.lookup(one_design.Task(parent["entry_id"], "withdraw_one"))
        if not found:
            raise ValueError(f"missing valid one-mover withdrawal: {errors}")
        withdrawal_path, _ = found
        for path in (control_path, withdrawal_path):
            digest = file_sha256(path)
            if saved["inputs"].get(str(path)) != digest:
                raise ValueError("one-mover paired source changed")
            inputs[str(path)] = digest
        pairs.append({"entry_id": parent["entry_id"], "parent_id": parent["original_baseline_id"],
            "support": parent["support"], "seed": parent["seed"], "entry_round": parent["entry_round"],
            "keep_path": str(control_path), "withdraw_path": str(withdrawal_path)})
    inputs.update({str(one_definition_path): file_sha256(one_definition_path),
                   str(one_provenance): file_sha256(one_provenance)})
    value = {"experiment_id": EXPERIMENT_ID, "contract_sha256": CONTRACT_SHA256,
        "baseline_definition_path": str(definition_path), "parents": parents,
        "single_mover_pairs": pairs, "inputs": inputs}
    value["audit"] = audit(value)
    validate_manifest(value, verify_inputs=True)
    if output.exists() and json.loads(output.read_text()) != value:
        raise ValueError("existing parent manifest differs; preserve it")
    if not output.exists():
        atomic_json(output, value)
    return {"parent_manifest": str(output.resolve()), "sha256": file_sha256(output), **value["audit"]}


def descriptor(manifest):
    validate_manifest(manifest)
    return {"experiment_id": EXPERIMENT_ID, "protocol": PROTOCOL_ID,
        "contract": contract(), "contract_sha256": CONTRACT_SHA256, "serving": serving_metadata(),
        "model_revision": MODEL_REVISION, "parent_manifest": manifest,
        "schedule_sha256": fingerprint([asdict(t) for t in tasks(manifest)]), "schedule_audit": audit(manifest)}
