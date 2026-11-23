"""Frozen individual Gemma probe: withdraw companions after genuine minority entry."""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path

from . import gemma_scripted_explorer as baseline
from .gemma_masked_explorer import history_for_agent

EXPERIMENT_ID = "gemma4_scripted_support_withdrawal_v1"
PROTOCOL_ID = "relative_feedback_stay_switch_individual_objective_v2_scripted_support_withdrawal_v1"
DEFAULT_TAG = "scripted-support-withdrawal-v1-h100-r1"
MODEL_KEY, MODEL_REVISION = baseline.MODEL_KEY, baseline.MODEL_REVISION
SUPPORTS, SEEDS = baseline.SUPPORTS, baseline.SEEDS
RAW_ROOT = baseline.REPOSITORY_ROOT/"vllm-results"/EXPERIMENT_ID
RESULTS_ROOT = baseline.REPOSITORY_ROOT/"results"/"gemma4-scripted-support-withdrawal-v1"
PARENT_MANIFEST = RESULTS_ROOT/"parent-inputs-v1.json"
COMPARISON_ROOT = baseline.REPOSITORY_ROOT/"results/gemma4-scripted-explorer-comparison-v1/review-20261020-01"
FAMILIES = ("one", "two", "staggered")
ARMS = ("withdraw_one", "withdraw_both", "withdraw_consecutive")
EXPECTED_PARENTS = {"one": 53, "two": 352, "staggered": 373}
EXPECTED_TASKS, EXPECTED_CALLS = 2228, 13948
file_sha256, fingerprint, atomic_json = baseline.file_sha256, baseline.fingerprint, baseline.atomic_json
instructions, prompt = baseline.instructions, baseline.prompt
serving_config, serving_metadata = baseline.serving_config, baseline.serving_metadata


@dataclass(frozen=True)
class Task:
    parent_id: str
    arm: str

    @property
    def task_id(self):
        return f"{self.parent_id}/{self.arm}"

    def dependency(self):
        return Task(self.parent_id, "withdraw_one") if self.arm == "withdraw_consecutive" else None


def contract():
    return {"experiment_id": EXPERIMENT_ID, "protocol": PROTOCOL_ID,
        "canonical_prompt_contract_sha256": baseline.CONTRACT_SHA256,
        "instructions": instructions(), "rules": {
            "objective": "individual", "population_size": 10, "rounds": "assigned R0; decisions R1--R14",
            "source": "fixed correct", "source_families": list(FAMILIES),
            "entry": "first correct-minority entry after the original scripted-arrival fork; entry <= R12",
            "staggered_eligibility": "entry >= original fork+2, after both arrivals are visible",
            "selection": "all eligible entries, including delayed entries; one checkpoint per saved arrival continuation",
            "preservation": "actual focal entry action and all prior native reasoning/observations unchanged",
            "withdraw_one": "first original companion SWITCHes back at entry; resumes majority following",
            "withdraw_both": "both original companions SWITCH back simultaneously at entry",
            "withdraw_consecutive": "first returns at entry; second at entry+1 regardless of focal response",
            "ordering": "original companion arrival order, with agent index breaking simultaneous-arrival ties",
            "remaining_companions": "STAY through R14; all other followers use majority of other nine",
            "shared_response": "consecutive withdrawal inherits the completed withdraw-one parent's genuine entry+1 decision",
            "first_new_response": "entry+1 for one/both withdrawal; entry+2 for consecutive withdrawal",
            "control": "reuse original arrival continuation with support retained",
            "response_repetitions": 1, "no_early_stopping": True}}


CONTRACT_SHA256 = fingerprint(contract())
# The new intervention owns this contract; upstream scientific contracts stay frozen.
EXPECTED_CONTRACT_SHA256 = "5cc9a2d29aa7b88f186d7135bc58b007fbf730ca194a9a237bf09129abd0ed12"
EXPECTED_PARENT_MANIFEST_FINGERPRINT = "256fc1d2015f2dbff4ea0383469fa799e28b75f3897a956da461fb63ee2b38bc"
if CONTRACT_SHA256 != EXPECTED_CONTRACT_SHA256:
    raise ValueError("withdrawal scientific contract changed")


def source_readers():
    from scripts.experiments.control.probes import run_gemma4_scripted_explorer_v1 as one
    from scripts.experiments.control.probes import run_gemma4_two_scripted_explorers_v1 as two
    from scripts.experiments.control.probes import run_gemma4_staggered_scripted_explorers_v1 as staggered
    return dict(zip(FAMILIES, (one, two, staggered)))


def source_roots():
    readers = source_readers()
    return {"one": baseline.RAW_ROOT/baseline.DEFAULT_TAG,
        "two": readers["two"].design.RAW_ROOT/"two-scripted-explorers-wrong-side-v1-h100-r1",
        "staggered": readers["staggered"].design.RAW_ROOT/"staggered-scripted-explorers-wrong-side-v1-h100-r1"}


def select_entry(row, family):
    text = row[f"{family}_first_entry_round"]
    if text in (None, ""):
        return None, "no_postcue_entry"
    entry, fork = int(text), int(row["fork_round"])
    if not fork < entry <= 14:
        raise ValueError("entry is outside its postcue window")
    if entry > 12:
        return None, "insufficient_two_decision_followup"
    if family == "staggered" and entry < fork+2:
        return None, "entry_before_second_arrival_visible"
    return entry, "eligible"


def tasks(manifest):
    children = [Task(p["entry_id"], arm) for p in manifest["parents"]
                for arm in (("withdraw_one",) if p["source_family"] == "one" else ARMS)]
    return tuple(sorted(children, key=lambda t: hashlib.sha256(f"{EXPERIMENT_ID}:{t.task_id}".encode()).digest()))


def parent_for(task, definition):
    return next(p for p in definition["parent_manifest"]["parents"] if p["entry_id"] == task.parent_id)


def original_task(parent):
    return baseline.Task(**parent["source_task"])


def generated_calls(task, parent):
    return 14-parent["entry_round"]-int(task.arm == "withdraw_consecutive")


def audit(manifest):
    parents = manifest["parents"]
    counts = dict(Counter(p["source_family"] for p in parents))
    if counts != EXPECTED_PARENTS or len({p["entry_id"] for p in parents}) != 778:
        raise ValueError("withdrawal selection differs from the approved 53/352/373 histories")
    by_id = {p["entry_id"]: p for p in parents}
    schedule = tasks(manifest)
    calls = sum(generated_calls(t, by_id[t.parent_id]) for t in schedule)
    if len(schedule) != EXPECTED_TASKS or len({t.task_id for t in schedule}) != EXPECTED_TASKS or calls != EXPECTED_CALLS:
        raise ValueError("withdrawal task/call budget differs from 2228/13948")
    return {"parent_histories": 778, "parents_by_family": counts, "new_continuations": len(schedule),
            "reused_controls": 778, "generated_llm_calls": calls,
            "original_baseline_games": len({p["original_baseline_id"] for p in parents}),
            "shared_seed_blocks": len({p["seed"] for p in parents})}


def validate_entry(parent, game):
    task = original_task(parent)
    if any(parent[k] != getattr(task, k) for k in ("support", "replicate", "seed", "fork_round")):
        raise ValueError("entry task metadata differs")
    if game["task"] != parent["source_task"] or game["task_id"] != parent["source_task_id"]:
        raise ValueError("wrong source continuation")
    a, correct, e = game["config"]["focal_agent"], game["correct_bit"], parent["entry_round"]
    first = next((r for r in range(task.fork_round+1, 15) if game["rounds"][r]["votes"][a] == correct), None)
    if first != e or e > 12 or (parent["source_family"] == "staggered" and e < task.fork_round+2):
        raise ValueError("entry checkpoint is outside approved eligibility")
    companions = [game["explorer_agent"]] if parent["source_family"] == "one" else game["explorer_agents"]
    if companions != parent["companions"] or len(companions) != (1 if parent["source_family"] == "one" else 2):
        raise ValueError("wrong original scripted companions")
    if (game["rounds"][e-1]["votes"][a] == correct or
        any(game["rounds"][e-1]["votes"][c] != correct for c in companions) or
        game["rounds"][e]["calls"][a]["action"] != "switch"):
        raise ValueError("entry does not switch toward existing correct companions")
    if fingerprint(game["rounds"][:e]) != parent["population_prefix_sha256"] or fingerprint(
            history_for_agent(game["rounds"][:e+1], a)) != parent["focal_history_sha256"]:
        raise ValueError("entry population/private history changed")


def prepare_parents(comparison, output):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("prepare and validate saved parents on a CPU Slurm allocation")
    comparison = comparison.resolve()
    prov = json.loads((comparison/"provenance.json").read_text())
    comparison_inputs = {str(comparison/"provenance.json"): file_sha256(comparison/"provenance.json")}
    for name, expected in prov["outputs"].items():
        if file_sha256(comparison/name) != expected:
            raise ValueError("pinned comparison hash mismatch")
        comparison_inputs[str(comparison/name)] = expected
    with (comparison/"matched-histories.csv").open(newline="") as stream:
        matched = list(csv.DictReader(stream))
    with (comparison/"coverage.csv").open(newline="") as stream:
        coverage = {(r["condition"], r["task_id"]): r for r in csv.DictReader(stream) if r["status"] == "valid"}
    if len(matched) != 2182 or len({r["task_id"] for r in matched}) != 2182:
        raise ValueError("require the complete 2182-fork comparison")
    inputs = {r["path"]: r["sha256"] for r in prov["inputs"]}
    readers, roots, sources, inventories = source_readers(), source_roots(), {}, {}
    for family in FAMILIES:
        path = roots[family]/"definition.json"
        if inputs.get(str(path)) != file_sha256(path):
            raise ValueError("source definition differs from pinned comparison")
        definition = json.loads(path.read_text())
        module = readers[family]
        expected = module.design.descriptor() if family == "one" else module.design.descriptor(definition["baseline_manifest"].get("fork_selection"))
        if any(definition.get(k) != v for k, v in expected.items()):
            raise ValueError("upstream scientific/serving contract changed")
        sources[family] = {"root": str(roots[family]), "definition_path": str(path), "sha256": file_sha256(path)}
        inventories[family] = module.Inventory(roots[family], definition)
    parents, exclusions = [], Counter()
    for row in matched:
        for family in FAMILIES:
            e, reason = select_entry(row, family)
            exclusions[reason] += 1
            if e is None:
                continue
            task = baseline.Task("explorer", *(int(row[k]) for k in ("support", "replicate", "seed", "fork_round")))
            found, errors = inventories[family].lookup(task)
            if not found:
                raise ValueError(f"source failed its existing artifact validator: {task.task_id}: {errors}")
            path, game = found
            source = coverage[family, task.task_id]
            if str(path) != source["artifact_path"] or file_sha256(path) != source["artifact_sha256"]:
                raise ValueError("validated parent differs from frozen coverage")
            a = game["config"]["focal_agent"]
            parent = {"entry_id": f"{family}/{task.task_id}/entry-{e:02d}", "source_family": family,
                "source_task": asdict(task), "source_task_id": task.task_id,
                "original_baseline_id": task.baseline().task_id,
                **{k: getattr(task, k) for k in ("support", "replicate", "seed", "fork_round")},
                "entry_round": e, "source_path": str(path.resolve()), "source_sha256": file_sha256(path),
                "companions": [game["explorer_agent"]] if family == "one" else game["explorer_agents"],
                "population_prefix_sha256": fingerprint(game["rounds"][:e]),
                "focal_history_sha256": fingerprint(history_for_agent(game["rounds"][:e+1], a))}
            validate_entry(parent, game)
            parents.append(parent)
    value = {"experiment_id": EXPERIMENT_ID, "contract_sha256": CONTRACT_SHA256,
        "comparison_inputs": comparison_inputs, "sources": sources,
        "parents": sorted(parents, key=lambda p: p["entry_id"]), "selection_counts": dict(exclusions)}
    value["audit"] = audit(value)
    if output.exists() and json.loads(output.read_text()) != value:
        raise ValueError("existing parent manifest differs; preserve it")
    if not output.exists():
        atomic_json(output, value)
    return {"parent_manifest": str(output.resolve()), "sha256": file_sha256(output), **value["audit"]}


def validate_manifest(manifest):
    if fingerprint(manifest) != EXPECTED_PARENT_MANIFEST_FINGERPRINT:
        raise ValueError("withdrawal saved-parent cohort changed")
    if manifest.get("experiment_id") != EXPERIMENT_ID or manifest.get("contract_sha256") != CONTRACT_SHA256:
        raise ValueError("withdrawal parent manifest identity changed")
    if audit(manifest) != manifest["audit"]:
        raise ValueError("withdrawal manifest count audit changed")
    for path, expected in manifest["comparison_inputs"].items():
        if file_sha256(Path(path)) != expected:
            raise ValueError("pinned comparison bytes changed")
    for source in manifest["sources"].values():
        if file_sha256(Path(source["definition_path"])) != source["sha256"]:
            raise ValueError("pinned upstream definition changed")


def descriptor(manifest):
    return {"experiment_id": EXPERIMENT_ID, "protocol": PROTOCOL_ID,
        "contract": contract(), "contract_sha256": CONTRACT_SHA256,
        "serving": serving_metadata(), "model_revision": MODEL_REVISION,
        "parent_manifest": manifest, "schedule_sha256": fingerprint([asdict(t) for t in tasks(manifest)]),
        "schedule_audit": audit(manifest)}
