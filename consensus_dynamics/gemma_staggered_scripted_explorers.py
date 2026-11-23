"""Two consecutive scripted departures paired to the frozen one-Gemma baselines."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from . import gemma_scripted_explorer as baseline_design
from .experiment import ACTION_FORMAT, assigned_initial_prompt, observation_prompt
from .gemma_scripted_fork_selection import build_selection, selection_descriptor

EXPERIMENT_ID = "gemma4_staggered_scripted_explorers_v1"
PROTOCOL_ID = "relative_feedback_stay_switch_individual_objective_v2_staggered_scripted_explorers_v1"
DEFAULT_TAG = "staggered-scripted-explorers-v1-h100-r1"
MODEL_KEY = baseline_design.MODEL_KEY
MODEL_REVISION = baseline_design.MODEL_REVISION
SUPPORTS, SEEDS, REPLICATES = baseline_design.SUPPORTS, baseline_design.SEEDS, baseline_design.REPLICATES
FORK_ROUNDS = baseline_design.FORK_ROUNDS
EXPLORER_COUNT = 2
Task = baseline_design.Task
tasks = baseline_design.tasks
population = baseline_design.population
instructions = baseline_design.instructions
prompt = baseline_design.prompt
serving_config = baseline_design.serving_config
serving_metadata = baseline_design.serving_metadata
file_sha256 = baseline_design.file_sha256
fingerprint = baseline_design.fingerprint
atomic_json = baseline_design.atomic_json
RAW_ROOT = baseline_design.REPOSITORY_ROOT/"vllm-results"/EXPERIMENT_ID
RESULTS_ROOT = baseline_design.REPOSITORY_ROOT/"results"/"gemma4-staggered-scripted-explorers-v1"
BASELINE_MANIFEST = RESULTS_ROOT/"baseline-inputs-v1.json"
BASELINE_ROOT = baseline_design.RAW_ROOT/baseline_design.DEFAULT_TAG


def contract():
    rules = {**baseline_design.RULES,
        "intervention": "select two lowest-index wrong-majority followers before fork; first SWITCHes at fork, second follows majority until SWITCH at fork+1; each STAYs thereafter through R14",
        "scripted_explorer_count": EXPLORER_COUNT,
        "scripted_departure_round_offsets": [0,1],
        "first_and_second_visible_decisions": "fork+1 and fork+2; second response unobserved for fork 13 within R0--R14",
        "baseline": "reuse all 200 validated one-Gemma baselines from gemma4_scripted_explorer_v1",
        "generated_baselines": 0,
        "task_order": "unchanged one-explorer fork schedule and order for matched comparisons"}
    return {"experiment_id": EXPERIMENT_ID, "protocol": PROTOCOL_ID, "rules": rules,
        "instructions": instructions(), "action_format": ACTION_FORMAT,
        "observations": {f"{kind}/{a}": fn(a,9-a)
            for kind,fn in (("initial",assigned_initial_prompt),("later",observation_prompt)) for a in range(10)}}


CONTRACT_SHA256 = fingerprint(contract())
EXPECTED_CONTRACT_SHA256 = "0efbe32aa5872bd8b9fc0eed470c5fa5687e22076cd26c10bb75c28321cecd51"
if CONTRACT_SHA256 != EXPECTED_CONTRACT_SHA256:
    raise ValueError("staggered-explorer scientific or canonical prompt contract changed")


def descriptor(fork_selection=None):
    value = {"experiment_id": EXPERIMENT_ID, "contract_sha256": CONTRACT_SHA256,
        "contract": contract(), "supports": list(SUPPORTS), "seeds": list(SEEDS),
        "baseline_games": 200, "generated_baseline_games": 0,
        "explorer_continuations": 2600, "expected_generated_llm_calls": 18200,
        "second_response_observed_continuations": 2400, "second_response_censored_continuations": 200,
        "serving": serving_metadata(), "model_revision": MODEL_REVISION,
        "schedule_sha256": fingerprint([asdict(t) for t in tasks("branches")])}
    if fork_selection is not None:
        value.update(selection_descriptor(fork_selection, value))
        value.update({key: fork_selection[key] for key in (
            "second_response_observed_continuations", "second_response_censored_continuations")})
    return value


def audit_schedule():
    audit = baseline_design.audit_schedule()
    calls = sum(14-t.fork_round for t in tasks("branches"))
    if calls != 18200 or len(tasks("branches")) != 2600:
        raise ValueError("staggered-explorer schedule changed")
    return {"reused_baseline_assignments": audit["baseline_assignments"],
        "unique_continuations": 2600, "generated_llm_calls": calls, "explorers_per_continuation": 2,
        "second_response_observed_continuations": 2400, "second_response_censored_continuations": 200}


def prepare_baselines(output: Path, source_root: Path, fork_eligibility="all"):
    """Validate and pin existing parent bytes on a CPU Slurm node; never copy games."""
    import os
    from scripts.experiments.control.probes.run_gemma4_scripted_explorer_v1 import Inventory
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("baseline preparation must run inside Slurm")
    definition_path = source_root.resolve()/"definition.json"
    definition = json.loads(definition_path.read_text())
    if any(definition.get(k) != v for k,v in baseline_design.descriptor().items()):
        raise ValueError("source cohort differs from the frozen one-explorer design")
    inventory = Inventory(source_root, definition)
    parents, games = [], {}
    for task in tasks("baseline"):
        found, errors = inventory.lookup(task)
        if not found:
            raise ValueError(f"missing validated baseline {task.task_id}: {errors}")
        path, game = found
        games[task.task_id] = game
        parents.append({"task_id": task.task_id, "path": str(path.resolve()), "sha256": file_sha256(path)})
    value = {"experiment_id": EXPERIMENT_ID, "baseline_experiment_id": baseline_design.EXPERIMENT_ID,
        "source_definition_path": str(definition_path), "source_definition_sha256": file_sha256(definition_path),
        "parent_count": len(parents), "parents": parents}
    if fork_eligibility != "all":
        value["fork_selection"] = build_selection(tasks("branches"), games, fork_eligibility, fingerprint)
    if output.exists() and json.loads(output.read_text()) != value:
        raise ValueError("existing baseline manifest differs; preserve it and use a new manifest")
    if not output.exists():
        atomic_json(output, value)
    return {"baseline_manifest": str(output.resolve()), "sha256": file_sha256(output),
        "parent_count": len(parents), "contract_sha256": CONTRACT_SHA256,
        "fork_eligibility": fork_eligibility,
        "selected_continuations": value.get("fork_selection", {}).get("selected_count", 2600)}
