"""Fork each saved Gemma minority decision and withdraw scripted support."""
from __future__ import annotations

import copy
from dataclasses import asdict
import json
from pathlib import Path
import re

from . import gemma_scripted_support_withdrawal_sweep as design
from . import gemma_two_scripted_explorers_engine as shared
from .core import ExperimentError
from .experiment import majority_follower_action
from .gemma_masked_explorer import history_for_agent


class CampaignHalted(ExperimentError):
    pass


def client_for(task, definition, base_url):
    return shared.client_for(design.original_task(design.checkpoint_for(task, definition)), base_url)


def request_for(votes, parent, round_number):
    return shared.request_for(votes, design.original_task(parent), round_number)


def withdrawal_rounds(task, parent):
    r, agents = parent["checkpoint_round"], parent["companions"]
    if task.arm == "withdraw_one":
        return {agents[0]: r}
    if task.arm == "withdraw_both":
        return {a: r for a in agents}
    if task.arm == "withdraw_consecutive":
        return {agents[0]: r, agents[1]: r + 1}
    raise ValueError("unknown withdrawal arm")


def make_round(votes, task, parent, round_number, focal_call):
    original = design.original_task(parent)
    pop = design.entry_design.baseline.population(original)
    withdrawals, calls = withdrawal_rounds(task, parent), []
    for agent in range(10):
        if agent == pop.focal_index:
            calls.append(copy.deepcopy(focal_call))
            continue
        agree, disagree = shared.counts(votes, agent)
        if agent == pop.source_index:
            action, policy = "stay", "fixed_correct_source"
        elif agent in withdrawals and round_number == withdrawals[agent]:
            if votes[agent] != pop.correct_bit:
                raise ValueError("withdrawing scripted companion is not currently correct")
            action, policy = "switch", "scripted_support_withdrawal"
        elif agent in parent["companions"] and (agent not in withdrawals or round_number < withdrawals[agent]):
            action, policy = "stay", "retained_scripted_companion"
        else:
            action, policy = majority_follower_action(agree, disagree), "majority_of_other_nine"
        calls.append({"agent": agent, "is_source": agent == pop.source_index,
            "decision_type": "scripted", "policy": policy, "agree_count": agree,
            "disagree_count": disagree, "action": action})
    calls.sort(key=lambda row: row["agent"])
    actions = {c["agent"]: c["action"] for c in calls}
    updated = [1-v if actions[a] == "switch" else v for a, v in enumerate(votes)]
    correct = sum(v == pop.correct_bit for v in updated)
    return {"round": round_number,
        "origin": "scripted_support_withdrawal" if round_number in withdrawals.values() else "synchronous_action",
        "votes": updated, "correct_support": correct, "calls": calls,
        "switches": sum(c["action"] == "switch" for c in calls), "unanimous": len(set(updated)) == 1,
        "correct_consensus": correct == 10}


def source_reference(parent, source):
    path = Path(parent["source_path"])
    if design.file_sha256(path) != parent["source_sha256"]:
        raise ValueError("original arrival trajectory changed")
    design.validate_checkpoint(parent, source)
    return {k: parent[k] for k in ("checkpoint_id", "source_path", "source_sha256", "checkpoint_round",
        "population_prefix_sha256", "focal_history_sha256")}


def shared_reference(task, definition, parent, source, dependency):
    if task.dependency() is None:
        if dependency is not None:
            raise ValueError("unexpected shared-response parent")
        return None
    if dependency is None:
        raise ValueError("consecutive withdrawal requires withdraw-one's completed first response")
    path, value = dependency
    r, a = parent["checkpoint_round"], source["config"]["focal_agent"]
    current_task = asdict(task.dependency())
    legacy_task = {"parent_id": parent["source_parent_id"], "arm": "withdraw_one"}
    if (value.get("task") != current_task and
            not (r == parent["entry_round"] and value.get("task") == legacy_task)):
        raise ValueError("shared response parent is not this checkpoint's withdraw-one arm")
    if value.get("status") != "complete" or value.get("checkpoint_round", value.get("entry_round")) != r:
        raise ValueError("shared response parent is incomplete or from a different checkpoint")
    if len(value.get("rounds", [])) <= r + 1:
        raise ValueError("shared response parent lacks the first post-fork decision")
    call = value["rounds"][r + 1]["calls"][a]
    if any(call.get(k) != v for k, v in request_for(value["rounds"][r]["votes"], parent, r + 1).items()):
        raise ValueError("shared response parent has a different focal observation")
    if value["rounds"][r + 1] != make_round(value["rounds"][r]["votes"],
            design.Task(task.checkpoint_id, "withdraw_one"), parent, r + 1, call):
        raise ValueError("shared response parent population update differs")
    return {"task_id": task.dependency().task_id, "path": str(path.resolve()),
        "sha256": design.file_sha256(path), "shared_round": r + 1,
        "focal_history_sha256": design.fingerprint(history_for_agent(value["rounds"][:r + 2], a))}


def summary_for(game):
    task = design.Task(**game["task"])
    r, a = game["checkpoint_round"], game["config"]["focal_agent"]
    generated_start = r + (2 if task.arm == "withdraw_consecutive" else 1)
    generated = [row["calls"][a] for row in game["rounds"][generated_start:]]
    inherited = [row["calls"][a] for row in game["rounds"][1:generated_start]]
    return {"generated_llm_calls": len(generated), "inherited_llm_calls": len(inherited),
        "shared_generated_parent_calls": int(task.arm == "withdraw_consecutive"),
        "generated_request_rounds": list(range(generated_start, r + 3)),
        "total_usage": {k: sum(c["usage"][k] for c in generated) for k in shared.USAGE_FIELDS},
        "inherited_usage": {k: sum(c["usage"][k] for c in inherited) for k in shared.USAGE_FIELDS},
        "termination_reason": "two_followup_decisions"}


def initial_game(task, definition, source, dependency, *, job_id, code_commit, attempt_tag=None):
    parent = design.checkpoint_for(task, definition)
    r, a = parent["checkpoint_round"], source["config"]["focal_agent"]
    source_ref = source_reference(parent, source)
    inherited = shared_reference(task, definition, parent, source, dependency)
    game = {"artifact_schema": design.EXPERIMENT_ID, "experiment_id": design.EXPERIMENT_ID,
        "protocol": design.PROTOCOL_ID, "status": "in_progress", "task": asdict(task), "task_id": task.task_id,
        "config": copy.deepcopy(source["config"]), "seed": parent["seed"],
        "source_index": source["source_index"], "correct_bit": source["correct_bit"],
        "contract_sha256": design.CONTRACT_SHA256, "definition_sha256": design.fingerprint(definition),
        "serving": design.serving_metadata(), "job_id": job_id, "code_commit": code_commit,
        "attempt_tag": attempt_tag, "parent": source_ref, "shared_response_parent": inherited,
        "checkpoint_id": parent["checkpoint_id"], "checkpoint_round": r,
        "companion_agents": parent["companions"],
        "withdrawal_rounds": {str(k): v for k, v in withdrawal_rounds(task, parent).items()},
        "rounds": copy.deepcopy(source["rounds"][:r])}
    game["rounds"].append(make_round(game["rounds"][-1]["votes"], task, parent, r,
                                      source["rounds"][r]["calls"][a]))
    if design.fingerprint(history_for_agent(game["rounds"], a)) != parent["focal_history_sha256"]:
        raise ValueError("Gemma's actual checkpoint action/native reasoning was overwritten")
    previous_id = None
    if inherited is not None:
        call = dependency[1]["rounds"][r + 1]["calls"][a]
        if any(call.get(k) != v for k, v in request_for(game["rounds"][-1]["votes"], parent, r + 1).items()):
            raise ValueError("shared first response request differs")
        game["rounds"].append(make_round(game["rounds"][-1]["votes"], task, parent, r + 1, call))
        if design.fingerprint(history_for_agent(game["rounds"], a)) != inherited["focal_history_sha256"]:
            raise ValueError("shared first response/native trace differs")
    return game, previous_id


def play(task, path, definition, *, source, dependency, client, job_id, code_commit,
         attempt_tag=None, should_abort=lambda: False):
    parent = design.checkpoint_for(task, definition)
    game, _ = initial_game(task, definition, source, dependency, job_id=job_id,
        code_commit=code_commit, attempt_tag=attempt_tag)
    design.atomic_json(path, game)
    a, r = game["config"]["focal_agent"], game["checkpoint_round"]
    previous_id = client.restore_history(history_for_agent(game["rounds"], a))
    for round_number in range(len(game["rounds"]), r + 3):
        if should_abort():
            game.update(status="interrupted", error="campaign halted between decisions")
            design.atomic_json(path, game)
            raise CampaignHalted(game["error"])
        request = request_for(game["rounds"][-1]["votes"], parent, round_number)
        game["pending_round"] = {"round": round_number, "request": request,
            "history_sha256": design.fingerprint(history_for_agent(game["rounds"], a))}
        design.atomic_json(path, game)
        try:
            response = client.create_action(instructions=request["instructions"], prompt=request["prompt"],
                previous_response_id=previous_id, round_number=round_number)
            call = {**request, "action": response.action, "response_id": response.response_id,
                "usage": asdict(response.usage), "reasoning_summaries": list(response.reasoning_summaries)}
            shared.validate_focal_call(call)
        except Exception as exc:
            game.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            if hasattr(exc, "evidence"):
                game["failure_evidence"] = exc.evidence
            design.atomic_json(path, game)
            raise
        previous_id = response.response_id
        game["rounds"].append(make_round(game["rounds"][-1]["votes"], task, parent, round_number, call))
        game.pop("pending_round")
        design.atomic_json(path, game)
        print(f"{task.task_id} R{round_number}: action={call['action']} correct_support="
              f"{game['rounds'][-1]['correct_support']}/10", flush=True)
    game.update(status="complete", summary=summary_for(game))
    validate_game(game, task, definition, source=source, dependency=dependency)
    design.atomic_json(path, game)
    return game


def validate_game(value, task, definition, *, source, dependency=None):
    game = json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else value
    parent = design.checkpoint_for(task, definition)
    if task not in design.tasks(definition["checkpoint_manifest"]):
        raise ValueError("task is outside the frozen per-round schedule")
    expected, _ = initial_game(task, definition, source, dependency, job_id=game.get("job_id"),
        code_commit=game.get("code_commit"), attempt_tag=game.get("attempt_tag"))
    for key, expected_value in expected.items():
        if key not in ("status", "rounds") and game.get(key) != expected_value:
            raise ValueError(f"per-round withdrawal identity/provenance mismatch: {key}")
    if (game.get("status") != "complete" or not re.fullmatch(r"[0-9a-f]{40}", game.get("code_commit", ""))
            or not isinstance(game.get("job_id"), str) or not game["job_id"]):
        raise ValueError("incomplete game or missing code/job provenance")
    rounds, r = game.get("rounds", []), parent["checkpoint_round"]
    inherited_length = len(expected["rounds"])
    if (len(rounds) != r + 3 or "pending_round" in game
            or rounds[:inherited_length] != expected["rounds"]):
        raise ValueError("wrong prefix or follow-up horizon; exactly two responses are required")
    a, correct = source["config"]["focal_agent"], source["correct_bit"]
    for round_number in (r + 1, r + 2):
        row = rounds[round_number]
        if len(row.get("calls", [])) != 10 or [c.get("agent") for c in row["calls"]] != list(range(10)):
            raise ValueError("one ordered call per participant is required")
        call = row["calls"][a]
        if any(call.get(k) != v for k, v in request_for(rounds[round_number - 1]["votes"], parent, round_number).items()):
            raise ValueError("Gemma count, seed, or canonical prompt mismatch")
        shared.validate_focal_call(call)
        if row != make_round(rounds[round_number - 1]["votes"], task, parent, round_number, call):
            raise ValueError("withdrawal timing or synchronous update differs")
        if any(type(v) is not int or v not in (0, 1) for v in row["votes"]):
            raise ValueError("invalid population state")
        if row["votes"][source["source_index"]] != correct:
            raise ValueError("informed source moved")
    if game.get("summary") != summary_for(game):
        raise ValueError("request/token accounting differs")
    expected_calls = 1 if task.arm == "withdraw_consecutive" else 2
    if game["summary"]["generated_llm_calls"] != expected_calls:
        raise ValueError("generated request count differs")
    return game
