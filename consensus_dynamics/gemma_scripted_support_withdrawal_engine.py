"""Synchronous withdrawals with real focal entry and shared first-response replay."""
from __future__ import annotations

import copy
from dataclasses import asdict
import json
from pathlib import Path
import re

from . import gemma_scripted_support_withdrawal as design
from . import gemma_two_scripted_explorers_engine as shared
from .core import ExperimentError
from .experiment import majority_follower_action
from .gemma_masked_explorer import history_for_agent


class CampaignHalted(ExperimentError):
    pass


def client_for(task, definition, base_url):
    return shared.client_for(design.original_task(design.parent_for(task, definition)), base_url)


def request_for(votes, parent, round_number):
    return shared.request_for(votes, design.original_task(parent), round_number)


def withdrawal_rounds(task, parent):
    e, agents = parent["entry_round"], parent["companions"]
    if task.arm == "withdraw_one":
        return {agents[0]: e}
    if task.arm == "withdraw_both" and len(agents) == 2:
        return {a: e for a in agents}
    if task.arm == "withdraw_consecutive" and len(agents) == 2:
        return {agents[0]: e, agents[1]: e+1}
    raise ValueError("withdrawal arm does not match available companions")


def make_round(votes, task, parent, round_number, focal_call):
    pop = design.baseline.population(design.original_task(parent))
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
                raise ValueError("withdrawing companion is not in the correct minority")
            action, policy = "switch", "scripted_support_withdrawal"
        elif agent in parent["companions"] and (agent not in withdrawals or round_number < withdrawals[agent]):
            action, policy = "stay", "retained_scripted_companion"
        else:
            action, policy = majority_follower_action(agree, disagree), "majority_of_other_nine"
        calls.append({"agent": agent, "is_source": agent == pop.source_index,
            "decision_type": "scripted", "policy": policy, "agree_count": agree,
            "disagree_count": disagree, "action": action})
    actions = {c["agent"]: c["action"] for c in calls}
    updated = [1-v if actions[a] == "switch" else v for a, v in enumerate(votes)]
    correct = sum(v == pop.correct_bit for v in updated)
    return {"round": round_number,
        "origin": "support_withdrawal" if round_number in withdrawals.values() else "synchronous_action",
        "votes": updated, "correct_support": correct, "calls": calls,
        "switches": sum(c["action"] == "switch" for c in calls), "unanimous": len(set(updated)) == 1,
        "correct_consensus": correct == 10}


def parent_reference(parent, source):
    path = Path(parent["source_path"])
    if design.file_sha256(path) != parent["source_sha256"]:
        raise ValueError("original arrival continuation changed")
    design.validate_entry(parent, source)
    return {k: parent[k] for k in ("entry_id", "source_path", "source_sha256", "entry_round",
                                  "population_prefix_sha256", "focal_history_sha256")}


def shared_reference(task, definition, parent, source, dependency):
    if task.dependency() is None:
        if dependency is not None:
            raise ValueError("unexpected generated parent")
        return None
    if dependency is None:
        raise ValueError("consecutive withdrawal requires a completed withdraw-one parent")
    path, game = dependency
    validate_game(game, task.dependency(), definition, source=source)
    a, e = source["config"]["focal_agent"], parent["entry_round"]
    return {"task_id": task.dependency().task_id, "path": str(path.resolve()),
        "sha256": design.file_sha256(path), "shared_round": e+1,
        "focal_history_sha256": design.fingerprint(history_for_agent(game["rounds"][:e+2], a))}


def summary_for(game):
    task = design.Task(**game["task"])
    start = game["entry_round"]+1+int(task.arm == "withdraw_consecutive")
    a = game["config"]["focal_agent"]
    generated = [r["calls"][a] for r in game["rounds"][start:]]
    inherited = [r["calls"][a] for r in game["rounds"][1:start]]
    return {"generated_llm_calls": len(generated), "inherited_llm_calls": len(inherited),
        "shared_generated_parent_calls": int(task.arm == "withdraw_consecutive"),
        "generated_request_rounds": list(range(start, 15)),
        "total_usage": {k: sum(c["usage"][k] for c in generated) for k in shared.USAGE_FIELDS},
        "inherited_usage": {k: sum(c["usage"][k] for c in inherited) for k in shared.USAGE_FIELDS},
        "termination_reason": "max_rounds"}


def initial_game(task, definition, source, dependency, *, job_id, code_commit, attempt_tag=None):
    parent = design.parent_for(task, definition)
    e, a = parent["entry_round"], source["config"]["focal_agent"]
    ref = parent_reference(parent, source)
    inherited = shared_reference(task, definition, parent, source, dependency)
    game = {"artifact_schema": design.EXPERIMENT_ID, "experiment_id": design.EXPERIMENT_ID,
        "protocol": design.PROTOCOL_ID, "status": "in_progress", "task": asdict(task), "task_id": task.task_id,
        "config": copy.deepcopy(source["config"]), "seed": parent["seed"],
        "source_index": source["source_index"], "correct_bit": source["correct_bit"],
        "contract_sha256": design.CONTRACT_SHA256, "definition_sha256": design.fingerprint(definition),
        "serving": design.serving_metadata(), "job_id": job_id, "code_commit": code_commit,
        "attempt_tag": attempt_tag, "parent": ref, "shared_response_parent": inherited,
        "entry_round": e, "companion_agents": parent["companions"],
        "withdrawal_rounds": {str(k): v for k, v in withdrawal_rounds(task, parent).items()},
        "rounds": copy.deepcopy(source["rounds"][:e])}
    game["rounds"].append(make_round(game["rounds"][-1]["votes"], task, parent, e, source["rounds"][e]["calls"][a]))
    if design.fingerprint(history_for_agent(game["rounds"], a)) != parent["focal_history_sha256"]:
        raise ValueError("entry action/native reasoning was overwritten")
    if inherited is not None:
        call = dependency[1]["rounds"][e+1]["calls"][a]
        if any(call.get(k) != v for k, v in request_for(game["rounds"][-1]["votes"], parent, e+1).items()):
            raise ValueError("shared first-response information is not identical")
        game["rounds"].append(make_round(game["rounds"][-1]["votes"], task, parent, e+1, call))
        if design.fingerprint(history_for_agent(game["rounds"], a)) != inherited["focal_history_sha256"]:
            raise ValueError("shared first response/native trace differs")
    return game


def play(task, path, definition, *, source, dependency, client, job_id, code_commit,
         attempt_tag=None, should_abort=lambda: False):
    parent = design.parent_for(task, definition)
    game = initial_game(task, definition, source, dependency, job_id=job_id, code_commit=code_commit,
                        attempt_tag=attempt_tag)
    design.atomic_json(path, game)
    a = game["config"]["focal_agent"]
    previous_id = client.restore_history(history_for_agent(game["rounds"], a))
    for r in range(len(game["rounds"]), 15):
        if should_abort():
            game.update(status="interrupted", error="campaign halted between decisions")
            design.atomic_json(path, game)
            raise CampaignHalted(game["error"])
        request = request_for(game["rounds"][-1]["votes"], parent, r)
        game["pending_round"] = {"round": r, "request": request,
            "history_sha256": design.fingerprint(history_for_agent(game["rounds"], a))}
        design.atomic_json(path, game)
        try:
            response = client.create_action(instructions=request["instructions"], prompt=request["prompt"],
                                            previous_response_id=previous_id, round_number=r)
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
        game["rounds"].append(make_round(game["rounds"][-1]["votes"], task, parent, r, call))
        game.pop("pending_round")
        design.atomic_json(path, game)
        print(f"{task.task_id} R{r}: action={call['action']} correct_support={game['rounds'][-1]['correct_support']}/10", flush=True)
    game.update(status="complete", summary=summary_for(game))
    validate_game(game, task, definition, source=source, dependency=dependency)
    design.atomic_json(path, game)
    return game


def validate_game(value, task, definition, *, source, dependency=None):
    game = json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else value
    parent = design.parent_for(task, definition)
    if task not in design.tasks(definition["parent_manifest"]):
        raise ValueError("task is outside the frozen withdrawal schedule")
    expected = initial_game(task, definition, source, dependency, job_id=game.get("job_id"),
                            code_commit=game.get("code_commit"), attempt_tag=game.get("attempt_tag"))
    for key, value in expected.items():
        if key not in ("status", "rounds") and game.get(key) != value:
            raise ValueError(f"withdrawal identity/provenance mismatch: {key}")
    if (game.get("status") != "complete" or not re.fullmatch(r"[0-9a-f]{40}", game.get("code_commit", ""))
        or not isinstance(game.get("job_id"), str) or not game["job_id"]):
        raise ValueError("incomplete game or missing code/job provenance")
    rounds = game.get("rounds", [])
    inherited = len(expected["rounds"])
    if len(rounds) != 15 or "pending_round" in game or rounds[:inherited] != expected["rounds"]:
        raise ValueError("incomplete or changed inherited population/decision prefix")
    a, correct = source["config"]["focal_agent"], source["correct_bit"]
    for r in range(parent["entry_round"], 15):
        row = rounds[r]
        if len(row.get("calls", [])) != 10 or [c.get("agent") for c in row["calls"]] != list(range(10)):
            raise ValueError("one ordered call per participant is required")
        call = row["calls"][a]
        if any(call.get(k) != v for k, v in request_for(rounds[r-1]["votes"], parent, r).items()):
            raise ValueError("Gemma count, seed, or canonical prompt mismatch")
        shared.validate_focal_call(call)
        if row != make_round(rounds[r-1]["votes"], task, parent, r, call):
            raise ValueError("withdrawal or synchronous update differs")
        if any(type(v) is not int or v not in (0, 1) for v in row["votes"]) or row["votes"][source["source_index"]] != correct:
            raise ValueError("invalid population state or moved source")
    if game.get("summary") != summary_for(game):
        raise ValueError("inherited/generated token or request accounting differs")
    if game["summary"]["generated_llm_calls"] != design.generated_calls(task, parent):
        raise ValueError("generated request budget differs")
    return game
