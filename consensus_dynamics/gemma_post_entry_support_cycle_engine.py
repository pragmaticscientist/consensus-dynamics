"""Native-history continuations for post-entry arrivals and withdrawals."""
from __future__ import annotations

import copy
from dataclasses import asdict
import json
from pathlib import Path
import re

from . import gemma_post_entry_support_cycle as design
from . import gemma_scripted_explorer_engine as shared
from .core import ExperimentError
from .experiment import majority_follower_action
from .gemma_masked_explorer import history_for_agent


class CampaignHalted(ExperimentError):
    pass


def client_for(task, parent, base_url):
    return shared.client_for(design.original_task(parent), base_url)


def request_for(votes, parent, r):
    return shared.request_for(votes, design.original_task(parent), r)


def schedules(task, parent):
    e, agents = parent["entry_round"], parent["companions"]
    arrivals = {agents[0]: e+1, agents[1]: e+(1 if task.arrival == "together" else 2)}
    departures = {} if task.stage == "arrival" else {
        agents[0]: task.checkpoint, agents[1]: task.checkpoint+(task.departure == "consecutive")}
    return arrivals, departures


def make_round(votes, task, parent, r, focal_call):
    pop = design.baseline.population(design.original_task(parent))
    arrivals, departures = schedules(task, parent)
    calls = []
    for a in range(10):
        if a == pop.focal_index:
            calls.append(copy.deepcopy(focal_call))
            continue
        agree, disagree = shared.counts(votes, a)
        if a == pop.source_index:
            action, policy = "stay", "fixed_correct_source"
        elif a in arrivals and r == arrivals[a]:
            if votes[a] == pop.correct_bit:
                raise ValueError("arriving companion is already correct")
            action, policy = "switch", "post_entry_arrival"
        elif a in departures and r == departures[a]:
            if votes[a] != pop.correct_bit:
                raise ValueError("departing companion is not correct")
            action, policy = "switch", "post_entry_departure"
        elif a in arrivals and arrivals[a] < r and (a not in departures or r < departures[a]):
            action, policy = "stay", "retained_scripted_companion"
        else:
            action, policy = majority_follower_action(agree, disagree), "majority_of_other_nine"
        calls.append({"agent": a, "is_source": a == pop.source_index, "decision_type": "scripted",
                      "policy": policy, "agree_count": agree, "disagree_count": disagree, "action": action})
    next_votes = [1-v if calls[a]["action"] == "switch" else v for a, v in enumerate(votes)]
    correct = next_votes.count(pop.correct_bit)
    return {"round": r, "origin": "post_entry_support_cycle", "votes": next_votes,
        "correct_support": correct, "calls": calls, "switches": sum(c["action"] == "switch" for c in calls),
        "unanimous": len(set(next_votes)) == 1, "correct_consensus": correct == 10}


def eligibility(task, parent, source):
    if task.stage == "arrival":
        return True, "eligible"
    e, q = parent["entry_round"], task.checkpoint
    if q not in range(e+(2 if task.arrival == "together" else 3), 13):
        return False, "outside_visible_two_response_window"
    a, correct = source["config"]["focal_agent"], source["correct_bit"]
    if any(row["votes"][a] != correct for row in source["rounds"][e:q+1]):
        return False, "returned_before_checkpoint"
    if any(source["rounds"][r]["votes"].count(correct) >= 5 or
           any(source["rounds"][r]["votes"][c] != correct for c in parent["companions"])
           for r in (q-1, q)):
        return False, "supporters_not_present_in_strict_minority"
    return True, "eligible"


def initial_game(task, parent, definition, source, source_path, *, job_id, code_commit, attempt_tag=None):
    if task.arrival not in design.ARRIVALS or (task.stage == "withdrawal" and task.departure not in design.DEPARTURES):
        raise ValueError("unknown intervention pattern")
    eligible, reason = eligibility(task, parent, source)
    if not eligible:
        raise ValueError(f"ineligible checkpoint: {reason}")
    cut = parent["entry_round"]+1 if task.stage == "arrival" else task.checkpoint
    a = source["config"]["focal_agent"]
    rounds = copy.deepcopy(source["rounds"][:cut])
    call = copy.deepcopy(source["rounds"][cut]["calls"][a])
    if any(call.get(k) != v for k, v in request_for(rounds[-1]["votes"], parent, cut).items()):
        raise ValueError("unaffected inherited focal request differs")
    rounds.append(make_round(rounds[-1]["votes"], task, parent, cut, call))
    if history_for_agent(rounds, a) != history_for_agent(source["rounds"][:cut+1], a):
        raise ValueError("inherited native action/reasoning history changed")
    return {"artifact_schema": design.EXPERIMENT_ID, "experiment_id": design.EXPERIMENT_ID,
        "protocol": design.PROTOCOL_ID, "status": "in_progress", "task": asdict(task), "task_id": task.task_id,
        "config": copy.deepcopy(source["config"]), "seed": parent["seed"],
        "source_index": source["source_index"], "correct_bit": source["correct_bit"],
        "contract_sha256": design.CONTRACT_SHA256, "definition_sha256": design.fingerprint(definition),
        "serving": design.serving_metadata(), "job_id": job_id, "code_commit": code_commit,
        "attempt_tag": attempt_tag, "entry_round": parent["entry_round"], "companions": parent["companions"],
        "inherited_through_round": cut, "parent_artifact": {"path": str(source_path),
            "sha256": design.file_sha256(Path(source_path))}, "rounds": rounds}


def summary_for(game):
    a, cut = game["config"]["focal_agent"], game["inherited_through_round"]
    calls = [r["calls"][a] for r in game["rounds"][1:]]
    return {"generated_llm_calls": 14-cut, "inherited_llm_calls": cut,
        "total_usage": {k: sum(c["usage"][k] for c in calls[cut:]) for k in shared.USAGE_FIELDS},
        "inherited_usage": {k: sum(c["usage"][k] for c in calls[:cut]) for k in shared.USAGE_FIELDS},
        "termination_reason": "max_rounds"}


def play(task, path, definition, *, parent, source, source_path, client, job_id, code_commit,
         attempt_tag=None, should_abort=lambda: False):
    game = initial_game(task, parent, definition, source, source_path,
                        job_id=job_id, code_commit=code_commit, attempt_tag=attempt_tag)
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
    game.update(status="complete", summary=summary_for(game))
    validate_game(game, task, parent, definition, source=source, source_path=source_path)
    design.atomic_json(path, game)
    return game


def validate_game(value, task, parent, definition, *, source, source_path):
    game = json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else value
    expected = initial_game(task, parent, definition, source, source_path, job_id=game.get("job_id"),
                            code_commit=game.get("code_commit"), attempt_tag=game.get("attempt_tag"))
    for key, val in expected.items():
        if key not in ("status", "rounds") and game.get(key) != val:
            raise ValueError(f"support-cycle identity/provenance mismatch: {key}")
    if (game.get("status") != "complete" or "pending_round" in game or
        not re.fullmatch(r"[0-9a-f]{40}", game.get("code_commit", "")) or not game.get("job_id")):
        raise ValueError("incomplete game or missing execution provenance")
    rows, inherited = game.get("rounds", []), len(expected["rounds"])
    if len(rows) != 15 or rows[:inherited] != expected["rounds"]:
        raise ValueError("incomplete/altered native prefix")
    a = game["config"]["focal_agent"]
    for r in range(game["inherited_through_round"], 15):
        row = rows[r]
        if len(row.get("calls", [])) != 10 or [c.get("agent") for c in row["calls"]] != list(range(10)):
            raise ValueError("one ordered call per participant required")
        call = row["calls"][a]
        if any(call.get(k) != v for k, v in request_for(rows[r-1]["votes"], parent, r).items()):
            raise ValueError("canonical count/prompt/seed differs")
        shared.validate_focal_call(call)
        if row != make_round(rows[r-1]["votes"], task, parent, r, call):
            raise ValueError("scripted timing or synchronous update differs")
        if row["votes"][game["source_index"]] != game["correct_bit"]:
            raise ValueError("fixed source moved")
    if game.get("summary") != summary_for(game) or game["summary"]["generated_llm_calls"] != design.generated_calls(task, parent):
        raise ValueError("generated/inherited accounting differs")
    return game
