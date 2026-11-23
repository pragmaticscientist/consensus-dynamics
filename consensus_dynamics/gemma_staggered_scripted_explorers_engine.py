"""Consecutive scripted departures with synchronous updates and native focal history."""
from __future__ import annotations

import copy
from dataclasses import asdict
import json
from pathlib import Path
import re

from . import gemma_staggered_scripted_explorers as design
from . import gemma_scripted_explorer_engine as baseline_engine
from .core import ExperimentError
from .gemma_scripted_fork_selection import require_eligible
from .experiment import majority_follower_action
from .gemma_masked_explorer import history_for_agent
from .vllm import VLLMStaySwitchClient
from .vllm_activation import request_seed_for_round
from .vllm_model_registry import VLLM_MODEL_SPECS

USAGE_FIELDS = ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens")


class CampaignHalted(ExperimentError):
    """Stop an in-flight continuation after a confirmed campaign/server failure."""


def client_for(task, base_url):
    spec = VLLM_MODEL_SPECS[design.MODEL_KEY]
    return VLLMStaySwitchClient(base_url=base_url, model=spec.served_model,
        sampling_seed=task.seed, agent_index=design.population(task).focal_index,
        **design.serving_metadata()["sampling"], max_output_tokens=spec.max_output_tokens,
        thinking=spec.thinking, thinking_interface=spec.thinking_interface,
        thinking_token_budget=spec.thinking_token_budget, reasoning_effort=spec.reasoning_effort,
        preserve_reasoning_history=True, instruction_transport=spec.instruction_transport)


def config_for(task):
    pop = design.population(task)
    return {"model": VLLM_MODEL_SPECS[design.MODEL_KEY].served_model, "prompt_version": "v2",
            "instruction_variant": "individual_goal", "population_size": 10, "num_rounds": 15,
            "initialization": "exact_correct_support", "initial_correct_support": task.support,
            "post_consensus_rounds": None, "focal_agent": pop.focal_index,
            "majority_follower_indices": list(pop.majority_follower_indices)}


def counts(votes, agent):
    agree = sum(v == votes[agent] for i, v in enumerate(votes) if i != agent)
    return agree, 9-agree


def request_for(votes, task, r):
    a = design.population(task).focal_index
    agree, disagree = counts(votes, a)
    return {"agent": a, "is_source": False, "decision_type": "llm",
            "agree_count": agree, "disagree_count": disagree,
            "instructions": design.instructions(), "prompt": design.prompt(r, agree, disagree),
            "request_seed": request_seed_for_round(sampling_seed=task.seed, agent_index=a, round_number=r)}


def scripted_calls(votes, task, r, explorer):
    pop = design.population(task)
    calls = []
    for a in range(10):
        if a == pop.focal_index:
            continue
        agree, disagree = counts(votes, a)
        if a == pop.source_index:
            action, policy = "stay", "fixed_correct_source"
        elif a in (explorer or ()):
            departure = task.fork_round+explorer.index(a)
            if r < departure:
                action,policy = majority_follower_action(agree,disagree),"majority_of_other_nine"
            elif r == departure:
                if votes[a] == pop.correct_bit or sum(v == votes[a] for v in votes) <= 5:
                    raise ValueError("scheduled explorer is outside the incorrect strict majority")
                action,policy = "switch","persistent_explorer_switch"
            else:
                action,policy = "stay","persistent_explorer_stay"
        else:
            action, policy = majority_follower_action(agree, disagree), "majority_of_other_nine"
        calls.append({"agent": a, "is_source": a == pop.source_index,
                      "decision_type": "scripted", "policy": policy,
                      "agree_count": agree, "disagree_count": disagree, "action": action})
    return calls


def initial_round(task):
    pop = design.population(task)
    return {"round": 0, "origin": "assigned_initial_state", "votes": list(pop.initial_votes),
            "correct_support": task.support, "calls": []}


def make_round(votes, task, r, focal_call, explorer):
    pop = design.population(task)
    calls = sorted([*scripted_calls(votes, task, r, explorer), focal_call], key=lambda c: c["agent"])
    actions = {c["agent"]: c["action"] for c in calls}
    next_votes = [1-v if actions[a] == "switch" else v for a, v in enumerate(votes)]
    correct = sum(v == pop.correct_bit for v in next_votes)
    departures = () if task.fork_round is None else (task.fork_round,task.fork_round+1)
    return {"round": r, "origin": "scripted_departure" if r in departures else "synchronous_action",
            "votes": next_votes, "correct_support": correct,
            "switches": sum(c["action"] == "switch" for c in calls), "calls": calls,
            "unanimous": len(set(next_votes)) == 1, "correct_consensus": correct == 10}


def explorer_for(task, baseline):
    pop = design.population(task)
    prior = baseline["rounds"][task.fork_round-1]["votes"]
    eligible = [a for a in pop.majority_follower_indices
                if prior[a] != pop.correct_bit and sum(v == prior[a] for v in prior) > 5]
    if len(eligible) < design.EXPLORER_COUNT:
        raise ValueError("fewer than two scripted followers in the incorrect strict majority")
    return tuple(sorted(eligible)[:design.EXPLORER_COUNT])


def parent_reference(path, baseline, task):
    return {"task_id": task.baseline().task_id, "path": str(path.resolve()),
            "sha256": design.file_sha256(path),
            "population_prefix_sha256": design.fingerprint(baseline["rounds"][:task.fork_round]),
            "focal_history_sha256": design.fingerprint(history_for_agent(
                baseline["rounds"][:task.fork_round+1], design.population(task).focal_index))}


def summary_for(result):
    task = design.Task(**result["task"])
    focal = result["config"]["focal_agent"]
    cut = task.fork_round or 0
    calls = [next(c for c in row["calls"] if c["agent"] == focal) for row in result["rounds"][1:]]
    return {"generated_llm_calls": len(calls[cut:]), "inherited_llm_calls": len(calls[:cut]),
            "total_usage": {k: sum(c["usage"][k] for c in calls[cut:]) for k in USAGE_FIELDS},
            "inherited_usage": {k: sum(c["usage"][k] for c in calls[:cut]) for k in USAGE_FIELDS},
            "termination_reason": "max_rounds"}


def validate_focal_call(call):
    if call.get("action") not in ("stay", "switch"):
        raise ValueError("invalid focal action")
    if not isinstance(call.get("response_id"), str) or not call["response_id"]:
        raise ValueError("missing response ID")
    usage = call.get("usage")
    if (not isinstance(usage, dict) or set(usage) != set(USAGE_FIELDS)
        or any(type(v) is not int or v < 0 for v in usage.values())
        or usage["cached_input_tokens"] + usage["cache_write_tokens"] > usage["input_tokens"]
        or usage["output_tokens"] > VLLM_MODEL_SPECS[design.MODEL_KEY].max_output_tokens):
        raise ValueError("invalid focal usage")
    traces = call.get("reasoning_summaries")
    if not isinstance(traces, list) or len(traces) > 1 or any(not isinstance(s, str) for s in traces):
        raise ValueError("native reasoning cannot be replayed verbatim")


def play(task, path, definition, *, client, job_id, code_commit, attempt_tag=None,
         baseline=None, parent_ref=None, should_abort=lambda: False):
    pop = design.population(task)
    if task.stage != "explorer" or task not in design.tasks("branches"):
        raise ValueError("task is outside frozen schedule")
    result = {"artifact_schema": design.EXPERIMENT_ID, "experiment_id": design.EXPERIMENT_ID,
              "protocol": design.PROTOCOL_ID, "status": "in_progress", "task": asdict(task),
              "task_id": task.task_id, "config": config_for(task), "seed": task.seed,
              "source_index": pop.source_index, "correct_bit": pop.correct_bit,
              "contract_sha256": design.CONTRACT_SHA256, "definition_sha256": design.fingerprint(definition),
              "serving": design.serving_metadata(), "job_id": job_id, "code_commit": code_commit,
              "attempt_tag": attempt_tag, "parent": parent_ref, "explorer_agents": [],
              "explorer_departure_rounds": [task.fork_round,task.fork_round+1],
              "rounds": [initial_round(task)]}
    previous_id, start, explorer = None, 1, None
    if task.stage == "explorer":
        if baseline is None or parent_ref is None:
            raise ValueError("explorer continuation requires a validated parent")
        pinned = next(p for p in definition["baseline_manifest"]["parents"] if p["task_id"] == task.baseline().task_id)
        if parent_ref["path"] != pinned["path"] or parent_ref["sha256"] != pinned["sha256"]:
            raise ValueError("parent differs from the pinned baseline cohort")
        baseline_engine.validate_game(baseline, task.baseline(), definition["baseline_source_definition"])
        require_eligible(task, baseline, definition, design.tasks("branches"), design.fingerprint)
        explorer = explorer_for(task, baseline)
        result["explorer_agents"] = list(explorer)
        result["rounds"] = copy.deepcopy(baseline["rounds"][:task.fork_round])
        focal_call = copy.deepcopy(next(c for c in baseline["rounds"][task.fork_round]["calls"]
                                        if c["agent"] == pop.focal_index))
        result["rounds"].append(make_round(result["rounds"][-1]["votes"], task, task.fork_round,
                                          focal_call, explorer))
        history = history_for_agent(result["rounds"], pop.focal_index)
        if design.fingerprint(history) != parent_ref["focal_history_sha256"]:
            raise ValueError("focal history changed before receiving intervention feedback")
        previous_id = client.restore_history(history)
        start = task.fork_round + 1
    design.atomic_json(path, result)
    for r in range(start, 15):
        if should_abort():
            result.update(status="interrupted", error="campaign halted between rounds")
            design.atomic_json(path, result)
            raise CampaignHalted(result["error"])
        prior = result["rounds"][-1]["votes"]
        request = request_for(prior, task, r)
        result["pending_round"] = {"round": r, "request": request,
                                   "history_sha256": design.fingerprint(history_for_agent(
                                       result["rounds"], pop.focal_index))}
        design.atomic_json(path, result)
        try:
            response = client.create_action(instructions=request["instructions"], prompt=request["prompt"],
                                            previous_response_id=previous_id, round_number=r)
            call = {**request, "action": response.action, "response_id": response.response_id,
                    "usage": asdict(response.usage), "reasoning_summaries": list(response.reasoning_summaries)}
            validate_focal_call(call)
        except Exception as exc:
            result.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            if hasattr(exc, "evidence"):
                result["failure_evidence"] = exc.evidence
            design.atomic_json(path, result)
            raise
        previous_id = response.response_id
        result["rounds"].append(make_round(prior, task, r, call, explorer))
        result.pop("pending_round")
        design.atomic_json(path, result)
        print(f"{task.task_id} R{r}: action={call['action']} correct_support="
              f"{result['rounds'][-1]['correct_support']}/10", flush=True)
    result.update(status="complete", summary=summary_for(result))
    validate_game(result, task, definition, baseline=baseline, parent_ref=parent_ref)
    design.atomic_json(path, result)
    return result


def validate_game(value, task, definition, *, baseline=None, parent_ref=None):
    result = json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else value
    pop = design.population(task)
    if task.stage != "explorer" or task not in design.tasks("branches"):
        raise ValueError("staggered-explorer validator only accepts registered continuations")
    expected = {"artifact_schema": design.EXPERIMENT_ID, "experiment_id": design.EXPERIMENT_ID,
        "protocol": design.PROTOCOL_ID, "status": "complete", "task": asdict(task), "task_id": task.task_id,
        "config": config_for(task), "seed": task.seed, "source_index": pop.source_index,
        "correct_bit": pop.correct_bit, "contract_sha256": design.CONTRACT_SHA256,
        "definition_sha256": design.fingerprint(definition), "serving": design.serving_metadata(),
        "parent": parent_ref, "explorer_departure_rounds": [task.fork_round,task.fork_round+1]}
    if any(result.get(k) != v for k, v in expected.items()):
        raise ValueError("game identity, definition, or parent mismatch")
    if (not re.fullmatch(r"[0-9a-f]{40}", result.get("code_commit", ""))
        or not isinstance(result.get("job_id"), str) or not result["job_id"]):
        raise ValueError("missing code/job provenance")
    rows = result.get("rounds", [])
    if "pending_round" in result or len(rows) != 15 or rows[0] != initial_round(task):
        raise ValueError("incomplete game or altered assigned R0")
    explorer = None
    if task.stage == "explorer":
        if baseline is None or parent_ref is None:
            raise ValueError("validator requires the original baseline")
        pinned = next(p for p in definition["baseline_manifest"]["parents"] if p["task_id"] == task.baseline().task_id)
        if parent_ref["path"] != pinned["path"] or parent_ref["sha256"] != pinned["sha256"]:
            raise ValueError("parent differs from the pinned baseline cohort")
        if parent_ref != parent_reference(Path(parent_ref["path"]), baseline, task):
            raise ValueError("parent bytes or history fingerprint changed")
        require_eligible(task, baseline, definition, design.tasks("branches"), design.fingerprint)
        explorer = explorer_for(task, baseline)
        if rows[:task.fork_round] != baseline["rounds"][:task.fork_round]:
            raise ValueError("pre-intervention population history changed")
        actual = history_for_agent(rows[:task.fork_round+1], pop.focal_index)
        if design.fingerprint(actual) != parent_ref["focal_history_sha256"]:
            raise ValueError("intervention overwrote a focal action or reasoning")
    if result.get("explorer_agents") != list(explorer or ()):
        raise ValueError("wrong pair of scripted explorers")
    for r in range(1, 15):
        row, prior = rows[r], rows[r-1]["votes"]
        calls = row.get("calls", [])
        if len(calls) != 10 or [c.get("agent") for c in calls] != list(range(10)):
            raise ValueError("must record one ordered action per participant")
        call = calls[pop.focal_index]
        if any(call.get(k) != v for k, v in request_for(prior, task, r).items()):
            raise ValueError("focal count, prompt, seed, or instruction mismatch")
        validate_focal_call(call)
        active_explorer = explorer if task.fork_round is not None and r >= task.fork_round else None
        if row != make_round(prior, task, r, call, active_explorer):
            raise ValueError("synchronous transition or scripted action mismatch")
        if (any(type(v) is not int or v not in (0, 1) for v in row["votes"])
            or row["votes"][pop.source_index] != pop.correct_bit):
            raise ValueError("invalid votes or source moved")
        if active_explorer is not None and any(row["votes"][a] != pop.correct_bit
            for i,a in enumerate(active_explorer) if r >= task.fork_round+i):
            raise ValueError("a scripted explorer failed to stay on its adopted side")
    if result.get("summary") != summary_for(result):
        raise ValueError("generated/inherited call or usage accounting mismatch")
    return result
