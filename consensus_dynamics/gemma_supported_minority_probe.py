"""Independent pre-switch probes for departures toward a supported minority."""
from __future__ import annotations

from collections import Counter
import copy
import json
import os
from pathlib import Path

from . import gemma_departure_probe_v2 as reference
from .experiment import assigned_initial_prompt, observation_prompt
from .paths import REPOSITORY_ROOT
from .vllm_activation import request_seed_for_round

EXPERIMENT_ID = "gemma4_supported_minority_belief_terminal_v1"
DEFAULT_TAG = "supported-minority-v1-h100-r1"
COHORT_PATH = REPOSITORY_ROOT/"results"/EXPERIMENT_ID/"cohort-manifest.json"
OBJECTIVES = ("individual",)
QUESTIONS = reference.QUESTIONS
PROTOCOL_IDS = {q: f"gemma4_supported_minority_{q}_v1" for q in QUESTIONS}
MODEL_KEY, MODEL_REVISION = reference.MODEL_KEY, reference.MODEL_REVISION
DEFAULT_SOURCE_ROOT = reference.DEFAULT_SOURCE_ROOT
SOURCE_MANIFEST, SOURCE_MANIFEST_SHA256 = reference.SOURCE_MANIFEST, reference.SOURCE_MANIFEST_SHA256
REFERENCE_COHORT_SHA256 = "3bba887f868109dc04c7ac714c9555d7175fd70e9f545ec79ee79f89f8a0a30a"
file_sha256, fingerprint, atomic_json = reference.file_sha256, reference.fingerprint, reference.atomic_json
serving_config, serving_metadata = reference.serving_config, reference.serving_metadata
source_game, predecision_history = reference.source_game, reference.predecision_history
CONFIDENCE_FIELD, BELIEF_CHOICES = reference.CONFIDENCE_FIELD, reference.BELIEF_CHOICES
validate_values = reference.validate_values
RULES = {
    "selection": "first SWITCH from a strict majority per uninformed agent per original individual V2 game; alternative support 2..4 before that decision",
    "post_update": "no selection on post-update side size; label minority/tie/majority for analysis only",
    "trend": "same target opinion across last two observations; peer-only support increase=growing, zero=stable, negative=declining; assigned-R0-only cases separate",
    "timing": "original counts, before original SWITCH and its reasoning; no future feedback",
    "branches": "three independent copies of original native predecision history; no cross-question answers",
    "questions": list(QUESTIONS), "repetitions": 1,
    "seed": "original game seed, focal index and decision round for each independent question",
    "source": "original 50 homogeneous Gemma4-31B individual V2 games; not signed-reward games",
}


def instructions(objective, question):
    if objective not in OBJECTIVES or question not in QUESTIONS:
        raise ValueError("unsupported objective or question")
    return reference.instructions(objective, question)


def prompt(question, departure_round, agree, disagree):
    if question not in QUESTIONS or type(departure_round) is not int or not 1 <= departure_round <= 14:
        raise ValueError("invalid probe question/round")
    if type(agree) is not int or type(disagree) is not int or agree+disagree != 9 or disagree not in (2,3,4):
        raise ValueError("probe requires a supported minority and nine peers")
    opening = ("Before your first decision, the experiment assigned your initial opinion in round 0. "
               if departure_round == 1 else
               "In the immediately preceding round, you held your current opinion. ")
    opening += f"Among the other nine participants, {agree} agreed with you and {disagree} disagreed with you."
    question_text = {"belief": reference.BELIEF_QUESTION, "confidence": reference.CONFIDENCE_QUESTION,
                     "terminal_action": reference.TERMINAL_QUESTION}[question]
    return opening+"\n\n"+question_text


def schema(question):
    value = copy.deepcopy(reference.schema(question))
    if question != "terminal_action":
        value["name"] = PROTOCOL_IDS[question]
    return value


def contract():
    return dict(experiment_id=EXPERIMENT_ID, protocol_ids=PROTOCOL_IDS, rules=RULES,
        instructions={q: instructions("individual",q) for q in QUESTIONS},
        prompts={f"{q}/{stage}/{k}": prompt(q,r,9-k,k) for q in QUESTIONS
                 for stage,r in (("initial",1),("later",2)) for k in (2,3,4)},
        schemas={q:schema(q) for q in QUESTIONS})


CONTRACT_SHA256 = fingerprint(contract())
EXPECTED_CONTRACT_SHA256 = "ffd9745835e05079d06a794bb2b0b17d7b38128b311b12353793134bb9607e51"
EXPECTED_COHORT_SHA256 = "ce27e41b41a49bffadcced8224e3cc86a9ba07a1aabd636579658418bee510fa"
if CONTRACT_SHA256 != EXPECTED_CONTRACT_SHA256:
    raise ValueError("supported-minority probe contract changed")


def select_events(game):
    selected, seen = [], set()
    for t in range(1,len(game["rounds"])):
        before, after = game["rounds"][t-1]["votes"], game["rounds"][t]["votes"]
        for call in game["rounds"][t]["calls"]:
            a = call["agent"]
            if call["is_source"] or call["action"] != "switch" or before.count(before[a]) <= 5:
                continue
            if a in seen:
                continue
            seen.add(a)
            k = len(before)-before.count(before[a])
            if k not in (2,3,4):
                continue
            if t == 1:
                delta, trend = None, "assigned_initial_state"
            else:
                target, previous = 1-before[a], game["rounds"][t-2]["votes"]
                delta = sum(v==target for i,v in enumerate(before) if i!=a)-sum(v==target for i,v in enumerate(previous) if i!=a)
                trend = "growing" if delta>0 else "stable" if delta==0 else "declining"
            post_support = after.count(after[a])
            selected.append(dict(agent=a, departure_round=t, relative_agree_count=9-k,
                relative_disagree_count=k, peer_support_change=delta, trend=trend,
                post_switch_support=post_support, post_switch_status="minority" if post_support<5 else
                "tie" if post_support==5 else "majority"))
    return selected


def build_cohort(source_root=DEFAULT_SOURCE_ROOT):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("freeze/audit the source cohort on a CPU Slurm node")
    if file_sha256(SOURCE_MANIFEST) != SOURCE_MANIFEST_SHA256:
        raise ValueError("baseline source manifest changed")
    cells = [c for c in json.loads(SOURCE_MANIFEST.read_text())["game_inputs"]
             if c["model"]==MODEL_KEY and c["objective"]=="individual"]
    if len(cells)!=50 or len({(c["support"],c["replicate"]) for c in cells})!=50:
        raise ValueError("require the original 50 individual baseline cells")
    agents, sources = [], []
    for cell in cells:
        game = source_game(cell,source_root)
        sources.append(dict(task_id=cell["task_id"],path=cell["path"],sha256=cell["sha256"]))
        events = select_events(game)
        for event in events:
            row = {**cell, **event, "source_task_id":cell["task_id"]}
            r,a = row["departure_round"],row["agent"]
            call = game["rounds"][r]["calls"][a]
            opening = (assigned_initial_prompt if r==1 else observation_prompt)(row["relative_agree_count"],row["relative_disagree_count"])
            if call["instructions"] != instructions("individual","terminal_action") or call["prompt"] != opening:
                raise ValueError("selected source observation/instructions changed")
            row["task_id"] = reference.previous.agent_id(row)
            row["simultaneous_departures"] = sum(e["departure_round"]==r for e in events)
            row["history_sha256"] = fingerprint(predecision_history(game,row))
            row["prefix_sha256"] = fingerprint(game["rounds"][:r])
            agents.append(row)
    agents.sort(key=lambda a:(a["support"],a["replicate"],a["agent"],a["departure_round"]))
    counts = Counter(a["post_switch_status"] for a in agents)
    if len(agents)!=56 or counts!={"minority":17,"tie":12,"majority":27} or len({a["source_task_id"] for a in agents})!=18:
        raise ValueError(f"supported-entry inventory differs from approved 56/18: {counts}")
    if Counter(a["trend"] for a in agents)!={"growing":56}:
        raise ValueError("approved growth inventory changed")
    return dict(experiment_id=EXPERIMENT_ID, contract_sha256=CONTRACT_SHA256, contract=contract(),
        source_manifest_sha256=SOURCE_MANIFEST_SHA256, reference_cohort_sha256=REFERENCE_COHORT_SHA256,
        source_games=sources, agents=agents, inventory=dict(histories=56,source_games=18,requests=168,
            post_switch_counts=dict(counts),trend_counts={"growing":56,"stable":0,"declining":0,"assigned_initial_state":0}))


def load_cohort(source_root=DEFAULT_SOURCE_ROOT):
    if EXPECTED_COHORT_SHA256 == "UNREGISTERED" or file_sha256(COHORT_PATH) != EXPECTED_COHORT_SHA256:
        raise ValueError("freeze the approved supported-entry cohort first")
    value = json.loads(COHORT_PATH.read_text())
    if value != build_cohort(source_root):
        raise ValueError("supported-entry cohort differs from frozen sources")
    return value


def tasks(cohort):
    return [{**a,"question":q,"probe_id":f"{a['task_id']}/{q}"} for a in cohort["agents"] for q in QUESTIONS]


def request_context(game, task):
    history = predecision_history(game,task)
    if fingerprint(history)!=task["history_sha256"] or fingerprint(game["rounds"][:task["departure_round"]])!=task["prefix_sha256"]:
        raise ValueError("predecision history changed")
    effective = copy.deepcopy(history)
    effective[0]["content"] = instructions(task["objective"],task["question"])
    agree,disagree = task["relative_agree_count"],task["relative_disagree_count"]
    text = prompt(task["question"],task["departure_round"],agree,disagree)
    effective.append({"role":"user","content":text})
    return dict(protocol_id=PROTOCOL_IDS[task["question"]],history_sha256=task["history_sha256"],
        instructions=effective[0]["content"],prompt=text,messages=effective,
        request_seed=request_seed_for_round(sampling_seed=task["seed"],agent_index=task["agent"],round_number=task["departure_round"]),
        relative_agree_count=agree,relative_disagree_count=disagree,schema=schema(task["question"]))
