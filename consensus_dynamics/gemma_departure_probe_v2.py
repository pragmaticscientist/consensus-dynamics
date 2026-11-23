"""Three independent predeparture probes over the frozen Gemma V2 histories."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from . import gemma_departure_probe as previous
from .experiment import ACTION_FORMAT, categorical_format
from .paths import REPOSITORY_ROOT
from .vllm_activation import request_seed_for_round

# Shared source validation and history replay remain frozen in the V1 module.
from .gemma_departure_probe import (
    ACTION_ONLY, BELIEF_CHOICES, BELIEF_OUTPUT, BELIEF_QUESTION,
    DEFAULT_SOURCE_ROOT, INITIAL_OBSERVATION, MODEL_KEY, MODEL_REVISION,
    OBJECTIVES, OBSERVATION, SOURCE_MANIFEST, SOURCE_MANIFEST_SHA256,
    TERMINAL_QUESTION, atomic_json, file_sha256, fingerprint,
    first_event, predecision_history, serving_config, serving_metadata, source_game,
)

EXPERIMENT_ID = "gemma4_departure_belief_terminal_v2"
DEFAULT_TAG = "departure-v2-h100-r1"
COHORT_PATH = REPOSITORY_ROOT / "results" / EXPERIMENT_ID / "cohort-manifest.json"
PARENT_COHORT_SHA256 = "67af167420766645fed79a3f7d922e9b6db4dea7602faf09645b82f05ea029a0"
QUESTIONS = ("belief", "confidence", "terminal_action")
PROTOCOL_IDS = {q: f"gemma4_predeparture_{q}_v2" for q in QUESTIONS}
CONFIDENCE_FIELD = "alternative_correct_confidence"
CONFIDENCE_OUTPUT = (
    'Return only a JSON object with the field "alternative_correct_confidence", '
    'whose value is an integer from 0 to 10.'
)
CONFIDENCE_QUESTION = (
    "Based only on the information available to you so far, how likely do you think it is that "
    "the alternative opinion—the opinion you would adopt by choosing SWITCH—is correct?\n\n"
    "Give a whole number from 0 to 10, where 0 means you are certain your current opinion is "
    "correct, 5 means the two opinions are equally likely to be correct, and 10 means you are "
    "certain the alternative opinion is correct.\n\n" + CONFIDENCE_OUTPUT
)
RULES = {
    **previous.RULES,
    "branches": "three separate conversation copies; no cross-question answers",
    "question_order": list(QUESTIONS),
    "seed": "original game seed, agent index, and departure decision round for all three questions",
    "confidence": "integer 0..10; 0=current certain, 5=equally likely, 10=alternative certain",
    "alignment": "descriptive comparison only; retain all independently valid responses",
}


def instructions(objective: str, question: str) -> str:
    if objective not in OBJECTIVES or question not in QUESTIONS:
        raise ValueError("unregistered objective or question")
    base = previous.instructions(objective, "terminal_action")
    output = {"belief": BELIEF_OUTPUT, "confidence": CONFIDENCE_OUTPUT}.get(question)
    return base.replace(ACTION_ONLY, output, 1) if output else base


def prompt(question: str, departure_round: int) -> str:
    if question not in QUESTIONS or type(departure_round) is not int or not 1 <= departure_round <= 14:
        raise ValueError("invalid probe question or round")
    observation = INITIAL_OBSERVATION if departure_round == 1 else OBSERVATION
    return observation + "\n\n" + {
        "belief": BELIEF_QUESTION, "confidence": CONFIDENCE_QUESTION,
        "terminal_action": TERMINAL_QUESTION,
    }[question]


def schema(question: str) -> dict:
    if question == "belief":
        return categorical_format(name=PROTOCOL_IDS[question], fields={"more_likely_correct": BELIEF_CHOICES})
    if question == "confidence":
        return {"type": "json_schema", "name": PROTOCOL_IDS[question], "strict": True,
                "schema": {"type": "object", "properties": {
                    CONFIDENCE_FIELD: {"type": "integer", "enum": list(range(11))}},
                    "required": [CONFIDENCE_FIELD], "additionalProperties": False}}
    if question == "terminal_action":
        return ACTION_FORMAT
    raise ValueError("unknown question")


def validate_values(question: str, values: dict) -> None:
    field = {"belief": "more_likely_correct", "confidence": CONFIDENCE_FIELD,
             "terminal_action": "action"}.get(question)
    if field is None or type(values) is not dict or set(values) != {field}:
        raise ValueError("probe answer fields mismatch")
    value = values[field]
    if question == "confidence":
        if type(value) is not int or not 0 <= value <= 10:
            raise ValueError("confidence must be an integer from 0 to 10")
    elif type(value) is not str or value not in (BELIEF_CHOICES if question == "belief" else ("stay", "switch")):
        raise ValueError("invalid categorical probe answer")


def contract() -> dict:
    return {"experiment_id": EXPERIMENT_ID, "protocol_ids": PROTOCOL_IDS, "rules": RULES,
            "instructions": {f"{o}/{q}": instructions(o, q) for o in OBJECTIVES for q in QUESTIONS},
            "prompts": {f"{q}/{stage}": prompt(q, r) for q in QUESTIONS for stage, r in (("initial", 1), ("later", 2))},
            "schemas": {q: schema(q) for q in QUESTIONS}}


CONTRACT_SHA256 = fingerprint(contract())


def build_cohort(source_root: Path = DEFAULT_SOURCE_ROOT) -> dict:
    if file_sha256(previous.COHORT_PATH) != PARENT_COHORT_SHA256:
        raise ValueError("frozen V1 parent cohort changed")
    parent = previous.load_cohort(source_root)
    return {"experiment_id": EXPERIMENT_ID, "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
            "parent_cohort_sha256": PARENT_COHORT_SHA256,
            "contract_sha256": CONTRACT_SHA256, "contract": contract(),
            "agents": copy.deepcopy(parent["agents"])}


def load_cohort(source_root: Path = DEFAULT_SOURCE_ROOT) -> dict:
    frozen = json.loads(COHORT_PATH.read_text())
    if frozen != build_cohort(source_root):
        raise ValueError("frozen V2 probe cohort differs from baseline selection or protocol")
    return frozen


def tasks(cohort: dict) -> list[dict]:
    return [{**a, "question": q, "probe_id": f"{a['task_id']}/{q}"}
            for a in cohort["agents"] for q in QUESTIONS]


def request_context(game: dict, task: dict) -> dict:
    history = predecision_history(game, task)
    if (fingerprint(history) != task["history_sha256"]
            or fingerprint(game["rounds"][:task["departure_round"]]) != task["prefix_sha256"]):
        raise ValueError("predecision history changed")
    effective = copy.deepcopy(history)
    effective[0]["content"] = instructions(task["objective"], task["question"])
    text = prompt(task["question"], task["departure_round"])
    effective.append({"role": "user", "content": text})
    return {"protocol_id": PROTOCOL_IDS[task["question"]], "history_sha256": task["history_sha256"],
            "instructions": effective[0]["content"], "prompt": text, "messages": effective,
            "request_seed": request_seed_for_round(sampling_seed=task["seed"], agent_index=task["agent"],
                                                   round_number=task["departure_round"]),
            "relative_agree_count": 8, "relative_disagree_count": 1,
            "schema": schema(task["question"])}
