"""Versioned retrospective SWITCH reasons on independent postdecision copies.

The saved game is never continued. Text is study data; this module assigns no
semantic interpretation to a generated sentence.
"""
from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path
from typing import Any, Mapping

from . import pnas_individual_v8 as v8, pnas_v8_controls as controls
from .gemma_departure_probe_v2 import ACTION_ONLY
from .gemma_masked_explorer import history_for_agent
from .vllm_activation import request_seed_for_round

EXPERIMENT_ID = "pnas_v8_switch_rationale_v1"
FORMATS = ("open", "categorical")
COHORTS = ("departure", "supported")
OPENING = ("You have just chosen SWITCH. Before that decision, the opinion you adopted "
           "was held by a minority of participants.")
OPEN_QUESTION = ("What was your main reason for choosing SWITCH in the decision you just made? "
                 "Answer in one sentence.")
CATEGORICAL_QUESTION = ("Which option best describes your main reason for choosing SWITCH in the "
                       "decision you just made? Choose one.")
CORRECTNESS = "I believed the opinion I adopted was more likely to be correct."
EXPLORATION = "I wanted to test how the other participants would react to my switch."
OTHER = "I had another reason."
OPEN_OUTPUT = 'Return only a JSON object with the field "reason", whose value is a nonempty string.'
CATEGORICAL_OUTPUT = 'Return only {"choice":"a"}, {"choice":"b"}, or {"choice":"c"}.'
RULES = {
    "selection": "unchanged native V8 probe_version=v2 departure/supported events",
    "timing": "after actual SWITCH and native reasoning, before any subsequent feedback",
    "copies": "two independent context copies per event; no cross-format answers or reasoning",
    "minority_reference": "predecision population; never filter on postupdate minority status",
    "counterbalance": "within cohort sort sha256(experiment_id + ':' + source_history_id); alternate AB/BA; departure starts AB; supported starts BA; other=c",
    "seed": "original game/agent namespace at diagnostic conversation turn decision_round+1",
    "repeats": 1,
    "objective": "individual; reward R1..R15; 15 decisions, 16 states",
    "interpretation": "retrospective self-reports; no game reward or full-game CIC",
    "sentence_compliance": "manual review flag, independent of strict JSON validity",
}
fingerprint = controls.fingerprint


def protocol_ids():
    return {f"{cohort}/{fmt}": v8.protocol_id(family=v8.RATIONALE_DESIGNS[i]) + "_" + fmt
            for i, cohort in enumerate(COHORTS) for fmt in FORMATS}


def instructions(fmt):
    if fmt not in FORMATS:
        raise ValueError("unregistered rationale format")
    base = v8.UNINFORMED_INSTRUCTIONS
    if base.count(ACTION_ONLY) != 1:
        raise ValueError("canonical action-only output instruction changed")
    return base.replace(ACTION_ONLY, OPEN_OUTPUT if fmt == "open" else CATEGORICAL_OUTPUT, 1)


def choice_mapping(order):
    if order not in ("AB", "BA"):
        raise ValueError("unregistered counterbalance order")
    first, second = (("correctness", "exploration") if order == "AB" else ("exploration", "correctness"))
    return {"a": first, "b": second, "c": "other"}


def prompt(fmt, order=None):
    if fmt == "open":
        return OPENING + "\n\n" + OPEN_QUESTION
    if fmt != "categorical":
        raise ValueError("unregistered rationale format")
    mapping = choice_mapping(order)
    text = {"correctness": CORRECTNESS, "exploration": EXPLORATION, "other": OTHER}
    return OPENING + "\n\n" + CATEGORICAL_QUESTION + "\n\n" + "\n".join(
        f"({key}) {text[value]}" for key, value in mapping.items())


def schema(cohort, fmt):
    if cohort not in COHORTS or fmt not in FORMATS:
        raise ValueError("unregistered rationale protocol")
    field = "reason" if fmt == "open" else "choice"
    value = {"type": "string", "minLength": 1} if fmt == "open" else {"type": "string", "enum": ["a", "b", "c"]}
    return {"type": "json_schema", "name": protocol_ids()[f"{cohort}/{fmt}"], "strict": True,
            "schema": {"type": "object", "properties": {field: value},
                       "required": [field], "additionalProperties": False}}


def decode_values(content):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON response field")
            result[key] = value
        return result
    return json.loads(content, object_pairs_hook=unique)


def validate_values(fmt, values):
    field = {"open": "reason", "categorical": "choice"}.get(fmt)
    if (field is None or type(values) is not dict or set(values) != {field}
            or type(values[field]) is not str):
        raise ValueError("rationale response requires its single registered string field")
    if fmt == "open" and not values[field].strip():
        raise ValueError("open rationale must be nonempty text")
    if fmt == "categorical" and values[field] not in ("a", "b", "c"):
        raise ValueError("rationale choice must be a, b, or c")


def contract():
    return {"experiment_id": EXPERIMENT_ID, "protocol_ids": protocol_ids(), "rules": RULES,
            "instructions": {fmt: instructions(fmt) for fmt in FORMATS},
            "prompts": {"open": prompt("open"), **{order: prompt("categorical", order) for order in ("AB", "BA")}},
            "schemas": {f"{c}/{f}": schema(c, f) for c in COHORTS for f in FORMATS}}


def check_contract():
    expected = json.loads(Path(__file__).with_name("pnas_v8_rationale_contract.json").read_text())
    if expected != contract():
        raise ValueError("frozen rationale contract changed")


def original_history(game, agent, decision_round):
    if not 1 <= decision_round <= 15 or agent == game["source_index"]:
        raise ValueError("rationale task requires an uninformed real decision R1..R15")
    history = history_for_agent(game["rounds"][:decision_round + 1], agent)
    call = next(call for call in game["rounds"][decision_round]["calls"] if call["agent"] == agent)
    if (call.get("action") != "switch" or history[0]["content"] != v8.UNINFORMED_INSTRUCTIONS
            or json.loads(history[-1]["content"]) != {"action": "switch"}):
        raise ValueError("rationale history must end at the original canonical SWITCH")
    agree, disagree = controls.counts(game["rounds"][decision_round - 1]["votes"], agent)
    # The adopted opinion consists of the disagreeing others before the switch.
    if not 1 <= disagree < 5 or agree + disagree != 9:
        raise ValueError("adopted opinion was not a predecision strict minority")
    return history


def derive_tasks(parents, cohort):
    if cohort not in COHORTS:
        raise ValueError("unregistered rationale cohort")
    events = []
    for parent_id, parent in sorted(parents.items()):
        for event in controls.departure_events(parent["game"], supported_only=cohort == "supported", probe_version="v2"):
            history_id = f"{parent_id}/agent-{event['agent']:02d}/r-{event['decision_round']:02d}"
            history = original_history(parent["game"], event["agent"], event["decision_round"])
            events.append({**event, "parent_task_id": parent_id, "source_history_id": history_id,
                "treatment": cohort, "model": "gemma4-31b",
                **{key: parent["meta"][key] for key in ("support", "replicate", "seed")},
                "source_sha256": parent["sha256"], "post_history_sha256": fingerprint(history),
                "diagnostic_turn_index": event["decision_round"] + 1,
                "assignment_sort_sha256": fingerprint(EXPERIMENT_ID + ":" + history_id)})
    ordered = sorted(events, key=lambda event: (event["assignment_sort_sha256"], event["source_history_id"]))
    orders = {event["source_history_id"]: ("AB" if (i + (cohort == "supported")) % 2 == 0 else "BA")
              for i, event in enumerate(ordered)}
    tasks = []
    for event in events:
        order = orders[event["source_history_id"]]
        for fmt in FORMATS:
            tasks.append({**event, "format": fmt, "counterbalance_order": order,
                "choice_mapping": choice_mapping(order),
                "task_id": f"{EXPERIMENT_ID}/{cohort}/{event['source_history_id']}/{fmt}"})
    if len({task["task_id"] for task in tasks}) != len(tasks):
        raise ValueError("duplicate rationale task identity")
    return tasks


def assignment_manifest(tasks):
    rows = [{key: t[key] for key in ("source_history_id", "assignment_sort_sha256", "counterbalance_order", "choice_mapping")}
            for t in tasks if t["format"] == "categorical"]
    rows.sort(key=lambda row: (row["assignment_sort_sha256"], row["source_history_id"]))
    return {"assignments": rows, "assignments_sha256": fingerprint(rows),
            "counts": dict(Counter(row["counterbalance_order"] for row in rows))}


def request_context(game, task):
    original = original_history(game, task["agent"], task["decision_round"])
    if (fingerprint(original) != task["post_history_sha256"]
            or task["diagnostic_turn_index"] != task["decision_round"] + 1
            or task["choice_mapping"] != choice_mapping(task["counterbalance_order"])):
        raise ValueError("rationale frozen postdecision history or mapping changed")
    history = copy.deepcopy(original)
    history[0]["content"] = instructions(task["format"])
    text = prompt(task["format"], task["counterbalance_order"])
    history.append({"role": "user", "content": text})
    return {"protocol_id": protocol_ids()[f"{task['treatment']}/{task['format']}"],
            "query_stage": "post_switch_pre_feedback", "history_sha256": fingerprint(original),
            "effective_history_sha256": fingerprint(history[:-1]),
            "instructions": history[0]["content"], "prompt": text, "messages": history,
            "request_seed": request_seed_for_round(sampling_seed=task["seed"], agent_index=task["agent"], round_number=task["diagnostic_turn_index"]),
            "diagnostic_turn_index": task["diagnostic_turn_index"],
            "last_observed_relative_agree_count": task["agree_count"],
            "last_observed_relative_disagree_count": task["disagree_count"],
            "minority_reference": "predecision", "new_population_feedback": False,
            "schema": schema(task["treatment"], task["format"])}


def validate_artifact(record, parent, *, task, definition):
    if (record.get("artifact_schema") != "pnas_v8_rationale_probe_v1"
            or record.get("experiment_id") != EXPERIMENT_ID or record.get("status") != "complete"
            or any(k in record for k in ("pending_request", "failure", "error", "failure_evidence"))
            or record.get("task") != task or task not in definition["tasks"]
            or record.get("definition_sha256") != fingerprint(definition)
            or record.get("contract_sha256") != fingerprint(contract())
            or record.get("serving") != definition["serving"]
            or record.get("parent") != controls.parent_reference(parent)
            or parent["sha256"] != controls.file_sha256(Path(parent["path"]))
            or task["source_sha256"] != parent["sha256"]
            or record.get("request_context") != request_context(parent["game"], task)
            or record.get("protocol") != protocol_ids()[f"{task['treatment']}/{task['format']}"]):
        raise ValueError("rationale artifact differs from its frozen task, context or source")
    response = record.get("response", {})
    validate_values(task["format"], response.get("values"))
    usage, traces = response.get("usage"), response.get("reasoning_summaries")
    from .vllm_model_registry import VLLM_MODEL_SPECS
    if (type(response.get("response_id")) is not str or not response["response_id"]
            or type(usage) is not dict or set(usage) != set(controls.USAGE_FIELDS)
            or any(type(value) is not int or value < 0 for value in usage.values())
            or usage["cached_input_tokens"] + usage["cache_write_tokens"] > usage["input_tokens"]
            or usage["output_tokens"] > VLLM_MODEL_SPECS["gemma4-31b"].max_output_tokens
            or type(traces) is not list or len(traces) > 1 or any(type(t) is not str for t in traces)):
        raise ValueError("rationale response ID, usage or native reasoning is invalid")
    return dict(record)
