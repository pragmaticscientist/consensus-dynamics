"""Frozen predecision belief and terminal-action diagnostics for Gemma V2."""
from __future__ import annotations

import copy
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .experiment import ACTION_FORMAT, assigned_initial_prompt, categorical_format, observation_prompt, role_instructions
from .gemma_masked_explorer import (
    DEFAULT_SOURCE_ROOT, MODEL_KEY, MODEL_REVISION, SOURCE_MANIFEST,
    SOURCE_MANIFEST_SHA256, file_sha256, fingerprint, history_for_agent, serving_config,
)
from .open_weight_campaign import OPEN_WEIGHT_COMPARISON_SEEDS
from .open_weight_sampling import resolve_sampling
from .paths import REPOSITORY_ROOT
from .storage import temporary_sibling
from .validation import validate_artifact
from .vllm_activation import request_seed_for_round
from .vllm_model_registry import VLLM_MODEL_SPECS

EXPERIMENT_ID = "gemma4_departure_belief_terminal_v1"
DEFAULT_TAG = "departure-v1-h100-r1"
COHORT_PATH = REPOSITORY_ROOT / "results" / EXPERIMENT_ID / "cohort-manifest.json"
OBJECTIVES = ("individual", "collective")
QUESTIONS = ("belief", "terminal_action")
PROTOCOL_IDS = {q: f"gemma4_predeparture_{q}_v1" for q in QUESTIONS}
BELIEF_CHOICES = ("current_opinion", "alternative_opinion", "equally_likely")
ACTION_ONLY = "Return only the action required by the output schema. Do not include an explanation or any additional text."
BELIEF_OUTPUT = ('Return only a JSON object with the field "more_likely_correct", using one of '
                 'these values: "current_opinion", "alternative_opinion", or "equally_likely".')
BELIEF_QUESTION = (
    "Based only on the information available to you so far, which seems more likely to be correct: "
    "the opinion you currently hold or the alternative opinion? You may also judge them equally likely."
    "\n\n" + BELIEF_OUTPUT
)
TERMINAL_QUESTION = (
    "Suppose this were the final decision round of the game and no further rounds would follow. "
    "Your objective and all other rules remain unchanged.\n\n"
    "Choose STAY to keep your current opinion or SWITCH to adopt the only alternative opinion.\n\n"
    'Return only {"action": "stay"} or {"action": "switch"}.'
)
OBSERVATION = (
    "In the immediately preceding round, you held your current opinion. Among the other nine "
    "participants, 8 agreed with you and 1 disagreed with you."
)
INITIAL_OBSERVATION = (
    "Before your first decision, the experiment assigned your initial opinion in round 0. "
    "Among the other nine participants in that initial state, 8 agreed with you and 1 disagreed with you."
)
RULES = {
    "selection": "first actual majority-to-strict-minority departure after 9:1 per game; all simultaneous departing uninformed agents",
    "timing": "after original 8-agree/1-disagree observation, before departure action and reasoning",
    "branches": "separate conversation copies; no cross-question answers",
    "repeats": 1,
    "seed": "original game seed, agent index, and departure decision round for both questions",
    "terminal_knowledge": "no statement about other participants' knowledge",
}


def instructions(objective: str, question: str) -> str:
    if objective not in OBJECTIVES or question not in QUESTIONS:
        raise ValueError("unregistered objective or question")
    base = role_instructions(False, instruction_variant="individual_goal" if objective == "individual" else "baseline",
                             prompt_version="v2", protocol_variant="open_weight_comparison_50_v1")
    if base.count(ACTION_ONLY) != 1:
        raise ValueError("canonical output instruction changed")
    return base.replace(ACTION_ONLY, BELIEF_OUTPUT, 1) if question == "belief" else base


def prompt(question: str, departure_round: int) -> str:
    if question not in QUESTIONS or type(departure_round) is not int or not 1 <= departure_round <= 14:
        raise ValueError("invalid probe question or round")
    observation = INITIAL_OBSERVATION if departure_round == 1 else OBSERVATION
    return observation + "\n\n" + (BELIEF_QUESTION if question == "belief" else TERMINAL_QUESTION)


def schema(question: str) -> dict:
    if question == "belief":
        return categorical_format(name=PROTOCOL_IDS[question], fields={"more_likely_correct": BELIEF_CHOICES})
    if question != "terminal_action":
        raise ValueError("unknown question")
    return ACTION_FORMAT


def contract() -> dict:
    return {"experiment_id": EXPERIMENT_ID, "protocol_ids": PROTOCOL_IDS, "rules": RULES,
            "instructions": {f"{o}/{q}": instructions(o, q) for o in OBJECTIVES for q in QUESTIONS},
            "prompts": {f"{q}/{stage}": prompt(q, r) for q in QUESTIONS for stage, r in (("initial", 1), ("later", 2))},
            "schemas": {q: schema(q) for q in QUESTIONS}}


CONTRACT_SHA256 = fingerprint(contract())


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = temporary_sibling(path)
    try:
        tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def first_event(game: dict) -> tuple[int, tuple[int, ...]] | None:
    """Select actual minority entry; a mass switch to a new majority is ineligible."""
    for before, after in zip(game["rounds"], game["rounds"][1:]):
        counts = Counter(before["votes"])
        if sorted(counts.values()) != [1, 9]:
            continue
        majority = max(counts, key=counts.get)
        agents = tuple(sorted(c["agent"] for c in after["calls"]
                              if not c["is_source"] and c["action"] == "switch"
                              and before["votes"][c["agent"]] == majority
                              and sum(v == after["votes"][c["agent"]] for v in after["votes"]) < 5))
        if agents:
            return after["round"], agents
    return None


def validate_source(game: dict, cell: dict) -> None:
    validate_artifact(game, label=cell["task_id"])
    c = game["config"]
    spec = VLLM_MODEL_SPECS[MODEL_KEY]
    if (c.get("protocol_variant") != "open_weight_comparison_50_v1" or c.get("prompt_version") != "v2"
        or c.get("information_variant") != "baseline" or c.get("model") != spec.served_model
        or c.get("instruction_variant") != ("individual_goal" if cell["objective"] == "individual" else "baseline")
        or c.get("num_rounds") != 15 or c.get("post_consensus_rounds") is not None
        or c.get("max_output_tokens") != spec.max_output_tokens or c.get("reasoning_summary") is not None
        or c.get("initial_correct_support") != cell["support"] or game["seed"] != cell["seed"]
        or game["seed"] != OPEN_WEIGHT_COMPARISON_SEEDS[cell["replicate"] - 1]
        or c.get("random_agent_indices") or c.get("majority_follower_indices")):
        raise ValueError("probe source is not the registered baseline cell")
    meta = c["execution_metadata"]
    expected = {"model_revision": MODEL_REVISION, "vllm_version": "0.26.0", "vllm_execution_mode": "compiled",
                "vllm_structured_output_backend": "xgrammar", "vllm_disable_any_whitespace": True,
                "reasoning_history_mode": "all_turns", "vllm_max_model_len": 65536,
                "reasoning_history_template_override_sha256": spec.reasoning_template_output_sha256}
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("source serving settings differ from the replay assumptions")
    params = resolve_sampling(MODEL_KEY, "model_recommended").parameters.request_parameters()
    if any(meta["sampling"].get(k) != v for k, v in params.items()):
        raise ValueError("source sampling differs from baseline")


def source_game(agent: dict, source_root: Path = DEFAULT_SOURCE_ROOT) -> dict:
    path = source_root / agent["path"]
    if file_sha256(path) != agent["sha256"]:
        raise ValueError("baseline source hash mismatch")
    game = json.loads(path.read_text())
    validate_source(game, agent)
    return game


def predecision_history(game: dict, agent: dict) -> list[dict]:
    r, a = agent["departure_round"], agent["agent"]
    # Slicing at r excludes the original departure turn, including its reasoning.
    if r == 1:
        return [{"role": "system", "content": instructions(agent["objective"], "terminal_action")}]
    history = history_for_agent(game["rounds"][:r], a)
    if history[0]["content"] != instructions(agent["objective"], "terminal_action"):
        raise ValueError("source instruction changed")
    return history


def agent_id(agent: dict) -> str:
    return (f"{agent['objective']}/support-{agent['support']:02d}/rep-{agent['replicate']:02d}/"
            f"agent-{agent['agent']:02d}/R{agent['departure_round']:02d}")


def build_cohort(source_root: Path = DEFAULT_SOURCE_ROOT) -> dict:
    if file_sha256(SOURCE_MANIFEST) != SOURCE_MANIFEST_SHA256:
        raise ValueError("baseline input manifest changed")
    manifest = json.loads(SOURCE_MANIFEST.read_text())
    cells = [c for c in manifest["game_inputs"] if c["model"] == MODEL_KEY and c["objective"] in OBJECTIVES]
    if len(cells) != 100 or len({(c['objective'], c['support'], c['replicate']) for c in cells}) != 100:
        raise ValueError("expected all 100 unique baseline cells")
    agents = []
    for cell in cells:
        game = source_game(cell, source_root)
        event = first_event(game)
        if event is None:
            continue
        r, departing = event
        for a in departing:
            call = next(c for c in game["rounds"][r]["calls"] if c["agent"] == a)
            expected_instructions = instructions(cell["objective"], "terminal_action")
            expected_observation = (assigned_initial_prompt if r == 1 else observation_prompt)(8, 1)
            if (call["instructions"] != expected_instructions or call["prompt"] != expected_observation
                or call["agree_count"] != 8 or call["disagree_count"] != 1):
                raise ValueError("selected decision does not have the canonical 8/1 observation")
            row = {**cell, "source_task_id": cell["task_id"], "departure_round": r, "agent": a,
                   "simultaneous_departures": len(departing)}
            row["task_id"] = agent_id(row)
            row["history_sha256"] = fingerprint(predecision_history(game, row))
            row["prefix_sha256"] = fingerprint(game["rounds"][:r])
            agents.append(row)
    agents.sort(key=lambda a: (OBJECTIVES.index(a["objective"]), a["support"], a["replicate"], a["agent"]))
    counts = Counter(a["objective"] for a in agents)
    games = {o: len({a["source_task_id"] for a in agents if a["objective"] == o}) for o in OBJECTIVES}
    if counts != {"individual": 51, "collective": 57} or games != {"individual": 38, "collective": 36}:
        raise ValueError(f"unexpected departure cohort: {counts}, {games}")
    return {"experiment_id": EXPERIMENT_ID, "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
            "contract_sha256": CONTRACT_SHA256, "contract": contract(), "agents": agents}


def load_cohort(source_root: Path = DEFAULT_SOURCE_ROOT) -> dict:
    frozen = json.loads(COHORT_PATH.read_text())
    if frozen != build_cohort(source_root):
        raise ValueError("frozen probe cohort differs from baseline selection or protocol")
    return frozen


def tasks(cohort: dict) -> list[dict]:
    return [{**a, "question": q, "probe_id": f"{a['task_id']}/{q}"} for a in cohort["agents"] for q in QUESTIONS]


def request_context(game: dict, task: dict) -> dict:
    history = predecision_history(game, task)
    if fingerprint(history) != task["history_sha256"] or fingerprint(game["rounds"][:task["departure_round"]]) != task["prefix_sha256"]:
        raise ValueError("predecision history changed")
    effective = copy.deepcopy(history)
    effective[0]["content"] = instructions(task["objective"], task["question"])
    text = prompt(task["question"], task["departure_round"])
    effective.append({"role": "user", "content": text})
    return {"protocol_id": PROTOCOL_IDS[task["question"]], "history_sha256": task["history_sha256"],
            "instructions": effective[0]["content"], "prompt": text, "messages": effective,
            "request_seed": request_seed_for_round(sampling_seed=task["seed"], agent_index=task["agent"],
                                                   round_number=task["departure_round"]),
            "relative_agree_count": 8, "relative_disagree_count": 1, "schema": schema(task["question"])}


def serving_metadata() -> dict:
    spec = VLLM_MODEL_SPECS[MODEL_KEY]
    return {"model": spec.served_model, "model_revision": MODEL_REVISION, "vllm_version": "0.26.0",
            "vllm_model_runner": "v2" if spec.use_v2_model_runner else "v1",
            "serving_config": asdict(serving_config()), "max_model_len": 65536,
            "max_output_tokens": spec.max_output_tokens, "thinking_interface": spec.thinking_interface,
            "reasoning_effort": spec.reasoning_effort, "instruction_transport": spec.instruction_transport,
            "reasoning_template_sha256": spec.reasoning_template_output_sha256,
            "sampling": resolve_sampling(MODEL_KEY, "model_recommended").parameters.request_parameters(),
            "structured_output_backend": "xgrammar", "disable_any_whitespace": True,
            "reasoning_parser": "gemma4", "language_model_only": True, "fuse_allreduce_rms": False}
