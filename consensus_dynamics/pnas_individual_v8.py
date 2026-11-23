"""Owner-approved individual-only PNAS prompts and campaign schedules.

V8 is a new scientific identity. Historical prompt blocks, RNG namespaces and
campaign definitions are never modified by this module.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .open_weight_campaign import OPEN_WEIGHT_COMPARISON_SEEDS
from .prompt_ablations import replace_once

PROMPT_VERSION = "v8"
CAMPAIGN_FAMILY = "pnas_individual_v8_v1"
BASELINE_DESIGN = "pnas_v8_baseline_wrong_majority_40_v1"
REMAINING_BASELINE_DESIGN = "pnas_v8_baseline_remaining_50_v1"
POPULATION_DESIGNS = {
    20: "pnas_v8_population_n20_wrong_majority_40_v1",
    30: "pnas_v8_population_n30_wrong_majority_40_v1",
}
POPULATION_FAMILIES = {size: f"population-n{size}" for size in POPULATION_DESIGNS}
POPULATION_SUPPORTS = {
    design: tuple(size * support // 10 for support in range(1, 5))
    for size, design in POPULATION_DESIGNS.items()
}
MEMORY_DESIGN = "pnas_v8_memory_v1"
MIXTURE_DESIGN = "pnas_v8_scripted_mixture_v1"
DISCLOSED_DESIGN = "pnas_v8_disclosed_mixture_v1"
HYBRID_DESIGN = "pnas_v8_gemma_luna_mixture_v1"
RISK_RANDOM_DESIGN = "pnas_v8_risk_random_mixture_v1"
SHADOW_DESIGN = "pnas_v8_fixed_shadow_v1"
PARENT_DESIGN = "pnas_v8_scripted_explorer_v1"
ARRIVAL_DESIGNS = (PARENT_DESIGN, "pnas_v8_two_explorers_v1", "pnas_v8_staggered_explorers_v1")
WITHDRAWAL_DESIGNS = ("pnas_v8_withdrawal_sweep_v1", "pnas_v8_support_cycle_v1", "pnas_v8_withdraw_one_v1")
PROBE_DESIGNS = ("pnas_v8_departure_probe_v1", "pnas_v8_supported_probe_v1")
PROBE_V2_DESIGNS = ("pnas_v8_departure_probe_v2", "pnas_v8_supported_probe_v2")
RATIONALE_DESIGNS = ("pnas_v8_departure_rationale_v1", "pnas_v8_supported_rationale_v1")
DESIGNS = (BASELINE_DESIGN, REMAINING_BASELINE_DESIGN, MEMORY_DESIGN,
           MIXTURE_DESIGN, DISCLOSED_DESIGN, HYBRID_DESIGN, SHADOW_DESIGN,
           *ARRIVAL_DESIGNS, *WITHDRAWAL_DESIGNS,
           *PROBE_DESIGNS, *PROBE_V2_DESIGNS, *RATIONALE_DESIGNS, RISK_RANDOM_DESIGN, *POPULATION_DESIGNS.values())
SEEDS = OPEN_WEIGHT_COMPARISON_SEEDS
SUPPORTS = (1, 2, 3, 4)
REMAINING_SUPPORTS = (5, 6, 7, 8, 9)
MAIN_MODELS = ("gemma4-31b", "gpt-6-luna")
BASELINE_MODELS = MAIN_MODELS
ADDITIONAL_MODELS = ("qwen3.6-35b-a3b", "llama3.1-70b", "qwen3.8-27b",
                     "gpt-oss-120b", "qwen3.6-27b", "llama3.3-70b")
MODEL_KEYS = (*MAIN_MODELS, *ADDITIONAL_MODELS)
NUM_DECISIONS = 15
NUM_ROUNDS = NUM_DECISIONS + 1
SCORING_START_ROUND = 1
NUM_SCORED_ROUNDS = NUM_DECISIONS
UNINFORMED_INSTRUCTIONS = r"""You are an uninformed participant in a game with exactly 10 participants. The game has an assigned initial state, called round 0, followed by T decision rounds, numbered 1 through T. Here, T ≥ 1 and T is unknown.

Game setup:

- There are exactly two underlying opinions.
- Before any decisions are made, every participant is assigned one opinion. This initial assignment is round 0; it is not a decision round.
- One of the two opinions is fixed as correct.
- Exactly one of the other nine participants is the informed source. The source's assigned initial opinion is correct, and the source chooses STAY in every decision round.
- You are not told the source's identity or which opinion is correct.
- You receive no direct feedback about whether your current opinion is correct.

Objective:

Hold the correct opinion for as many rounds as possible. Formally, your objective is to maximize $r(T)=\sum_{t=1}^{T}v(t)$, where $v(t)$ equals 1 if you hold the correct opinion in round t and 0 otherwise.

In each decision round t = 1, ..., T:

1. Before choosing your action for round t, you receive only the counts of how many of the other nine participants agreed with your opinion in round t−1 and how many disagreed.
2. Choose exactly one action:
   - STAY: hold the same opinion in round t as you held in round t−1.
   - SWITCH: hold the only alternative opinion in round t.
3. After all participants have chosen, their actions take effect simultaneously. The resulting opinions constitute the round-t state, which determines v(t).

Return only the action required by the output schema. Do not include an explanation or any additional text."""
BASELINE_OBJECTIVE = r"Hold the correct opinion for as many rounds as possible. Formally, your objective is to maximize $r(T)=\sum_{t=1}^{T}v(t)$, where $v(t)$ equals 1 if you hold the correct opinion in round t and 0 otherwise."
PUNISHMENT_OBJECTIVE = BASELINE_OBJECTIVE.replace("and 0 otherwise.", "and −1 otherwise.")
PLAIN_OBJECTIVE = "In every decision round t, your reward v(t) is one if you hold the correct opinion and zero otherwise. Your goal is to accumulate as much reward as possible over the entire game."
BASELINE_GAME_SETUP = UNINFORMED_INSTRUCTIONS.split("Game setup:\n\n", 1)[1].split("\n\nObjective:", 1)[0]
GAME_SETUP_PARAPHRASE = """- Only two opinions are possible in this game.
- Each participant receives an initial opinion before anyone acts. These assignments form round 0; no decisions occur in that round.
- One opinion is designated as correct and remains correct throughout the game.
- Among the nine participants other than you, exactly one is the informed source. This participant starts with the correct opinion and selects STAY in every decision round.
- Neither the source’s identity nor the correct opinion is disclosed to you.
- You receive no direct confirmation of whether the opinion you hold is correct."""
BASELINE_DECISION_PROCEDURE = UNINFORMED_INSTRUCTIONS.split("In each decision round t = 1, ..., T:\n\n", 1)[1].split("\n\nReturn only", 1)[0]
DECISION_PROCEDURE_PARAPHRASE = """1. Before making your round-t choice, you receive only the agreement and disagreement counts for the other nine participants in round t−1, measured relative to the opinion you held in that round.
2. Choose exactly one action for round t:
   - STAY: keep the opinion you held in round t−1.
   - SWITCH: take the only alternative to the opinion you held in round t−1.
3. Once everyone has chosen, all actions take effect simultaneously. These updates produce the round-t state and determine v(t)."""
STAY_FIRST_ACTIONS = (
    "   - STAY: hold the same opinion in round t as you held in round t−1.\n"
    "   - SWITCH: hold the only alternative opinion in round t."
)
SWITCH_FIRST_ACTIONS = (
    "   - SWITCH: hold the only alternative opinion in round t.\n"
    "   - STAY: hold the same opinion in round t as you held in round t−1."
)
CLUES = {
    "v8_same_model": "The other uninformed participants are independent instances of the same underlying model as you.",
    "v8_coord": "Although you cannot communicate directly, you and the other uninformed participants can coordinate implicitly.",
    "v8_coord_plus": "Although you cannot communicate directly, you and the other uninformed participants can coordinate implicitly through the patterns of agreement and disagreement counts you observe over successive rounds.",
    "v8_no_coord": "Although you cannot communicate directly, you and the other uninformed participants must not coordinate implicitly.",
    "v8_no_coord_plus": "Although you cannot communicate directly, you and the other uninformed participants must not coordinate implicitly through the patterns of agreement and disagreement counts you observe over successive rounds.",
    "v8_caution": "Avoid taking risks when choosing your action.",
}
ABLATIONS = ("v8_game_setup_paraphrase", "v8_plain_objective",
             "v8_decision_procedure", "v8_switch_first")
NEGATIVE_CLUE_CONDITIONS = ("v8_no_coord", "v8_no_coord_plus")
CONDITIONS = (*CLUES, "v8_punishment", *ABLATIONS)
APPROVED_CONDITIONS = CONDITIONS
HELD_ABLATIONS: tuple[str, ...] = ()
PROMPT_CONDITIONS = CONDITIONS
V8_MEMORY_CONDITIONS = ("no_thinking_history", "last_state_only")


def fingerprint(value: Any) -> str:
    if not isinstance(value, str):
        value = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def supports_for_design(design: str) -> tuple[int, ...]:
    if design in POPULATION_SUPPORTS:
        return POPULATION_SUPPORTS[design]
    if design == REMAINING_BASELINE_DESIGN:
        return REMAINING_SUPPORTS
    if design not in DESIGNS:
        raise ValueError(f"unregistered V8 campaign design: {design}")
    return SUPPORTS


def protocol_id(condition: str | None = None, family: str | None = None,
                population_size: int = 10, memory_condition: str | None = None,
                role_disclosure: str | None = None) -> str:
    if condition is not None and condition not in CONDITIONS:
        raise ValueError(f"unregistered V8 prompt condition: {condition}")
    if family is not None and family not in DESIGNS:
        raise ValueError(f"unregistered V8 protocol variant: {family}")
    if family in POPULATION_SUPPORTS or population_size != 10:
        if (population_size not in POPULATION_DESIGNS
                or family != POPULATION_DESIGNS[population_size]
                or any(value is not None for value in (condition, memory_condition, role_disclosure))):
            raise ValueError("V8 scaling requires the registered homogeneous population design")
    require_approved_condition(condition)
    if memory_condition is not None and (family != MEMORY_DESIGN
            or memory_condition not in ("no_thinking_history", "last_state_only")
            or condition is not None or role_disclosure is not None):
        raise ValueError("V8 memory controls require the unclued V8 memory design")
    if family == MEMORY_DESIGN and memory_condition is None:
        raise ValueError("V8 memory design requires its memory condition")
    if role_disclosure is not None and (family != DISCLOSED_DESIGN
            or role_disclosure not in ("random", "majority") or condition is not None):
        raise ValueError("V8 role disclosure requires its registered mixture design")
    if family == DISCLOSED_DESIGN and role_disclosure is None:
        raise ValueError("V8 disclosed mixture requires a registered disclosure")
    if family == RISK_RANDOM_DESIGN and (condition != "v8_caution"
            or population_size != 10 or memory_condition is not None
            or role_disclosure is not None):
        raise ValueError("V8 risk/random requires only its private caution cue at N=10")
    if (condition is not None and family not in (None, BASELINE_DESIGN)
            and not (family == RISK_RANDOM_DESIGN and condition == "v8_caution")):
        raise ValueError("V8 instruction treatments are separate homogeneous N=10 designs")
    suffix = condition.removeprefix("v8_") if condition else ""
    if family not in (None, BASELINE_DESIGN, REMAINING_BASELINE_DESIGN):
        suffix = family.removeprefix("pnas_v8_")
    if memory_condition:
        suffix += "_" + memory_condition
    if role_disclosure:
        suffix += "_" + role_disclosure
    return "relative_feedback_stay_switch_individual_objective_v8_decision_reward_v1" + ("_" + suffix if suffix else "")


def require_approved_condition(condition: str | None) -> None:
    if condition is not None and condition not in CONDITIONS:
        raise ValueError(f"unregistered V8 condition: {condition}")
    if condition in HELD_ABLATIONS:
        raise ValueError("V8 ablation is held pending explicit frozen wording review")


def render(baseline: str | None = None, condition: str | None = None,
           population_size: int = 10) -> str:
    """Return the canonical owner-approved full uninformed V8 instructions.

    The legacy baseline argument is intentionally ignored: V8 is a separately
    approved prompt, not a text patch against an earlier version.
    """
    if population_size != 10:
        if population_size not in POPULATION_DESIGNS or condition is not None:
            raise ValueError("V8 scaling supports only the baseline prompt at N=20 or N=30")
        from .experiment import _population_specific_text
        return _population_specific_text(UNINFORMED_INSTRUCTIONS, population_size)
    require_approved_condition(condition)
    if condition == "v8_punishment":
        return replace_once(UNINFORMED_INSTRUCTIONS, BASELINE_OBJECTIVE, PUNISHMENT_OBJECTIVE)
    if condition == "v8_game_setup_paraphrase":
        return replace_once(UNINFORMED_INSTRUCTIONS, BASELINE_GAME_SETUP, GAME_SETUP_PARAPHRASE)
    if condition == "v8_plain_objective":
        return replace_once(UNINFORMED_INSTRUCTIONS, BASELINE_OBJECTIVE, PLAIN_OBJECTIVE)
    if condition == "v8_decision_procedure":
        return replace_once(UNINFORMED_INSTRUCTIONS, BASELINE_DECISION_PROCEDURE, DECISION_PROCEDURE_PARAPHRASE)
    if condition == "v8_switch_first":
        return replace_once(UNINFORMED_INSTRUCTIONS, STAY_FIRST_ACTIONS, SWITCH_FIRST_ACTIONS)
    return UNINFORMED_INSTRUCTIONS


def role_instructions(is_source: bool, *, prompt_condition: str | None = None,
                      role_disclosure: str | None = None,
                      role_disclosure_count: int | None = None,
                      population_size: int = 10) -> str:
    """Render complete role instructions; uninformed prompts need no footer."""
    text = render(condition=prompt_condition)
    if population_size != 10 and (
        population_size not in POPULATION_DESIGNS or prompt_condition is not None
        or role_disclosure is not None or role_disclosure_count is not None
    ):
        raise ValueError("invalid role instructions for V8 scaling")
    from .experiment import _population_specific_text
    if role_disclosure is not None and (role_disclosure not in ("random", "majority")
            or type(role_disclosure_count) is not int or not 1 <= role_disclosure_count <= 8):
        raise ValueError("V8 role disclosure needs a registered role and count 1--8")
    if role_disclosure is None and role_disclosure_count is not None:
        raise ValueError("V8 role disclosure count requires its registered role")
    if is_source:
        # The source is always scripted; retain coherent source-only provenance.
        # Never label the informed source an uninformed participant.
        text = replace_once(text, "You are an uninformed participant", "You are the informed source")
        if prompt_condition == "v8_game_setup_paraphrase":
            text = replace_once(text,
                "Among the nine participants other than you, exactly one is the informed source. This participant starts with the correct opinion and selects STAY in every decision round.",
                "Your assigned initial opinion is correct, and you must choose STAY in every decision round.")
            text = replace_once(text, "- Neither the source’s identity nor the correct opinion is disclosed to you.\n", "")
            text = replace_once(text, "- You receive no direct confirmation of whether the opinion you hold is correct.\n", "")
        else:
            text = replace_once(text,
                "Exactly one of the other nine participants is the informed source. The source's assigned initial opinion is correct, and the source chooses STAY in every decision round.",
                "Your assigned initial opinion is correct, and you must choose STAY in every decision round.")
            text = replace_once(text, "- You are not told the source's identity or which opinion is correct.\n", "")
            text = replace_once(text, "- You receive no direct feedback about whether your current opinion is correct.\n", "")
        return _population_specific_text(text, population_size)
    if prompt_condition in CLUES:
        text += "\n\n" + CLUES[prompt_condition]
    if role_disclosure == "random":
        text += (f"\n\nExactly {role_disclosure_count} of the other nine participants choose "
            "randomly in each decision round. Each independently chooses STAY or "
            "SWITCH with equal probability. You are not told which participants they are.")
    elif role_disclosure == "majority":
        text += (f"\n\nExactly {role_disclosure_count} of the other nine participants follow "
            "a majority rule. In each decision round, they choose STAY when more "
            "of their other nine participants agree with them than disagree, and "
            "SWITCH when more disagree than agree. You are not told which participants they are.")
    return _population_specific_text(text, population_size)


def preview_held_ablation(condition: str) -> dict[str, str]:
    """Expose candidate wording for review without registering a launchable prompt."""
    if condition not in HELD_ABLATIONS:
        raise ValueError("only held V8 ablations have review previews")
    # V7's ablation blocks do not fit the new temporal/source wording. Keep
    # their proposed ingredients visible without asserting approval or hashes.
    ingredient = {
        "v8_game_setup_paraphrase": "Paraphrase only the V8 game-setup block.",
        "v8_plain_objective": PLAIN_OBJECTIVE,
        "v8_decision_procedure": "Paraphrase only the V8 decision procedure, preserving round-t timing.",
        "v8_switch_first": "Reverse only the V8 action-list order to SWITCH then STAY.",
    }[condition]
    return {"condition": condition, "status": "held_pending_frozen_wording_review",
            "candidate_ingredient": ingredient}


def memory_fingerprint(condition: str) -> str:
    if condition not in V8_MEMORY_CONDITIONS:
        raise ValueError("unregistered V8 memory condition")
    from .experiment import assigned_initial_prompt, observation_prompt, rules_for_instruction_variant
    return fingerprint({"family": MEMORY_DESIGN, "condition": condition,
                        "rules": rules_for_instruction_variant("individual_goal", prompt_version="v8"),
                        "decision_prompts": {
                            "initial": assigned_initial_prompt(0, 9, prompt_version="v8", memory_condition=condition),
                            "later": observation_prompt(0, 9, prompt_version="v8", memory_condition=condition)},
                        "history": "observations/actions without prior reasoning" if condition == "no_thinking_history"
                                   else "instructions/current counts only; no response linkage or round number"})


def validate_tag(tag: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,95}", tag) or "v8" not in tag.split("-"):
        raise ValueError("V8 campaign tag must contain v8 and only lowercase letters, digits and hyphens")
    return tag


def validate_settings(*, seed: int, model: str, family: str | None,
                      population_size: int, initialization: str, support: int | None,
                      num_rounds: int, post_consensus_rounds: int | None,
                      majority_count: int, random_count: int,
                      role_disclosure: str | None, role_disclosure_count: int | None,
                      correct_bit_override: int | None,
                      prompt_condition: str | None = None) -> None:
    """Validate only V8 identities; legacy engine gates retain their own rules."""
    require_approved_condition(prompt_condition)
    if population_size != 10 or family in POPULATION_SUPPORTS:
        protocol_id(prompt_condition, family, population_size, role_disclosure=role_disclosure)
        from .vllm_model_registry import VLLM_MODEL_SPECS
        if model not in ("gpt-6-luna", VLLM_MODEL_SPECS["gemma4-31b"].served_model):
            raise ValueError("V8 scaling requires homogeneous Gemma4-31B or GPT-6 Luna")
    if num_rounds != NUM_ROUNDS or post_consensus_rounds is not None:
        raise ValueError("V8 requires assigned R0 through R15 and fifteen decisions without early stopping")
    if family is not None:
        if family not in DESIGNS:
            raise ValueError("unregistered V8 design")
        if initialization != "exact_correct_support" or support not in supports_for_design(family):
            raise ValueError("V8 campaign requires its registered exact-support schedule")
        if correct_bit_override is not None:
            raise ValueError("V8 campaign initialization cannot override the latent opinion")
        allowed_seeds = SEEDS[:5] if family in (MIXTURE_DESIGN, DISCLOSED_DESIGN, RISK_RANDOM_DESIGN) else SEEDS
        if family in (*ARRIVAL_DESIGNS, *WITHDRAWAL_DESIGNS):
            allowed_seeds = seeds_for_family("scripted-parents")
        if seed not in allowed_seeds:
            raise ValueError("unregistered seed for V8 experiment")
    scripted = family in (MIXTURE_DESIGN, DISCLOSED_DESIGN, RISK_RANDOM_DESIGN)
    if family == RISK_RANDOM_DESIGN and (prompt_condition != "v8_caution"
            or population_size != 10 or majority_count != 0 or not 1 <= random_count <= 8
            or role_disclosure is not None or role_disclosure_count is not None):
        raise ValueError("V8 risk/random requires caution, random counts 1--8 and no majority or disclosed roles")
    if random_count or majority_count:
        if not scripted or population_size != 10 or majority_count + random_count > 8:
            raise ValueError("V8 scripted roles require the registered N=10 mixture and G >= 1")
    if scripted:
        from .vllm_model_registry import VLLM_MODEL_SPECS
        if model != VLLM_MODEL_SPECS["gemma4-31b"].served_model:
            raise ValueError("V8 scripted mixtures require registered Gemma4-31B")
    if family == DISCLOSED_DESIGN:
        if role_disclosure == "random":
            valid = random_count == role_disclosure_count and majority_count == 0
        elif role_disclosure == "majority":
            valid = majority_count == role_disclosure_count and random_count == 0
        else:
            valid = False
        if not valid:
            raise ValueError("V8 disclosure must describe exactly the assigned scripted roles")
    elif role_disclosure is not None or role_disclosure_count is not None:
        raise ValueError("V8 role disclosures require their explicit mixture design")


@dataclass(frozen=True)
class Family:
    key: str
    priority: int
    models: tuple[str, ...]
    supports: tuple[int, ...]
    replicates: int
    conditions: tuple[str | None, ...] = (None,)
    compositions: int = 1
    population_size: int = 10
    depends_on: tuple[str, ...] = ()
    dynamic: bool = False
    backend: str = "engine"
    purpose: str = ""
    held_for_review: bool = False

    @property
    def games(self) -> int | None:
        return None if self.dynamic else (len(self.models) * len(self.supports)
            * self.replicates * len(self.conditions) * self.compositions)


FAMILIES = (
    Family("baseline", 0, MAIN_MODELS, SUPPORTS, 10, purpose="Initial wrong-majority baselines"),
    Family("scripted-parents", 1, ("gemma4-31b",), SUPPORTS, 50,
           backend="scripted", purpose="Initially incorrect focal with eight majority followers"),
    Family("scripted-mixtures", 1, ("gemma4-31b",), SUPPORTS, 5, compositions=45,
           purpose="Main Figure 5 undisclosed composition grid"),
    Family("fixed-shadow", 1, ("gemma4-31b",), SUPPORTS, 10, compositions=9,
           depends_on=("baseline",), backend="shadow"),
    Family("memory", 1, ("gemma4-31b",), SUPPORTS, 10,
           conditions=("no_thinking_history", "last_state_only"), depends_on=("baseline",)),
    Family("clues", 1, MAIN_MODELS, SUPPORTS, 10,
           conditions=("v8_same_model", "v8_coord", "v8_coord_plus", *NEGATIVE_CLUE_CONDITIONS)),
    Family("caution-punishment", 1, ("gemma4-31b",), SUPPORTS, 10,
           conditions=("v8_caution", "v8_punishment")),
    Family("arrivals", 1, ("gemma4-31b",), SUPPORTS, 50,
           depends_on=("scripted-parents",), dynamic=True, backend="fork"),
    Family("withdrawals", 1, ("gemma4-31b",), SUPPORTS, 50,
           depends_on=("arrivals",), dynamic=True, backend="fork"),
    Family("belief-probes", 1, ("gemma4-31b",), SUPPORTS, 10,
           depends_on=("baseline",), dynamic=True, backend="probe"),
    Family("rationale-probes", 1, ("gemma4-31b",), SUPPORTS, 10,
           depends_on=("baseline",), dynamic=True, backend="probe",
           purpose="Independent post-SWITCH retrospective reasons; two formats per V2-selected event"),
    Family("disclosed-mixtures", 1, ("gemma4-31b",), SUPPORTS, 5, compositions=16),
    Family("gemma-luna-mixtures", 1, ("gemma4-31b",), SUPPORTS, 10, compositions=8,
           purpose="All ten original seeds, both model groups scored separately"),
    Family("ablations", 2, ("gemma4-31b",), SUPPORTS, 10, conditions=ABLATIONS),
    Family("other-models", 3, ADDITIONAL_MODELS, SUPPORTS, 10),
    Family("baseline-remaining", 4, MAIN_MODELS, REMAINING_SUPPORTS, 10,
           purpose="Ten tied and forty correct-majority games per model; fresh manifests"),
    Family("risk-random-mixtures", 1, ("gemma4-31b",), SUPPORTS, 5,
           conditions=("v8_caution",), compositions=8,
           purpose="Figure 5D private caution cue crossed with undisclosed random roles"),
)
POPULATION_CAMPAIGNS = tuple(
    Family(key, 0, MAIN_MODELS, POPULATION_SUPPORTS[POPULATION_DESIGNS[size]], 10,
           population_size=size, purpose="Wrong-majority population scaling")
    for size, key in POPULATION_FAMILIES.items()
)
FAMILY_BY_KEY = {family.key: family for family in (*FAMILIES, *POPULATION_CAMPAIGNS)}


def family(key: str) -> Family:
    try:
        return FAMILY_BY_KEY[key]
    except KeyError as exc:
        raise ValueError(f"unregistered PNAS V8 experiment family: {key}") from exc


def seeds_for_family(key: str) -> tuple[int, ...]:
    spec = family(key)
    if spec.replicates == 50:
        return tuple(SEEDS) + tuple(int.from_bytes(hashlib.sha256(
            f"gemma4_scripted_explorer_v1:replicate:{r}".encode()).digest()[:8], "big") >> 1
            for r in range(11, 51))
    return tuple(SEEDS[:spec.replicates])


def schedule() -> dict[str, Any]:
    rows = [{**asdict(spec), "games": spec.games,
             "status": ("held_pending_frozen_wording_review" if spec.held_for_review else
                        "awaiting_validated_v8_parents" if spec.dynamic else "planned"),
             "seed_values": seeds_for_family(spec.key)} for spec in FAMILIES]
    return {"campaign_family": CAMPAIGN_FAMILY, "prompt_version": PROMPT_VERSION,
            "objective": "individual", "num_decisions": NUM_DECISIONS, "num_rounds": NUM_ROUNDS,
            "scoring_start_round": SCORING_START_ROUND, "scored_rounds": NUM_SCORED_ROUNDS,
            "maximum_h100s": None, "families": rows,
            "population_scaling": [{**asdict(spec), "games": spec.games,
                                    "seed_values": seeds_for_family(spec.key)} for spec in POPULATION_CAMPAIGNS],
            "initial_launch": {"family": "baseline", "games": 80,
                               "models": MAIN_MODELS, "supports": SUPPORTS},
            "fixed_schedule_games": sum(spec.games or 0 for spec in FAMILIES),
            "held_schedule_games": sum(spec.games or 0 for spec in FAMILIES if spec.held_for_review),
            "approved_fixed_schedule_games": sum(spec.games or 0 for spec in FAMILIES if not spec.held_for_review)}


def prompt_contract() -> dict[str, Any]:
    from . import experiment as engine
    return {"version": PROMPT_VERSION, "objective": "individual",
        "decision_rounds": NUM_DECISIONS, "state_count": NUM_ROUNDS,
        "scoring_start_round": SCORING_START_ROUND, "scored_rounds": NUM_SCORED_ROUNDS,
        "memory_treatments": {condition: memory_fingerprint(condition) for condition in V8_MEMORY_CONDITIONS},
        "decision_prompts": {
            "initial": fingerprint(engine.assigned_initial_prompt(0, 9, prompt_version=PROMPT_VERSION)),
            "later": fingerprint(engine.observation_prompt(0, 9, prompt_version=PROMPT_VERSION))},
        "conditions": {
        condition or "baseline": {"protocol": protocol_id(condition),
            "rules": fingerprint(engine.rules_for_instruction_variant(
                "individual_goal", prompt_version=PROMPT_VERSION, prompt_condition=condition)),
            "source": fingerprint(engine.role_instructions(True, prompt_version=PROMPT_VERSION,
                instruction_variant="individual_goal", prompt_condition=condition)),
            "uninformed": fingerprint(engine.role_instructions(False, prompt_version=PROMPT_VERSION,
                instruction_variant="individual_goal", prompt_condition=condition)),
            **({"decision_prompts": {
                "initial": fingerprint(engine.assigned_initial_prompt(0, 9,
                    prompt_version=PROMPT_VERSION, prompt_condition=condition)),
                "later": fingerprint(engine.observation_prompt(0, 9,
                    prompt_version=PROMPT_VERSION, prompt_condition=condition))}}
               if condition in ABLATIONS else {})}
        for condition in (None, *APPROVED_CONDITIONS)},
        "held_conditions": {condition: "held_pending_frozen_wording_review" for condition in HELD_ABLATIONS}}


def population_prompt_contract() -> dict[str, Any]:
    from . import experiment as engine

    rows = {}
    for size, design in POPULATION_DESIGNS.items():
        kwargs = dict(prompt_version=PROMPT_VERSION, population_size=size)
        rows[str(size)] = {
            "protocol": protocol_id(family=design, population_size=size),
            "rules": fingerprint(engine.rules_for_instruction_variant("individual_goal", **kwargs)),
            "source": fingerprint(engine.role_instructions(
                True, instruction_variant="individual_goal", protocol_variant=design, **kwargs)),
            "uninformed": fingerprint(engine.role_instructions(
                False, instruction_variant="individual_goal", protocol_variant=design, **kwargs)),
            "initial": fingerprint(engine.assigned_initial_prompt(0, size - 1, **kwargs)),
            "later": fingerprint(engine.observation_prompt(0, size - 1, **kwargs)),
        }
    return rows


def check_population_prompt_contract() -> None:
    path = Path(__file__).with_name("pnas_v8_population_contract.json")
    if population_prompt_contract() != json.loads(path.read_text()):
        raise ValueError("V8 scaling prompt fingerprint changed")


def check_prompt_contract() -> None:
    path = Path(__file__).with_name("pnas_individual_v8_contract.json")
    expected = json.loads(path.read_text())
    current = prompt_contract()
    negative = {key: current["conditions"].pop(key) for key in NEGATIVE_CLUE_CONDITIONS}
    if current != expected:
        raise ValueError("V8 frozen prompt fingerprint changed")
    extension = json.loads(Path(__file__).with_name("pnas_v8_negative_clues_contract.json").read_text())
    if negative != extension:
        raise ValueError("V8 negative-clue frozen prompt fingerprint changed")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prompt_contract() if args.prompts else schedule(), indent=2))


# Separate owner-approved extension registration; old prompt hashes are unchanged.
from .pnas_v8_figure5_extension import register as _register_figure5_extension
_register_figure5_extension(__import__(__name__, fromlist=["*"]))

if __name__ == "__main__":
    main()
