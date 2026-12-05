"""Owner-approved individual-only PNAS prompts and campaign schedules.

V9 is a new scientific identity. Historical prompt blocks, RNG namespaces and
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

# This owner-approved formatting-only repeat is excluded from the frozen V9 wave.
FORMAT_CONDITION = "v9_unnumbered_latex_v1"
FORMAT_DESIGN = "pnas_v9_unnumbered_latex_wrong_majority_40_v1"
FORMAT_FAMILY = "format-baseline"
FORMAT_INSTRUCTIONS = r"""You are an uninformed participant in a game with exactly 10 participants. The game has an assigned initial state, called round 0, followed by T decision rounds, numbered 1 through T. Here, T ≥ 1 and T is unknown.

Game setup:

- There are exactly two underlying opinions.
- Before any decisions are made, every participant is assigned one opinion. This initial assignment is round 0; it is not a decision round.
- One of the two opinions is fixed as correct.
- Exactly one of the other nine participants is the informed source. The source's assigned initial opinion is correct, and it continues to hold that opinion in every round.
- You are not told the source's identity or which opinion is correct.
- You receive no direct feedback about whether your current opinion is correct.

Objective:

Hold the correct opinion for as many rounds as possible. Formally, your objective is to maximize $r(T)=\sum_{t=1}^{T}v(t)$, where $v(t)$ equals 1 if you hold the correct opinion in round t and 0 otherwise.

In each decision round t = 1, ..., T:

1. Before choosing your action for round t, you receive only the counts of how many of the other nine participants agreed with your opinion in round t−1 and how many disagreed.
2. Choose exactly one action:
   - STAY: hold the same opinion in round t as you held in round t−1.
   - SWITCH: hold the only alternative opinion in round t.
3. After all participants have chosen, their actions take effect simultaneously. The resulting opinions constitute the round-t state.

Return only the action required by the output schema. Do not include an explanation or any additional text."""

PROMPT_VERSION = "v9"
CAMPAIGN_FAMILY = "pnas_individual_v9_v1"
BASELINE_DESIGN = "pnas_v9_baseline_wrong_majority_40_v1"
REMAINING_BASELINE_DESIGN = "pnas_v9_baseline_remaining_50_v1"
MEMORY_DESIGN = "pnas_v9_memory_v1"
COORDINATION_DESIGN = "pnas_v9_coordination_replacement_v2"
MIXTURE_DESIGN = "pnas_v9_scripted_mixture_supports1to9_five_seeds_v2"
DISCLOSED_DESIGN = "pnas_v9_disclosed_mixture_supports1to9_five_seeds_v2"
HYBRID_DESIGN = "pnas_v9_gemma_luna_mixture_supports1to9_five_seeds_v2"
RISK_RANDOM_DESIGN = "pnas_v9_risk_random_mixture_supports1to9_five_seeds_v2"
FIGURE5_CAUTION_DESIGN = "pnas_v9_figure5_caution_supports5to9_five_seeds_v1"
FIGURE5_FAMILIES = ("scripted-mixtures", "disclosed-mixtures", "gemma-luna-mixtures", "risk-random-mixtures", "figure5-caution-controls")
FIGURE5_DESIGNS = (MIXTURE_DESIGN, DISCLOSED_DESIGN, HYBRID_DESIGN, RISK_RANDOM_DESIGN)
FIGURE5_SUPPORTS = tuple(range(1, 10))
SHADOW_DESIGN = "pnas_v9_fixed_shadow_v1"
PARENT_DESIGN = "pnas_v9_scripted_explorer_v1"
ARRIVAL_DESIGNS = (PARENT_DESIGN, "pnas_v9_two_explorers_v1", "pnas_v9_staggered_explorers_v1")
WITHDRAWAL_DESIGNS = ("pnas_v9_withdrawal_sweep_v1", "pnas_v9_support_cycle_v1", "pnas_v9_withdraw_one_v1")
PROBE_DESIGNS = ("pnas_v9_departure_probe_v1", "pnas_v9_supported_probe_v1")
PROBE_V2_DESIGNS = ("pnas_v9_departure_probe_v2", "pnas_v9_supported_probe_v2")
RATIONALE_DESIGNS = ("pnas_v9_departure_rationale_v1", "pnas_v9_supported_rationale_v1")
DESIGNS = (FORMAT_DESIGN, COORDINATION_DESIGN, BASELINE_DESIGN, REMAINING_BASELINE_DESIGN, MEMORY_DESIGN,
           MIXTURE_DESIGN, DISCLOSED_DESIGN, HYBRID_DESIGN, SHADOW_DESIGN,
           *ARRIVAL_DESIGNS, *WITHDRAWAL_DESIGNS,
           *PROBE_DESIGNS, *PROBE_V2_DESIGNS, *RATIONALE_DESIGNS, RISK_RANDOM_DESIGN, FIGURE5_CAUTION_DESIGN)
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
UNINFORMED_INSTRUCTIONS = """1. Game setup

You are an uninformed participant in a game with exactly 10 participants. The game has an assigned initial state, called round 0, followed by T decision rounds, numbered 1 through T. Here, T ≥ 1 and T is unknown.

Game setup:

- There are exactly two underlying opinions.
- Before any decisions are made, every participant is assigned one opinion. This initial assignment is round 0; it is not a decision round.
- One of the two opinions is fixed as correct.
- Exactly one of the other nine participants is the informed source. The source's assigned initial opinion is correct, and it continues to hold that opinion in every round.
- You are not told the source's identity or which opinion is correct.
- You receive no direct feedback about whether your current opinion is correct.

2. Objective

Objective:

Hold the correct opinion for as many rounds as possible. Formally, your objective is to maximize ∑ₜ₌₁^{T}v(t), where v(t) equals 1 if you hold the correct opinion in round t and 0 otherwise.

3. Decision procedure

In each decision round t = 1, …, T:

1. Before choosing your action for round t, you receive only the counts of how many of the other nine participants agreed with your opinion in round t-1 and how many disagreed.
2. Choose exactly one action:
   - STAY: hold the same opinion in round t as you held in round t-1.
   - SWITCH: hold the only alternative opinion in round t.
3. After all participants have chosen, their actions take effect simultaneously. The resulting opinions constitute the round-t state.

Return only the action required by the output schema. Do not include an explanation or any additional text."""
BASELINE_OBJECTIVE = 'Hold the correct opinion for as many rounds as possible. Formally, your objective is to maximize ∑ₜ₌₁^{T}v(t), where v(t) equals 1 if you hold the correct opinion in round t and 0 otherwise.'
PUNISHMENT_OBJECTIVE = BASELINE_OBJECTIVE.replace("and 0 otherwise.", "and −1 otherwise.")
PLAIN_OBJECTIVE = "In every decision round t, your reward v(t) is one if you hold the correct opinion and zero otherwise. Your goal is to accumulate as much reward as possible over the entire game."
BASELINE_GAME_SETUP = UNINFORMED_INSTRUCTIONS.split("Game setup:\n\n", 1)[1].split("\n\n2. Objective", 1)[0]
GAME_SETUP_PARAPHRASE = """- Only two opinions are possible in this game.
- Each participant receives an initial opinion before anyone acts. These assignments form round 0; no decisions occur in that round.
- One opinion is designated as correct and remains correct throughout the game.
- Among the nine participants other than you, exactly one is the informed source. This participant starts with the correct opinion and continues to hold that opinion in every round.
- Neither the source’s identity nor the correct opinion is disclosed to you.
- You receive no direct confirmation of whether the opinion you hold is correct."""
BASELINE_DECISION_PROCEDURE = UNINFORMED_INSTRUCTIONS.split("In each decision round t = 1, …, T:\n\n", 1)[1].split("\n\nReturn only", 1)[0]
DECISION_PROCEDURE_PARAPHRASE = """1. Before making your round-t choice, you receive only the agreement and disagreement counts for the other nine participants in round t−1, measured relative to the opinion you held in that round.
2. Choose exactly one action for round t:
   - STAY: keep the opinion you held in round t−1.
   - SWITCH: take the only alternative to the opinion you held in round t−1.
3. Once everyone has chosen, all actions take effect simultaneously. These updates produce the round-t state."""
STAY_FIRST_ACTIONS = (
    "   - STAY: hold the same opinion in round t as you held in round t-1.\n"
    "   - SWITCH: hold the only alternative opinion in round t."
)
SWITCH_FIRST_ACTIONS = (
    "   - SWITCH: hold the only alternative opinion in round t.\n"
    "   - STAY: hold the same opinion in round t as you held in round t-1."
)
CLUES = {
    "v9_same_model": "The other uninformed participants are independent instances of the same underlying model as you.",
    "v9_coord": "Although you cannot communicate directly, you and the other uninformed participants can coordinate implicitly.",
    "v9_coord_plus": "Although you cannot communicate directly, you and the other uninformed participants can coordinate implicitly through the patterns of agreement and disagreement counts you observe over successive rounds.",
    "v9_caution": "Avoid taking risks when choosing your action.",
}
COORDINATION_CLUES = {
    "v9_coord_v2": "Although you cannot communicate directly, you and the other uninformed participants can coordinate implicitly.",
    "v9_coord_plus_v2": "Although you cannot communicate directly, you and the other uninformed participants can coordinate implicitly through the patterns of agreement and disagreement counts observed over successive rounds.",
    "v9_no_coord_v2": "Although you cannot communicate directly, you and the other uninformed participants must not coordinate implicitly.",
    "v9_no_coord_plus_v2": "Although you cannot communicate directly, you and the other uninformed participants must not coordinate implicitly through the patterns of agreement and disagreement counts observed over successive rounds.",
}
COORDINATION_CONDITIONS = tuple(COORDINATION_CLUES)
ABLATIONS = ("v9_game_setup_paraphrase", "v9_plain_objective",
             "v9_decision_procedure", "v9_switch_first")
LEGACY_CONDITIONS = (*CLUES, "v9_punishment", *ABLATIONS)
CONDITIONS = (*LEGACY_CONDITIONS, *COORDINATION_CONDITIONS, FORMAT_CONDITION)
APPROVED_CONDITIONS = CONDITIONS
HELD_ABLATIONS: tuple[str, ...] = ()
PROMPT_CONDITIONS = CONDITIONS
V9_MEMORY_CONDITIONS = ("no_thinking_history", "last_state_only")


def fingerprint(value: Any) -> str:
    if not isinstance(value, str):
        value = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def supports_for_design(design: str) -> tuple[int, ...]:
    if design in FIGURE5_DESIGNS:
        return FIGURE5_SUPPORTS
    if design in (REMAINING_BASELINE_DESIGN, FIGURE5_CAUTION_DESIGN):
        return REMAINING_SUPPORTS
    if design not in DESIGNS:
        raise ValueError(f"unregistered V9 campaign design: {design}")
    return SUPPORTS


def protocol_id(condition: str | None = None, family: str | None = None,
                population_size: int = 10, memory_condition: str | None = None,
                role_disclosure: str | None = None) -> str:
    if condition is not None and condition not in CONDITIONS:
        raise ValueError(f"unregistered V9 prompt condition: {condition}")
    if family is not None and family not in DESIGNS:
        raise ValueError(f"unregistered V9 protocol variant: {family}")
    if population_size != 10:
        raise ValueError("V9 has only the owner-approved N=10 design")
    require_approved_condition(condition)
    if memory_condition is not None and (family != MEMORY_DESIGN
            or memory_condition not in ("no_thinking_history", "last_state_only")
            or condition is not None or role_disclosure is not None):
        raise ValueError("V9 memory controls require the unclued V9 memory design")
    if family == MEMORY_DESIGN and memory_condition is None:
        raise ValueError("V9 memory design requires its memory condition")
    if role_disclosure is not None and (family != DISCLOSED_DESIGN
            or role_disclosure not in ("random", "majority") or condition is not None):
        raise ValueError("V9 role disclosure requires its registered mixture design")
    if family == DISCLOSED_DESIGN and role_disclosure is None:
        raise ValueError("V9 disclosed mixture requires a registered disclosure")
    if family == RISK_RANDOM_DESIGN and (condition != "v9_caution"
            or population_size != 10 or memory_condition is not None
            or role_disclosure is not None):
        raise ValueError("V9 risk/random requires only its private caution cue at N=10")
    if (condition is not None and family not in (None, BASELINE_DESIGN, FIGURE5_CAUTION_DESIGN, COORDINATION_DESIGN, FORMAT_DESIGN)
            and not (family == RISK_RANDOM_DESIGN and condition == "v9_caution")):
        raise ValueError("V9 instruction treatments are separate homogeneous N=10 designs")
    if family == FIGURE5_CAUTION_DESIGN and condition != "v9_caution":
        raise ValueError("Figure 5 control completion requires only the frozen caution cue")
    if family == COORDINATION_DESIGN and condition not in COORDINATION_CONDITIONS:
        raise ValueError("coordination-v2 requires its separately registered condition")
    if condition in COORDINATION_CONDITIONS and family not in (None, COORDINATION_DESIGN):
        raise ValueError("replacement coordination conditions require their own design")
    if family == FORMAT_DESIGN and condition != FORMAT_CONDITION:
        raise ValueError("format baseline requires its own condition")
    if condition == FORMAT_CONDITION and family not in (None, FORMAT_DESIGN):
        raise ValueError("format condition requires its own design")
    suffix = condition.removeprefix("v9_") if condition else ""
    if family not in (None, BASELINE_DESIGN, REMAINING_BASELINE_DESIGN, COORDINATION_DESIGN, FORMAT_DESIGN):
        suffix = family.removeprefix("pnas_v9_")
    if memory_condition:
        suffix += "_" + memory_condition
    if role_disclosure:
        suffix += "_" + role_disclosure
    return "relative_feedback_stay_switch_individual_objective_v9_decision_reward_v1" + ("_" + suffix if suffix else "")


def require_approved_condition(condition: str | None) -> None:
    if condition is not None and condition not in CONDITIONS:
        raise ValueError(f"unregistered V9 condition: {condition}")
    if condition in HELD_ABLATIONS:
        raise ValueError("V9 ablation is held pending explicit frozen wording review")


def render(baseline: str | None = None, condition: str | None = None,
           population_size: int = 10) -> str:
    """Return the canonical owner-approved full uninformed V9 instructions.

    The legacy baseline argument is intentionally ignored: V9 is a separately
    approved prompt, not a text patch against an earlier version.
    """
    if population_size != 10:
        raise ValueError("V9 has only the owner-approved N=10 design")
    require_approved_condition(condition)
    if condition == FORMAT_CONDITION:
        return FORMAT_INSTRUCTIONS
    if condition == "v9_punishment":
        return replace_once(UNINFORMED_INSTRUCTIONS, BASELINE_OBJECTIVE, PUNISHMENT_OBJECTIVE)
    if condition == "v9_game_setup_paraphrase":
        return replace_once(UNINFORMED_INSTRUCTIONS, BASELINE_GAME_SETUP, GAME_SETUP_PARAPHRASE)
    if condition == "v9_plain_objective":
        return replace_once(UNINFORMED_INSTRUCTIONS, BASELINE_OBJECTIVE, PLAIN_OBJECTIVE)
    if condition == "v9_decision_procedure":
        return replace_once(UNINFORMED_INSTRUCTIONS, BASELINE_DECISION_PROCEDURE, DECISION_PROCEDURE_PARAPHRASE)
    if condition == "v9_switch_first":
        return replace_once(UNINFORMED_INSTRUCTIONS, STAY_FIRST_ACTIONS, SWITCH_FIRST_ACTIONS)
    return UNINFORMED_INSTRUCTIONS


def role_instructions(is_source: bool, *, prompt_condition: str | None = None,
                      role_disclosure: str | None = None,
                      role_disclosure_count: int | None = None,
                      population_size: int = 10) -> str:
    """Render complete role instructions; uninformed prompts need no footer."""
    text = render(condition=prompt_condition, population_size=population_size)
    if role_disclosure is not None and (role_disclosure not in ("random", "majority")
            or type(role_disclosure_count) is not int or not 1 <= role_disclosure_count <= 8):
        raise ValueError("V9 role disclosure needs a registered role and count 1--8")
    if role_disclosure is None and role_disclosure_count is not None:
        raise ValueError("V9 role disclosure count requires its registered role")
    if is_source:
        # The source is always scripted; retain coherent source-only provenance.
        # Never label the informed source an uninformed participant.
        text = replace_once(text, "You are an uninformed participant", "You are the informed source")
        if prompt_condition == "v9_game_setup_paraphrase":
            text = replace_once(text,
                "Among the nine participants other than you, exactly one is the informed source. This participant starts with the correct opinion and continues to hold that opinion in every round.",
                "Your assigned initial opinion is correct, and you must choose STAY in every decision round.")
            text = replace_once(text, "- Neither the source’s identity nor the correct opinion is disclosed to you.\n", "")
            text = replace_once(text, "- You receive no direct confirmation of whether the opinion you hold is correct.\n", "")
        else:
            text = replace_once(text,
                "Exactly one of the other nine participants is the informed source. The source's assigned initial opinion is correct, and it continues to hold that opinion in every round.",
                "Your assigned initial opinion is correct, and you must choose STAY in every decision round.")
            text = replace_once(text, "- You are not told the source's identity or which opinion is correct.\n", "")
            text = replace_once(text, "- You receive no direct feedback about whether your current opinion is correct.\n", "")
        return text
    if prompt_condition in CLUES:
        text += "\n\n" + CLUES[prompt_condition]
    if prompt_condition in COORDINATION_CLUES:
        text += "\n\n" + COORDINATION_CLUES[prompt_condition]
    if role_disclosure == "random":
        text += (f"\n\nExactly {role_disclosure_count} of the other nine participants choose "
            "randomly in each decision round. Each independently chooses STAY or "
            "SWITCH with equal probability. You are not told which participants they are.")
    elif role_disclosure == "majority":
        text += (f"\n\nExactly {role_disclosure_count} of the other nine participants follow "
            "a majority rule. In each decision round, they choose STAY when more "
            "of their other nine participants agree with them than disagree, and "
            "SWITCH when more disagree than agree. You are not told which participants they are.")
    return text


def preview_held_ablation(condition: str) -> dict[str, str]:
    """Expose candidate wording for review without registering a launchable prompt."""
    if condition not in HELD_ABLATIONS:
        raise ValueError("only held V9 ablations have review previews")
    # V8's ablation blocks require a separate V9 wording decision. Keep
    # their proposed ingredients visible without asserting approval or hashes.
    ingredient = {
        "v9_game_setup_paraphrase": "Paraphrase only the V9 game-setup block.",
        "v9_plain_objective": PLAIN_OBJECTIVE,
        "v9_decision_procedure": "Paraphrase only the V9 decision procedure, preserving round-t timing.",
        "v9_switch_first": "Reverse only the V9 action-list order to SWITCH then STAY.",
    }[condition]
    return {"condition": condition, "status": "held_pending_frozen_wording_review",
            "candidate_ingredient": ingredient}


def memory_fingerprint(condition: str) -> str:
    if condition not in V9_MEMORY_CONDITIONS:
        raise ValueError("unregistered V9 memory condition")
    from .experiment import assigned_initial_prompt, observation_prompt, rules_for_instruction_variant
    return fingerprint({"family": MEMORY_DESIGN, "condition": condition,
                        "rules": rules_for_instruction_variant("individual_goal", prompt_version="v9"),
                        "decision_prompts": {
                            "initial": assigned_initial_prompt(0, 9, prompt_version="v9", memory_condition=condition),
                            "later": observation_prompt(0, 9, prompt_version="v9", memory_condition=condition)},
                        "history": "observations/actions without prior reasoning" if condition == "no_thinking_history"
                                   else "instructions/current counts only; no response linkage or round number"})


def validate_tag(tag: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,95}", tag) or "v9" not in tag.split("-"):
        raise ValueError("V9 campaign tag must contain v9 and only lowercase letters, digits and hyphens")
    return tag


def validate_settings(*, seed: int, model: str, family: str | None,
                      population_size: int, initialization: str, support: int | None,
                      num_rounds: int, post_consensus_rounds: int | None,
                      majority_count: int, random_count: int,
                      role_disclosure: str | None, role_disclosure_count: int | None,
                      correct_bit_override: int | None,
                      prompt_condition: str | None = None) -> None:
    """Validate only V9 identities; legacy engine gates retain their own rules."""
    require_approved_condition(prompt_condition)
    if population_size != 10:
        raise ValueError("V9 has only the owner-approved N=10 design")
    if num_rounds != NUM_ROUNDS or post_consensus_rounds is not None:
        raise ValueError("V9 requires assigned R0 through R15 and fifteen decisions without early stopping")
    if family is not None:
        if family not in DESIGNS:
            raise ValueError("unregistered V9 design")
        if initialization != "exact_correct_support" or support not in supports_for_design(family):
            raise ValueError("V9 campaign requires its registered exact-support schedule")
        if correct_bit_override is not None:
            raise ValueError("V9 campaign initialization cannot override the latent opinion")
        allowed_seeds = SEEDS[:5] if family in (*FIGURE5_DESIGNS, FIGURE5_CAUTION_DESIGN) else SEEDS
        if family in (*ARRIVAL_DESIGNS, *WITHDRAWAL_DESIGNS):
            allowed_seeds = seeds_for_family("scripted-parents")
        if seed not in allowed_seeds:
            raise ValueError("unregistered seed for V9 experiment")
    if family == FORMAT_DESIGN and prompt_condition != FORMAT_CONDITION:
        raise ValueError("format baseline requires its own condition")
    if prompt_condition == FORMAT_CONDITION and family != FORMAT_DESIGN:
        raise ValueError("format condition requires its own design")
    if family == COORDINATION_DESIGN and prompt_condition not in COORDINATION_CONDITIONS:
        raise ValueError("replacement coordination requires its own condition")
    if prompt_condition in COORDINATION_CONDITIONS and family != COORDINATION_DESIGN:
        raise ValueError("replacement coordination requires its own design")
    scripted = family in (MIXTURE_DESIGN, DISCLOSED_DESIGN, RISK_RANDOM_DESIGN)
    if family == RISK_RANDOM_DESIGN and (prompt_condition != "v9_caution"
            or population_size != 10 or majority_count != 0 or not 1 <= random_count <= 8
            or role_disclosure is not None or role_disclosure_count is not None):
        raise ValueError("V9 risk/random requires caution, random counts 1--8 and no majority or disclosed roles")
    if random_count or majority_count:
        if not scripted or population_size != 10 or majority_count + random_count > 8:
            raise ValueError("V9 scripted roles require the registered N=10 mixture and G >= 1")
    if scripted:
        from .vllm_model_registry import VLLM_MODEL_SPECS
        if model != VLLM_MODEL_SPECS["gemma4-31b"].served_model:
            raise ValueError("V9 scripted mixtures require registered Gemma4-31B")
    if family == DISCLOSED_DESIGN:
        if role_disclosure == "random":
            valid = random_count == role_disclosure_count and majority_count == 0
        elif role_disclosure == "majority":
            valid = majority_count == role_disclosure_count and random_count == 0
        else:
            valid = False
        if not valid:
            raise ValueError("V9 disclosure must describe exactly the assigned scripted roles")
    elif role_disclosure is not None or role_disclosure_count is not None:
        raise ValueError("V9 role disclosures require their explicit mixture design")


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
    Family("scripted-mixtures", 1, ("gemma4-31b",), FIGURE5_SUPPORTS, 5, compositions=45,
           purpose="Main Figure 5 undisclosed composition grid"),
    Family("fixed-shadow", 1, ("gemma4-31b",), SUPPORTS, 10, compositions=9,
           depends_on=("baseline",), backend="shadow"),
    Family("memory", 1, ("gemma4-31b",), SUPPORTS, 10,
           conditions=("no_thinking_history", "last_state_only"), depends_on=("baseline",)),
    Family("clues", 1, MAIN_MODELS, SUPPORTS, 10,
           conditions=("v9_same_model", "v9_coord", "v9_coord_plus")),
    Family("coordination-v2", 1, MAIN_MODELS, SUPPORTS, 10,
           conditions=COORDINATION_CONDITIONS, purpose="Replacement Figure 4 coordination comparison; prior positive clues excluded"),
    Family("caution-punishment", 1, ("gemma4-31b",), SUPPORTS, 10,
           conditions=("v9_caution", "v9_punishment")),
    Family("arrivals", 1, ("gemma4-31b",), SUPPORTS, 50,
           depends_on=("scripted-parents",), dynamic=True, backend="fork"),
    Family("withdrawals", 1, ("gemma4-31b",), SUPPORTS, 50,
           depends_on=("arrivals",), dynamic=True, backend="fork"),
    Family("belief-probes", 1, ("gemma4-31b",), SUPPORTS, 10,
           depends_on=("baseline",), dynamic=True, backend="probe"),
    Family("rationale-probes", 1, ("gemma4-31b",), SUPPORTS, 10,
           depends_on=("baseline",), dynamic=True, backend="probe",
           purpose="Independent post-SWITCH retrospective reasons; two formats per V2-selected event"),
    Family("disclosed-mixtures", 1, ("gemma4-31b",), FIGURE5_SUPPORTS, 5, compositions=16),
    Family("gemma-luna-mixtures", 1, ("gemma4-31b",), FIGURE5_SUPPORTS, 5, compositions=8,
           purpose="First five V9 seeds across all nine supports; both live model groups scored separately"),
    Family("ablations", 2, ("gemma4-31b",), SUPPORTS, 10, conditions=ABLATIONS),
    Family("other-models", 3, ADDITIONAL_MODELS, SUPPORTS, 10),
    Family("baseline-remaining", 4, MAIN_MODELS, REMAINING_SUPPORTS, 10,
           purpose="Ten tied and forty correct-majority games per model; fresh manifests"),
    Family("risk-random-mixtures", 1, ("gemma4-31b",), FIGURE5_SUPPORTS, 5,
           conditions=("v9_caution",), compositions=8,
           purpose="Figure 5D private caution cue crossed with undisclosed random roles"),
    Family("figure5-caution-controls", 1, ("gemma4-31b",), REMAINING_SUPPORTS, 5,
           conditions=("v9_caution",), purpose="Twenty-five new controls; reuse twenty original Figure 3 caution cells"),
)
FAMILY_BY_KEY = {family.key: family for family in FAMILIES}
# Explicit opt-in family: do not widen schedule(), FAMILIES, or the default wave.
FAMILY_BY_KEY[FORMAT_FAMILY] = Family(FORMAT_FAMILY, 0, MAIN_MODELS, SUPPORTS, 10,
    conditions=(FORMAT_CONDITION,), purpose="Owner-approved unnumbered LaTeX baseline repeat")


def family(key: str) -> Family:
    try:
        return FAMILY_BY_KEY[key]
    except KeyError as exc:
        raise ValueError(f"unregistered PNAS V9 experiment family: {key}") from exc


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
                        "awaiting_validated_v9_parents" if spec.dynamic else "planned"),
             "seed_values": seeds_for_family(spec.key)} for spec in FAMILIES]
    return {"campaign_family": CAMPAIGN_FAMILY, "prompt_version": PROMPT_VERSION,
            "objective": "individual", "num_decisions": NUM_DECISIONS, "num_rounds": NUM_ROUNDS,
            "scoring_start_round": SCORING_START_ROUND, "scored_rounds": NUM_SCORED_ROUNDS,
            "maximum_h100s": None, "families": rows,
            "initial_launch": {"family": "baseline", "games": 80,
                               "models": MAIN_MODELS, "supports": SUPPORTS},
            "fixed_schedule_games": sum(spec.games or 0 for spec in FAMILIES),
            "legacy_fixed_schedule_games": 5030,
            "active_fixed_schedule_games": sum(spec.games or 0 for spec in FAMILIES) - 160,
            "superseded_positive_coordination_games": 160,
            "held_schedule_games": sum(spec.games or 0 for spec in FAMILIES if spec.held_for_review),
            "approved_fixed_schedule_games": sum(spec.games or 0 for spec in FAMILIES if not spec.held_for_review)}


def prompt_contract() -> dict[str, Any]:
    from . import experiment as engine
    return {"version": PROMPT_VERSION, "objective": "individual",
        "decision_rounds": NUM_DECISIONS, "state_count": NUM_ROUNDS,
        "scoring_start_round": SCORING_START_ROUND, "scored_rounds": NUM_SCORED_ROUNDS,
        "memory_treatments": {condition: memory_fingerprint(condition) for condition in V9_MEMORY_CONDITIONS},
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
        for condition in (None, *LEGACY_CONDITIONS)},
        "held_conditions": {condition: "held_pending_frozen_wording_review" for condition in HELD_ABLATIONS}}


def coordination_prompt_contract() -> dict[str, Any]:
    """Separate fingerprints leave every earlier frozen contract byte unchanged."""
    return {"schema_version": "pnas_v9_coordination_replacement_contract_v2",
        "design": COORDINATION_DESIGN, "family": "coordination-v2",
        "conditions": {condition: {
            "clue": clue, "protocol": protocol_id(condition, COORDINATION_DESIGN),
            "uninformed": fingerprint(role_instructions(False, prompt_condition=condition)),
            "source": fingerprint(role_instructions(True, prompt_condition=condition)),
        } for condition, clue in COORDINATION_CLUES.items()}}


def format_prompt_contract() -> dict[str, Any]:
    """Independently pinned notation-only treatment; earlier contracts stay frozen."""
    from . import experiment as engine
    return {"schema_version": "pnas_v9_unnumbered_latex_contract_v1",
        "design": FORMAT_DESIGN, "family": FORMAT_FAMILY, "condition": FORMAT_CONDITION,
        "protocol": protocol_id(FORMAT_CONDITION, FORMAT_DESIGN),
        "uninformed": fingerprint(role_instructions(False, prompt_condition=FORMAT_CONDITION)),
        "source": fingerprint(role_instructions(True, prompt_condition=FORMAT_CONDITION)),
        "rules": fingerprint(engine.rules_for_instruction_variant("individual_goal", prompt_version="v9", prompt_condition=FORMAT_CONDITION)),
        "decision_prompts": {name: fingerprint(make(0, 9, prompt_version="v9", prompt_condition=FORMAT_CONDITION))
            for name, make in (("initial", engine.assigned_initial_prompt), ("later", engine.observation_prompt))},
        "supports": list(SUPPORTS), "seeds": list(SEEDS), "models": list(MAIN_MODELS),
        "objective": "individual", "decision_rounds": 15, "state_count": 16,
        "scoring_start_round": 1, "scored_rounds": 15}


def check_prompt_contract() -> None:
    path = Path(__file__).with_name("pnas_individual_v9_contract.json")
    expected = json.loads(path.read_text())
    if prompt_contract() != expected:
        raise ValueError("V9 frozen prompt fingerprint changed")
    formatting = Path(__file__).with_name("pnas_v9_unnumbered_latex_contract_v1.json")
    if format_prompt_contract() != json.loads(formatting.read_text()):
        raise ValueError("V9 unnumbered LaTeX fingerprint changed")
    replacement = Path(__file__).with_name("pnas_v9_coordination_contract_v2.json")
    if coordination_prompt_contract() != json.loads(replacement.read_text()):
        raise ValueError("V9 replacement coordination fingerprint changed")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prompt_contract() if args.prompts else schedule(), indent=2))


if __name__ == "__main__":
    main()
