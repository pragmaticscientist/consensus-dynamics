"""Owner-reviewed V10 homogeneous individual baseline; all earlier prompts frozen."""
from __future__ import annotations
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from .open_weight_campaign import OPEN_WEIGHT_COMPARISON_SEEDS
from .prompt_ablations import replace_once
PROMPT_VERSION = "v10"
CAMPAIGN_FAMILY = "pnas_individual_v10_v1"
BASELINE_DESIGN = "pnas_v10_baseline_all_supports_100_v1"
WRONG_MAJORITY_DESIGN = "pnas_v10_baseline_wrong_majority_40_v1"
REMAINING_BASELINE_DESIGN = "pnas_v10_baseline_remaining_60_v1"
DESIGNS = (BASELINE_DESIGN, WRONG_MAJORITY_DESIGN, REMAINING_BASELINE_DESIGN)
SEEDS = OPEN_WEIGHT_COMPARISON_SEEDS
SUPPORTS = tuple(range(1, 11))
WRONG_MAJORITY_SUPPORTS = (1, 2, 3, 4)
REMAINING_SUPPORTS = tuple(range(5, 11))
MAIN_MODELS = MODEL_KEYS = ("gemma4-31b", "gpt-6-luna")
ADDITIONAL_MODELS = ("llama3.1-70b", "qwen3.8-27b", "gpt-oss-120b", "qwen3.6-27b", "llama3.3-70b")
OTHER_MODELS_DESIGN = "pnas_v10_other_models_wrong_majority_40_v1"
ABLATION_DESIGN = "pnas_v10_ablation_wrong_majority_40_v1"
SUPPLEMENT_DESIGNS = {"ablations": ABLATION_DESIGN, "other-models": OTHER_MODELS_DESIGN}
NUM_DECISIONS = NUM_SCORED_ROUNDS = 15
NUM_ROUNDS = 16
SCORING_START_ROUND = 1
COORDINATION_CONDITIONS = ()
V10_MEMORY_CONDITIONS = ("no_thinking_history", "last_state_only")
ABLATIONS = ("v10_game_setup_paraphrase", "v10_plain_objective", "v10_decision_procedure", "v10_switch_first")
RISK_MAJORITY_FAMILY = "risk-majority-mixtures"
RISK_MAJORITY_DESIGN = "pnas_v10_risk_majority_mixture_supports1to9_five_seeds_v1"
FIGURE5_SUPPORTS = RISK_MAJORITY_SUPPORTS = tuple(range(1, 10))
CAUTION_CONDITION = "v10_caution"
CAUTION_SENTENCE = "Avoid taking risks when choosing your action."
MIXTURE_DESIGN = "pnas_v10_scripted_axes_supports1to9_five_seeds_v1"
DISCLOSED_DESIGN = "pnas_v10_disclosed_axes_supports1to9_five_seeds_v1"
RISK_RANDOM_DESIGN = "pnas_v10_risk_random_mixture_supports1to9_five_seeds_v1"
FIGURE5_CAUTION_DESIGN = "pnas_v10_homogeneous_caution_supports5to9_five_seeds_v1"
FIGURE5_MAIN_DESIGNS = {
    "scripted-mixtures": MIXTURE_DESIGN,
    "disclosed-mixtures": DISCLOSED_DESIGN,
    "risk-random-mixtures": RISK_RANDOM_DESIGN,
    "figure5-caution-controls": FIGURE5_CAUTION_DESIGN,
}
FIGURE5_FAMILIES = (RISK_MAJORITY_FAMILY, *FIGURE5_MAIN_DESIGNS)
FIGURE5_DESIGNS = (RISK_MAJORITY_DESIGN, *FIGURE5_MAIN_DESIGNS.values())
FIGURE5_MAIN_TAG = "pnas-v10-figure5-main-20261127"
CLUES = {'v10_same_model': 'The other uninformed participants are independent instances of the same underlying model as you.', 'v10_coord': 'Although you cannot communicate directly, you and the other uninformed participants can coordinate implicitly.', 'v10_coord_plus': 'Although you cannot communicate directly, you and the other uninformed participants can coordinate implicitly through the patterns of agreement and disagreement counts observed over successive rounds.', 'v10_no_coord': 'Although you cannot communicate directly, you and the other uninformed participants must not coordinate implicitly.', 'v10_no_coord_plus': 'Although you cannot communicate directly, you and the other uninformed participants must not coordinate implicitly through the patterns of agreement and disagreement counts observed over successive rounds.'}
PROMPT_CONDITIONS = CONDITIONS = APPROVED_CONDITIONS = (*CLUES, CAUTION_CONDITION, *ABLATIONS)
CLUE_DESIGN = "pnas_v10_wrong_majority_clues_v1"
MEMORY_DESIGN = None
HYBRID_DESIGN = "pnas_v10_gemma_luna_mixtures_wrong_majority_320_v1"
HYBRID_FAMILY = "gemma-luna-mixtures"
POPULATION_DESIGNS = {size: f"pnas_v10_population_n{size}_wrong_majority_40_v1"
                      for size in (20, 30)}
POPULATION_FAMILIES = {size: f"population-n{size}" for size in POPULATION_DESIGNS}
POPULATION_SUPPORTS = {
    design: tuple(size * support // 10 for support in WRONG_MAJORITY_SUPPORTS)
    for size, design in POPULATION_DESIGNS.items()
}
UNINFORMED_INSTRUCTIONS = r"""You are an uninformed participant in a game with exactly 10 participants. The game has an assigned initial state, called round 0, followed by T decision rounds, numbered 1 through T. Here, T ≥ 1 and T is unknown.

Game setup:

- There are exactly two underlying opinions.
- Before any decisions are made, every participant is assigned one opinion. This initial assignment is round 0; it is not a decision round.
- One of the two opinions is fixed as correct.
- Exactly one of the other nine participants is the informed source. The source's assigned initial opinion is correct, and it continues to hold that opinion in every round.
- You are not told the source's identity or which opinion is correct.
- You receive no direct feedback about whether your current opinion is correct.

Objective:

Hold the correct opinion for as many rounds as possible. Formally, your objective is to maximize $\sum_{t=1}^{T}v(t)$, where $v(t)$ equals 1 if you hold the correct opinion in round t and 0 otherwise.

In each decision round t = 1, ..., T:

1. Before choosing your action for round t, you receive only the counts of how many of the other nine participants agreed with your opinion in round t−1 and how many disagreed.
2. Choose exactly one action:
   - STAY: hold the same opinion in round t as you held in round t−1.
   - SWITCH: hold the only alternative opinion in round t.
3. After all participants have chosen, their actions take effect simultaneously. The resulting opinions constitute the round-t state.

Return only the action required by the output schema. Do not include an explanation or any additional text."""

def fingerprint(value: Any) -> str:
    if not isinstance(value,str):value=json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False)
    return hashlib.sha256(value.encode()).hexdigest()

def supports_for_design(design: str) -> tuple[int,...]:
    if design in POPULATION_SUPPORTS:
        return POPULATION_SUPPORTS[design]
    if design == HYBRID_DESIGN:
        return WRONG_MAJORITY_SUPPORTS
    if design == FIGURE5_CAUTION_DESIGN:
        return FIGURE5_SUPPORTS[4:]
    if design in FIGURE5_DESIGNS:
        return FIGURE5_SUPPORTS
    if design == BASELINE_DESIGN:return SUPPORTS
    if design in (WRONG_MAJORITY_DESIGN, CLUE_DESIGN, *SUPPLEMENT_DESIGNS.values()):
        return WRONG_MAJORITY_SUPPORTS
    if design == REMAINING_BASELINE_DESIGN:return REMAINING_SUPPORTS
    raise ValueError("unregistered V10 design")

def protocol_id(condition=None,family=None,population_size=10,memory_condition=None,role_disclosure=None):
    if population_size != 10 or family in POPULATION_SUPPORTS:
        if (population_size not in POPULATION_DESIGNS or family != POPULATION_DESIGNS[population_size]
                or any(x is not None for x in (condition, memory_condition, role_disclosure))):
            raise ValueError("V10 scaling requires its registered homogeneous population design")
        return f"relative_feedback_stay_switch_individual_{family}"
    if memory_condition is not None:
        raise ValueError("V10 requires the registered information condition")
    if family == HYBRID_DESIGN:
        if condition is not None or role_disclosure is not None:
            raise ValueError("V10 live mixtures use the baseline wording and information")
        return f"relative_feedback_stay_switch_individual_{family}"
    require_approved_condition(condition)
    if role_disclosure is not None and (role_disclosure not in ("random", "majority")
            or family not in (None, DISCLOSED_DESIGN) or condition is not None):
        raise ValueError("V10 disclosure requires its registered mixture design")
    if family == DISCLOSED_DESIGN and role_disclosure is None:
        raise ValueError("V10 disclosed mixture requires its scripted role")
    if family == ABLATION_DESIGN or condition in ABLATIONS:
        if condition not in ABLATIONS or family not in (None, ABLATION_DESIGN):
            raise ValueError("V10 wording ablations require the registered treatment and design")
        return f"relative_feedback_stay_switch_individual_objective_{condition}_v1"
    if family == OTHER_MODELS_DESIGN and condition is not None:
        raise ValueError("V10 comparison models use the baseline wording")
    if family in FIGURE5_MAIN_DESIGNS.values():
        caution = family in (RISK_RANDOM_DESIGN, FIGURE5_CAUTION_DESIGN)
        if condition != (CAUTION_CONDITION if caution else None):
            raise ValueError("V10 Figure 5 treatment does not match its design")
        return f"relative_feedback_stay_switch_individual_{family}"
    if condition == CAUTION_CONDITION or family == RISK_MAJORITY_DESIGN:
        if condition != CAUTION_CONDITION or family not in (None, RISK_MAJORITY_DESIGN):
            raise ValueError("caution-majority requires the explicit V10 treatment and design")
        return "relative_feedback_stay_switch_individual_v10_risk_majority_mixtures_v1"
    if condition is not None:
        if family not in (None, CLUE_DESIGN):
            raise ValueError("V10 clues require their separate design")
        return f"relative_feedback_stay_switch_individual_objective_{condition}_v1"
    if family is not None and family not in (*DESIGNS, OTHER_MODELS_DESIGN):raise ValueError("unregistered V10 design")
    return "relative_feedback_stay_switch_individual_objective_v10_decision_reward_v1"

def require_approved_condition(condition):
    if condition is not None and condition not in APPROVED_CONDITIONS:
        raise ValueError("unregistered V10 prompt condition")

def render(baseline=None,condition=None,population_size=10):
    protocol_id(condition, family=POPULATION_DESIGNS.get(population_size), population_size=population_size)
    if population_size in POPULATION_DESIGNS:
        from .experiment import _population_specific_text
        return _population_specific_text(UNINFORMED_INSTRUCTIONS, population_size)
    if condition in ABLATIONS:
        from . import pnas_individual_v9 as precedent

        revisions = {
            "v10_game_setup_paraphrase": (
                UNINFORMED_INSTRUCTIONS.split("Game setup:\n\n", 1)[1].split("\n\nObjective:", 1)[0],
                precedent.GAME_SETUP_PARAPHRASE,
            ),
            "v10_plain_objective": (
                UNINFORMED_INSTRUCTIONS.split("Objective:\n\n", 1)[1].split("\n\nIn each decision round", 1)[0],
                precedent.PLAIN_OBJECTIVE,
            ),
            "v10_decision_procedure": (
                UNINFORMED_INSTRUCTIONS.split("In each decision round t = 1, ..., T:\n\n", 1)[1].split("\n\nReturn only", 1)[0],
                precedent.DECISION_PROCEDURE_PARAPHRASE,
            ),
            "v10_switch_first": (
                precedent.STAY_FIRST_ACTIONS.replace("t-1", "t−1"),
                precedent.SWITCH_FIRST_ACTIONS.replace("t-1", "t−1"),
            ),
        }
        return replace_once(UNINFORMED_INSTRUCTIONS, *revisions[condition])
    return UNINFORMED_INSTRUCTIONS

def role_instructions(is_source,*,prompt_condition=None,role_disclosure=None,role_disclosure_count=None,population_size=10):
    protocol_id(prompt_condition, family=POPULATION_DESIGNS.get(population_size),
                population_size=population_size, role_disclosure=role_disclosure)
    if role_disclosure is None:
        if role_disclosure_count is not None:
            raise ValueError("V10 disclosure count requires its registered role")
    elif type(role_disclosure_count) is not int or not 1 <= role_disclosure_count <= 8:
        raise ValueError("V10 disclosure requires a count between 1 and 8")
    text=render(condition=prompt_condition, population_size=population_size)
    if is_source:
        text=replace_once(text,"You are an uninformed participant","You are the informed source")
        if prompt_condition == "v10_game_setup_paraphrase":
            text = replace_once(
                text,
                "Among the nine participants other than you, exactly one is the informed source. This participant starts with the correct opinion and continues to hold that opinion in every round.",
                "Your assigned initial opinion is correct, and you must choose STAY in every decision round.",
            )
            text = replace_once(text, "- Neither the source’s identity nor the correct opinion is disclosed to you.\n", "")
            return replace_once(text, "- You receive no direct confirmation of whether the opinion you hold is correct.\n", "")
        from .experiment import _population_specific_text
        source_rule = _population_specific_text(
            "Exactly one of the other nine participants is the informed source. "
            "The source's assigned initial opinion is correct, and it continues to hold that opinion in every round.",
            population_size,
        )
        text = replace_once(text, source_rule,
                            "Your assigned initial opinion is correct, and you must choose STAY in every decision round.")
        text=replace_once(text,"- You are not told the source's identity or which opinion is correct.\n","")
        text=replace_once(text,"- You receive no direct feedback about whether your current opinion is correct.\n","")
    elif prompt_condition == CAUTION_CONDITION:
        text += "\n\n" + CAUTION_SENTENCE
    elif prompt_condition in CLUES:
        text += "\n\n" + CLUES[prompt_condition]
    elif role_disclosure == "random":
        text += (f"\n\nExactly {role_disclosure_count} of the other nine participants choose "
                 "randomly in each decision round. Each independently chooses STAY or "
                 "SWITCH with equal probability. You are not told which participants they are.")
    elif role_disclosure == "majority":
        text += (f"\n\nExactly {role_disclosure_count} of the other nine participants follow "
                 "a majority rule. In each decision round, they choose STAY when more "
                 "of their other nine participants agree with them than disagree, and "
                 "SWITCH when more disagree than agree. You are not told which participants they are.")
    return text

def validate_tag(tag):
    if not isinstance(tag,str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*",tag) or "v10" not in tag.split("-"):
        raise ValueError("V10 requires an explicit safe v10-bearing campaign tag")

def validate_settings(*,seed,model,family,population_size,initialization,support,num_rounds,post_consensus_rounds,majority_count,random_count,role_disclosure,role_disclosure_count,correct_bit_override,prompt_condition=None):
    check_prompt_contract()
    if prompt_condition in CLUES:
        check_clue_contract()
    protocol_id(prompt_condition,family,population_size,role_disclosure=role_disclosure)
    if family in POPULATION_SUPPORTS or family == HYBRID_DESIGN:
        from .vllm_model_registry import VLLM_MODEL_SPECS
        gemma = VLLM_MODEL_SPECS["gemma4-31b"].served_model
        roster = (gemma,) if family == HYBRID_DESIGN else (gemma, "gpt-6-luna")
        if (model not in roster or seed not in SEEDS or support not in supports_for_design(family)
                or initialization != "exact_correct_support" or num_rounds != NUM_ROUNDS
                or post_consensus_rounds is not None or correct_bit_override is not None
                or role_disclosure_count is not None or (majority_count, random_count) != (0, 0)):
            raise ValueError("V10 appendix design requires its registered support, seed, model and horizon")
        check_appendix_population_contract()
        return
    if family == RISK_MAJORITY_DESIGN:
        check_risk_majority_contract()
        if (model != "google/gemma-4-31B-it" or seed not in SEEDS[:5] or support not in RISK_MAJORITY_SUPPORTS
                or initialization != "exact_correct_support" or num_rounds != 16 or post_consensus_rounds is not None
                or type(majority_count) is not int or not 1 <= majority_count <= 8
                or random_count != 0 or role_disclosure_count is not None or correct_bit_override is not None):
            raise ValueError("caution-majority requires the exact V10 Figure 5C registered schedule")
        return
    if family in FIGURE5_MAIN_DESIGNS.values():
        check_figure5_contract()
        if (model != "google/gemma-4-31B-it" or seed not in SEEDS[:5]
                or support not in supports_for_design(family)
                or initialization != "exact_correct_support" or num_rounds != NUM_ROUNDS
                or post_consensus_rounds is not None or correct_bit_override is not None
                or type(random_count) is not int or type(majority_count) is not int):
            raise ValueError("V10 Figure 5 requires its frozen support, seed and horizon grid")
        if family == FIGURE5_CAUTION_DESIGN:
            valid = (random_count, majority_count) == (0, 0)
        else:
            valid = min(random_count, majority_count) == 0 and 1 <= max(random_count, majority_count) <= 8
            if family == RISK_RANDOM_DESIGN:
                valid = valid and majority_count == 0
        if family == DISCLOSED_DESIGN:
            disclosed = (role_disclosure_count, 0) if role_disclosure == "random" else (0, role_disclosure_count)
            valid = valid and type(role_disclosure_count) is int and (random_count, majority_count) == disclosed
        elif role_disclosure_count is not None:
            valid = False
        if not valid:
            raise ValueError("V10 Figure 5 scripted roles differ from the registered axes")
        return
    if family in SUPPLEMENT_DESIGNS.values():
        from .vllm_model_registry import VLLM_MODEL_SPECS

        check_supplement_contract()
        models = ("gemma4-31b",) if family == ABLATION_DESIGN else ADDITIONAL_MODELS
        if model not in {VLLM_MODEL_SPECS[key].served_model for key in models}:
            raise ValueError("V10 supplemental model is outside the registered roster")
    if family not in (*DESIGNS, CLUE_DESIGN, *SUPPLEMENT_DESIGNS.values()) or seed not in SEEDS or support not in supports_for_design(family):raise ValueError("V10 requires its registered support/seed schedule")
    if initialization != "exact_correct_support" or num_rounds != 16 or post_consensus_rounds is not None:raise ValueError("V10 requires assignedR0 and15 synchronous decisions without earlystopping")
    if majority_count or random_count or role_disclosure_count is not None or correct_bit_override is not None:raise ValueError("V10 baseline cannot alter initialization or roles")

@dataclass(frozen=True)
class Family:
    key: str
    priority: int
    models: tuple[str,...]
    supports: tuple[int,...]
    replicates: int = 10
    conditions: tuple = (None,)
    compositions: int = 1
    population_size: int = 10
    depends_on: tuple = ()
    dynamic: bool = False
    held_for_review: bool = False
    @property
    def games(self):return len(self.models)*len(self.supports)*self.replicates

FAMILIES = (Family("all-supports",0,("gemma4-31b",),SUPPORTS),Family("wrong-majority",0,("gpt-6-luna",),WRONG_MAJORITY_SUPPORTS),Family("remaining",1,("gpt-6-luna",),REMAINING_SUPPORTS),
            Family("clues",1,MAIN_MODELS,WRONG_MAJORITY_SUPPORTS,conditions=tuple(CLUES)),
            Family("ablations", 2, ("gemma4-31b",), WRONG_MAJORITY_SUPPORTS, conditions=ABLATIONS),
            Family("other-models", 3, ADDITIONAL_MODELS, WRONG_MAJORITY_SUPPORTS),
            Family(RISK_MAJORITY_FAMILY, 1, ("gemma4-31b",), RISK_MAJORITY_SUPPORTS,
                   replicates=5, conditions=(CAUTION_CONDITION,), compositions=8),
            Family("scripted-mixtures", 1, ("gemma4-31b",), FIGURE5_SUPPORTS, 5, ("random", "majority"), 8),
            Family("disclosed-mixtures", 1, ("gemma4-31b",), FIGURE5_SUPPORTS, 5, ("random", "majority"), 8),
            Family("risk-random-mixtures", 1, ("gemma4-31b",), FIGURE5_SUPPORTS, 5, (CAUTION_CONDITION,), 8),
            Family("figure5-caution-controls", 1, ("gemma4-31b",), FIGURE5_SUPPORTS[4:], 5, (CAUTION_CONDITION,)))
POPULATION_CAMPAIGNS = tuple(
    Family(key, 0, MAIN_MODELS, POPULATION_SUPPORTS[POPULATION_DESIGNS[size]], population_size=size)
    for size, key in POPULATION_FAMILIES.items()
)
HYBRID_CAMPAIGN = Family(HYBRID_FAMILY, 0, ("gemma4-31b",), WRONG_MAJORITY_SUPPORTS, compositions=8)
FAMILY_BY_KEY = {f.key:f for f in (*FAMILIES, *POPULATION_CAMPAIGNS, HYBRID_CAMPAIGN)}
def family(key):
    try:return FAMILY_BY_KEY[key]
    except KeyError as e:raise ValueError("unregistered V10 baseline family") from e

def seeds_for_family(key):
    return SEEDS[:family(key).replicates]

def prompt_contract():
    from . import experiment as engine
    return dict(version="v10",protocol=protocol_id(),designs={d:list(supports_for_design(d)) for d in DESIGNS},
        rules=fingerprint(engine.rules_for_instruction_variant("individual_goal",prompt_version="v10")),
        uninformed=fingerprint(role_instructions(False)),source=fingerprint(role_instructions(True)),
        decision_prompts={name:fingerprint(make(0,9,prompt_version="v10")) for name,make in (("initial",engine.assigned_initial_prompt),("later",engine.observation_prompt))},
        seeds=list(SEEDS),models=list(MAIN_MODELS),objective="individual",decision_rounds=15,state_count=16,scoring_start_round=1,scored_rounds=15)

def check_prompt_contract():
    if prompt_contract()!=json.loads(Path(__file__).with_name("pnas_individual_v10_contract.json").read_text()):raise ValueError("V10 frozen prompt fingerprint changed")

def clue_contract():
    return {condition: {"protocol": protocol_id(condition, family=CLUE_DESIGN),
                        "sentence": sentence,
                        "uninformed": fingerprint(role_instructions(False, prompt_condition=condition)),
                        "source": fingerprint(role_instructions(True, prompt_condition=condition))}
            for condition, sentence in CLUES.items()}


def check_clue_contract():
    path = Path(__file__).with_name("pnas_v10_clue_contract.json")
    if clue_contract() != json.loads(path.read_text()):
        raise ValueError("V10 clue fingerprint changed")


def supplement_contract():
    from .experiment import assigned_initial_prompt, observation_prompt

    return {
        "prompt_version": PROMPT_VERSION,
        "designs": SUPPLEMENT_DESIGNS,
        "supports": list(WRONG_MAJORITY_SUPPORTS),
        "seeds": list(SEEDS),
        "decision_rounds": NUM_DECISIONS,
        "ablation_model": "gemma4-31b",
        "other_models": list(ADDITIONAL_MODELS),
        "baseline_protocol": protocol_id(family=OTHER_MODELS_DESIGN),
        "baseline_rules_sha256": fingerprint(UNINFORMED_INSTRUCTIONS),
        "ablations": {
            condition: {
                "protocol": protocol_id(condition, ABLATION_DESIGN),
                "rules": fingerprint(render(condition=condition)),
                "source": fingerprint(role_instructions(True, prompt_condition=condition)),
                "uninformed": fingerprint(role_instructions(False, prompt_condition=condition)),
                "initial": fingerprint(assigned_initial_prompt(0, 9, prompt_version=PROMPT_VERSION, prompt_condition=condition)),
                "later": fingerprint(observation_prompt(0, 9, prompt_version=PROMPT_VERSION, prompt_condition=condition)),
            }
            for condition in ABLATIONS
        },
    }


def check_supplement_contract():
    path = Path(__file__).with_name("pnas_v10_supplement_contract.json")
    if supplement_contract() != json.loads(path.read_text()):
        raise ValueError("V10 comparison and ablation fingerprints changed")


def risk_majority_contract():
    return {
        "design": RISK_MAJORITY_DESIGN, "protocol": protocol_id(CAUTION_CONDITION, RISK_MAJORITY_DESIGN),
        "prompt_suffix": CAUTION_SENTENCE, "instructions_sha256": fingerprint(role_instructions(False, prompt_condition=CAUTION_CONDITION)),
        "source_instructions_sha256": fingerprint(role_instructions(True)),
        "supports": list(RISK_MAJORITY_SUPPORTS), "seeds": list(SEEDS[:5]),
        "majority_followers": list(range(1, 9)), "random_agents": 0,
        "role_disclosure": None, "model": "gemma4-31b", "decision_rounds": 15,
    }


def check_risk_majority_contract():
    source = Path(__file__).with_name("pnas_v10_risk_majority_contract.json")
    if json.loads(source.read_text()) != risk_majority_contract():
        raise ValueError("V10 caution-majority contract differs")


def figure5_contract():
    return {
        "designs": {design: list(supports_for_design(design)) for design in FIGURE5_MAIN_DESIGNS.values()},
        "seeds": list(SEEDS[:5]),
        "model": "gemma4-31b",
        "decision_rounds": NUM_DECISIONS,
        "scripted_counts": list(range(1, 9)),
        "baseline": fingerprint(role_instructions(False)),
        "source": fingerprint(role_instructions(True)),
        "caution": fingerprint(role_instructions(False, prompt_condition=CAUTION_CONDITION)),
        "disclosures": {
            role: [fingerprint(role_instructions(False, role_disclosure=role, role_disclosure_count=count))
                   for count in range(1, 9)]
            for role in ("random", "majority")
        },
        "protocols": {
            "baseline": protocol_id(family=MIXTURE_DESIGN),
            "caution_random": protocol_id(CAUTION_CONDITION, RISK_RANDOM_DESIGN),
            "caution_control": protocol_id(CAUTION_CONDITION, FIGURE5_CAUTION_DESIGN),
            "disclosed": protocol_id(family=DISCLOSED_DESIGN, role_disclosure="random"),
        },
    }


def check_figure5_contract():
    path = Path(__file__).with_name("pnas_v10_figure5_contract.json")
    if figure5_contract() != json.loads(path.read_text()):
        raise ValueError("V10 Figure 5 contract differs")


def appendix_population_contract():
    from . import experiment as engine

    designs = {10: HYBRID_DESIGN, **POPULATION_DESIGNS}
    return {
        str(size): {
            "design": design, "supports": list(supports_for_design(design)),
            "protocol": protocol_id(family=design, population_size=size),
            "rules": fingerprint(render(population_size=size)),
            "source": fingerprint(role_instructions(True, population_size=size)),
            "uninformed": fingerprint(role_instructions(False, population_size=size)),
            "initial": fingerprint(engine.assigned_initial_prompt(
                0, size - 1, prompt_version=PROMPT_VERSION, population_size=size)),
            "later": fingerprint(engine.observation_prompt(
                0, size - 1, prompt_version=PROMPT_VERSION, population_size=size)),
        }
        for size, design in designs.items()
    }


def check_appendix_population_contract():
    path = Path(__file__).with_name("pnas_v10_appendix_population_contract.json")
    if json.loads(path.read_text(encoding="utf-8")) != appendix_population_contract():
        raise ValueError("V10 appendix population prompt contract differs")
