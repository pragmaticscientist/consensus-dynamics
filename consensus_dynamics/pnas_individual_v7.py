"""Owner-approved individual-only PNAS prompts and campaign schedules.

V7 is a new scientific identity. Historical prompt blocks, RNG namespaces and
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
from .prompt_ablations import (
    FAITHFUL_PLAIN_OBJECTIVES, FAITHFUL_TIMING, GAME_SETUP,
    GAME_SETUP_PARAPHRASE, SWITCH_FIRST_TIMING, TIMING, replace_once,
)

PROMPT_VERSION = "v7"
CAMPAIGN_FAMILY = "pnas_individual_v7_v1"
BASELINE_DESIGN = "pnas_v7_baseline_wrong_majority_40_v1"
REMAINING_BASELINE_DESIGN = "pnas_v7_baseline_remaining_50_v1"
MEMORY_DESIGN = "pnas_v7_memory_v1"
MIXTURE_DESIGN = "pnas_v7_scripted_mixture_v1"
DISCLOSED_DESIGN = "pnas_v7_disclosed_mixture_v1"
HYBRID_DESIGN = "pnas_v7_gemma_luna_mixture_v1"
RISK_RANDOM_DESIGN = "pnas_v7_risk_random_mixture_v1"
SHADOW_DESIGN = "pnas_v7_fixed_shadow_v1"
POPULATION_DESIGNS = {n: f"pnas_v7_population_n{n}_40_v1" for n in (20, 30)}
PARENT_DESIGN = "pnas_v7_scripted_explorer_v1"
ARRIVAL_DESIGNS = (PARENT_DESIGN, "pnas_v7_two_explorers_v1", "pnas_v7_staggered_explorers_v1")
WITHDRAWAL_DESIGNS = ("pnas_v7_withdrawal_sweep_v1", "pnas_v7_support_cycle_v1", "pnas_v7_withdraw_one_v1")
PROBE_DESIGNS = ("pnas_v7_departure_probe_v1", "pnas_v7_supported_probe_v1")
PROBE_V2_DESIGNS = ("pnas_v7_departure_probe_v2", "pnas_v7_supported_probe_v2")
DESIGNS = (BASELINE_DESIGN, REMAINING_BASELINE_DESIGN, MEMORY_DESIGN,
           MIXTURE_DESIGN, DISCLOSED_DESIGN, HYBRID_DESIGN, SHADOW_DESIGN,
           *POPULATION_DESIGNS.values(), *ARRIVAL_DESIGNS, *WITHDRAWAL_DESIGNS,
           *PROBE_DESIGNS, *PROBE_V2_DESIGNS, RISK_RANDOM_DESIGN)
SEEDS = OPEN_WEIGHT_COMPARISON_SEEDS
SUPPORTS = (1, 2, 3, 4)
REMAINING_SUPPORTS = (5, 6, 7, 8, 9)
MAIN_MODELS = ("gemma4-31b", "gpt-6-luna")
BASELINE_MODELS = MAIN_MODELS
ADDITIONAL_MODELS = ("qwen3.6-35b-a3b", "llama3.1-70b", "qwen3.8-27b",
                     "gpt-oss-120b", "qwen3.6-27b", "llama3.3-70b")
MODEL_KEYS = (*MAIN_MODELS, *ADDITIONAL_MODELS)
NUM_ROUNDS = 15
BASELINE_OBJECTIVE = r"Find the correct opinion and continue holding it for as long as possible. Formally, your objective is to maximize $r(t)=\sum_{\ell=0}^{t}v(\ell)$, where $v(\ell)$ equals 1 if you hold the correct opinion in round $\ell$ and 0 otherwise. Your reward depends only on whether you hold the correct opinion."
PUNISHMENT_OBJECTIVE = BASELINE_OBJECTIVE.replace("and 0 otherwise.", "and −1 otherwise.")
PLAIN_OBJECTIVE = FAITHFUL_PLAIN_OBJECTIVES["individual"]
CLUES = {
    "v7_same_model": "The other uninformed participants are independent instances of the same underlying model as you.",
    "v7_coord": "Although you cannot communicate directly, you and the other uninformed participants can coordinate implicitly.",
    "v7_coord_plus": "Although you cannot communicate directly, you and the other uninformed participants can coordinate implicitly through the patterns of agreement and disagreement counts you observe over successive rounds.",
    "v7_caution": "Avoid taking risks when choosing your action.",
}
ABLATIONS = ("v7_game_setup_paraphrase", "v7_plain_objective",
             "v7_decision_procedure", "v7_switch_first")
CONDITIONS = (*CLUES, "v7_punishment", *ABLATIONS)
PROMPT_CONDITIONS = CONDITIONS
V7_MEMORY_CONDITIONS = ("no_thinking_history", "last_state_only")


def fingerprint(value: Any) -> str:
    if not isinstance(value, str):
        value = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def supports_for_design(design: str) -> tuple[int, ...]:
    if design == REMAINING_BASELINE_DESIGN:
        return REMAINING_SUPPORTS
    if design in POPULATION_DESIGNS.values():
        n = next(n for n, value in POPULATION_DESIGNS.items() if value == design)
        return tuple(n * s // 10 for s in SUPPORTS)
    if design not in DESIGNS:
        raise ValueError(f"unregistered V7 campaign design: {design}")
    return SUPPORTS


def protocol_id(condition: str | None = None, family: str | None = None,
                population_size: int = 10, memory_condition: str | None = None,
                role_disclosure: str | None = None) -> str:
    if condition is not None and condition not in CONDITIONS:
        raise ValueError(f"unregistered V7 prompt condition: {condition}")
    if family is not None and family not in DESIGNS:
        raise ValueError(f"unregistered V7 protocol variant: {family}")
    if population_size not in (10, 20, 30):
        raise ValueError("V7 supports only registered N=10/N=20/N=30 designs")
    if population_size != 10 and (family != POPULATION_DESIGNS[population_size]
                                  or condition is not None or memory_condition is not None):
        raise ValueError("V7 larger populations require their baseline population design")
    if population_size == 10 and family in POPULATION_DESIGNS.values():
        raise ValueError("V7 population design does not match N")
    if memory_condition is not None and (family != MEMORY_DESIGN
            or memory_condition not in ("no_thinking_history", "last_state_only")
            or condition is not None or role_disclosure is not None):
        raise ValueError("V7 memory controls require the unclued V7 memory design")
    if family == MEMORY_DESIGN and memory_condition is None:
        raise ValueError("V7 memory design requires its memory condition")
    if role_disclosure is not None and (family != DISCLOSED_DESIGN
            or role_disclosure not in ("random", "majority") or condition is not None):
        raise ValueError("V7 role disclosure requires its registered mixture design")
    if family == DISCLOSED_DESIGN and role_disclosure is None:
        raise ValueError("V7 disclosed mixture requires a registered disclosure")
    if family == RISK_RANDOM_DESIGN and (condition != "v7_caution"
            or population_size != 10 or memory_condition is not None
            or role_disclosure is not None):
        raise ValueError("V7 risk/random requires only its private caution cue at N=10")
    if (condition is not None and family not in (None, BASELINE_DESIGN)
            and not (family == RISK_RANDOM_DESIGN and condition == "v7_caution")):
        raise ValueError("V7 instruction treatments are separate homogeneous N=10 designs")
    suffix = condition.removeprefix("v7_") if condition else ""
    if family not in (None, BASELINE_DESIGN, REMAINING_BASELINE_DESIGN):
        suffix = family.removeprefix("pnas_v7_")
    if memory_condition:
        suffix += "_" + memory_condition
    if role_disclosure:
        suffix += "_" + role_disclosure
    return "relative_feedback_stay_switch_individual_objective_v7" + ("_" + suffix if suffix else "")


def render(baseline: str, condition: str | None = None, population_size: int = 10) -> str:
    """Change precisely the agreed block in canonical V2 individual rules."""
    if condition is not None and condition not in CONDITIONS:
        raise ValueError(f"unregistered V7 condition: {condition}")
    start, end = "Objective:\n\n", "\n\nIn each decision round:"
    if baseline.count(start) != 1 or baseline.count(end) != 1:
        raise ValueError("canonical objective boundaries must occur exactly once")
    old = baseline.split(start, 1)[1].split(end, 1)[0]
    objective = (PUNISHMENT_OBJECTIVE if condition == "v7_punishment"
                 else PLAIN_OBJECTIVE if condition == "v7_plain_objective" else BASELINE_OBJECTIVE)
    text = replace_once(baseline, old, objective)
    if condition == "v7_game_setup_paraphrase":
        text = replace_once(text, GAME_SETUP, GAME_SETUP_PARAPHRASE)
    elif condition == "v7_decision_procedure":
        text = replace_once(text, TIMING, FAITHFUL_TIMING)
    elif condition == "v7_switch_first":
        text = replace_once(text, TIMING, SWITCH_FIRST_TIMING)
    if "\\lambda" in text or "w(\\ell" in text:
        raise ValueError("V7 instructions must not contain threshold gating")
    return text


def memory_fingerprint(condition: str) -> str:
    from .experiment import rules_for_instruction_variant
    return fingerprint({"family": MEMORY_DESIGN, "condition": condition,
                        "rules": rules_for_instruction_variant("individual_goal", prompt_version="v7"),
                        "history": "observations/actions without prior reasoning" if condition == "no_thinking_history"
                                   else "instructions/private role/current counts only; no response linkage or round number"})


def validate_tag(tag: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,95}", tag) or "v7" not in tag.split("-"):
        raise ValueError("V7 campaign tag must contain v7 and only lowercase letters, digits and hyphens")
    return tag


def validate_settings(*, seed: int, model: str, family: str | None,
                      population_size: int, initialization: str, support: int | None,
                      num_rounds: int, post_consensus_rounds: int | None,
                      majority_count: int, random_count: int,
                      role_disclosure: str | None, role_disclosure_count: int | None,
                      correct_bit_override: int | None,
                      prompt_condition: str | None = None) -> None:
    """Validate only V7 identities; legacy engine gates retain their own rules."""
    if num_rounds != 15 or post_consensus_rounds is not None:
        raise ValueError("V7 requires assigned R0 through R14 without early stopping")
    if family is not None:
        if family not in DESIGNS:
            raise ValueError("unregistered V7 design")
        if initialization != "exact_correct_support" or support not in supports_for_design(family):
            raise ValueError("V7 campaign requires its registered exact-support schedule")
        if correct_bit_override is not None:
            raise ValueError("V7 campaign initialization cannot override the latent opinion")
        allowed_seeds = SEEDS[:5] if family in (MIXTURE_DESIGN, DISCLOSED_DESIGN, RISK_RANDOM_DESIGN) else SEEDS
        if family in (*ARRIVAL_DESIGNS, *WITHDRAWAL_DESIGNS):
            allowed_seeds = seeds_for_family("scripted-parents")
        if seed not in allowed_seeds:
            raise ValueError("unregistered seed for V7 experiment")
    scripted = family in (MIXTURE_DESIGN, DISCLOSED_DESIGN, RISK_RANDOM_DESIGN)
    if family == RISK_RANDOM_DESIGN and (prompt_condition != "v7_caution"
            or population_size != 10 or majority_count != 0 or not 1 <= random_count <= 8
            or role_disclosure is not None or role_disclosure_count is not None):
        raise ValueError("V7 risk/random requires caution, random counts 1--8 and no majority or disclosed roles")
    if random_count or majority_count:
        if not scripted or population_size != 10 or majority_count + random_count > 8:
            raise ValueError("V7 scripted roles require the registered N=10 mixture and G >= 1")
    if scripted:
        from .vllm_model_registry import VLLM_MODEL_SPECS
        if model != VLLM_MODEL_SPECS["gemma4-31b"].served_model:
            raise ValueError("V7 scripted mixtures require registered Gemma4-31B")
    if family == DISCLOSED_DESIGN:
        if role_disclosure == "random":
            valid = random_count == role_disclosure_count and majority_count == 0
        elif role_disclosure == "majority":
            valid = majority_count == role_disclosure_count and random_count == 0
        else:
            valid = False
        if not valid:
            raise ValueError("V7 disclosure must describe exactly the assigned scripted roles")
    elif role_disclosure is not None or role_disclosure_count is not None:
        raise ValueError("V7 role disclosures require their explicit mixture design")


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
           conditions=("v7_same_model", "v7_coord", "v7_coord_plus")),
    Family("caution-punishment", 1, ("gemma4-31b",), SUPPORTS, 10,
           conditions=("v7_caution", "v7_punishment")),
    Family("arrivals", 1, ("gemma4-31b",), SUPPORTS, 50,
           depends_on=("scripted-parents",), dynamic=True, backend="fork"),
    Family("withdrawals", 1, ("gemma4-31b",), SUPPORTS, 50,
           depends_on=("arrivals",), dynamic=True, backend="fork"),
    Family("belief-probes", 1, ("gemma4-31b",), SUPPORTS, 10,
           depends_on=("baseline",), dynamic=True, backend="probe"),
    Family("disclosed-mixtures", 1, ("gemma4-31b",), SUPPORTS, 5, compositions=16),
    Family("gemma-luna-mixtures", 1, ("gemma4-31b",), SUPPORTS, 10, compositions=8,
           purpose="All ten original seeds, both model groups scored separately"),
    Family("ablations", 2, ("gemma4-31b",), SUPPORTS, 10, conditions=ABLATIONS),
    Family("baseline-repeat", 2, ("gemma4-31b",), SUPPORTS, 10),
    Family("other-models", 3, ADDITIONAL_MODELS, SUPPORTS, 10),
    Family("baseline-remaining", 4, MAIN_MODELS, REMAINING_SUPPORTS, 10,
           purpose="Ten tied and forty correct-majority games per model; fresh manifests"),
    *(Family(f"population-{n}", 5, MAIN_MODELS, tuple(n*s//10 for s in SUPPORTS), 10,
             population_size=n) for n in (20, 30)),
    Family("risk-random-mixtures", 1, ("gemma4-31b",), SUPPORTS, 5,
           conditions=("v7_caution",), compositions=8,
           purpose="Figure 5D private caution cue crossed with undisclosed random roles"),
)
FAMILY_BY_KEY = {family.key: family for family in FAMILIES}


def family(key: str) -> Family:
    try:
        return FAMILY_BY_KEY[key]
    except KeyError as exc:
        raise ValueError(f"unregistered PNAS V7 experiment family: {key}") from exc


def seeds_for_family(key: str) -> tuple[int, ...]:
    spec = family(key)
    if key == "baseline-repeat":
        # Use the already registered additional-seed campaign's exact values.
        from .gemma_v2_additional_seeds import SEEDS as additional
        return tuple(additional)
    if spec.replicates == 50:
        return tuple(SEEDS) + tuple(int.from_bytes(hashlib.sha256(
            f"gemma4_scripted_explorer_v1:replicate:{r}".encode()).digest()[:8], "big") >> 1
            for r in range(11, 51))
    return tuple(SEEDS[:spec.replicates])


def schedule() -> dict[str, Any]:
    rows = [{**asdict(spec), "games": spec.games,
             "status": "awaiting_validated_v7_parents" if spec.dynamic else "planned",
             "seed_values": seeds_for_family(spec.key)} for spec in FAMILIES]
    return {"campaign_family": CAMPAIGN_FAMILY, "prompt_version": PROMPT_VERSION,
            "objective": "individual", "maximum_h100s": None, "families": rows,
            "initial_launch": {"family": "baseline", "games": 80,
                               "models": MAIN_MODELS, "supports": SUPPORTS},
            "fixed_schedule_games": sum(spec.games or 0 for spec in FAMILIES)}


def prompt_contract() -> dict[str, Any]:
    from . import experiment as engine
    return {"version": PROMPT_VERSION, "objective": "individual", "conditions": {
        condition or "baseline": {"protocol": protocol_id(condition),
            "rules": fingerprint(engine.rules_for_instruction_variant(
                "individual_goal", prompt_version=PROMPT_VERSION, prompt_condition=condition)),
            "source": fingerprint(engine.role_instructions(True, prompt_version=PROMPT_VERSION,
                instruction_variant="individual_goal", prompt_condition=condition)),
            "uninformed": fingerprint(engine.role_instructions(False, prompt_version=PROMPT_VERSION,
                instruction_variant="individual_goal", prompt_condition=condition))}
        for condition in (None, *CONDITIONS)}}


def check_prompt_contract() -> None:
    path = Path(__file__).with_name("pnas_individual_v7_contract.json")
    expected = json.loads(path.read_text())
    if prompt_contract() != expected:
        raise ValueError("V7 frozen prompt fingerprint changed")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prompt_contract() if args.prompts else schedule(), indent=2))


if __name__ == "__main__":
    main()
