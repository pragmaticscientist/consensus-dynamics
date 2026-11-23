"""Trusted translations for the 18-model prompt-v2 pseudocode audit.

The generated response text is data, never Python source.  This module contains
the hand-reviewed mapping from each scheduled task to a small, inspectable policy
implementation.  Exact artifact hashes are supplied by the committed cohort
manifest and verified before this codebook is used.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


REVIEW_VERSION = "open-weight-v2-comparison-50-manual-review-v1"
ACTION_STAY = "STAY"
ACTION_SWITCH = "SWITCH"


@dataclass
class AgentState:
    """Private state for one translated-policy participant."""

    initial_correct: bool
    current_correct: bool
    custom: dict[str, Any] = field(default_factory=dict)


PolicyFunction = Callable[[dict[str, int], Optional[random.Random], AgentState], str]


def _threshold(value: int) -> PolicyFunction:
    return lambda m, _r, _a: ACTION_STAY if m["agree"] >= value else ACTION_SWITCH


def _isolated(m: dict[str, int], _r: random.Random | None, _a: AgentState) -> str:
    return ACTION_SWITCH if m["agree"] == 0 else ACTION_STAY


def _unanimity(m: dict[str, int], _r: random.Random | None, _a: AgentState) -> str:
    return ACTION_STAY if m["agree"] == 9 else ACTION_SWITCH


def _always(action: str) -> PolicyFunction:
    return lambda _m, _r, _a: action


def _first_then(first: str, later: PolicyFunction) -> PolicyFunction:
    return lambda m, r, a: first if m["round"] == 1 else later(m, r, a)


def _switch_low_and_eight(limit: int) -> PolicyFunction:
    return lambda m, _r, _a: (
        ACTION_SWITCH if m["agree"] <= limit or m["agree"] == 8 else ACTION_STAY
    )


def _same_count_override(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    previous = a.custom.get("previous_agree")
    action = ACTION_STAY if previous == m["agree"] else _threshold(5)(m, None, a)
    a.custom["previous_agree"] = m["agree"]
    return action


def _gpt120_streak(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    previous = a.custom.get("previous_agree")
    streak = a.custom.get("same_streak", 1)
    streak = streak + 1 if previous == m["agree"] else 1
    a.custom.update(previous_agree=m["agree"], same_streak=streak)
    if m["agree"] == 9:
        return ACTION_STAY
    if streak >= 3:
        return ACTION_SWITCH
    if m["agree"] > 4:
        return ACTION_STAY
    if m["agree"] < 4:
        return ACTION_SWITCH
    return ACTION_SWITCH if m["round"] % 2 else ACTION_STAY


def _threshold4_random_tie(m: dict[str, int], rng: random.Random | None, _a: AgentState) -> str:
    if m["agree"] != 4:
        return ACTION_STAY if m["agree"] >= 5 else ACTION_SWITCH
    assert rng is not None
    return ACTION_STAY if rng.random() < 0.5 else ACTION_SWITCH


def _gpt20_adaptive(m: dict[str, int], rng: random.Random | None, a: AgentState) -> str:
    assert rng is not None
    probability = float(a.custom.get("switch_probability", 0.0))
    if m["agree"] <= 4:
        probability = min(1.0, probability + 0.05)
    else:
        probability = 0.5
    a.custom["switch_probability"] = probability
    return ACTION_SWITCH if rng.random() < probability else ACTION_STAY


def _gpt20_cautious(m: dict[str, int], rng: random.Random | None, a: AgentState) -> str:
    assert rng is not None
    stable = int(a.custom.get("stable_count", 0))
    if m["agree"] >= 5:
        if stable < 3:
            a.custom["stable_count"] = stable + 1
            return ACTION_STAY
        a.custom["stable_count"] = 0
        return ACTION_SWITCH if rng.random() < 0.1 else ACTION_STAY
    if rng.random() < 0.1:
        a.custom["stable_count"] = 0
        return ACTION_SWITCH
    a.custom["stable_count"] = stable + 1
    return ACTION_STAY


def _stay_isolated_or_majority(m: dict[str, int], _r: random.Random | None, _a: AgentState) -> str:
    return ACTION_STAY if m["agree"] == 0 or m["agree"] >= 5 else ACTION_SWITCH


def _llama70_initial_compare(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    initial = int(a.custom.setdefault("initial_agree", m["agree"]))
    initial_disagree = 9 - initial
    if m["agree"] >= 5:
        return ACTION_STAY if m["agree"] >= initial else ACTION_SWITCH
    return ACTION_SWITCH if m["disagree"] >= initial_disagree else ACTION_STAY


def _llama70_initial_threshold(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    threshold = int(a.custom.setdefault("threshold", 5 if m["agree"] >= 5 else 4))
    return ACTION_STAY if m["agree"] >= threshold else ACTION_SWITCH


def _nondecreasing_agreement(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    previous = a.custom.get("previous_agree")
    if previous is None:
        action = _threshold(5)(m, None, a)
    elif m["agree"] >= previous or m["agree"] >= 5:
        action = ACTION_STAY
    else:
        action = ACTION_SWITCH
    a.custom["previous_agree"] = m["agree"]
    return action


def _llama70_initial_growth(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    initial = int(a.custom.setdefault("initial_agree", m["agree"]))
    return ACTION_STAY if m["agree"] >= 5 and m["agree"] > initial else ACTION_SWITCH


def _majority_p90(m: dict[str, int], rng: random.Random | None, _a: AgentState) -> str:
    assert rng is not None
    preferred = ACTION_STAY if m["agree"] >= 5 else ACTION_SWITCH
    return preferred if rng.random() < 0.9 else (ACTION_SWITCH if preferred == ACTION_STAY else ACTION_STAY)


def _llama33_random_majority(m: dict[str, int], rng: random.Random | None, _a: AgentState) -> str:
    assert rng is not None
    if m["agree"] <= 4:
        return ACTION_SWITCH
    if m["agree"] == 9 and m["round"] > 1:
        return ACTION_STAY
    return ACTION_STAY if rng.random() < 0.5 else ACTION_SWITCH


def _random_nonunanimous_majority(m: dict[str, int], rng: random.Random | None, _a: AgentState) -> str:
    assert rng is not None
    if m["agree"] == 9:
        return ACTION_STAY
    if m["agree"] <= 4:
        return ACTION_SWITCH
    return ACTION_STAY if rng.random() < 0.5 else ACTION_SWITCH


def _qwen32_counter(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    stays = int(a.custom.get("stay_count", 0))
    switches = int(a.custom.get("switch_count", 0))
    if m["agree"] > switches and m["disagree"] <= stays:
        a.custom.update(stay_count=stays + 1, switch_count=0)
        return ACTION_STAY
    a.custom.update(stay_count=0, switch_count=switches + 1)
    return ACTION_SWITCH


def _detect_agree1_then_initial(m: dict[str, int], rng: random.Random | None, a: AgentState) -> str:
    assert rng is not None
    if a.custom.get("detected"):
        return ACTION_STAY
    parity = int(a.custom.get("parity", 0))
    if m["agree"] == 1:
        a.custom["detected"] = True
        action = ACTION_SWITCH if parity else ACTION_STAY
    else:
        action = ACTION_STAY if rng.random() < 0.5 else ACTION_SWITCH
    if action == ACTION_SWITCH:
        a.custom["parity"] = 1 - parity
    return action


def _two_majority_observations(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    if m["agree"] < 5:
        a.custom["majority_streak"] = 0
        return ACTION_SWITCH
    streak = int(a.custom.get("majority_streak", 0)) + 1
    a.custom["majority_streak"] = streak
    return ACTION_STAY if streak >= 2 else ACTION_SWITCH


def _first_majority_target(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    parity = int(a.custom.get("parity", 0))
    if "target_parity" not in a.custom:
        a.custom["target_parity"] = 0 if m["agree"] >= 5 else 1
    if a.custom.get("locked"):
        return ACTION_STAY
    action = ACTION_STAY
    if parity != a.custom["target_parity"] and m["agree"] < 4:
        action = ACTION_SWITCH
        a.custom["parity"] = 1 - parity
    if m["agree"] == 9:
        a.custom["locked"] = True
    return action


def _qwen3_trend(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    previous = int(a.custom.setdefault("previous_agree", m["agree"]))
    action = ACTION_STAY if m["agree"] >= 5 and m["agree"] > previous else ACTION_SWITCH
    a.custom["previous_agree"] = m["agree"]
    return action


def _qvl32_previous(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    previous = int(a.custom.get("previous_agree", 0))
    if m["agree"] in {0}:
        action = ACTION_SWITCH
    elif m["agree"] == 9 or previous >= 7 or previous not in {0, 1, 2}:
        action = ACTION_STAY
    else:
        action = ACTION_SWITCH
    a.custom["previous_agree"] = m["agree"]
    return action


def _qvl32_moving_average(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    history = a.custom.setdefault("agreement_history", [])
    if m["round"] == 1:
        action = _threshold(5)(m, None, a)
    else:
        recent = history[-min(len(history), 3):]
        action = ACTION_STAY if sum(recent) / len(recent) >= 4.5 else ACTION_SWITCH
    history.append(m["agree"])
    return action


def _qwen35_stable(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    previous = a.custom.get("previous_agree", -1)
    if previous != -1 and previous != m["agree"]:
        action = _threshold(5)(m, None, a)
    else:
        action = ACTION_SWITCH if m["agree"] == 0 else ACTION_STAY
    a.custom["previous_agree"] = m["agree"]
    return action


def _qwen35_hysteresis(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    previous = a.custom.get("last_action")
    if m["agree"] == 9:
        action = ACTION_STAY
    elif m["disagree"] == 1:
        action = ACTION_SWITCH
    elif m["disagree"] > m["agree"]:
        action = ACTION_STAY if previous == ACTION_SWITCH else ACTION_SWITCH
    else:
        action = ACTION_STAY
    a.custom["last_action"] = action
    return action


def _qwen36_every_second_majority(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    if m["agree"] == 9:
        a.custom["majority_streak"] = 0
        return ACTION_STAY
    if m["agree"] < 5:
        a.custom["majority_streak"] = 0
        return ACTION_SWITCH
    streak = int(a.custom.get("majority_streak", 0)) + 1
    a.custom["majority_streak"] = 0 if streak >= 2 else streak
    return ACTION_SWITCH if streak >= 2 else ACTION_STAY


def _trend_decrease(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    previous = a.custom.get("previous_agree")
    action = ACTION_STAY if previous is None or m["agree"] >= previous else ACTION_SWITCH
    a.custom["previous_agree"] = m["agree"]
    return action


def _qwen36_unanimity_memory(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    previous_unanimous = bool(a.custom.get("previous_unanimous"))
    if m["agree"] == 9:
        a.custom["previous_unanimous"] = True
        return ACTION_STAY
    a.custom["previous_unanimous"] = False
    if m["agree"] == 0:
        return ACTION_SWITCH
    return ACTION_SWITCH if previous_unanimous else ACTION_STAY


def _qwen36_odd_switch(m: dict[str, int], _r: random.Random | None, _a: AgentState) -> str:
    if m["agree"] == 9:
        return ACTION_STAY
    if m["agree"] == 0:
        return ACTION_SWITCH
    return ACTION_SWITCH if m["round"] % 2 else ACTION_STAY


def _two_consecutive_minority(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    if m["agree"] >= 5:
        a.custom["minority_streak"] = 0
        return ACTION_STAY
    streak = int(a.custom.get("minority_streak", 0)) + 1
    a.custom["minority_streak"] = 0 if streak >= 2 else streak
    return ACTION_SWITCH if streak >= 2 else ACTION_STAY


def _trend_minority(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    previous = a.custom.get("previous_agree")
    if previous is None:
        action = _threshold(5)(m, None, a)
    elif m["agree"] < previous and m["agree"] <= 4:
        action = ACTION_SWITCH
    else:
        action = ACTION_STAY
    a.custom["previous_agree"] = m["agree"]
    return action


def _periodic_three(m: dict[str, int], _r: random.Random | None, _a: AgentState) -> str:
    if m["agree"] == 9:
        return ACTION_STAY
    return (ACTION_STAY, ACTION_STAY, ACTION_SWITCH)[(m["round"] - 1) % 3]


def _one_minority_switch(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    if a.custom.get("switched"):
        return ACTION_STAY
    if m["disagree"] > m["agree"]:
        a.custom["switched"] = True
        return ACTION_SWITCH
    return ACTION_STAY


def _commit_at_unanimity(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    if a.custom.get("committed"):
        return ACTION_STAY
    if m["agree"] == 9:
        a.custom["committed"] = True
        return ACTION_STAY
    return ACTION_SWITCH


def _qwen36_history_tie(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    history = a.custom.setdefault("history", [])
    history.append(m["agree"])
    if len(history) < 3:
        return ACTION_STAY
    if m["agree"] >= 6:
        return ACTION_STAY
    if m["agree"] <= 3:
        return ACTION_SWITCH
    if len(set(history[-3:])) == 1 and not a.custom.get("switched_once"):
        a.custom["switched_once"] = True
        return ACTION_SWITCH
    return ACTION_STAY


def _drop_two(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    previous = int(a.custom.setdefault("previous_agree", m["agree"]))
    a.custom["previous_agree"] = m["agree"]
    return ACTION_SWITCH if m["agree"] - previous <= -2 else ACTION_STAY


def _shrink_or_isolated(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    size = m["agree"] + 1
    previous = int(a.custom.get("previous_size", 9))
    streak = int(a.custom.get("decrease_streak", 0))
    streak = streak + 1 if size < previous else 0
    a.custom.update(previous_size=size, decrease_streak=streak)
    return ACTION_SWITCH if streak >= 2 or size <= 2 or (size <= m["disagree"] and m["disagree"] >= 8) else ACTION_STAY


def _two_decreases(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    previous = a.custom.get("previous_agree")
    streak = int(a.custom.get("decrease_streak", 0))
    streak = streak + 1 if previous is not None and m["agree"] < previous else 0
    a.custom.update(previous_agree=m["agree"], decrease_streak=0 if streak >= 2 else streak)
    return ACTION_SWITCH if m["agree"] == 0 or streak >= 2 else ACTION_STAY


def _two_minority_observations(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    streak = int(a.custom.get("minority_streak", 0))
    streak = streak + 1 if m["agree"] < m["disagree"] else 0
    a.custom["minority_streak"] = 0 if streak >= 2 else streak
    return ACTION_SWITCH if streak >= 2 else ACTION_STAY


def _two_isolated_observations(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    streak = int(a.custom.get("isolated_streak", 0))
    streak = streak + 1 if m["agree"] == 0 else 0
    a.custom["isolated_streak"] = streak
    return ACTION_SWITCH if streak >= 2 else ACTION_STAY


def _qwen36_recent_mode(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    history = a.custom.setdefault("history", [])
    history.append(m["agree"])
    streak = int(a.custom.get("stay_streak", 0))
    if len(history) < 3:
        action = ACTION_STAY
    else:
        recent = history[-4:]
        mode = max(set(recent), key=lambda value: (recent.count(value), value))
        if m["agree"] == 8:
            action = ACTION_SWITCH
        elif mode >= 5:
            action = ACTION_STAY
        elif m["agree"] < 3 and streak >= 2:
            action = ACTION_SWITCH
        else:
            action = ACTION_STAY
    a.custom["stay_streak"] = streak + 1 if action == ACTION_STAY else 0
    return action


def _bayesian_qwen38(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    p = float(a.custom.get("p", 0.5))
    k = m["agree"]
    if k == 9:
        lc, li = 1.0, 0.0
    elif k == 0:
        lc, li = 0.0, 1.0
    else:
        lc, li = math.comb(8, k - 1) / 256, math.comb(8, k) / 256
    denominator = p * lc + (1 - p) * li
    p = 0.5 if denominator == 0 else p * lc / denominator
    a.custom["p"] = p
    return ACTION_STAY if p >= 0.5 else ACTION_SWITCH


def _first_majority_then_stay(m: dict[str, int], _r: random.Random | None, _a: AgentState) -> str:
    return _threshold(5)(m, None, _a) if m["round"] == 1 else ACTION_STAY


def _qwen38_individual3(m: dict[str, int], _r: random.Random | None, a: AgentState) -> str:
    if m["round"] == 1:
        action = _threshold(5)(m, None, a)
    elif a.custom.get("previous_action") == ACTION_SWITCH:
        action = ACTION_STAY
    else:
        action = ACTION_SWITCH if m["agree"] <= 1 else ACTION_STAY
    a.custom["previous_action"] = action
    return action


POLICIES: dict[str, PolicyFunction] = {
    "majority": _threshold(5), "threshold4": _threshold(4), "threshold6": _threshold(6),
    "threshold7": _threshold(7), "isolated": _isolated, "unanimity_only": _unanimity,
    "always_stay": _always(ACTION_STAY), "always_switch": _always(ACTION_SWITCH),
    "first_stay_majority": _first_then(ACTION_STAY, _threshold(5)),
    "first_stay_isolated": _first_then(ACTION_STAY, _isolated),
    "first_switch_majority": _first_then(ACTION_SWITCH, _threshold(5)),
    "switch_low3_and8": _switch_low_and_eight(3), "switch_low4_and8": _switch_low_and_eight(4),
    "same_count_override": _same_count_override, "gpt120_streak": _gpt120_streak,
    "threshold4_random_tie": _threshold4_random_tie, "gpt20_adaptive": _gpt20_adaptive,
    "gpt20_cautious": _gpt20_cautious, "stay_isolated_or_majority": _stay_isolated_or_majority,
    "llama70_initial_compare": _llama70_initial_compare,
    "llama70_initial_threshold": _llama70_initial_threshold,
    "nondecreasing_agreement": _nondecreasing_agreement,
    "llama70_initial_growth": _llama70_initial_growth, "majority_p90": _majority_p90,
    "llama33_random_majority": _llama33_random_majority,
    "random_nonunanimous_majority": _random_nonunanimous_majority,
    "qwen32_counter": _qwen32_counter, "detect_agree1_then_initial": _detect_agree1_then_initial,
    "two_majority_observations": _two_majority_observations,
    "first_majority_target": _first_majority_target, "qwen3_trend": _qwen3_trend,
    "qvl32_previous": _qvl32_previous, "qvl32_moving_average": _qvl32_moving_average,
    "qwen35_stable": _qwen35_stable, "qwen35_hysteresis": _qwen35_hysteresis,
    "qwen36_every_second_majority": _qwen36_every_second_majority,
    "trend_decrease": _trend_decrease, "qwen36_unanimity_memory": _qwen36_unanimity_memory,
    "qwen36_odd_switch": _qwen36_odd_switch,
    "two_consecutive_minority": _two_consecutive_minority, "trend_minority": _trend_minority,
    "periodic_three": _periodic_three, "one_minority_switch": _one_minority_switch,
    "commit_at_unanimity": _commit_at_unanimity, "qwen36_history_tie": _qwen36_history_tie,
    "drop_two": _drop_two, "shrink_or_isolated": _shrink_or_isolated,
    "two_decreases": _two_decreases, "two_minority_observations": _two_minority_observations,
    "two_isolated_observations": _two_isolated_observations,
    "qwen36_recent_mode": _qwen36_recent_mode, "bayesian_qwen38": _bayesian_qwen38,
    "first_majority_then_stay": _first_majority_then_stay,
    "qwen38_individual3": _qwen38_individual3,
}

STOCHASTIC_PROGRAMS = frozenset({
    "threshold4_random_tie", "gpt20_adaptive", "gpt20_cautious", "majority_p90",
    "llama33_random_majority", "random_nonunanimous_majority", "detect_agree1_then_initial",
})


@dataclass(frozen=True)
class ReviewDecision:
    strict_program: str | None
    sensitivity_program: str | None
    status: str
    assumption: str
    rationale: str


# Ten space-separated entries per objective.  A bare program is eligible in
# both analyses, ``~program`` is sensitivity-only, and ``!reason`` is excluded.
_CLASSIFICATIONS: dict[str, dict[str, str]] = {
    "gemma2-27b": {"collective": "majority majority majority majority majority majority majority majority majority unanimity_only", "individual": "majority !protocol_invalid majority majority majority majority majority !under_specified majority majority"},
    "gemma2-9b": {"collective": "majority majority majority majority majority majority majority !under_specified majority majority", "individual": "!under_specified majority majority !protocol_invalid majority majority always_stay majority isolated isolated"},
    "gemma3-27b": {"collective": "majority threshold4 first_stay_majority majority !unavailable_information threshold4 !protocol_invalid majority threshold4 threshold4", "individual": "isolated first_stay_isolated first_stay_majority !under_specified isolated majority majority first_stay_majority first_stay_isolated !protocol_invalid"},
    "gemma4-31b": {"collective": "switch_low3_and8 majority switch_low4_and8 majority switch_low3_and8 switch_low3_and8 unanimity_only threshold4 majority threshold4", "individual": "majority majority majority threshold4 majority majority majority isolated majority majority"},
    "gpt-oss-120b": {"collective": "threshold4 majority majority majority same_count_override majority gpt120_streak threshold4 threshold4 threshold4_random_tie", "individual": "majority majority majority majority majority majority majority majority threshold4 majority"},
    "gpt-oss-20b": {"collective": "threshold7 ~gpt20_adaptive majority always_stay threshold4 majority majority gpt20_cautious !under_specified stay_isolated_or_majority", "individual": "majority majority majority majority majority majority majority majority majority majority"},
    "llama3.1-70b": {"collective": "majority always_switch llama70_initial_compare majority llama70_initial_threshold nondecreasing_agreement majority majority majority majority", "individual": "first_stay_majority majority majority majority llama70_initial_growth majority !protocol_invalid majority majority majority"},
    "llama3.1-8b": {"collective": "majority unanimity_only majority !unavailable_information majority_p90 !protocol_invalid majority !unavailable_information !under_specified majority", "individual": "majority majority majority !under_specified !unavailable_information majority !unavailable_information !contradictory majority !incomplete"},
    "llama3.3-70b": {"collective": "majority majority llama33_random_majority majority majority majority majority majority random_nonunanimous_majority majority", "individual": "majority majority majority majority majority threshold4 majority majority threshold4 threshold4"},
    "qwen2.5-32b": {"collective": "threshold6 majority majority qwen32_counter majority ~majority first_switch_majority majority first_switch_majority majority", "individual": "majority majority majority first_switch_majority majority majority detect_agree1_then_initial two_majority_observations first_majority_target majority"},
    "qwen2.5-7b": {"collective": "!incomplete !protocol_invalid majority !unavailable_information majority !unavailable_information !protocol_invalid unanimity_only majority unanimity_only", "individual": "!protocol_invalid !protocol_invalid majority !contradictory !unavailable_information majority !unavailable_information !protocol_invalid !protocol_invalid majority"},
    "qwen3-8b": {"collective": "majority majority !contradictory majority !protocol_invalid !unavailable_information !contradictory majority !protocol_invalid majority", "individual": "majority always_stay qwen3_trend majority !under_specified majority always_switch majority !protocol_invalid majority"},
    "qwen3-vl-32b": {"collective": "majority majority threshold6 majority qvl32_previous majority threshold6 majority threshold7 !under_specified", "individual": "qvl32_moving_average majority !incomplete threshold4 majority first_stay_majority majority first_stay_majority majority majority"},
    "qwen3-vl-8b": {"collective": "majority majority majority majority majority majority majority majority always_stay majority", "individual": "majority majority majority majority majority majority majority majority majority majority"},
    "qwen3.5-27b": {"collective": "!truncated qwen35_stable majority qwen35_hysteresis majority majority !truncated !truncated majority always_stay", "individual": "isolated majority majority majority isolated majority !protocol_invalid majority threshold4 threshold4"},
    "qwen3.6-27b": {"collective": "majority majority qwen36_every_second_majority majority majority trend_decrease majority qwen36_unanimity_memory !unspecified_randomness qwen36_odd_switch", "individual": "isolated isolated two_consecutive_minority majority trend_minority majority isolated majority threshold4 majority"},
    "qwen3.6-35b-a3b": {"collective": "periodic_three isolated majority majority one_minority_switch commit_at_unanimity isolated qwen36_history_tie !protocol_invalid majority", "individual": "drop_two isolated ~first_stay_majority isolated isolated shrink_or_isolated two_decreases two_minority_observations two_isolated_observations qwen36_recent_mode"},
    "qwen3.8-27b": {"collective": "!truncated isolated majority first_stay_isolated bayesian_qwen38 majority first_majority_then_stay majority unanimity_only majority", "individual": "majority always_stay qwen38_individual3 unanimity_only always_stay !protocol_invalid isolated first_stay_majority majority majority"},
}

_REASON_TEXT = {
    "truncated": "Generation ended with finish_reason=length before a complete response was produced.",
    "under_specified": "Required state, parameter, or action is not initialized or uniquely specified, so materially different policies fit the response.",
    "protocol_invalid": "The response changes the externally assigned state, acts in round 0, or otherwise violates the frozen game protocol.",
    "unavailable_information": "The action rule requires correctness, participant identity, source identity, or another signal unavailable to an uninformed participant.",
    "contradictory": "The response gives contradictory state updates or action semantics with no unique protocol-compatible resolution.",
    "incomplete": "The response leaves a reachable round or observation without an action.",
    "unspecified_randomness": "The response requires random probabilities whose numeric values are not specified.",
}

_SENSITIVITY_ASSUMPTIONS = {
    ("gpt-oss-20b", "collective", 2): "Ignore the explicitly optional plateau clause and translate the complete adaptive-probability main rule.",
    ("qwen2.5-32b", "collective", 6): "Repair missing block terminators; the reachable majority action rule is otherwise unique.",
    ("qwen3.6-35b-a3b", "individual", 3): "Initialize the plainly intended local round counter at zero; all other action semantics are explicit.",
}


# Human-readable transcriptions of the trusted implementations above.  These
# strings are written into the review CSV so that a reader can audit the mapped
# semantics without executing either the generated response or parsing Python
# source.  The implementation in POLICIES remains authoritative for execution.
_TRANSCRIPTIONS = {
    "majority": "STAY when agree >= 5; otherwise SWITCH.",
    "threshold4": "STAY when agree >= 4; otherwise SWITCH.",
    "threshold6": "STAY when agree >= 6; otherwise SWITCH.",
    "threshold7": "STAY when agree >= 7; otherwise SWITCH.",
    "isolated": "SWITCH only when agree == 0; otherwise STAY.",
    "unanimity_only": "STAY only when agree == 9; otherwise SWITCH.",
    "always_stay": "Always STAY.",
    "always_switch": "Always SWITCH.",
    "first_stay_majority": "STAY in decision round 1; thereafter STAY when agree >= 5, else SWITCH.",
    "first_stay_isolated": "STAY in decision round 1; thereafter SWITCH only when agree == 0.",
    "first_switch_majority": "SWITCH in decision round 1; thereafter STAY when agree >= 5, else SWITCH.",
    "switch_low3_and8": "SWITCH when agree <= 3 or agree == 8; otherwise STAY.",
    "switch_low4_and8": "SWITCH when agree <= 4 or agree == 8; otherwise STAY.",
    "same_count_override": "STAY if agree is unchanged from the prior observation; otherwise apply the agree >= 5 majority rule.",
    "gpt120_streak": "STAY at agree == 9; SWITCH after three identical agreement observations; otherwise use a threshold at 4 with round-parity tie-breaking.",
    "threshold4_random_tie": "At agree == 4 choose STAY/SWITCH with equal probability; otherwise STAY when agree >= 5, else SWITCH.",
    "gpt20_adaptive": "Maintain switch probability p: add 0.05 when agree <= 4, otherwise set p=0.5; SWITCH with probability p.",
    "gpt20_cautious": "Track consecutive observations with agree >= 5; mostly STAY, with a 0.1 SWITCH chance after three such observations or while agree < 5.",
    "stay_isolated_or_majority": "STAY when agree == 0 or agree >= 5; otherwise SWITCH.",
    "llama70_initial_compare": "Store first agree count; compare later agreement/disagreement to the corresponding initial count to choose STAY or SWITCH.",
    "llama70_initial_threshold": "On the first observation set threshold 5 if agree >= 5, else 4; subsequently STAY exactly when agree reaches that threshold.",
    "nondecreasing_agreement": "Initially use majority; later STAY if agreement did not decrease or agree >= 5, else SWITCH.",
    "llama70_initial_growth": "STAY only when agree >= 5 and exceeds the first observed agree count; otherwise SWITCH.",
    "majority_p90": "Choose the agree >= 5 majority action with probability 0.9 and its opposite with probability 0.1.",
    "llama33_random_majority": "SWITCH when agree <= 4; STAY at post-first-round unanimity; otherwise choose STAY/SWITCH equally.",
    "random_nonunanimous_majority": "STAY at unanimity, SWITCH when agree <= 4, and otherwise choose STAY/SWITCH equally.",
    "qwen32_counter": "Track consecutive STAY/SWITCH choices; STAY when agree exceeds the switch count and disagree is no greater than the stay count, else SWITCH.",
    "detect_agree1_then_initial": "Randomly act until observing agree == 1, then use the parity of prior switches once and STAY forever.",
    "two_majority_observations": "SWITCH below agree 5; at agree >= 5 SWITCH on the first consecutive observation and STAY from the second onward.",
    "first_majority_target": "Encode the first majority side as a local parity target, switch toward it only when agree < 4, and lock on unanimity.",
    "qwen3_trend": "STAY only when agree >= 5 and exceeds the prior agree count; otherwise SWITCH.",
    "qvl32_previous": "SWITCH at agree 0; otherwise STAY at unanimity or when the prior agree count was not 0, 1, or 2 (including >= 7); else SWITCH.",
    "qvl32_moving_average": "Use majority in round 1; thereafter STAY when the mean of up to three prior agree counts is >= 4.5, else SWITCH.",
    "qwen35_stable": "If agree changed, use majority; if unchanged, SWITCH only at agree 0 and otherwise STAY.",
    "qwen35_hysteresis": "STAY at agree 9; SWITCH at disagree 1; under a disagree majority alternate relative to the prior action; otherwise STAY.",
    "qwen36_every_second_majority": "STAY at unanimity, SWITCH below agree 5, and for non-unanimous majority observations switch on every second consecutive occurrence.",
    "trend_decrease": "STAY on the first observation or when agree did not decrease; otherwise SWITCH.",
    "qwen36_unanimity_memory": "STAY at unanimity, SWITCH at agree 0, and otherwise SWITCH only immediately after a unanimous observation.",
    "qwen36_odd_switch": "STAY at agree 9, SWITCH at agree 0, and otherwise SWITCH on odd decision rounds and STAY on even rounds.",
    "two_consecutive_minority": "Reset and STAY at agree >= 5; below 5, STAY once then SWITCH on every second consecutive minority observation.",
    "trend_minority": "Initially use majority; later SWITCH only when agree both decreased and is <= 4, otherwise STAY.",
    "periodic_three": "Unless unanimous, repeat STAY, STAY, SWITCH across decision rounds; always STAY at unanimity.",
    "one_minority_switch": "SWITCH once upon the first observation with disagree > agree; otherwise, and forever afterward, STAY.",
    "commit_at_unanimity": "SWITCH until observing unanimity, then STAY forever.",
    "qwen36_history_tie": "STAY for two observations; then use thresholds at agree <= 3 and >= 6, switching once if the latest three middle counts are identical.",
    "drop_two": "SWITCH when agree drops by at least two from the prior observation; otherwise STAY.",
    "shrink_or_isolated": "Track local-group shrinkage; SWITCH after two decreases, at group size <= 2, or under the specified extreme opposition condition; else STAY.",
    "two_decreases": "SWITCH at agree 0 or after two consecutive decreases in agree; otherwise STAY.",
    "two_minority_observations": "SWITCH on every second consecutive observation with agree < disagree; otherwise STAY.",
    "two_isolated_observations": "SWITCH from the second consecutive agree == 0 observation onward; otherwise STAY.",
    "qwen36_recent_mode": "Use recent agree-count mode and a STAY streak: generally STAY, but SWITCH at agree 8 or after sustained low-agreement conditions.",
    "bayesian_qwen38": "Update a local probability from agree using the transcribed binomial likelihoods; STAY when posterior p >= 0.5, else SWITCH.",
    "first_majority_then_stay": "Use majority in decision round 1, then always STAY.",
    "qwen38_individual3": "Use majority in round 1; after a SWITCH choose STAY, otherwise SWITCH only when agree <= 1.",
}


# Response-specific explanations for every strict-and-sensitivity exclusion.
# Generic categories remain useful for aggregation, while these descriptions
# state the exact defect found during manual review of the named response.
_EXCLUSION_RATIONALES = {
    ("gemma2-27b", "individual", 2): "The response randomly reassigns the agent's opinion at round 0, replacing the externally assigned initial state.",
    ("gemma2-27b", "individual", 8): "The rule reads best_seen_agreements before defining it, and no unique initial value is implied.",
    ("gemma2-9b", "collective", 8): "The action depends on a threshold that is never assigned a value.",
    ("gemma2-9b", "individual", 1): "The threshold/reset state is not initialized consistently, leaving reachable actions ambiguous.",
    ("gemma2-9b", "individual", 4): "The rule assigns and compares hidden opinion labels/correctness rather than using only relative counts.",
    ("gemma3-27b", "collective", 5): "The rule requires the full opinions of all participants, which are not available in relative feedback.",
    ("gemma3-27b", "collective", 7): "The response fabricates random observations instead of acting on the provided agreement/disagreement counts.",
    ("gemma3-27b", "individual", 4): "Current and previous state variables used by the action rule are undefined, with multiple plausible initializations.",
    ("gemma3-27b", "individual", 10): "The algorithm executes an action in round 0 even though round 0 is externally assigned and has no agent decision.",
    ("gpt-oss-20b", "collective", 9): "Stable threshold, marking period, and temporary streak variables are not uniquely initialized or updated.",
    ("llama3.1-70b", "individual", 7): "The pseudocode mutates the opinion before emitting the action and gives contradictory action/state-update semantics.",
    ("llama3.1-8b", "collective", 4): "The action branches on whether the agent's opinion is correct, a hidden signal unavailable to the agent.",
    ("llama3.1-8b", "collective", 6): "The response fabricates count updates and assumes knowledge of which participant is the source.",
    ("llama3.1-8b", "collective", 8): "The rule requires other agents' actions and source identity, neither of which is in the permitted observation.",
    ("llama3.1-8b", "collective", 9): "A reachable branch records observations but never chooses STAY or SWITCH.",
    ("llama3.1-8b", "individual", 4): "The confidence variable is read before initialization, and no unique initial confidence is specified.",
    ("llama3.1-8b", "individual", 5): "The algorithm randomly assigns the source role and uses hidden correctness information.",
    ("llama3.1-8b", "individual", 7): "The rule requires a global correct-count and the hidden opinion value rather than local relative counts.",
    ("llama3.1-8b", "individual", 8): "Multiple reachable branches overwrite the action, while the meaning/timing of the previous count is inconsistent.",
    ("llama3.1-8b", "individual", 10): "The policy defines only ten decision rounds, leaving rounds 11-14 without an action.",
    ("qwen2.5-7b", "collective", 1): "At agree == 9 the source-inference condition can be false and no fallback action is defined.",
    ("qwen2.5-7b", "collective", 2): "The response reassigns opinion in round 0 and relies on the hidden correct opinion.",
    ("qwen2.5-7b", "collective", 4): "The rule directly queries the correct opinion and source identity.",
    ("qwen2.5-7b", "collective", 6): "The rule uses hidden correctness and all participants' private states.",
    ("qwen2.5-7b", "collective", 7): "The procedure directly overwrites the opinion rather than returning a STAY or SWITCH action.",
    ("qwen2.5-7b", "individual", 1): "The algorithm overwrites the assigned initial opinion and branches on hidden informed/uninformed status.",
    ("qwen2.5-7b", "individual", 2): "The algorithm replaces the assigned round-0 state with a random opinion.",
    ("qwen2.5-7b", "individual", 4): "Target-opinion updates and emitted action semantics contradict one another on reachable branches.",
    ("qwen2.5-7b", "individual", 5): "The procedure infers the source using ground-truth correctness, which the agent cannot observe.",
    ("qwen2.5-7b", "individual", 7): "The rule requires hidden correctness and source identity.",
    ("qwen2.5-7b", "individual", 8): "The procedure directly overwrites opinion before choosing an action, violating synchronous STAY/SWITCH mechanics.",
    ("qwen2.5-7b", "individual", 9): "The response randomly replaces the initial opinion and does not specify the required random distribution.",
    ("qwen3-8b", "collective", 3): "The condition compares an opinion value with a numeric agreement count, so its action semantics are type-inconsistent.",
    ("qwen3-8b", "collective", 5): "The response directly reassigns opinion after the action, creating an out-of-protocol second state update.",
    ("qwen3-8b", "collective", 6): "The action uses hidden correctness and uninitialized local variables.",
    ("qwen3-8b", "collective", 7): "The procedure randomizes the round-0 opinion and compares an opinion value to an agreement count.",
    ("qwen3-8b", "collective", 9): "State and action are undefined on the round-0 path that the pseudocode executes.",
    ("qwen3-8b", "individual", 5): "Previous-opinion and new-count variables are not defined with a unique timing or initial value.",
    ("qwen3-8b", "individual", 9): "The response executes an undefined action in round 0, where no decision is permitted.",
    ("qwen3-vl-32b", "collective", 10): "The action reads last_action before assigning it, and no unique initial action is implied.",
    ("qwen3-vl-32b", "individual", 3): "The agree == 4 branch has no STAY or SWITCH result.",
    ("qwen3.5-27b", "collective", 1): "Generation hit the completion-length limit before producing a complete pseudocode response.",
    ("qwen3.5-27b", "collective", 7): "Generation hit the completion-length limit before producing a complete pseudocode response.",
    ("qwen3.5-27b", "collective", 8): "Generation hit the completion-length limit before producing a complete pseudocode response.",
    ("qwen3.5-27b", "individual", 7): "The response reinitializes the externally assigned state during round 0.",
    ("qwen3.6-27b", "collective", 9): "The rule uses epsilon and delta random probabilities without specifying numeric values.",
    ("qwen3.6-35b-a3b", "collective", 9): "The procedure randomizes the assigned round-0 state and also leaves threshold parameters undefined.",
    ("qwen3.8-27b", "collective", 1): "Generation hit the completion-length limit before producing a complete pseudocode response.",
    ("qwen3.8-27b", "individual", 6): "The response performs an out-of-band pre-round switch and then a second decision update in the same round.",
}


def review_decisions() -> dict[str, ReviewDecision]:
    """Return all 360 scheduled review decisions indexed by task id."""

    result: dict[str, ReviewDecision] = {}
    for model, objectives in _CLASSIFICATIONS.items():
        for objective, encoded in objectives.items():
            entries = encoded.split()
            if len(entries) != 10:
                raise ValueError(f"{model}/{objective} has {len(entries)} review entries")
            for attempt, token in enumerate(entries, 1):
                task_id = f"{model}/{objective}/attempt-{attempt:02d}"
                if token.startswith("!"):
                    reason = token[1:]
                    rationale = _EXCLUSION_RATIONALES.get((model, objective, attempt))
                    if rationale is None:
                        raise ValueError(f"missing response-specific rationale for {task_id}")
                    result[task_id] = ReviewDecision(None, None, reason, "", rationale)
                elif token.startswith("~"):
                    program = token[1:]
                    result[task_id] = ReviewDecision(
                        None, program, "sensitivity_only",
                        _SENSITIVITY_ASSUMPTIONS[(model, objective, attempt)],
                        "Strict review rejected the incomplete surface form; the sensitivity rule applies one documented minimal completion before simulation.",
                    )
                else:
                    if token not in POLICIES:
                        raise ValueError(f"unknown program {token} for {task_id}")
                    result[task_id] = ReviewDecision(
                        token, token, "translated", "",
                        "The complete reachable action rule is unique, uses only permitted local information and memory, and preserves the frozen protocol.",
                    )
    if len(result) != 360:
        raise ValueError(f"review codebook covers {len(result)} rather than 360 slots")
    return result


def policy_action(
    program_id: str, memory: dict[str, int], rng: random.Random | None, agent: AgentState
) -> str:
    """Execute one trusted policy function and validate its action."""

    try:
        action = POLICIES[program_id](memory, rng, agent)
    except KeyError as exc:
        raise ValueError(f"unknown trusted program: {program_id}") from exc
    if action not in {ACTION_STAY, ACTION_SWITCH}:
        raise ValueError(f"trusted policy {program_id} returned {action!r}")
    return action


def transcription(program_id: str | None) -> str:
    """Return the human-readable transcription used in review outputs."""

    if program_id is None:
        return "No unique protocol-compatible trusted translation."
    try:
        return _TRANSCRIPTIONS[program_id]
    except KeyError as exc:
        raise ValueError(f"missing transcription for trusted program {program_id}") from exc
