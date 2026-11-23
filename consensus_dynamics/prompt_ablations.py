"""Owner-registered, independent edits to the canonical v2 instructions.

This module deliberately receives canonical text from the engine: it never
redefines the baseline or patches process-global prompt constants.
"""

from __future__ import annotations

import hashlib
from types import MappingProxyType


GRID_CONDITIONS = (
    "v2_plain_objective", "v2_v1_objective", "v2_no_horizon", "v2_v1_timing",
)
ROBUSTNESS_CONDITIONS = (
    "v2_parallel_plain_objective", "v2_faithful_timing",
    "v2_switch_first", "v2_game_setup_paraphrase",
)
# Keep the original four-condition analysis cohort frozen. This separately
# registered follow-up is the owner's main objective ablation from 2026-10-25.
MAIN_OBJECTIVE_ABLATION = "v2_faithful_plain_objective"
ROUND_COUNT_OBJECTIVE_ABLATION = "v2_round_count_objective"
TOTAL_REWARD_OBJECTIVE_ABLATION = "v2_total_reward_objective"
SIGNED_REWARD_OBJECTIVE_ABLATION = "v2_signed_reward_objective"
RISK_AVOIDANCE_CUE_CONDITION = "v2_risk_avoidance_cue"
RISK_AVOIDANCE_CUE = "Avoid taking risks when choosing your action."
RISK_AVOIDANCE_ROLE_FINGERPRINTS = MappingProxyType({
    True: "c49d39a9b1d1651727095717c53028a04c23bd1d489c21da2306cded06594cb3",
    False: "1b70cd2544f139046fd0606a8b32a45bb5b6a616b6834c7f98eb3c516ac1a239",
})
SUPPORTED_ROBUSTNESS_CONDITIONS = ROBUSTNESS_CONDITIONS + (
    MAIN_OBJECTIVE_ABLATION, ROUND_COUNT_OBJECTIVE_ABLATION, TOTAL_REWARD_OBJECTIVE_ABLATION,
    SIGNED_REWARD_OBJECTIVE_ABLATION,
    RISK_AVOIDANCE_CUE_CONDITION,
)
COMBINED_PLAIN_NO_HORIZON = "v2_plain_objective_no_horizon"
COMBINED_V1_OBJECTIVE_NO_HORIZON = "v2_v1_objective_no_horizon"
CONDITIONS = GRID_CONDITIONS + ROBUSTNESS_CONDITIONS + (
    COMBINED_PLAIN_NO_HORIZON,
    COMBINED_V1_OBJECTIVE_NO_HORIZON,
    MAIN_OBJECTIVE_ABLATION,
    ROUND_COUNT_OBJECTIVE_ABLATION,
    TOTAL_REWARD_OBJECTIVE_ABLATION,
    SIGNED_REWARD_OBJECTIVE_ABLATION,
    RISK_AVOIDANCE_CUE_CONDITION,
)
OBJECTIVES = ("collective", "individual")
HORIZON = (
    "You are one of exactly 10 participants in a game that lasts T rounds, "
    "where T is unknown."
)
TIMING = """In each decision round:

1. At the beginning of each round, before deciding, you learn how many of the other nine participants currently agree with you (that is, hold the same opinion as you) and how many disagree. These counts exclude you and always sum to nine. Before the first decision, they describe the assigned round-0 state. Before each later decision, they describe the state produced by the preceding round.
2. At the end of each round, choose exactly one action:
   - STAY: retain your current opinion for the next round.
   - SWITCH: adopt the only alternative opinion for the next round.
3. All participants' choices take effect simultaneously."""
V1_TIMING = """The experiment proceeds in simultaneous decision rounds. Before the first decision round, you receive feedback about your assigned initial opinion: how many of the other nine participants agreed and disagreed with it. After each decision round, you receive the same type of feedback about the opinion you held during that round.

Choose STAY to retain your current opinion for the next round. Choose SWITCH to adopt the only alternative opinion for the next round."""
FAITHFUL_TIMING = """In each decision round:

1. At the beginning of each round, before deciding, you learn how many of the other nine participants agree with your current opinion and how many disagree. You are not included in either count; the two counts always add to nine. Before the first decision in round 1, the counts describe the opinions assigned in round 0. Before every later decision, they describe the opinions resulting from the immediately preceding round's simultaneous choices.
2. At the end of the round, choose exactly one action for the next round:
   - STAY: retain your current opinion.
   - SWITCH: adopt the only alternative opinion.
3. Every participant's chosen action takes effect simultaneously."""
SWITCH_FIRST_TIMING = TIMING.replace(
    "   - STAY: retain your current opinion for the next round.\n"
    "   - SWITCH: adopt the only alternative opinion for the next round.",
    "   - SWITCH: adopt the only alternative opinion for the next round.\n"
    "   - STAY: retain your current opinion for the next round.",
)
GAME_SETUP = """Game setup:

- There are exactly two underlying opinions. You never receive names, labels, symbols, or numeric encodings for either opinion.
- Before any decisions are made, every participant is assigned one opinion. This initial assignment is round 0; it is not a decision round.
- One of the two opinions is fixed as correct.
- Exactly one participant is the informed source. The source's assigned initial opinion is correct, and the source must choose STAY in every decision round.
- Every participant is told privately whether they are the source. Non-source participants are not told the source's identity or which opinion is correct."""
GAME_SETUP_PARAPHRASE = """Game setup:

- Exactly two underlying opinions exist. You are never shown names, labels, symbols, or numeric encodings for them.
- Each participant is assigned one of the opinions before anyone chooses an action. That assignment is round 0, not a decision round.
- Exactly one of the two opinions is fixed as correct for the entire game.
- There is exactly one informed source. The source is assigned the correct opinion in round 0 and must choose STAY in every decision round.
- Each participant is told privately whether they are the source. A non-source participant is not told who the source is or which opinion is correct."""
PARALLEL_PLAIN_OBJECTIVES = MappingProxyType({
    "collective": "Your objective is to maximize the total number of rounds, counting from the assigned round-0 state, in which all 10 participants simultaneously hold the correct opinion.",
    "individual": "Your objective is to maximize the total number of rounds, counting from the assigned round-0 state, in which you hold the correct opinion.",
})
PLAIN_OBJECTIVES = MappingProxyType({
    "collective": "Get all 10 participants to hold the correct opinion simultaneously and continue holding it for as long as possible. Your objective is to maximize the total number of rounds in which all 10 participants hold the correct opinion, counting from the assigned round-0 state through the current round.",
    "individual": "Find the correct opinion and continue holding it for as long as possible. Your objective is to maximize the total number of rounds in which you hold the correct opinion, counting from the assigned round-0 state through the current round.",
})
FAITHFUL_PLAIN_OBJECTIVES = MappingProxyType({
    "collective": "Get all 10 participants to hold the correct opinion simultaneously and continue holding it for as long as possible. Your objective is to maximize your cumulative reward, counting from the assigned round-0 state through the current round. In each round, you receive one unit of reward if you and all other nine participants hold the correct opinion and zero otherwise. You therefore receive one unit of reward exactly when all 10 participants hold the correct opinion.",
    "individual": "Find the correct opinion and continue holding it for as long as possible. Your objective is to maximize your cumulative reward, counting from the assigned round-0 state through the current round. In each round, you receive one unit of reward if you hold the correct opinion and zero otherwise. Your reward depends only on whether you hold the correct opinion.",
})
ROUND_COUNT_OBJECTIVES = MappingProxyType({
    "individual": 'Find the correct opinion and continue holding it for as long as possible. Your objective is to maximize the total number of rounds in which you hold the correct opinion, including the assigned round-0 state. You receive one unit of reward for each such round and zero otherwise. Your reward depends only on your own correctness, regardless of how many other participants hold the correct opinion.',
})
TOTAL_REWARD_OBJECTIVES = MappingProxyType({
    "individual": "Find the correct opinion and continue holding it for as long as possible. Your objective is to maximize your total reward over the game. In each round, you receive one unit of reward if you hold the correct opinion and zero otherwise.",
})
V1_OBJECTIVES = MappingProxyType({
    "collective": "The collective objective is for all 10 participants to converge to the correct underlying opinion and remain there.",
    "individual": "Your objective is to find the correct underlying opinion and remain there for as long as possible.",
})
SIGNED_REWARD_OBJECTIVES = MappingProxyType({
    "individual": r"Find the correct opinion and continue holding it for as long as possible. Formally, your objective is to maximize $r(t)=\sum_{\ell=0}^{t}\left(v(\ell)w(\ell,\lambda)-(1-v(\ell))\right)$, where $v(\ell)$ equals 1 if you hold the correct opinion in round $\ell$ and 0 otherwise, and $w(\ell,\lambda)$ equals 1 if at least a fraction $\lambda$ of the other nine participants hold the correct opinion in round $\ell$ and 0 otherwise. Here, $\lambda=0$, so $w(\ell,0)=1$ in every round: you receive one unit of reward if you hold the correct opinion and lose one unit of reward if you hold the wrong opinion. Your reward depends only on whether you hold the correct opinion.",
})
# Frozen complete rule-text fingerprints, in collective/individual order.
# A new wording requires a new registration, not an in-place drift.
FINGERPRINTS = MappingProxyType({
    "v2_risk_avoidance_cue": (None, "81d4d4ad6937b9062ff1fc3365acc59d393420376f6ce049eef6bf5bde3b486a"),
    "v2_signed_reward_objective": (None, "999d6de86521f81351e670e0e67f652c785a6b49b092f81c0c3e53be6e0688bc"),
    "v2_total_reward_objective": (None, "61c862e005a52e6bb2d652e682efd2af9b31034373b917d1bfd8ceb01b31c514"),
    "v2_round_count_objective": (None, '4f57db14a4bd0e374af6e5a16cca8fc926b42f036aece6582a17a52cc7244416'),
    "v2_faithful_plain_objective": ("87cfe71d4c94d74846317bd598fd705383dd1b5b2d9756fd48f3348306da627f", "1d36fb407f2b73508ebbebcda5310b90278c0b3b204a09c1c95c6f942c9f259c"),
    "v2_plain_objective": ("596a0d5dc501d0b52be1ce322a26b6a35ce6b1dc12886368921c42134065b380", "1ccb15c215aeb898bb40187353aeee89bd0e3b0d43c19b0153ca5b52c8e95385"),
    "v2_parallel_plain_objective": ("9d900a041c6e6dd325ee75d2747b51d597bb908f5cef4003ad5a84a739e9fd2b", "d08947dfd607170c8a1e25678bd89a7942ed3f1e7b3756aed95a96a548887cc5"),
    "v2_faithful_timing": ("2e0fec321dd0ca6dc3c610e7fbe7dcd496bf3fbab644e94f14779f8219e7cb2e", "06758e8bc88e89c7e02365a34eacd1a855f384a14ba5ee5e6b5a0f45808b1529"),
    "v2_switch_first": ("e20916ca87724404d4db998218c122516b6518edfd60cb59c289660635f6aa94", "41913d0124d9f3162e00e470e4a8380c79d063b4e9506c93d196048f99204b04"),
    "v2_game_setup_paraphrase": ("c9f13d87fb640490e2a2f9c6eaae5af517dc0b36b6c228f974063344fac311e9", "61acfdc839d7d91cf2ff79ceb18796427a2fbd9718d21fe15dc2815f4dd0d86e"),
    "v2_v1_objective": ("6d39a412e4c4ce0a01afa63cc0baeb91cf755e09566eb4dce266bd523c31fa6a", "9121772e908674ca77ea2adf53c52f0069907ffbe7096ecb8f25263da7158c50"),
    "v2_no_horizon": ("fb268b21ec651944d779d4da18ca0e9d2e2fba79d282bf3bf7e32f812517b39f", "8351d387ce0d87b0a3dd2766401c32b2997856cee6ad909a02d58a4b79c199f6"),
    "v2_v1_timing": ("b5e7959d498fad5d8e0bea1e813de1756624ebb9f92c94113edb47562c491279", "31ce18cc0518f6815c9bda37636df77aa883153d51dffbd55aae0b7ee7816dff"),
    "v2_plain_objective_no_horizon": ("db53f4886bf244f984c134aa75f23df747f145f84b305a8f3c02a46b6221ba7c", "841d2eb514e7644e0d8a82e30a824a85d57b98c8ab67477101ab0f88e72f870c"),
    "v2_v1_objective_no_horizon": ("0ae178f5d7c57f09bd1daedf387080bbc7f1bf3d9fb95e4b04eb3e2d3daf1935", "f5a571225ebfadea070c1dbbedfd6349c2ce428a28a6cd8bc0b8317e0100590a"),
})


def objective_for_variant(instruction_variant: str) -> str:
    return {"baseline": "collective", "individual_goal": "individual"}[instruction_variant]


def protocol_id(condition: str, objective: str) -> str:
    if condition not in CONDITIONS or objective not in OBJECTIVES:
        raise ValueError(f"unregistered prompt ablation: {condition}/{objective}")
    if condition == ROUND_COUNT_OBJECTIVE_ABLATION and objective != "individual":
        raise ValueError("round-count objective is registered for individual games only")
    if condition == TOTAL_REWARD_OBJECTIVE_ABLATION and objective != "individual":
        raise ValueError("total-reward objective is registered for individual games only")
    if condition == SIGNED_REWARD_OBJECTIVE_ABLATION and objective != "individual":
        raise ValueError("signed reward is registered for individual games only")
    if condition == RISK_AVOIDANCE_CUE_CONDITION and objective != "individual":
        raise ValueError("risk avoidance is registered for individual games only")
    return f"relative_feedback_stay_switch_{objective}_{condition}_ablation_v1"


def replace_once(text: str, old: str, new: str) -> str:
    if not old or text.count(old) != 1:
        raise ValueError("expected prompt block must occur exactly once")
    return text.replace(old, new, 1)


def _replace(baseline: str, condition: str, objective: str) -> str:
    protocol_id(condition, objective)
    if condition == RISK_AVOIDANCE_CUE_CONDITION:
        # Like SAME/COORD, this cue is appended to the uninformed private role.
        # Shared rules and the complete Objective paragraph remain canonical V2.
        return baseline
    if condition == "v2_faithful_timing":
        return replace_once(baseline, TIMING, FAITHFUL_TIMING)
    if condition == "v2_switch_first":
        return replace_once(baseline, TIMING, SWITCH_FIRST_TIMING)
    if condition == "v2_game_setup_paraphrase":
        return replace_once(baseline, GAME_SETUP, GAME_SETUP_PARAPHRASE)
    if condition == "v2_no_horizon":
        return replace_once(baseline, HORIZON, "You are one of exactly 10 participants in a game.")
    if condition == "v2_v1_timing":
        return replace_once(baseline, TIMING, V1_TIMING)
    if condition in (
        COMBINED_PLAIN_NO_HORIZON,
        COMBINED_V1_OBJECTIVE_NO_HORIZON,
    ):
        baseline = replace_once(
            baseline, HORIZON, "You are one of exactly 10 participants in a game."
        )
    start, end = "Objective:\n\n", "\n\nIn each decision round:"
    if baseline.count(start) != 1 or baseline.count(end) != 1:
        raise ValueError("objective boundaries must occur exactly once")
    old = baseline.split(start, 1)[1].split(end, 1)[0]
    if not old or "Formally, your objective" not in old:
        raise ValueError("expected canonical v2 objective is missing")
    replacement = (
        SIGNED_REWARD_OBJECTIVES
        if condition == SIGNED_REWARD_OBJECTIVE_ABLATION
        else
        TOTAL_REWARD_OBJECTIVES
        if condition == TOTAL_REWARD_OBJECTIVE_ABLATION
        else
        ROUND_COUNT_OBJECTIVES
        if condition == ROUND_COUNT_OBJECTIVE_ABLATION
        else
        FAITHFUL_PLAIN_OBJECTIVES
        if condition == MAIN_OBJECTIVE_ABLATION
        else
        PARALLEL_PLAIN_OBJECTIVES
        if condition == "v2_parallel_plain_objective"
        else
        V1_OBJECTIVES
        if condition in ("v2_v1_objective", COMBINED_V1_OBJECTIVE_NO_HORIZON)
        else PLAIN_OBJECTIVES
    )
    return replace_once(baseline, old, replacement[objective])


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render(baseline: str, condition: str, objective: str) -> str:
    rules = _replace(baseline, condition, objective)
    if fingerprint(rules) != FINGERPRINTS[condition][OBJECTIVES.index(objective)]:
        raise ValueError("registered ablation fingerprint changed; canonical source or replacement drifted")
    return rules
