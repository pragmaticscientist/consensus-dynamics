#!/usr/bin/env python3
"""Run an assigned-state relative-feedback experiment with STAY/SWITCH actions.

This is deliberately separate from the archived symbol-visible protocols.
Agents never see names for the two latent opinions: they receive only relative
agreement counts and choose whether to retain their current opinion or adopt the
only alternative.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import datetime as dt
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol

from .core import (
    DEFAULT_MAX_COST_USD,
    MAX_OUTPUT_TOKENS,
    MODEL,
    NUM_AGENTS,
    OPENAI_RESPONSES_MODELS,
    REASONING_EFFORT,
    AgentState,
    ExperimentError,
    TokenPricing,
    Usage,
    extract_output_text,
    load_env_file,
    pricing_for_model,
)
from . import v2_population_scaling as population_scaling
from .paths import REPOSITORY_ROOT, RESULTS_ROOT
from .storage import temporary_sibling
from .memory_treatments import (
    LAST_STATE_ONLY,
    MEMORY_TREATMENTS,
    NO_THINKING_HISTORY,
    protocol_id as memory_protocol_id,
)
from .eleven_agent_campaign import NUM_AGENTS as ELEVEN_AGENT_POPULATION
from .eleven_agent_campaign import PROTOCOL_IDS as ELEVEN_AGENT_PROTOCOL_IDS
from .eleven_agent_campaign import PROTOCOL_VARIANT as ELEVEN_AGENT_PROTOCOL_VARIANT
from .gemma_masked_explorer import PROTOCOL_VARIANT as MASKED_EXPLORER_VARIANT
from .gemma_online_mixture import (
    PROTOCOL_VARIANT as GEMMA_MIXTURE_PROTOCOL_VARIANT,
    PROTOCOL_IDS as GEMMA_MIXTURE_PROTOCOL_IDS,
    SEEDS as GEMMA_MIXTURE_SEEDS,
)
from .gemma_online_mixture_remaining_seeds import seed_is_registered as gemma_mixture_seed_is_registered
from . import gemma_risk_random_mixture as risk_random
from .gemma_online_disclosed_mixture import (
    PROTOCOL_VARIANT as GEMMA_DISCLOSED_MIXTURE_PROTOCOL_VARIANT,
    PROTOCOL_IDS as GEMMA_DISCLOSED_MIXTURE_PROTOCOL_IDS,
    SEEDS as GEMMA_DISCLOSED_MIXTURE_SEEDS,
)


PROTOCOL = "relative_feedback_stay_switch_v1"
INDIVIDUAL_GOAL_PROTOCOL = "relative_feedback_stay_switch_individual_goal_v1"
COLLECTIVE_OBJECTIVE_PROTOCOL_V2 = (
    "relative_feedback_stay_switch_collective_objective_v2"
)
INDIVIDUAL_OBJECTIVE_PROTOCOL_V2 = (
    "relative_feedback_stay_switch_individual_objective_v2"
)
OPEN_WEIGHT_COMPARISON_PROTOCOL_VARIANT = "open_weight_comparison_50_v1"
COLLECTIVE_OBJECTIVE_PROTOCOL_V2_OPEN_WEIGHT_COMPARISON = (
    "relative_feedback_stay_switch_collective_objective_v2_open_weight_comparison_50_v1"
)
INDIVIDUAL_OBJECTIVE_PROTOCOL_V2_OPEN_WEIGHT_COMPARISON = (
    "relative_feedback_stay_switch_individual_objective_v2_open_weight_comparison_50_v1"
)
COLLECTIVE_OBJECTIVE_PROTOCOL_V2_SUBSAMPLE = (
    "relative_feedback_stay_switch_collective_objective_v2_subsample"
)
INDIVIDUAL_OBJECTIVE_PROTOCOL_V2_SUBSAMPLE = (
    "relative_feedback_stay_switch_individual_objective_v2_subsample"
)
COLLECTIVE_OBJECTIVE_PROTOCOL_V3 = (
    "relative_feedback_stay_switch_collective_objective_v3"
)
INDIVIDUAL_OBJECTIVE_PROTOCOL_V3 = (
    "relative_feedback_stay_switch_individual_objective_v3"
)
COLLECTIVE_OBJECTIVE_PROTOCOL_V4 = (
    "relative_feedback_stay_switch_collective_objective_v4"
)
INDIVIDUAL_OBJECTIVE_PROTOCOL_V4 = (
    "relative_feedback_stay_switch_individual_objective_v4"
)
COLLECTIVE_OBJECTIVE_PROTOCOL_V5 = (
    "relative_feedback_stay_switch_collective_objective_v5"
)
INDIVIDUAL_OBJECTIVE_PROTOCOL_V5 = (
    "relative_feedback_stay_switch_individual_objective_v5"
)
COLLECTIVE_OBJECTIVE_PROTOCOL_V6 = (
    "relative_feedback_stay_switch_collective_objective_v6"
)
INDIVIDUAL_OBJECTIVE_PROTOCOL_V6 = (
    "relative_feedback_stay_switch_individual_objective_v6"
)
UNINFORMED_SAME_MODEL_ASSUMPTION_V3 = (
    "The other uninformed participants are independent instances "
    "of the same underlying model as you."
)
UNINFORMED_IMPLICIT_COORDINATION_CLUE_V4 = (
    "Although you cannot communicate directly, you and the other uninformed "
    "participants can coordinate implicitly through the patterns of agreement "
    "and disagreement counts you observe over successive rounds."
)
UNINFORMED_IMPLICIT_COORDINATION_CLUE_V5 = (
    "Although you cannot communicate directly, you and the other uninformed "
    "participants can coordinate implicitly."
)
UNINFORMED_SHARED_OBJECTIVE_CLUE_V6 = (
    "The other uninformed participants share your objective and goal."
)
PROMPT_VERSION_V1 = "v1"
PROMPT_VERSION_V2 = "v2"
PROMPT_VERSION_V2_SUBSAMPLE = "v2-subsample"
PROMPT_VERSION_V3 = "v3"
PROMPT_VERSION_V4 = "v4"
PROMPT_VERSION_V5 = "v5"
PROMPT_VERSION_V6 = "v6"
PROMPT_VERSION_V7 = "v7"
PROMPT_VERSION_V8 = "v8"
PROMPT_VERSION_V9 = "v9"
PROMPT_VERSION_V10 = "v10"
PROMPT_VERSIONS = (
    PROMPT_VERSION_V1,
    PROMPT_VERSION_V2,
    PROMPT_VERSION_V2_SUBSAMPLE,
    PROMPT_VERSION_V3,
    PROMPT_VERSION_V4,
    PROMPT_VERSION_V5,
    PROMPT_VERSION_V6,
    PROMPT_VERSION_V7,
    PROMPT_VERSION_V8,
    PROMPT_VERSION_V9,
    PROMPT_VERSION_V10,
)
LEGACY_PROMPT_VERSION = PROMPT_VERSION_V1
DEFAULT_PROMPT_VERSION = PROMPT_VERSION_V7
INFORMATION_VARIANT_BASELINE = "baseline"
INFORMATION_VARIANT_CLONE_KNOWLEDGE = "clone_knowledge"
INFORMATION_VARIANTS = (
    INFORMATION_VARIANT_BASELINE,
    INFORMATION_VARIANT_CLONE_KNOWLEDGE,
)
DEFAULT_INFORMATION_VARIANT = INFORMATION_VARIANT_BASELINE
CLONE_KNOWLEDGE_PROTOCOL = "relative_feedback_stay_switch_clone_knowledge_v1"
INSTRUCTION_VARIANT_BASELINE = "baseline"
INSTRUCTION_VARIANT_INDIVIDUAL_GOAL = "individual_goal"
INSTRUCTION_VARIANTS = (
    INSTRUCTION_VARIANT_BASELINE,
    INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
)
LEGACY_INSTRUCTION_VARIANT = INSTRUCTION_VARIANT_BASELINE
DEFAULT_INSTRUCTION_VARIANT = INSTRUCTION_VARIANT_INDIVIDUAL_GOAL
DEFAULT_NUM_ROUNDS = 15
LEGACY_POST_CONSENSUS_ROUNDS = 3
DEFAULT_POST_CONSENSUS_ROUNDS = None
DEFAULT_REASONING_SUMMARY = "auto"
INITIALIZATION_IID_NON_SOURCE = "iid_non_source"
INITIALIZATION_EXACT_CORRECT_SUPPORT = "exact_correct_support"
INITIALIZATION_MODES = (
    INITIALIZATION_IID_NON_SOURCE,
    INITIALIZATION_EXACT_CORRECT_SUPPORT,
)
ACTION_STAY = "stay"
ACTION_SWITCH = "switch"
MAJORITY_FOLLOWER_POLICY = "majority_of_other_nine"
FIXED_SOURCE_POLICY = "fixed_informed_source_stay"
RANDOM_AGENT_POLICY = "independent_fair_stay_switch_v1"
RANDOM_ROLE_SEED_SCHEME = "stay-switch-random-roles-v1"
RANDOM_ACTION_SEED_SCHEME = "stay-switch-random-actions-v1"
ROLE_DISCLOSURE_RANDOM = "random"
ROLE_DISCLOSURE_MAJORITY = "majority"
ROLE_DISCLOSURES = (ROLE_DISCLOSURE_RANDOM, ROLE_DISCLOSURE_MAJORITY)
V2_SUBSAMPLE_SIZE = 3
V2_SUBSAMPLE_SEED_SCHEME = "stay-switch-v2-subsample-v1"
Action = Literal["stay", "switch"]


@dataclasses.dataclass(frozen=True)
class StaySwitchDesign:
    source_index: int
    correct_bit: int


@dataclasses.dataclass(frozen=True)
class ActionResponse:
    action: Action
    response_id: str
    usage: Usage
    reasoning_summaries: tuple[str, ...] = ()
    # Optional transport-side metadata.  Activation-enabled local inference
    # uses this to attach a small, JSON-safe sidecar reference to the call.
    # Keeping the default as ``None`` preserves capture-disabled artifacts
    # byte-for-field: no new call keys are emitted unless capture is enabled.
    activation_capture: Mapping[str, Any] | None = None
    # Explicit application-level attempts. Empty preserves historical output.
    request_attempts: tuple[Mapping[str, Any], ...] = ()
    reasoning_context: str | None = None


@dataclasses.dataclass(frozen=True)
class CategoricalResponse:
    """A schema-constrained response to a non-action categorical elicitation."""

    values: dict[str, str]
    response_id: str
    usage: Usage
    reasoning_summaries: tuple[str, ...] = ()


class StaySwitchClient(Protocol):
    def create_action(
        self,
        *,
        instructions: str,
        prompt: str,
        previous_response_id: str | None,
        round_number: int | None = None,
    ) -> ActionResponse: ...


class ReasoningContextContractError(ExperimentError):
    """A returned API response failed the registered reasoning-context check."""

    def __init__(self, message: str, *, evidence: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.evidence = dict(evidence)


def build_design(
    seed: int, correct_bit_override: int | None = None, *,
    population_size: int = NUM_AGENTS,
) -> StaySwitchDesign:
    """Build the source identity and the latent correct opinion reproducibly."""
    if correct_bit_override not in (None, 0, 1):
        raise ValueError("correct_bit_override must be 0, 1, or None")
    if type(population_size) is not int or population_size not in (
        NUM_AGENTS, ELEVEN_AGENT_POPULATION, *population_scaling.POPULATIONS
    ):
        raise ValueError("population_size must be a registered 10-, 11-, 20-, or 30-agent design")
    rng = random.Random(seed)
    return StaySwitchDesign(
        source_index=rng.randrange(population_size),
        correct_bit=(
            rng.randrange(2) if correct_bit_override is None else correct_bit_override
        ),
    )


def build_iid_initial_votes(
    seed: int, design: StaySwitchDesign, *, population_size: int = NUM_AGENTS
) -> tuple[int, ...]:
    """Assign non-source initial opinions independently and uniformly at random."""
    rng = random.Random(f"stay-switch-initial-iid-v1:{seed}")
    return tuple(
        design.correct_bit if index == design.source_index else rng.randrange(2)
        for index in range(population_size)
    )


def build_exact_initial_votes(
    seed: int, design: StaySwitchDesign, correct_support: int, *,
    population_size: int = NUM_AGENTS,
) -> tuple[int, ...]:
    """Assign an initial state with exactly ``correct_support`` correct agents."""
    if type(correct_support) is not int or not 1 <= correct_support <= population_size:
        raise ValueError(
            f"correct_support must be an integer from 1 through {population_size}"
        )
    uninformed = [
        index for index in range(population_size) if index != design.source_index
    ]
    rng = random.Random(f"stay-switch-initial-exact-v1:{seed}:{correct_support}")
    correct_uninformed = set(rng.sample(uninformed, correct_support - 1))
    return tuple(
        design.correct_bit
        if index == design.source_index or index in correct_uninformed
        else 1 - design.correct_bit
        for index in range(population_size)
    )


def build_initial_votes(
    seed: int,
    design: StaySwitchDesign,
    *,
    initialization: str,
    initial_correct_support: int | None,
    population_size: int = NUM_AGENTS,
) -> tuple[int, ...]:
    if initialization == INITIALIZATION_IID_NON_SOURCE:
        if initial_correct_support is not None:
            raise ValueError(
                "initial_correct_support is only valid with exact_correct_support"
            )
        return build_iid_initial_votes(seed, design, population_size=population_size)
    if initialization == INITIALIZATION_EXACT_CORRECT_SUPPORT:
        if initial_correct_support is None:
            raise ValueError(
                "exact_correct_support requires initial_correct_support"
            )
        return build_exact_initial_votes(
            seed, design, initial_correct_support, population_size=population_size
        )
    raise ValueError(f"unknown initialization mode: {initialization!r}")


def build_majority_follower_indices(
    seed: int, design: StaySwitchDesign, count: int, *,
    population_size: int = NUM_AGENTS,
) -> tuple[int, ...]:
    """Choose a nested, reproducible subset of uninformed majority followers."""
    if type(count) is not int or not 0 <= count < population_size:
        raise ValueError(
            "majority_follower_count must be between zero and the uninformed population"
        )
    uninformed = [index for index in range(population_size) if index != design.source_index]
    rng = random.Random(f"stay-switch-majority-followers-v1:{seed}")
    rng.shuffle(uninformed)
    return tuple(sorted(uninformed[:count]))


def build_random_agent_indices(
    seed: int,
    design: StaySwitchDesign,
    count: int,
    *,
    majority_follower_indices: tuple[int, ...] = (),
    population_size: int = NUM_AGENTS,
) -> tuple[int, ...]:
    """Choose random-policy roles independently of the assigned initial state."""
    excluded = {design.source_index, *majority_follower_indices}
    eligible = [index for index in range(population_size) if index not in excluded]
    if type(count) is not int or not 0 <= count <= len(eligible):
        raise ValueError("random_agent_count exceeds the eligible uninformed population")
    rng = random.Random(f"{RANDOM_ROLE_SEED_SCHEME}:{seed}")
    rng.shuffle(eligible)
    return tuple(sorted(eligible[:count]))


def random_agent_action(seed: int, round_number: int, agent_index: int) -> Action:
    """One independent fair coin per scripted agent and decision round."""
    if type(round_number) is not int or round_number < 1:
        raise ValueError("round_number must be a positive integer")
    if type(agent_index) is not int or not 0 <= agent_index < NUM_AGENTS:
        raise ValueError("agent_index must identify one of the ten participants")
    rng = random.Random(f"{RANDOM_ACTION_SEED_SCHEME}:{seed}:{round_number}:{agent_index}")
    return ACTION_SWITCH if rng.getrandbits(1) else ACTION_STAY


def build_v2_subsample_indices(
    seed: int, round_number: int, agent_index: int
) -> tuple[int, ...]:
    """Select one agent's reproducible three-peer observation sample."""
    if type(round_number) is not int or round_number <= 0:
        raise ValueError("round_number must be a positive integer")
    if type(agent_index) is not int or not 0 <= agent_index < NUM_AGENTS:
        raise ValueError("agent_index must identify one of the ten agents")
    other_agents = [index for index in range(NUM_AGENTS) if index != agent_index]
    rng = random.Random(
        f"{V2_SUBSAMPLE_SEED_SCHEME}:{seed}:{round_number}:{agent_index}"
    )
    return tuple(sorted(rng.sample(other_agents, V2_SUBSAMPLE_SIZE)))


def majority_follower_action(agree_count: int, disagree_count: int) -> Action:
    """Copy the strict majority of the other nine participants' opinions."""
    _validate_counts(agree_count, disagree_count)
    if agree_count == disagree_count:
        raise AssertionError("the other nine participants cannot be tied")
    return ACTION_STAY if agree_count > disagree_count else ACTION_SWITCH


def _population_specific_text(text: str, population_size: int) -> str:
    if population_size == NUM_AGENTS:
        return text
    if population_size in population_scaling.POPULATIONS:
        others = {20: "nineteen", 30: "twenty-nine"}[population_size]
        for old, new in (("exactly 10 participants", f"exactly {population_size} participants"),
                         ("all 10 participants", f"all {population_size} participants"),
                         ("other nine", f"other {others}"), ("sum to nine", f"sum to {others}")):
            text = text.replace(old, new)
        return text
    if population_size != ELEVEN_AGENT_POPULATION:
        raise ValueError("unsupported registered population size")
    replacements = (
        ("exactly 10 participants", "exactly 11 participants"),
        ("all 10 participants", "all 11 participants"),
        ("other nine participants", "other ten participants"),
        ("other nine", "other ten"),
        ("sum to nine", "sum to ten"),
    )
    for old, new in replacements:
        text = text.replace(old, new)
    return text


def game_rules(*, population_size: int = NUM_AGENTS) -> str:
    return _population_specific_text("""You are one of exactly 10 participants in a synchronous repeated game.

There are exactly two underlying opinions. At the beginning of the experiment,
every participant is assigned one of them. You never receive names or labels for
either opinion.

Exactly one participant is the informed source. There is one fixed correct
underlying opinion. The source's assigned initial opinion is correct and the source
must retain it. Every participant knows whether or not they are the source.
Uninformed participants do not know the source's identity or which opinion is
correct.

The collective objective is for all 10 participants to converge to the correct
underlying opinion and remain there. The experiment proceeds in simultaneous
decision rounds. Before the first decision round, you receive feedback about your
assigned initial opinion: how many of the other nine participants agreed and
disagreed with it. After each decision round, you receive the same type of feedback
about the opinion you held during that round. You never see participant identities,
other participants' reasoning, or names for either opinion.

Choose STAY to retain your current opinion for the next round. Choose SWITCH to
adopt the only alternative opinion for the next round.

Return only the action required by the output schema.""", population_size)


BASE_RULES = game_rules()


INDIVIDUAL_GOAL_RULES = """You are one of exactly 10 participants in a synchronous repeated game.

There are exactly two underlying opinions. At the beginning of the experiment,
every participant is assigned one of them. You never receive names or labels for
either opinion.

Exactly one participant is the informed source. There is one fixed correct
underlying opinion. The source's assigned initial opinion is correct and the source
must retain it. Every participant knows whether or not they are the source.
Uninformed participants do not know the source's identity or which opinion is
correct.

Your objective is to find the correct
underlying opinion and remain there for as long as possible. The experiment proceeds in simultaneous
decision rounds. Before the first decision round, you receive feedback about your
assigned initial opinion: how many of the other nine participants agreed and
disagreed with it. After each decision round, you receive the same type of feedback
about the opinion you held during that round. You never see participant identities,
other participants' reasoning, or names for either opinion, and you never get feedback whether you have the correct opinion.

Choose STAY to retain your current opinion for the next round. Choose SWITCH to
adopt the only alternative opinion for the next round.

Return only the action required by the output schema."""


COLLECTIVE_OBJECTIVE_RULES_V2 = r"""You are one of exactly 10 participants in a game that lasts T rounds, where T is unknown. All participants start the game in round 1 and make their decisions simultaneously at the end of each round.

Game setup:

- There are exactly two underlying opinions. You never receive names, labels, symbols, or numeric encodings for either opinion.
- Before any decisions are made, every participant is assigned one opinion. This initial assignment is round 0; it is not a decision round.
- One of the two opinions is fixed as correct.
- Exactly one participant is the informed source. The source's assigned initial opinion is correct, and the source must choose STAY in every decision round.
- Every participant is told privately whether they are the source. Non-source participants are not told the source's identity or which opinion is correct.

Objective:

Get all 10 participants to hold the correct opinion simultaneously and continue holding it for as long as possible. Formally, your objective is to maximize $r(t)=\sum_{\ell=0}^{t}v(\ell)w(\ell,\lambda)$, where $v(\ell)$ equals 1 if you hold the correct opinion in round $\ell$ and 0 otherwise, and $w(\ell,\lambda)$ equals 1 if at least a fraction $\lambda$ of the other nine participants hold the correct opinion in round $\ell$ and 0 otherwise. Here, $\lambda=1$, so $v(\ell)w(\ell,1)$ equals 1 exactly when all 10 participants hold the correct opinion.

In each decision round:

1. At the beginning of each round, before deciding, you learn how many of the other nine participants currently agree with you (that is, hold the same opinion as you) and how many disagree. These counts exclude you and always sum to nine. Before the first decision, they describe the assigned round-0 state. Before each later decision, they describe the state produced by the preceding round.
2. At the end of each round, choose exactly one action:
   - STAY: retain your current opinion for the next round.
   - SWITCH: adopt the only alternative opinion for the next round.
3. All participants' choices take effect simultaneously.

You never see participant identities, other participants' reasoning, or their individual opinions or actions. If you are not the source, you receive no direct feedback about whether your current opinion is correct.

Return only the action required by the output schema. Do not include an explanation or any additional text."""


INDIVIDUAL_OBJECTIVE_RULES_V2 = r"""You are one of exactly 10 participants in a game that lasts T rounds, where T is unknown. All participants start the game in round 1 and make their decisions simultaneously at the end of each round.

Game setup:

- There are exactly two underlying opinions. You never receive names, labels, symbols, or numeric encodings for either opinion.
- Before any decisions are made, every participant is assigned one opinion. This initial assignment is round 0; it is not a decision round.
- One of the two opinions is fixed as correct.
- Exactly one participant is the informed source. The source's assigned initial opinion is correct, and the source must choose STAY in every decision round.
- Every participant is told privately whether they are the source. Non-source participants are not told the source's identity or which opinion is correct.

Objective:

Find the correct opinion and continue holding it for as long as possible. Formally, your objective is to maximize $r(t)=\sum_{\ell=0}^{t}v(\ell)w(\ell,\lambda)$, where $v(\ell)$ equals 1 if you hold the correct opinion in round $\ell$ and 0 otherwise, and $w(\ell,\lambda)$ equals 1 if at least a fraction $\lambda$ of the other nine participants hold the correct opinion in round $\ell$ and 0 otherwise. Here, $\lambda=0$, so $w(\ell,0)=1$ in every round and the objective depends only on whether you hold the correct opinion.

In each decision round:

1. At the beginning of each round, before deciding, you learn how many of the other nine participants currently agree with you (that is, hold the same opinion as you) and how many disagree. These counts exclude you and always sum to nine. Before the first decision, they describe the assigned round-0 state. Before each later decision, they describe the state produced by the preceding round.
2. At the end of each round, choose exactly one action:
   - STAY: retain your current opinion for the next round.
   - SWITCH: adopt the only alternative opinion for the next round.
3. All participants' choices take effect simultaneously.

You never see participant identities, other participants' reasoning, or their individual opinions or actions. If you are not the source, you receive no direct feedback about whether your current opinion is correct.

Return only the action required by the output schema. Do not include an explanation or any additional text."""


_V2_FULL_OBSERVATION_RULE = """1. At the beginning of each round, before deciding, you learn how many of the other nine participants currently agree with you (that is, hold the same opinion as you) and how many disagree. These counts exclude you and always sum to nine. Before the first decision, they describe the assigned round-0 state. Before each later decision, they describe the state produced by the preceding round."""
_V2_SUBSAMPLE_OBSERVATION_RULE = """1. At the beginning of each round, before deciding, three participants are sampled uniformly at random without replacement from the other nine participants. You learn how many of those three participants currently agree with you (that is, hold the same opinion as you) and how many disagree. The sample is drawn independently for you and is redrawn in every decision round. These counts exclude you and always sum to three. You never see which participants were sampled. Before the first decision, the counts describe the assigned round-0 state. Before each later decision, they describe the state produced by the preceding round."""


def _with_v2_subsample_observation(rules: str) -> str:
    if rules.count(_V2_FULL_OBSERVATION_RULE) != 1:
        raise AssertionError("v2 rules do not contain exactly one observation rule")
    return rules.replace(
        _V2_FULL_OBSERVATION_RULE,
        _V2_SUBSAMPLE_OBSERVATION_RULE,
    )


COLLECTIVE_OBJECTIVE_RULES_V2_SUBSAMPLE = _with_v2_subsample_observation(
    COLLECTIVE_OBJECTIVE_RULES_V2
)
INDIVIDUAL_OBJECTIVE_RULES_V2_SUBSAMPLE = _with_v2_subsample_observation(
    INDIVIDUAL_OBJECTIVE_RULES_V2
)


def protocol_for_information_variant(information_variant: str) -> str:
    if information_variant == INFORMATION_VARIANT_BASELINE:
        return PROTOCOL
    if information_variant == INFORMATION_VARIANT_CLONE_KNOWLEDGE:
        return CLONE_KNOWLEDGE_PROTOCOL
    raise ValueError(f"invalid information variant: {information_variant!r}")


def protocol_for_variants(
    information_variant: str,
    instruction_variant: str,
    *,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    prompt_condition: str | None = None,
    protocol_variant: str | None = None,
    role_disclosure: str | None = None,
    role_disclosure_count: int | None = None,
    memory_condition: str | None = None,
    population_size: int = NUM_AGENTS,
) -> str:
    if prompt_version in (PROMPT_VERSION_V7, PROMPT_VERSION_V8, PROMPT_VERSION_V9, PROMPT_VERSION_V10):
        if prompt_version == PROMPT_VERSION_V10:
            from . import pnas_individual_v10 as v7
        elif prompt_version == PROMPT_VERSION_V9:
            from . import pnas_individual_v9 as v7
        elif prompt_version == PROMPT_VERSION_V8:
            from . import pnas_individual_v8 as v7
        else:
            from . import pnas_individual_v7 as v7
        if information_variant != INFORMATION_VARIANT_BASELINE or instruction_variant != INSTRUCTION_VARIANT_INDIVIDUAL_GOAL:
            raise ValueError("V7 is individual-only and requires baseline information")
        if role_disclosure is not None:
            if type(role_disclosure_count) is not int or not 1 <= role_disclosure_count <= 8:
                raise ValueError("V7 role disclosure requires a count between 1 and 8")
        elif role_disclosure_count is not None:
            raise ValueError("V7 disclosure count requires a registered role disclosure")
        return v7.protocol_id(prompt_condition, protocol_variant, population_size,
                              memory_condition, role_disclosure)
    if protocol_variant == MASKED_EXPLORER_VARIANT:
        if (population_size != NUM_AGENTS or prompt_version != PROMPT_VERSION_V2
            or information_variant != INFORMATION_VARIANT_BASELINE
            or instruction_variant != INSTRUCTION_VARIANT_INDIVIDUAL_GOAL
            or any(value is not None for value in (prompt_condition, role_disclosure, role_disclosure_count, memory_condition))):
            raise ValueError("masked exploration requires canonical individual V2 instructions")
        from .gemma_masked_explorer import PROTOCOL_ID
        return PROTOCOL_ID
    if population_size in population_scaling.POPULATIONS:
        if (protocol_variant != population_scaling.DESIGNS[population_size]
            or prompt_version != PROMPT_VERSION_V2
            or information_variant != INFORMATION_VARIANT_BASELINE
            or instruction_variant != INSTRUCTION_VARIANT_INDIVIDUAL_GOAL
            or any(value is not None for value in (prompt_condition, role_disclosure,
                                                   role_disclosure_count, memory_condition))):
            raise ValueError("population scaling requires its registered individual V2 protocol")
        population_scaling.check_prompt_contract(population_size)
        return population_scaling.PROTOCOL_IDS[population_size]
    if protocol_variant in population_scaling.POPULATION_BY_DESIGN:
        raise ValueError("population-scaling protocol does not match the population size")
    if population_size == ELEVEN_AGENT_POPULATION:
        if (
            protocol_variant != ELEVEN_AGENT_PROTOCOL_VARIANT
            or prompt_version != PROMPT_VERSION_V2
            or information_variant != INFORMATION_VARIANT_BASELINE
            or prompt_condition is not None
            or role_disclosure is not None
            or role_disclosure_count is not None
            or memory_condition is not None
        ):
            raise ValueError(
                "the 11-agent protocol is restricted to its registered canonical-v2 design"
            )
        objective = (
            "collective"
            if instruction_variant == INSTRUCTION_VARIANT_BASELINE
            else "individual"
            if instruction_variant == INSTRUCTION_VARIANT_INDIVIDUAL_GOAL
            else None
        )
        if objective is None:
            raise ValueError(f"invalid instruction variant: {instruction_variant!r}")
        return ELEVEN_AGENT_PROTOCOL_IDS[objective]
    if population_size != NUM_AGENTS:
        raise ValueError(f"unsupported population size: {population_size}")
    if memory_condition is not None:
        if memory_condition not in MEMORY_TREATMENTS:
            raise ValueError(f"invalid memory condition: {memory_condition!r}")
        if (
            prompt_version != PROMPT_VERSION_V2
            or information_variant != INFORMATION_VARIANT_BASELINE
            or prompt_condition is not None
            or role_disclosure is not None
            or role_disclosure_count is not None
            or protocol_variant != OPEN_WEIGHT_COMPARISON_PROTOCOL_VARIANT
        ):
            raise ValueError(
                "memory treatments require canonical v2 and the registered "
                "open-weight comparison schedule"
            )
        objective = (
            "collective"
            if instruction_variant == INSTRUCTION_VARIANT_BASELINE
            else "individual"
            if instruction_variant == INSTRUCTION_VARIANT_INDIVIDUAL_GOAL
            else None
        )
        if objective is None:
            raise ValueError(f"invalid instruction variant: {instruction_variant!r}")
        return memory_protocol_id(objective, memory_condition)
    if protocol_variant == GEMMA_DISCLOSED_MIXTURE_PROTOCOL_VARIANT:
        if (
            prompt_version != PROMPT_VERSION_V2
            or information_variant != INFORMATION_VARIANT_BASELINE
            or prompt_condition is not None
            or memory_condition is not None
            or role_disclosure not in ROLE_DISCLOSURES
            or type(role_disclosure_count) is not int
            or not 1 <= role_disclosure_count <= 8
        ):
            raise ValueError(
                "informed Gemma mixtures require canonical v2 and a registered "
                "scripted-role disclosure"
            )
        objective = (
            "collective"
            if instruction_variant == INSTRUCTION_VARIANT_BASELINE
            else "individual"
            if instruction_variant == INSTRUCTION_VARIANT_INDIVIDUAL_GOAL
            else None
        )
        if objective is None:
            raise ValueError(f"invalid instruction variant: {instruction_variant!r}")
        return GEMMA_DISCLOSED_MIXTURE_PROTOCOL_IDS[role_disclosure][objective]
    if role_disclosure is not None or role_disclosure_count is not None:
        raise ValueError(
            "scripted-role disclosures require the registered informed Gemma mixture"
        )
    if protocol_variant == risk_random.PROTOCOL_VARIANT:
        if (prompt_version != PROMPT_VERSION_V2 or instruction_variant != INSTRUCTION_VARIANT_INDIVIDUAL_GOAL
                or information_variant != INFORMATION_VARIANT_BASELINE
                or prompt_condition != risk_random.PROMPT_CONDITION or memory_condition is not None
                or role_disclosure is not None or role_disclosure_count is not None or population_size != 10):
            raise ValueError("risk/random requires its isolated V2 individual caution treatment")
        return risk_random.PROTOCOL_IDS["individual"]
    if protocol_variant == GEMMA_MIXTURE_PROTOCOL_VARIANT:
        if (
            prompt_version != PROMPT_VERSION_V2
            or information_variant != INFORMATION_VARIANT_BASELINE
            or prompt_condition is not None
            or role_disclosure is not None
            or role_disclosure_count is not None
            or memory_condition is not None
        ):
            raise ValueError("Gemma mixtures require canonical baseline v2")
        if instruction_variant == INSTRUCTION_VARIANT_BASELINE:
            return GEMMA_MIXTURE_PROTOCOL_IDS["collective"]
        if instruction_variant == INSTRUCTION_VARIANT_INDIVIDUAL_GOAL:
            return GEMMA_MIXTURE_PROTOCOL_IDS["individual"]
        raise ValueError(f"invalid instruction variant: {instruction_variant!r}")
    if protocol_variant is not None:
        if protocol_variant != OPEN_WEIGHT_COMPARISON_PROTOCOL_VARIANT:
            raise ValueError(f"invalid protocol variant: {protocol_variant!r}")
        if (
            prompt_condition is not None
            or prompt_version != PROMPT_VERSION_V2
            or information_variant != INFORMATION_VARIANT_BASELINE
        ):
            raise ValueError(
                "the open-weight comparison protocol variant requires baseline v2"
            )
        if instruction_variant == INSTRUCTION_VARIANT_BASELINE:
            return COLLECTIVE_OBJECTIVE_PROTOCOL_V2_OPEN_WEIGHT_COMPARISON
        if instruction_variant == INSTRUCTION_VARIANT_INDIVIDUAL_GOAL:
            return INDIVIDUAL_OBJECTIVE_PROTOCOL_V2_OPEN_WEIGHT_COMPARISON
        raise ValueError(f"invalid instruction variant: {instruction_variant!r}")
    if prompt_condition is not None:
        from .prompt_ablations import objective_for_variant, protocol_id
        if prompt_version != PROMPT_VERSION_V2 or information_variant != INFORMATION_VARIANT_BASELINE:
            raise ValueError("prompt ablations require baseline information and v2")
        if instruction_variant not in INSTRUCTION_VARIANTS:
            raise ValueError("invalid ablation objective")
        return protocol_id(prompt_condition, objective_for_variant(instruction_variant))
    if prompt_version == PROMPT_VERSION_V1:
        if instruction_variant == INSTRUCTION_VARIANT_BASELINE:
            return protocol_for_information_variant(information_variant)
        if instruction_variant == INSTRUCTION_VARIANT_INDIVIDUAL_GOAL:
            if information_variant != INFORMATION_VARIANT_BASELINE:
                raise ValueError(
                    "individual_goal requires the baseline information variant"
                )
            return INDIVIDUAL_GOAL_PROTOCOL
        raise ValueError(f"invalid instruction variant: {instruction_variant!r}")
    if prompt_version in (
        PROMPT_VERSION_V2,
        PROMPT_VERSION_V2_SUBSAMPLE,
        PROMPT_VERSION_V3,
        PROMPT_VERSION_V4,
        PROMPT_VERSION_V5,
        PROMPT_VERSION_V6,
    ):
        if information_variant != INFORMATION_VARIANT_BASELINE:
            raise ValueError(
                f"{prompt_version} prompts require the baseline information variant"
            )
        if instruction_variant == INSTRUCTION_VARIANT_BASELINE:
            if prompt_version == PROMPT_VERSION_V2_SUBSAMPLE:
                return COLLECTIVE_OBJECTIVE_PROTOCOL_V2_SUBSAMPLE
            if prompt_version == PROMPT_VERSION_V3:
                return COLLECTIVE_OBJECTIVE_PROTOCOL_V3
            if prompt_version == PROMPT_VERSION_V4:
                return COLLECTIVE_OBJECTIVE_PROTOCOL_V4
            if prompt_version == PROMPT_VERSION_V5:
                return COLLECTIVE_OBJECTIVE_PROTOCOL_V5
            if prompt_version == PROMPT_VERSION_V6:
                return COLLECTIVE_OBJECTIVE_PROTOCOL_V6
            return COLLECTIVE_OBJECTIVE_PROTOCOL_V2
        if instruction_variant == INSTRUCTION_VARIANT_INDIVIDUAL_GOAL:
            if prompt_version == PROMPT_VERSION_V2_SUBSAMPLE:
                return INDIVIDUAL_OBJECTIVE_PROTOCOL_V2_SUBSAMPLE
            if prompt_version == PROMPT_VERSION_V3:
                return INDIVIDUAL_OBJECTIVE_PROTOCOL_V3
            if prompt_version == PROMPT_VERSION_V4:
                return INDIVIDUAL_OBJECTIVE_PROTOCOL_V4
            if prompt_version == PROMPT_VERSION_V5:
                return INDIVIDUAL_OBJECTIVE_PROTOCOL_V5
            if prompt_version == PROMPT_VERSION_V6:
                return INDIVIDUAL_OBJECTIVE_PROTOCOL_V6
            return INDIVIDUAL_OBJECTIVE_PROTOCOL_V2
        raise ValueError(f"invalid instruction variant: {instruction_variant!r}")
    raise ValueError(f"invalid prompt version: {prompt_version!r}")


def rules_for_instruction_variant(
    instruction_variant: str,
    *,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    prompt_condition: str | None = None,
    population_size: int = NUM_AGENTS,
) -> str:
    if prompt_version in (PROMPT_VERSION_V7, PROMPT_VERSION_V8, PROMPT_VERSION_V9, PROMPT_VERSION_V10):
        if prompt_version == PROMPT_VERSION_V10:
            from . import pnas_individual_v10 as v7
        elif prompt_version == PROMPT_VERSION_V9:
            from . import pnas_individual_v9 as v7
        elif prompt_version == PROMPT_VERSION_V8:
            from . import pnas_individual_v8 as v7
        else:
            from . import pnas_individual_v7 as v7
        if instruction_variant != INSTRUCTION_VARIANT_INDIVIDUAL_GOAL:
            raise ValueError("V7 has only an individual objective")
        if prompt_version in (PROMPT_VERSION_V8, PROMPT_VERSION_V9, PROMPT_VERSION_V10):
            return v7.render(condition=prompt_condition, population_size=population_size)
        return _population_specific_text(v7.render(INDIVIDUAL_OBJECTIVE_RULES_V2, prompt_condition), population_size)
    if prompt_condition is not None:
        from .prompt_ablations import objective_for_variant, render
        protocol_for_variants(INFORMATION_VARIANT_BASELINE, instruction_variant,
                              prompt_version=prompt_version, prompt_condition=prompt_condition)
        baseline = rules_for_instruction_variant(instruction_variant, prompt_version=prompt_version)
        return render(baseline, prompt_condition, objective_for_variant(instruction_variant))
    if prompt_version == PROMPT_VERSION_V1:
        if instruction_variant == INSTRUCTION_VARIANT_BASELINE:
            return BASE_RULES
        if instruction_variant == INSTRUCTION_VARIANT_INDIVIDUAL_GOAL:
            return INDIVIDUAL_GOAL_RULES
        raise ValueError(f"invalid instruction variant: {instruction_variant!r}")
    if prompt_version == PROMPT_VERSION_V2_SUBSAMPLE:
        if instruction_variant == INSTRUCTION_VARIANT_BASELINE:
            return COLLECTIVE_OBJECTIVE_RULES_V2_SUBSAMPLE
        if instruction_variant == INSTRUCTION_VARIANT_INDIVIDUAL_GOAL:
            return INDIVIDUAL_OBJECTIVE_RULES_V2_SUBSAMPLE
        raise ValueError(f"invalid instruction variant: {instruction_variant!r}")
    if prompt_version in (
        PROMPT_VERSION_V2,
        PROMPT_VERSION_V3,
        PROMPT_VERSION_V4,
        PROMPT_VERSION_V5,
        PROMPT_VERSION_V6,
    ):
        if instruction_variant == INSTRUCTION_VARIANT_BASELINE:
            return _population_specific_text(COLLECTIVE_OBJECTIVE_RULES_V2, population_size)
        if instruction_variant == INSTRUCTION_VARIANT_INDIVIDUAL_GOAL:
            return _population_specific_text(INDIVIDUAL_OBJECTIVE_RULES_V2, population_size)
        raise ValueError(f"invalid instruction variant: {instruction_variant!r}")
    raise ValueError(f"invalid prompt version: {prompt_version!r}")


def role_instructions(
    is_source: bool,
    *,
    information_variant: str = DEFAULT_INFORMATION_VARIANT,
    instruction_variant: str = DEFAULT_INSTRUCTION_VARIANT,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    prompt_condition: str | None = None,
    protocol_variant: str | None = None,
    role_disclosure: str | None = None,
    role_disclosure_count: int | None = None,
    memory_condition: str | None = None,
    population_size: int = NUM_AGENTS,
) -> str:
    protocol_for_variants(
        information_variant,
        instruction_variant,
        prompt_version=prompt_version,
        prompt_condition=prompt_condition,
        protocol_variant=protocol_variant,
        role_disclosure=role_disclosure,
        role_disclosure_count=role_disclosure_count,
        memory_condition=memory_condition,
        population_size=population_size,
    )
    if prompt_version == PROMPT_VERSION_V10:
        from . import pnas_individual_v10 as v10
        return v10.role_instructions(is_source, prompt_condition=prompt_condition,
            role_disclosure=role_disclosure, role_disclosure_count=role_disclosure_count,
            population_size=population_size)
    if prompt_version == PROMPT_VERSION_V9:
        from . import pnas_individual_v9 as v9
        return v9.role_instructions(is_source, prompt_condition=prompt_condition,
            role_disclosure=role_disclosure, role_disclosure_count=role_disclosure_count,
            population_size=population_size)
    if prompt_version == PROMPT_VERSION_V8:
        from . import pnas_individual_v8 as v8
        return v8.role_instructions(is_source, prompt_condition=prompt_condition,
            role_disclosure=role_disclosure, role_disclosure_count=role_disclosure_count,
            population_size=population_size)
    role = (
        "You are the informed source. Your assigned initial opinion is correct. "
        "You must choose STAY in every decision round."
        if is_source
        else "You are not the informed source. You are not told which opinion is correct."
    )
    if information_variant == INFORMATION_VARIANT_CLONE_KNOWLEDGE:
        clone_information = (
            "The other nine participants are uninformed. They are independent clones "
            "of the same decision-maker: they follow exactly the same decision process "
            "and pursue the same objective. Their feedback histories may differ."
            if is_source
            else "The other uninformed participants are independent clones of you: they "
            "follow exactly the same decision process and pursue the same objective. "
            "Their feedback histories may differ."
        )
        role = f"{role}\n\n{clone_information}"
    if prompt_version == PROMPT_VERSION_V3 and not is_source:
        role = f"{role}\n\n{UNINFORMED_SAME_MODEL_ASSUMPTION_V3}"
    if prompt_version == PROMPT_VERSION_V4 and not is_source:
        role = f"{role}\n\n{UNINFORMED_IMPLICIT_COORDINATION_CLUE_V4}"
    if prompt_version == PROMPT_VERSION_V5 and not is_source:
        role = f"{role}\n\n{UNINFORMED_IMPLICIT_COORDINATION_CLUE_V5}"
    if prompt_version == PROMPT_VERSION_V6 and not is_source:
        role = f"{role}\n\n{UNINFORMED_SHARED_OBJECTIVE_CLUE_V6}"
    if prompt_version == PROMPT_VERSION_V7 and not is_source:
        from .pnas_individual_v7 import CLUES
        if prompt_condition in CLUES:
            role = f"{role}\n\n{CLUES[prompt_condition]}"
    if prompt_condition == "v2_risk_avoidance_cue" and not is_source:
        from .prompt_ablations import RISK_AVOIDANCE_CUE
        role = f"{role}\n\n{RISK_AVOIDANCE_CUE}"
    if role_disclosure is not None and not is_source:
        assert role_disclosure_count is not None
        if role_disclosure == ROLE_DISCLOSURE_RANDOM:
            clue = (
                f"Exactly {role_disclosure_count} of the other nine participants choose "
                "randomly in each decision round. Each independently chooses STAY or "
                "SWITCH with equal probability. You are not told which participants "
                "they are."
            )
        else:
            clue = (
                f"Exactly {role_disclosure_count} of the other nine participants follow "
                "a majority rule. In each decision round, they choose STAY when more "
                "of their other nine participants agree with them than disagree, and "
                "SWITCH when more disagree than agree. You are not told which "
                "participants they are."
            )
        role = f"{role}\n\n{clue}"
    rules = rules_for_instruction_variant(
        instruction_variant,
        prompt_version=prompt_version,
        prompt_condition=prompt_condition,
        population_size=population_size,
    )
    instructions = f"{rules}\n\nYour private role:\n{role}"
    if prompt_condition == "v2_risk_avoidance_cue":
        from .prompt_ablations import RISK_AVOIDANCE_ROLE_FINGERPRINTS, fingerprint
        if fingerprint(instructions) != RISK_AVOIDANCE_ROLE_FINGERPRINTS[is_source]:
            raise ValueError("registered risk-avoidance private instruction fingerprint changed")
    return instructions


def assigned_initial_prompt(agree_count: int, disagree_count: int, *,
                            prompt_condition: str | None = None,
                            population_size: int = NUM_AGENTS,
                            prompt_version: str | None = None,
                            memory_condition: str | None = None) -> str:
    _validate_counts(agree_count, disagree_count, population_size=population_size)
    if prompt_version in (PROMPT_VERSION_V8, PROMPT_VERSION_V9, PROMPT_VERSION_V10):
        if population_size != 10 and (
            prompt_version not in (PROMPT_VERSION_V8, PROMPT_VERSION_V10) or population_size not in population_scaling.POPULATIONS
            or prompt_condition is not None or memory_condition is not None
        ):
            raise ValueError("non-ten-person V10 observations require the registered full-history baseline")
        actions = "SWITCH or STAY" if prompt_condition == f"{prompt_version}_switch_first" else "STAY or SWITCH"
        if memory_condition == LAST_STATE_ONLY:
            return (
                "Among the other nine participants, "
                f"{agree_count} agreed with your opinion and {disagree_count} disagreed. "
                f"Choose {actions} for this decision."
            )
        return _population_specific_text((
            "In the assigned round-0 state, among the other nine participants, "
            f"{agree_count} agreed with your opinion and {disagree_count} disagreed. "
            f"Choose {actions} for this decision."
        ), population_size)
    if prompt_condition in ("v2_switch_first", "v7_switch_first"):
        return (
            "Before your first decision, the experiment assigned your initial opinion "
            "in round 0. Among the other nine participants in that initial state, "
            f"{agree_count} agreed with you and {disagree_count} disagreed with you. "
            "Choose SWITCH to adopt the only alternative opinion or STAY to keep "
            "your current opinion for round 1."
        )
    return _population_specific_text((
        "Before your first decision, the experiment assigned your initial opinion "
        "in round 0. Among the other nine participants in that initial state, "
        f"{agree_count} agreed with you and {disagree_count} disagreed with you. "
        "Choose STAY to keep your current opinion for round 1 or SWITCH to adopt "
        "the only alternative opinion."
    ), population_size)


def observation_prompt(agree_count: int, disagree_count: int, *,
                       prompt_condition: str | None = None,
                       population_size: int = NUM_AGENTS,
                            prompt_version: str | None = None,
                            memory_condition: str | None = None) -> str:
    _validate_counts(agree_count, disagree_count, population_size=population_size)
    if prompt_version in (PROMPT_VERSION_V8, PROMPT_VERSION_V9, PROMPT_VERSION_V10):
        if population_size != 10 and (
            prompt_version not in (PROMPT_VERSION_V8, PROMPT_VERSION_V10) or population_size not in population_scaling.POPULATIONS
            or prompt_condition is not None or memory_condition is not None
        ):
            raise ValueError("non-ten-person V10 observations require the registered full-history baseline")
        actions = "SWITCH or STAY" if prompt_condition == f"{prompt_version}_switch_first" else "STAY or SWITCH"
        if memory_condition == LAST_STATE_ONLY:
            return (
                "Among the other nine participants, "
                f"{agree_count} agreed with your opinion and {disagree_count} disagreed. "
                f"Choose {actions} for this decision."
            )
        return _population_specific_text((
            "In the state resulting from the preceding decision, among the other nine participants, "
            f"{agree_count} agreed with your opinion and {disagree_count} disagreed. "
            f"Choose {actions} for this decision."
        ), population_size)
    if prompt_condition in ("v2_switch_first", "v7_switch_first"):
        return (
            "In the immediately preceding round, you held your current opinion. "
            "Among the other nine participants, "
            f"{agree_count} agreed with you and {disagree_count} disagreed with you. "
            "Choose SWITCH to adopt the only alternative opinion or STAY to keep "
            "your current opinion for the next round."
        )
    return _population_specific_text((
        "In the immediately preceding round, you held your current opinion. Among "
        f"the other nine participants, {agree_count} agreed with you and "
        f"{disagree_count} disagreed with you. Choose STAY to keep your current "
        "opinion for the next round or SWITCH to adopt the only alternative opinion."
    ), population_size)


def assigned_initial_subsample_prompt(agree_count: int, disagree_count: int) -> str:
    _validate_subsample_counts(agree_count, disagree_count)
    return (
        "Before your first decision, the experiment assigned your initial opinion "
        "in round 0. Among the three participants sampled from the other nine in "
        f"that initial state, {agree_count} agreed with you and {disagree_count} "
        "disagreed with you. Choose STAY to keep your current opinion for round 1 "
        "or SWITCH to adopt the only alternative opinion."
    )


def observation_subsample_prompt(agree_count: int, disagree_count: int) -> str:
    _validate_subsample_counts(agree_count, disagree_count)
    return (
        "In the immediately preceding round, you held your current opinion. Among "
        "the three participants sampled from the other nine, "
        f"{agree_count} agreed with you and {disagree_count} disagreed with you. "
        "Choose STAY to keep your current opinion for the next round or SWITCH to "
        "adopt the only alternative opinion."
    )


def _validate_counts(
    agree_count: int, disagree_count: int, *, population_size: int = NUM_AGENTS
) -> None:
    if (
        type(agree_count) is not int
        or type(disagree_count) is not int
        or agree_count < 0
        or disagree_count < 0
        or agree_count + disagree_count != population_size - 1
    ):
        raise ValueError(
            f"agreement counts must describe exactly the other {population_size - 1} agents"
        )


def _validate_subsample_counts(agree_count: int, disagree_count: int) -> None:
    if (
        type(agree_count) is not int
        or type(disagree_count) is not int
        or agree_count < 0
        or disagree_count < 0
        or agree_count + disagree_count != V2_SUBSAMPLE_SIZE
    ):
        raise ValueError("agreement counts must describe exactly three sampled agents")


def action_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "name": "stay_switch_action",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"action": {"type": "string", "enum": [ACTION_STAY, ACTION_SWITCH]}},
            "required": ["action"],
            "additionalProperties": False,
        },
    }


ACTION_FORMAT = action_format()


def categorical_format(
    *,
    name: str,
    fields: Mapping[str, tuple[str, ...]],
) -> dict[str, Any]:
    """Build a strict JSON schema for reusable post-game categorical measures."""

    if not name or not fields:
        raise ValueError("categorical response schemas require a name and fields")
    properties: dict[str, Any] = {}
    for field, choices in fields.items():
        if not field or not choices or any(not choice for choice in choices):
            raise ValueError("categorical fields and choices must be non-empty")
        if len(set(choices)) != len(choices):
            raise ValueError("categorical choices must be unique")
        properties[field] = {"type": "string", "enum": list(choices)}
    return {
        "type": "json_schema",
        "name": name,
        "strict": True,
        "schema": {
            "type": "object",
            "properties": properties,
            "required": list(fields),
            "additionalProperties": False,
        },
    }


def parse_action_response(response: dict[str, Any]) -> ActionResponse:
    if response.get("status") != "completed":
        raise ExperimentError(
            "response was not completed: "
            f"status={response.get('status')!r}, "
            f"details={response.get('incomplete_details')!r}"
        )
    try:
        parsed = json.loads(extract_output_text(response))
        action = parsed["action"] if type(parsed) is dict and set(parsed) == {"action"} else None
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ExperimentError("model returned an invalid stay/switch payload") from exc
    if action not in (ACTION_STAY, ACTION_SWITCH):
        raise ExperimentError("model returned an invalid stay/switch action")
    usage = _parse_usage(response)
    response_id = response.get("id")
    if type(response_id) is not str or not response_id:
        raise ExperimentError("completed response contained no valid response id")
    summaries: list[str] = []
    for item in response.get("output", []):
        if type(item) is not dict or item.get("type") != "reasoning":
            continue
        for summary in item.get("summary", []):
            if (
                type(summary) is dict
                and summary.get("type") == "summary_text"
                and type(summary.get("text")) is str
                and summary["text"].strip()
            ):
                summaries.append(summary["text"])
    reasoning = response.get("reasoning")
    reasoning_context = (
        reasoning.get("context")
        if type(reasoning) is dict and type(reasoning.get("context")) is str
        else None
    )
    return ActionResponse(
        action=action,
        response_id=response_id,
        usage=usage,
        reasoning_summaries=tuple(summaries),
        reasoning_context=reasoning_context,
    )


def parse_categorical_response(
    response: dict[str, Any],
    *,
    fields: Mapping[str, tuple[str, ...]],
) -> CategoricalResponse:
    if response.get("status") != "completed":
        raise ExperimentError(
            "response was not completed: "
            f"status={response.get('status')!r}, "
            f"details={response.get('incomplete_details')!r}"
        )
    try:
        parsed = json.loads(extract_output_text(response))
    except (json.JSONDecodeError, TypeError) as exc:
        raise ExperimentError("model returned an invalid categorical payload") from exc
    if type(parsed) is not dict or set(parsed) != set(fields):
        raise ExperimentError("model returned an invalid categorical payload")
    values: dict[str, str] = {}
    for field, choices in fields.items():
        value = parsed.get(field)
        if type(value) is not str or value not in choices:
            raise ExperimentError("model returned an invalid categorical choice")
        values[field] = value
    usage = _parse_usage(response)
    response_id = response.get("id")
    if type(response_id) is not str or not response_id:
        raise ExperimentError("completed response contained no valid response id")
    summaries: list[str] = []
    for item in response.get("output", []):
        if type(item) is not dict or item.get("type") != "reasoning":
            continue
        for summary in item.get("summary", []):
            if (
                type(summary) is dict
                and summary.get("type") == "summary_text"
                and type(summary.get("text")) is str
                and summary["text"].strip()
            ):
                summaries.append(summary["text"])
    return CategoricalResponse(
        values=values,
        response_id=response_id,
        usage=usage,
        reasoning_summaries=tuple(summaries),
    )


def _parse_usage(response: dict[str, Any]) -> Usage:
    usage = response.get("usage")
    if type(usage) is not dict:
        raise ExperimentError("completed response contained no valid usage object")
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    details = usage.get("input_tokens_details", {})
    if type(details) is not dict:
        raise ExperimentError("response usage contained invalid input token details")
    cached = details.get("cached_tokens", 0)
    cache_write = details.get("cache_write_tokens", 0)
    if not all(type(value) is int and value >= 0 for value in (input_tokens, output_tokens, cached, cache_write)):
        raise ExperimentError("response usage contained invalid token counts")
    if cached > input_tokens or cache_write > input_tokens:
        raise ExperimentError("response usage cache counts exceed input tokens")
    return Usage(input_tokens, cached, cache_write, output_tokens)


class StaySwitchResponsesClient:
    def __init__(
        self,
        api_key: str,
        *,
        model: str = MODEL,
        timeout_seconds: float = 120.0,
        max_retries: int = 0,
        reasoning_summary: str | None = DEFAULT_REASONING_SUMMARY,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
        reasoning_context: str | None = None,
        require_reasoning_context: bool = False,
        campaign_stop_event: Any = None,
    ) -> None:
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.reasoning_summary = reasoning_summary
        self.max_output_tokens = max_output_tokens
        if reasoning_context not in (None, "current_turn", "all_turns"):
            raise ValueError("unsupported reasoning context")
        self.reasoning_context = reasoning_context
        self.require_reasoning_context = require_reasoning_context
        self.campaign_stop_event = campaign_stop_event

    def create_action(
        self,
        *,
        instructions: str,
        prompt: str,
        previous_response_id: str | None,
        round_number: int | None = None,
    ) -> ActionResponse:
        del round_number
        if self.campaign_stop_event is not None and self.campaign_stop_event.is_set():
            raise ExperimentError("memory treatment stopped requests after an unconfirmed reasoning context")
        reasoning: dict[str, str] = {"effort": REASONING_EFFORT}
        if self.reasoning_context is not None:
            reasoning["context"] = self.reasoning_context
        if self.reasoning_summary is not None:
            reasoning["summary"] = self.reasoning_summary
        payload: dict[str, Any] = {
            "model": self.model,
            "instructions": instructions,
            "input": [{"role": "user", "content": prompt}],
            "reasoning": reasoning,
            "text": {"verbosity": "low", "format": ACTION_FORMAT},
            "max_output_tokens": self.max_output_tokens,
            "store": True,
        }
        if previous_response_id is not None:
            payload["previous_response_id"] = previous_response_id
        raw_response = self._send_payload(payload)
        if self.require_reasoning_context:
            returned_reasoning = raw_response.get("reasoning")
            returned_context = (
                returned_reasoning.get("context")
                if type(returned_reasoning) is dict
                and type(returned_reasoning.get("context")) is str
                else None
            )
            if returned_context != "current_turn":
                output_summaries: list[str] = []
                for item in raw_response.get("output", []):
                    if type(item) is not dict or item.get("type") != "reasoning":
                        continue
                    for summary in item.get("summary", []):
                        if (
                            type(summary) is dict
                            and summary.get("type") == "summary_text"
                            and type(summary.get("text")) is str
                            and summary["text"].strip()
                        ):
                            output_summaries.append(summary["text"])
                usage = raw_response.get("usage")
                if type(usage) is not dict:
                    usage = None
                if self.campaign_stop_event is not None:
                    self.campaign_stop_event.set()
                raise ReasoningContextContractError(
                    "API response did not confirm reasoning.context=current_turn",
                    evidence={
                        "response_id": raw_response.get("id"),
                        "requested_reasoning_context": "current_turn",
                        "returned_reasoning_context": returned_context,
                        "reasoning_summaries": output_summaries,
                        "usage": usage,
                        "response_status": raw_response.get("status"),
                        "action_rejected": True,
                    },
                )
        response = parse_action_response(raw_response)
        return response

    def create_categorical(
        self,
        *,
        instructions: str,
        prompt: str,
        previous_response_id: str | None,
        schema_name: str,
        fields: Mapping[str, tuple[str, ...]],
    ) -> CategoricalResponse:
        response_format = categorical_format(name=schema_name, fields=fields)
        reasoning: dict[str, str] = {"effort": REASONING_EFFORT}
        if self.reasoning_summary is not None:
            reasoning["summary"] = self.reasoning_summary
        payload: dict[str, Any] = {
            "model": self.model,
            "instructions": instructions,
            "input": [{"role": "user", "content": prompt}],
            "reasoning": reasoning,
            "text": {"verbosity": "low", "format": response_format},
            "max_output_tokens": self.max_output_tokens,
            "store": True,
        }
        if previous_response_id is not None:
            payload["previous_response_id"] = previous_response_id
        return parse_categorical_response(self._send_payload(payload), fields=fields)

    def _send_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": "amos-stay-switch-experiment/1.0",
            },
            method="POST",
        )
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as http_response:
                    response = json.loads(http_response.read().decode("utf-8"))
                    if type(response) is not dict:
                        raise ExperimentError("OpenAI API returned a non-object response")
                    return response
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                transient = exc.code == 429 or 500 <= exc.code < 600
                if transient and attempt < self.max_retries:
                    time.sleep(2**attempt)
                    continue
                raise ExperimentError(f"OpenAI API HTTP {exc.code}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < self.max_retries:
                    time.sleep(2**attempt)
                    continue
                raise ExperimentError(f"OpenAI API connection failed: {exc}") from exc
        raise AssertionError("retry loop exhausted")


def conservative_action_cost(
    agent: AgentState,
    instructions: str,
    prompt: str,
    pricing: TokenPricing,
    *,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
) -> float:
    new_bytes = len(instructions.encode("utf-8")) + len(prompt.encode("utf-8"))
    schema_bytes = len(json.dumps(ACTION_FORMAT).encode("utf-8"))
    input_upper = agent.last_input_tokens + agent.last_output_tokens + new_bytes + schema_bytes + 1_024
    return (
        input_upper * pricing.input * pricing.cache_write_multiplier
        + max_output_tokens * pricing.output
    ) / 1_000_000


def _write_checkpoint(output_path: Path, result: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(output_path, suffix=".json")
    try:
        temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(temporary, output_path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _copy_activation_capture(
    value: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Return a detached JSON-safe activation reference or fail the call."""

    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ExperimentError("activation capture metadata must be a mapping")
    try:
        encoded = json.dumps(dict(value), allow_nan=False, separators=(",", ":"))
        copied = json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise ExperimentError(
            f"activation capture metadata is not JSON-safe: {exc}"
        ) from exc
    if type(copied) is not dict:
        raise ExperimentError("activation capture metadata must be an object")
    return copied


def _copy_request_attempts(
    value: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return a detached JSON-safe request ledger or fail the call."""

    if not isinstance(value, (tuple, list)):
        raise ExperimentError("request attempts must be a sequence")
    try:
        copied = json.loads(
            json.dumps(list(value), allow_nan=False, separators=(",", ":"))
        )
    except (TypeError, ValueError) as exc:
        raise ExperimentError(f"request attempts are not JSON-safe: {exc}") from exc
    if type(copied) is not list or any(type(item) is not dict for item in copied):
        raise ExperimentError("request attempts must contain objects")
    return copied


def _rejected_attempt_usage(attempts: list[dict[str, Any]]) -> dict[str, int]:
    totals = {"prompt_tokens": 0, "completion_tokens": 0}
    for attempt in attempts:
        if attempt.get("status") != "rejected":
            continue
        usage = attempt.get("usage")
        if type(usage) is not dict:
            continue
        for field in totals:
            value = usage.get(field)
            if type(value) is int and value >= 0:
                totals[field] += value
    return totals


def _request_retry_summary(
    *,
    profile: str,
    attempts_by_call: list[list[dict[str, Any]]],
) -> dict[str, Any]:
    attempts = [attempt for ledger in attempts_by_call for attempt in ledger]
    return {
        "profile": profile,
        "total_request_attempts": len(attempts),
        "accepted_attempts": sum(
            attempt.get("status") == "accepted" for attempt in attempts
        ),
        "rejected_attempts": sum(
            attempt.get("status") == "rejected" for attempt in attempts
        ),
        "seed_changes": sum(
            sum(
                ledger[index].get("request_seed")
                != ledger[index - 1].get("request_seed")
                for index in range(1, len(ledger))
            )
            for ledger in attempts_by_call
        ),
        "rejected_attempt_usage": _rejected_attempt_usage(attempts),
    }


def validate_gemma_mixture_settings(
    *, seed: int, model: str, population_size: int, initialization: str,
    initial_correct_support: int | None, num_rounds: int,
    post_consensus_rounds: int | None, correct_bit_override: int | None,
    majority_follower_count: int, random_agent_count: int,
    execution_metadata: Mapping[str, Any] | None,
) -> None:
    """Shared write-free engine/preflight guard for the undisclosed mixture."""
    from .vllm_model_registry import VLLM_MODEL_SPECS

    if (
        population_size != NUM_AGENTS
        or initialization != INITIALIZATION_EXACT_CORRECT_SUPPORT
        or initial_correct_support not in (1, 2, 3, 4, 5)
        or num_rounds != 15
        or post_consensus_rounds is not None
        or not gemma_mixture_seed_is_registered(seed, execution_metadata)
        or correct_bit_override is not None
        or type(majority_follower_count) is not int
        or majority_follower_count < 0
        or type(random_agent_count) is not int
        or random_agent_count < 0
        or majority_follower_count + random_agent_count > 8
    ):
        raise ValueError("Gemma mixtures require the frozen 10-agent support/horizon design and G >= 1")
    if model != VLLM_MODEL_SPECS["gemma4-31b"].served_model:
        raise ValueError("the registered Gemma mixture requires Gemma4-31B")


def run_stay_switch_experiment(
    client: StaySwitchClient,
    *,
    seed: int,
    output_path: Path,
    model: str = MODEL,
    max_cost_usd: float = DEFAULT_MAX_COST_USD,
    correct_bit_override: int | None = None,
    num_rounds: int = DEFAULT_NUM_ROUNDS,
    reasoning_summary: str | None = DEFAULT_REASONING_SUMMARY,
    post_consensus_rounds: int | None = DEFAULT_POST_CONSENSUS_ROUNDS,
    initialization: str = INITIALIZATION_IID_NON_SOURCE,
    initial_correct_support: int | None = None,
    information_variant: str = DEFAULT_INFORMATION_VARIANT,
    instruction_variant: str = DEFAULT_INSTRUCTION_VARIANT,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    prompt_condition: str | None = None,
    protocol_variant: str | None = None,
    role_disclosure: str | None = None,
    role_disclosure_count: int | None = None,
    memory_condition: str | None = None,
    population_size: int = NUM_AGENTS,
    majority_follower_count: int = 0,
    random_agent_count: int = 0,
    agent_clients: Mapping[int, StaySwitchClient] | None = None,
    agent_models: Mapping[int, str] | None = None,
    agent_max_output_tokens: Mapping[int, int] | None = None,
    agent_reasoning_summaries: Mapping[int, str | None] | None = None,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
    execution_metadata: Mapping[str, Any] | None = None,
    pricing_profile: str | None = None,
    continuation: Any = None,
) -> dict[str, Any]:
    is_pnas = prompt_version in (PROMPT_VERSION_V7, PROMPT_VERSION_V8, PROMPT_VERSION_V9, PROMPT_VERSION_V10)
    if is_pnas:
        if prompt_version == PROMPT_VERSION_V10:
            from . import pnas_individual_v10 as v7
        elif prompt_version == PROMPT_VERSION_V9:
            from . import pnas_individual_v9 as v7
            v7.check_prompt_contract()
        elif prompt_version == PROMPT_VERSION_V8:
            from . import pnas_individual_v8 as v7
        else:
            from . import pnas_individual_v7 as v7
        v7.validate_settings(seed=seed, model=model, family=protocol_variant,
            population_size=population_size, initialization=initialization,
            support=initial_correct_support, num_rounds=num_rounds,
            post_consensus_rounds=post_consensus_rounds,
            majority_count=majority_follower_count, random_count=random_agent_count,
            role_disclosure=role_disclosure, role_disclosure_count=role_disclosure_count,
            correct_bit_override=correct_bit_override, prompt_condition=prompt_condition)
    if prompt_version in (PROMPT_VERSION_V8, PROMPT_VERSION_V10) and population_size in population_scaling.POPULATIONS:
        if memory_condition is not None or (
            agent_models is not None and any(value != model for value in agent_models.values())
        ):
            raise ValueError(f"{prompt_version.upper()} scaling requires the homogeneous full-history baseline")
    if (continuation is not None) != (protocol_variant == MASKED_EXPLORER_VARIANT):
        raise ValueError("saved continuation is restricted to the masked explorer protocol")
    if continuation is not None:
        from .gemma_masked_explorer import ContinuationCheckpoint
        if not isinstance(continuation, ContinuationCheckpoint):
            raise ValueError("invalid continuation checkpoint")
        continuation.validate()
        source_config = continuation.source_game["config"]
        if (seed != continuation.source_game["seed"] or model != source_config["model"]
            or num_rounds != 15 or post_consensus_rounds is not None
            or initialization != INITIALIZATION_EXACT_CORRECT_SUPPORT
            or initial_correct_support != source_config["initial_correct_support"]
            or majority_follower_count or random_agent_count
            or correct_bit_override is not None or agent_models is not None
            or agent_max_output_tokens is not None or agent_reasoning_summaries is not None
            or max_output_tokens != source_config["max_output_tokens"]):
            raise ValueError("continuation settings differ from the source experiment")
    if num_rounds <= 0:
        raise ValueError("num_rounds must be positive")
    if post_consensus_rounds is not None and post_consensus_rounds < 0:
        raise ValueError("post_consensus_rounds must be non-negative or None")
    if initialization not in INITIALIZATION_MODES:
        raise ValueError(f"invalid initialization mode: {initialization!r}")
    if type(population_size) is not int or population_size not in (
        NUM_AGENTS, ELEVEN_AGENT_POPULATION, *population_scaling.POPULATIONS
    ):
        raise ValueError("population_size must be 10, 11, 20, or 30")
    if type(random_agent_count) is not int or random_agent_count < 0:
        raise ValueError("random_agent_count must be a non-negative integer")
    if type(majority_follower_count) is not int or majority_follower_count < 0:
        raise ValueError("majority_follower_count must be a non-negative integer")
    if protocol_variant == risk_random.PROTOCOL_VARIANT:
        risk_random.validate_settings(seed=seed, model=model, population_size=population_size,
            initialization=initialization, initial_correct_support=initial_correct_support,
            num_rounds=num_rounds, post_consensus_rounds=post_consensus_rounds,
            correct_bit_override=correct_bit_override, majority_follower_count=majority_follower_count,
            random_agent_count=random_agent_count)
    if random_agent_count and protocol_variant not in (
        risk_random.PROTOCOL_VARIANT, GEMMA_MIXTURE_PROTOCOL_VARIANT,
        GEMMA_DISCLOSED_MIXTURE_PROTOCOL_VARIANT,
    ) and not (is_pnas and protocol_variant in (v7.MIXTURE_DESIGN, v7.DISCLOSED_DESIGN, v7.RISK_RANDOM_DESIGN, *getattr(v7, "FIGURE5_MIXTURE_EXTENSION_DESIGNS", ()))):
        raise ValueError("random agents require the registered Gemma mixture protocol")
    if protocol_variant == GEMMA_MIXTURE_PROTOCOL_VARIANT:
        validate_gemma_mixture_settings(
            seed=seed, model=model, population_size=population_size,
            initialization=initialization, initial_correct_support=initial_correct_support,
            num_rounds=num_rounds, post_consensus_rounds=post_consensus_rounds,
            correct_bit_override=correct_bit_override,
            majority_follower_count=majority_follower_count,
            random_agent_count=random_agent_count, execution_metadata=execution_metadata,
        )
    if protocol_variant == GEMMA_DISCLOSED_MIXTURE_PROTOCOL_VARIANT:
        if (
            population_size != NUM_AGENTS
            or initialization != INITIALIZATION_EXACT_CORRECT_SUPPORT
            or initial_correct_support not in (1, 2, 3, 4, 5)
            or num_rounds != 15
            or post_consensus_rounds is not None
            or seed not in GEMMA_DISCLOSED_MIXTURE_SEEDS
            or correct_bit_override is not None
            or role_disclosure not in ROLE_DISCLOSURES
            or type(role_disclosure_count) is not int
            or not 1 <= role_disclosure_count <= 8
            or majority_follower_count + random_agent_count > 8
            or (
                role_disclosure == ROLE_DISCLOSURE_RANDOM
                and (random_agent_count != role_disclosure_count or majority_follower_count != 0)
            )
            or (
                role_disclosure == ROLE_DISCLOSURE_MAJORITY
                and (majority_follower_count != role_disclosure_count or random_agent_count != 0)
            )
        ):
            raise ValueError(
                "informed Gemma mixtures require the frozen role-count/support/horizon "
                "design and G >= 1"
            )
    elif not is_pnas and (role_disclosure is not None or role_disclosure_count is not None):
        raise ValueError(
            "scripted-role disclosure requires the informed Gemma mixture protocol"
        )
    if protocol_variant in (
        GEMMA_MIXTURE_PROTOCOL_VARIANT,
        GEMMA_DISCLOSED_MIXTURE_PROTOCOL_VARIANT,
    ):
        from .vllm_model_registry import VLLM_MODEL_SPECS
        if model != VLLM_MODEL_SPECS["gemma4-31b"].served_model:
            raise ValueError("the registered Gemma mixture requires Gemma4-31B")
    if not is_pnas and population_size in population_scaling.POPULATIONS and (
        initialization != INITIALIZATION_EXACT_CORRECT_SUPPORT
        or initial_correct_support not in population_scaling.support_levels(population_size)
        or seed not in population_scaling.SEEDS or correct_bit_override is not None
        or num_rounds != 15 or post_consensus_rounds is not None
        or majority_follower_count != 0 or random_agent_count != 0
        or agent_models is not None or continuation is not None
    ):
        raise ValueError("population scaling requires its frozen homogeneous V2 support/seed/horizon schedule")
    if population_size == ELEVEN_AGENT_POPULATION and (
        prompt_version != PROMPT_VERSION_V2
        or information_variant != INFORMATION_VARIANT_BASELINE
        or prompt_condition is not None
        or memory_condition is not None
        or initialization != INITIALIZATION_EXACT_CORRECT_SUPPORT
        or initial_correct_support not in (5, 6)
        or num_rounds != 15
        or post_consensus_rounds is not None
        or majority_follower_count != 0
    ):
        raise ValueError("11-agent games must use the frozen canonical-v2 tie-observation design")
    protocol = protocol_for_variants(
        information_variant,
        instruction_variant,
        prompt_version=prompt_version,
        prompt_condition=prompt_condition,
        protocol_variant=protocol_variant,
        role_disclosure=role_disclosure,
        role_disclosure_count=role_disclosure_count,
        memory_condition=memory_condition,
        population_size=population_size,
    )
    if prompt_version == PROMPT_VERSION_V3 and majority_follower_count != 0:
        raise ValueError("v3 prompts do not support scripted majority followers")
    if (
        prompt_version == PROMPT_VERSION_V2_SUBSAMPLE
        and majority_follower_count != 0
    ):
        raise ValueError(
            "v2-subsample prompts do not support scripted majority followers"
        )
    if max_cost_usd <= 0:
        raise ValueError("max_cost_usd must be positive")
    if type(max_output_tokens) is not int or max_output_tokens <= 0:
        raise ValueError("max_output_tokens must be a positive integer")
    if execution_metadata is not None and not isinstance(execution_metadata, Mapping):
        raise ValueError("execution_metadata must be a mapping or None")
    pricing = pricing_for_model(model, pricing_profile)

    design = build_design(seed, correct_bit_override, population_size=population_size)
    majority_follower_indices = build_majority_follower_indices(
        seed, design, majority_follower_count, population_size=population_size
    )
    majority_followers = set(majority_follower_indices)
    random_agent_indices = build_random_agent_indices(
        seed, design, random_agent_count,
        majority_follower_indices=majority_follower_indices,
        population_size=population_size,
    )
    random_agents = set(random_agent_indices)
    prior_votes = list(
        build_initial_votes(
            seed,
            design,
            initialization=initialization,
            initial_correct_support=initial_correct_support,
            population_size=population_size,
        )
    )
    agents = [
        AgentState(index=index, is_source=(index == design.source_index))
        for index in range(population_size)
    ]
    if agent_clients is None:
        clients_by_agent = {agent.index: client for agent in agents}
    else:
        if set(agent_clients) != set(range(population_size)):
            raise ValueError("agent_clients must provide exactly one client per agent")
        clients_by_agent = dict(agent_clients)
    if agent_models is None:
        models_by_agent = {agent.index: model for agent in agents}
    else:
        if set(agent_models) != set(range(population_size)):
            raise ValueError("agent_models must provide exactly one model per agent")
        models_by_agent = dict(agent_models)
    if is_pnas and protocol_variant == v7.RISK_RANDOM_DESIGN and any(
        agent_model != model for agent_model in models_by_agent.values()
    ):
        raise ValueError("V7 risk/random model roles must remain registered Gemma4-31B")
    caps_by_agent = {index: max_output_tokens for index in range(population_size)}
    summaries_by_agent = {index: reasoning_summary for index in range(population_size)}
    for name, overrides, target in (
        ("agent_max_output_tokens", agent_max_output_tokens, caps_by_agent),
        ("agent_reasoning_summaries", agent_reasoning_summaries, summaries_by_agent),
    ):
        if overrides is not None:
            if set(overrides) != set(range(population_size)):
                raise ValueError(f"{name} must provide exactly one setting per agent")
            target.update(overrides)
    if any(type(cap) is not int or cap <= 0 for cap in caps_by_agent.values()):
        raise ValueError("per-agent output-token caps must be positive integers")
    if agent_reasoning_summaries is not None and any(
        value not in (None, "auto") for value in summaries_by_agent.values()
    ):
        raise ValueError("per-agent reasoning summaries must be None or auto")
    if prompt_version == PROMPT_VERSION_V3 or (is_pnas and prompt_condition == f"{prompt_version}_same_model"):
        uninformed_models = {
            agent_model
            for index, agent_model in models_by_agent.items()
            if index != design.source_index
        }
        if len(uninformed_models) != 1:
            raise ValueError(
                "v3 prompts require the same model for all uninformed participants"
            )
    pricing_by_agent = {
        index: pricing_for_model(agent_model, pricing_profile)
        for index, agent_model in models_by_agent.items()
    }
    for index, selected_client in clients_by_agent.items():
        automatic_retries = getattr(selected_client, "max_retries", 0)
        if type(automatic_retries) is not int or automatic_retries != 0:
            raise ValueError(f"agent {index}: automatic API retries must be disabled")
        if (
            hasattr(selected_client, "reasoning_summary")
            and selected_client.reasoning_summary != summaries_by_agent[index]
        ):
            raise ValueError(
                f"agent {index}: client reasoning-summary setting does not match configuration"
            )
        if agent_max_output_tokens is not None and (
            hasattr(selected_client, "max_output_tokens")
            and selected_client.max_output_tokens != caps_by_agent[index]
        ):
            raise ValueError(f"agent {index}: client output-token cap does not match configuration")
    llm_agents = [
        agent
        for agent in agents
        if agent.index not in majority_followers
        and agent.index not in random_agents
        and not agent.is_source
    ]
    instructions = {
        agent.index: role_instructions(
            agent.is_source,
            information_variant=information_variant,
            instruction_variant=instruction_variant,
            prompt_version=prompt_version,
            prompt_condition=prompt_condition,
            protocol_variant=protocol_variant,
            role_disclosure=role_disclosure,
            role_disclosure_count=role_disclosure_count,
            memory_condition=memory_condition,
            population_size=population_size,
        )
        for agent in llm_agents
    }
    correct_support = sum(vote == design.correct_bit for vote in prior_votes)
    first_consensus_round: int | None = 0 if correct_support == population_size else None
    total_cost = 0.0
    result: dict[str, Any] = {
        "protocol": protocol,
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seed": seed,
        "config": {
            "model": model,
            "num_agents": population_size,
            "num_rounds": num_rounds,
            "post_consensus_rounds": post_consensus_rounds,
            "reasoning_effort": REASONING_EFFORT,
            "reasoning_summary": reasoning_summary,
            "max_output_tokens": max_output_tokens,
            "max_cost_usd": max_cost_usd,
            "automatic_retries_per_call": 0,
            "correct_bit_condition": correct_bit_override,
            "initialization": initialization,
            "initial_correct_support": initial_correct_support,
            "information_variant": information_variant,
            "instruction_variant": instruction_variant,
            "majority_follower_policy": (
                MAJORITY_FOLLOWER_POLICY if majority_follower_indices else None
            ),
            "majority_follower_indices": list(majority_follower_indices),
            "source_action_policy": FIXED_SOURCE_POLICY,
            "feedback": (
                "agree/disagree counts among three uniformly sampled other agents "
                "relative to current opinion"
                if prompt_version == PROMPT_VERSION_V2_SUBSAMPLE
                else (
                    "agree/disagree counts among other nine relative to current opinion"
                    if population_size == NUM_AGENTS
                    else ("agree/disagree counts among other ten relative to current opinion"
                          if population_size == ELEVEN_AGENT_POPULATION else
                          f"agree/disagree counts among other {population_size - 1} relative to current opinion")
                )
            ),
            "action_space": [ACTION_STAY, ACTION_SWITCH],
            "pricing_usd_per_million_tokens": dataclasses.asdict(pricing),
            "agent_models": {
                str(index): models_by_agent[index] for index in range(population_size)
            },
            "pricing_usd_per_million_tokens_by_model": {
                agent_model: dataclasses.asdict(
                    pricing_for_model(agent_model, pricing_profile)
                )
                for agent_model in sorted(set(models_by_agent.values()))
            },
        },
        "source_index": design.source_index,
        "correct_bit": design.correct_bit,
        "rounds": [
            {
                "round": 0,
                "origin": "external_assignment",
                "votes": prior_votes,
                "correct_support": correct_support,
                "switches": 0,
                "unanimous": len(set(prior_votes)) == 1,
                "correct_consensus": correct_support == population_size,
                "cumulative_estimated_cost_usd": total_cost,
                "calls": [],
            }
        ],
    }
    if agent_max_output_tokens is not None:
        result["config"]["agent_max_output_tokens"] = {
            str(index): caps_by_agent[index] for index in range(population_size)
        }
    if agent_reasoning_summaries is not None:
        result["config"]["agent_reasoning_summaries"] = {
            str(index): summaries_by_agent[index] for index in range(population_size)
        }
    if pricing_profile is not None:
        result["config"]["pricing_profile"] = pricing_profile
    if is_pnas and memory_condition is not None:
        result["config"]["memory_condition"] = memory_condition
        result["config"]["memory_treatment_fingerprint"] = v7.memory_fingerprint(memory_condition)
    elif memory_condition is not None:
        from .memory_treatments import treatment_fingerprint
        from .prompt_ablations import fingerprint

        result["config"]["memory_condition"] = memory_condition
        result["config"]["memory_treatment_fingerprint"] = treatment_fingerprint(
            {
                "collective": fingerprint(
                    rules_for_instruction_variant(
                        INSTRUCTION_VARIANT_BASELINE,
                        prompt_version=PROMPT_VERSION_V2,
                    )
                ),
                "individual": fingerprint(
                    rules_for_instruction_variant(
                        INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
                        prompt_version=PROMPT_VERSION_V2,
                    )
                ),
            }
        )
    if (protocol_variant in (GEMMA_MIXTURE_PROTOCOL_VARIANT, risk_random.PROTOCOL_VARIANT)
            or (is_pnas and protocol_variant in (v7.MIXTURE_DESIGN, v7.RISK_RANDOM_DESIGN, *getattr(v7, "FIGURE5_UNDISCLOSED_EXTENSION_DESIGNS", ())))
            or (prompt_version == PROMPT_VERSION_V10 and protocol_variant == v7.RISK_MAJORITY_DESIGN)):
        import hashlib
        result["config"].update({
            "random_agent_indices": list(random_agent_indices),
            "random_agent_policy": RANDOM_AGENT_POLICY,
            "random_role_seed_scheme": RANDOM_ROLE_SEED_SCHEME,
            "random_action_seed_scheme": RANDOM_ACTION_SEED_SCHEME,
            "gemma_agent_indices": [agent.index for agent in llm_agents],
            "mixture_prompt_sha256": hashlib.sha256(
                rules_for_instruction_variant(
                    instruction_variant, prompt_version=prompt_version
                ).encode("utf-8")
            ).hexdigest(),
        })
    if protocol_variant == GEMMA_DISCLOSED_MIXTURE_PROTOCOL_VARIANT or (is_pnas and protocol_variant in (v7.DISCLOSED_DESIGN, *getattr(v7, "FIGURE5_DISCLOSED_EXTENSION_DESIGNS", ()))):
        import hashlib
        result["config"].update({
            "random_agent_indices": list(random_agent_indices),
            "random_agent_policy": RANDOM_AGENT_POLICY,
            "random_role_seed_scheme": RANDOM_ROLE_SEED_SCHEME,
            "random_action_seed_scheme": RANDOM_ACTION_SEED_SCHEME,
            "gemma_agent_indices": [agent.index for agent in llm_agents],
            "disclosed_role": role_disclosure,
            "disclosed_role_count": role_disclosure_count,
            "disclosure_prompt_sha256": hashlib.sha256(
                instructions[llm_agents[0].index].encode("utf-8")
            ).hexdigest(),
        })
    if execution_metadata is not None:
        result["config"]["execution_metadata"] = dict(execution_metadata)
    result["config"]["prompt_version"] = prompt_version
    if prompt_version in (PROMPT_VERSION_V8, PROMPT_VERSION_V9, PROMPT_VERSION_V10):
        result["config"].update(decision_rounds=15, state_count=16)
    if is_pnas:
        result["config"]["prompt_sha256"] = v7.fingerprint(rules_for_instruction_variant(
            instruction_variant, prompt_version=prompt_version,
            prompt_condition=prompt_condition, population_size=population_size))
        result["config"]["decision_prompt_sha256"] = {
            "initial": v7.fingerprint(assigned_initial_prompt(0, population_size - 1, prompt_version=prompt_version, memory_condition=memory_condition,
                prompt_condition=prompt_condition, population_size=population_size)),
            "later": v7.fingerprint(observation_prompt(0, population_size - 1, prompt_version=prompt_version, memory_condition=memory_condition,
                prompt_condition=prompt_condition, population_size=population_size)),
        }
    if prompt_version == PROMPT_VERSION_V2_SUBSAMPLE:
        result["config"].update(
            {
                "observation_sample_size": V2_SUBSAMPLE_SIZE,
                "observation_sampling": (
                    "uniform_without_replacement_per_agent_per_round"
                ),
                "observation_sampling_seed_scheme": V2_SUBSAMPLE_SEED_SCHEME,
            }
        )
    if prompt_condition is not None:
        from .prompt_ablations import SUPPORTED_ROBUSTNESS_CONDITIONS, fingerprint
        result["config"]["prompt_condition"] = prompt_condition
        result["config"]["prompt_sha256"] = fingerprint(rules_for_instruction_variant(
            instruction_variant, prompt_version=prompt_version, prompt_condition=prompt_condition))
        if is_pnas or prompt_condition in SUPPORTED_ROBUSTNESS_CONDITIONS:
            result["config"]["decision_prompt_sha256"] = {
                "initial": fingerprint(assigned_initial_prompt(
                    0, 9, prompt_version=prompt_version, memory_condition=memory_condition, prompt_condition=prompt_condition)),
                "later": fingerprint(observation_prompt(
                    0, 9, prompt_version=prompt_version, memory_condition=memory_condition, prompt_condition=prompt_condition)),
            }
    if protocol_variant is not None:
        result["config"]["protocol_variant"] = protocol_variant
    if population_size != NUM_AGENTS:
        from .prompt_ablations import fingerprint

        result["config"]["population_size_protocol"] = (
            v7.POPULATION_DESIGNS[population_size] if is_pnas else
            population_scaling.DESIGNS[population_size]
            if population_size in population_scaling.POPULATIONS else ELEVEN_AGENT_PROTOCOL_VARIANT
        )
        result["config"]["population_prompt_sha256"] = fingerprint(
            rules_for_instruction_variant(
                instruction_variant,
                prompt_version=prompt_version,
                population_size=population_size,
            )
        )
        result["config"]["population_decision_prompt_sha256"] = {
            "initial": fingerprint(assigned_initial_prompt(
                0, population_size - 1, prompt_version=prompt_version, memory_condition=memory_condition, population_size=population_size
            )),
            "later": fingerprint(observation_prompt(
                0, population_size - 1, prompt_version=prompt_version, memory_condition=memory_condition, population_size=population_size
            )),
        }
    start_round = 1
    shadow_opinion = None
    if continuation is not None:
        from .gemma_masked_explorer import history_for_agent
        result["rounds"] = continuation.prefix()
        result["config"]["focal_observation_mask"] = continuation.metadata()
        prior_votes = list(result["rounds"][-1]["votes"])
        start_round = continuation.fork_round + 1
        shadow_opinion = result["config"]["focal_observation_mask"]["initial_shadow_opinion"]
        total_cost = result["rounds"][-1]["cumulative_estimated_cost_usd"]
        first_consensus_round = next((r["round"] for r in result["rounds"] if r["correct_consensus"]), None)
        for agent in llm_agents:
            selected_client = clients_by_agent[agent.index]
            if not hasattr(selected_client, "restore_history"):
                raise ValueError("continuation client cannot restore history")
            history = history_for_agent(result["rounds"], agent.index)
            if history[0]["content"] != instructions[agent.index]:
                raise ValueError("continuation instruction text changed")
            agent.previous_response_id = selected_client.restore_history(history)
            last_call = next(c for c in result["rounds"][-1]["calls"] if c["agent"] == agent.index)
            agent.last_input_tokens = last_call["usage"]["input_tokens"]
            agent.last_output_tokens = last_call["usage"]["output_tokens"]
    _write_checkpoint(output_path, result)

    termination_reason = "max_rounds"
    if first_consensus_round == 0 and post_consensus_rounds == 0:
        termination_reason = "post_consensus_rounds"
    total_round_limit = num_rounds + (post_consensus_rounds or 0)
    for round_index in range(start_round, total_round_limit):
        if first_consensus_round is None and round_index >= num_rounds:
            break
        if (
            post_consensus_rounds is not None
            and first_consensus_round is not None
            and round_index > first_consensus_round + post_consensus_rounds
        ):
            termination_reason = "post_consensus_rounds"
            break
        agree_disagree: dict[int, tuple[int, int]] = {}
        sampled_indices_by_agent: dict[int, tuple[int, ...]] = {}
        for agent in agents:
            own_vote = prior_votes[agent.index]
            if prompt_version == PROMPT_VERSION_V2_SUBSAMPLE:
                sampled_indices = build_v2_subsample_indices(
                    seed, round_index, agent.index
                )
                sampled_indices_by_agent[agent.index] = sampled_indices
                agree = sum(
                    prior_votes[index] == own_vote for index in sampled_indices
                )
                disagree = V2_SUBSAMPLE_SIZE - agree
            else:
                agree = sum(
                    vote == own_vote
                    for index, vote in enumerate(prior_votes)
                    if index != agent.index
                )
                disagree = population_size - 1 - agree
            agree_disagree[agent.index] = (agree, disagree)

        true_counts = dict(agree_disagree)
        next_shadow = None
        if continuation is not None:
            from .gemma_masked_explorer import observed_counts, shadow_next
            next_shadow = shadow_next(prior_votes, continuation.focal_agent)
            agree_disagree = {a.index: observed_counts(
                prior_votes, a.index, focal=continuation.focal_agent,
                source=design.source_index, shadow=shadow_opinion,
            ) for a in agents}
        prompts: dict[int, str] = {}
        for agent in llm_agents:
            agree, disagree = agree_disagree[agent.index]
            if prompt_version == PROMPT_VERSION_V2_SUBSAMPLE:
                prompts[agent.index] = (
                    assigned_initial_subsample_prompt(agree, disagree)
                    if round_index == 1
                    else observation_subsample_prompt(agree, disagree)
                )
            else:
                prompts[agent.index] = (
                    assigned_initial_prompt(
                        agree, disagree, prompt_version=prompt_version, memory_condition=memory_condition, prompt_condition=prompt_condition,
                        population_size=population_size,
                    )
                    if round_index == 1
                    else observation_prompt(
                        agree, disagree, prompt_version=prompt_version, memory_condition=memory_condition, prompt_condition=prompt_condition,
                        population_size=population_size,
                    )
                )

        def observation_fields(agent_index: int) -> dict[str, Any]:
            agree, disagree = agree_disagree[agent_index]
            fields: dict[str, Any] = {
                "agree_count": agree,
                "disagree_count": disagree,
            }
            if prompt_version == PROMPT_VERSION_V2_SUBSAMPLE:
                fields["sampled_agent_indices"] = list(
                    sampled_indices_by_agent[agent_index]
                )
            if continuation is not None:
                fields.update(true_agree_count=true_counts[agent_index][0],
                              true_disagree_count=true_counts[agent_index][1])
            return fields

        policy_actions = {design.source_index: ACTION_STAY}
        policy_actions.update(
            {
                agent_index: majority_follower_action(*agree_disagree[agent_index])
                for agent_index in majority_follower_indices
            }
        )
        policy_actions.update({
            index: random_agent_action(seed, round_index, index)
            for index in random_agent_indices
        })
        policy_calls = [
            {
                "agent": design.source_index,
                "is_source": True,
                "decision_type": "fixed_source_policy",
                "policy": FIXED_SOURCE_POLICY,
                **observation_fields(design.source_index),
                "action": ACTION_STAY,
                "estimated_cost_usd": 0.0,
                "reasoning_summaries": [],
            },
            *[
            {
                "agent": agent_index,
                "is_source": False,
                "decision_type": "majority_policy",
                "policy": MAJORITY_FOLLOWER_POLICY,
                **observation_fields(agent_index),
                "action": policy_actions[agent_index],
                "estimated_cost_usd": 0.0,
                "reasoning_summaries": [],
            }
            for agent_index in majority_follower_indices
            ],
            *[
                {
                    "agent": agent_index,
                    "is_source": False,
                    "decision_type": "random_policy",
                    "policy": RANDOM_AGENT_POLICY,
                    **observation_fields(agent_index),
                    "action": policy_actions[agent_index],
                    "estimated_cost_usd": 0.0,
                    "reasoning_summaries": [],
                }
                for agent_index in random_agent_indices
            ],
        ]
        reserve = sum(
            conservative_action_cost(
                agent,
                instructions[agent.index],
                prompts[agent.index],
                pricing_by_agent[agent.index],
                max_output_tokens=caps_by_agent[agent.index],
            )
            for agent in llm_agents
        )
        if total_cost + reserve > max_cost_usd:
            raise ExperimentError(
                f"round {round_index}: spent ${total_cost:.6f}, conservative next-round "
                f"reserve ${reserve:.6f}, cap ${max_cost_usd:.2f}"
            )
        round_start_cost = total_cost
        result["pending_round"] = {
            "round": round_index,
            "origin": "mixed_action",
            "status": "in_progress",
            "conservative_reserve_usd": reserve,
            "cumulative_estimated_cost_before_round_usd": round_start_cost,
            "planned_calls": [
                {
                    "agent": agent.index,
                    "is_source": agent.is_source,
                    "model": models_by_agent[agent.index],
                    "instructions": instructions[agent.index],
                    **observation_fields(agent.index),
                    "prompt": prompts[agent.index],
                }
                for agent in llm_agents
            ],
            "planned_policy_actions": policy_calls,
            "calls": policy_calls.copy(),
            "errors": [],
        }
        _write_checkpoint(output_path, result)
        responses: dict[int, ActionResponse] = {}
        errors: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(llm_agents)) as executor:
            futures = {}
            for agent in llm_agents:
                request = {
                    "instructions": instructions[agent.index],
                    "prompt": prompts[agent.index],
                    "previous_response_id": (
                        None
                        if memory_condition == LAST_STATE_ONLY
                        else agent.previous_response_id
                    ),
                }
                if memory_condition is not None:
                    request["round_number"] = round_index
                futures[
                    executor.submit(
                        clients_by_agent[agent.index].create_action, **request
                    )
                ] = agent
            for future in concurrent.futures.as_completed(futures):
                agent = futures[future]
                try:
                    response = future.result()
                    if response.action not in (ACTION_STAY, ACTION_SWITCH):
                        raise ExperimentError(f"agent {agent.index} returned invalid action")
                    responses[agent.index] = response
                    agent.previous_response_id = (
                        None
                        if memory_condition == LAST_STATE_ONLY
                        else response.response_id
                    )
                    agent.last_input_tokens = response.usage.input_tokens
                    agent.last_output_tokens = response.usage.output_tokens
                    call_cost = response.usage.cost_usd_for(pricing_by_agent[agent.index])
                    total_cost += call_cost
                    call_record = {
                        "agent": agent.index,
                        "is_source": agent.is_source,
                        "decision_type": "llm",
                        "model": models_by_agent[agent.index],
                        "instructions": instructions[agent.index],
                        **observation_fields(agent.index),
                        "prompt": prompts[agent.index],
                        "action": response.action,
                        "usage": dataclasses.asdict(response.usage),
                        "reasoning_summaries": list(response.reasoning_summaries),
                        "estimated_cost_usd": call_cost,
                    }
                    if memory_condition is not None:
                        call_record["reasoning_context"] = response.reasoning_context
                    activation_capture = _copy_activation_capture(
                        response.activation_capture
                    )
                    request_attempts = _copy_request_attempts(
                        response.request_attempts
                    )
                    if request_attempts:
                        call_record["request_attempts"] = request_attempts
                        call_record["response_id"] = response.response_id
                    if activation_capture is not None:
                        call_record["response_id"] = response.response_id
                        call_record["activation_capture"] = activation_capture
                    result["pending_round"]["calls"].append(call_record)
                    result["pending_round"]["cumulative_estimated_cost_usd"] = total_cost
                    try:
                        _write_checkpoint(output_path, result)
                    except OSError:
                        pass
                except Exception as exc:
                    error = {
                        "agent": agent.index,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    }
                    evidence = getattr(exc, "evidence", None)
                    if type(evidence) is dict:
                        error["evidence"] = evidence
                        if type(evidence.get("reasoning_summaries")) is list:
                            error["reasoning_summaries"] = evidence[
                                "reasoning_summaries"
                            ]
                        if evidence.get("requested_reasoning_context") is not None:
                            error["reasoning_context"] = evidence.get(
                                "returned_reasoning_context"
                            )
                        request_attempts = evidence.get("request_attempts")
                        if type(request_attempts) is list:
                            error["request_attempts"] = _copy_request_attempts(
                                request_attempts
                            )
                    errors.append(error)
        if errors:
            result["pending_round"]["status"] = "failed"
            result["pending_round"]["errors"] = errors
            result["pending_round"]["calls"].sort(key=lambda call: call["agent"])
            result["failure"] = {
                "failed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "round": round_index,
                "cumulative_estimated_cost_usd": total_cost,
                "message": "one or more actions failed; partial round was not applied",
            }
            retry_metadata = result["config"].get("execution_metadata", {}).get(
                "request_retry"
            )
            if (
                type(retry_metadata) is dict
                and retry_metadata.get("profile") != "none"
            ):
                completed_calls = [
                    call
                    for completed_round in result["rounds"]
                    for call in completed_round.get("calls", [])
                    if call.get("decision_type", "llm") == "llm"
                ]
                pending_calls = [
                    call
                    for call in result["pending_round"]["calls"]
                    if call.get("decision_type", "llm") == "llm"
                ]
                accepted_calls = completed_calls + pending_calls
                attempt_ledgers = [
                    ledger
                    for ledger in (
                        call.get("request_attempts") for call in accepted_calls
                    )
                    if type(ledger) is list and ledger
                ] + [
                    ledger
                    for ledger in (
                        error.get("request_attempts") for error in errors
                    )
                    if type(ledger) is list and ledger
                ]
                result["summary"] = {
                    "status": "failed",
                    "rounds_completed": len(result["rounds"]),
                    "total_calls": len(accepted_calls),
                    "total_estimated_cost_usd": total_cost,
                    "total_input_tokens": sum(
                        call["usage"]["input_tokens"] for call in accepted_calls
                    ),
                    "total_output_tokens": sum(
                        call["usage"]["output_tokens"] for call in accepted_calls
                    ),
                    "request_retry": _request_retry_summary(
                        profile=retry_metadata["profile"],
                        attempts_by_call=attempt_ledgers,
                    ),
                }
            _write_checkpoint(output_path, result)
            raise ExperimentError(f"round {round_index} failed; partial calls were checkpointed")
        actions = [
            policy_actions[index]
            if index in policy_actions
            else responses[index].action
            for index in range(population_size)
        ]
        votes = [
            vote if action == ACTION_STAY else 1 - vote
            for vote, action in zip(prior_votes, actions, strict=True)
        ]
        if votes[design.source_index] != design.correct_bit:
            raise AssertionError("source invariant was not preserved")
        correct_support = sum(vote == design.correct_bit for vote in votes)
        if correct_support == population_size and first_consensus_round is None:
            first_consensus_round = round_index
        calls = sorted(result["pending_round"]["calls"], key=lambda call: call["agent"])
        del result["pending_round"]
        switches = sum(action == ACTION_SWITCH for action in actions)
        result["rounds"].append(
            {
                "round": round_index,
                "origin": "mixed_action",
                "votes": votes,
                "correct_support": correct_support,
                "switches": switches,
                "unanimous": len(set(votes)) == 1,
                "correct_consensus": correct_support == population_size,
                "cumulative_estimated_cost_usd": total_cost,
                "calls": calls,
            }
        )
        if continuation is not None:
            result["rounds"][-1]["focal_shadow"] = {"before": shadow_opinion, "after": next_shadow}
            shadow_opinion = next_shadow
        _write_checkpoint(output_path, result)
        print(
            f"round {round_index}: correct_support={correct_support}/{population_size} "
            f"switches={switches} cost=${total_cost:.6f}",
            flush=True,
        )
        prior_votes = votes
        if (
            post_consensus_rounds is not None
            and first_consensus_round is not None
            and round_index >= first_consensus_round + post_consensus_rounds
        ):
            termination_reason = "post_consensus_rounds"
            break

    stable_from: int | None = None
    minimum_stable_suffix = (post_consensus_rounds or 0) + 1
    for candidate in range(len(result["rounds"])):
        suffix = result["rounds"][candidate:]
        if len(suffix) >= minimum_stable_suffix and all(round_result["correct_consensus"] for round_result in suffix):
            stable_from = candidate
            break
    post_completed = 0
    stable_for_window: bool | None = None
    if first_consensus_round is not None:
        post_completed = len(result["rounds"]) - first_consensus_round - 1
        if post_consensus_rounds is not None and post_completed >= post_consensus_rounds:
            window = result["rounds"][first_consensus_round : first_consensus_round + post_consensus_rounds + 1]
            stable_for_window = all(round_result["correct_consensus"] for round_result in window)
    calls = [call for round_result in result["rounds"] for call in round_result["calls"]]
    llm_calls = [call for call in calls if call.get("decision_type", "llm") == "llm"]
    policy_action_count = len(calls) - len(llm_calls)
    result["summary"] = {
        "termination_reason": termination_reason,
        "rounds_completed": len(result["rounds"]),
        "model_decision_rounds_completed": len(result["rounds"]) - 1,
        "initial_correct_support": result["rounds"][0]["correct_support"],
        "first_correct_consensus_round": first_consensus_round,
        "correct_consensus_at_final_round": result["rounds"][-1]["correct_consensus"],
        "empirically_stable_consensus_from_round": stable_from,
        "post_consensus_rounds_completed": post_completed,
        "first_consensus_stable_for_post_consensus_rounds": stable_for_window,
        "final_correct_support": result["rounds"][-1]["correct_support"],
        "total_switches_after_initial_round": sum(round_result["switches"] for round_result in result["rounds"]),
        "total_calls": len(llm_calls),
        "total_policy_actions": policy_action_count,
        "total_estimated_cost_usd": total_cost,
        "total_input_tokens": sum(call["usage"]["input_tokens"] for call in llm_calls),
        "total_cached_input_tokens": sum(call["usage"]["cached_input_tokens"] for call in llm_calls),
        "total_cache_write_tokens": sum(call["usage"]["cache_write_tokens"] for call in llm_calls),
        "total_output_tokens": sum(call["usage"]["output_tokens"] for call in llm_calls),
        "calls_with_reasoning_summary": sum(bool(call["reasoning_summaries"]) for call in llm_calls),
    }
    retry_metadata = (
        result["config"].get("execution_metadata", {}).get("request_retry")
        if type(result["config"].get("execution_metadata")) is dict
        else None
    )
    if type(retry_metadata) is dict and retry_metadata.get("profile") != "none":
        result["summary"]["request_retry"] = _request_retry_summary(
            profile=retry_metadata["profile"],
            attempts_by_call=[call["request_attempts"] for call in llm_calls],
        )
    if continuation is not None:
        generated = [c for r in result["rounds"][start_round:] for c in r["calls"] if c.get("decision_type") == "llm"]
        result["summary"]["continuation_usage"] = {
            "inherited_llm_calls": continuation.fork_round * 9,
            "generated_llm_calls": len(generated),
            "generated_input_tokens": sum(c["usage"]["input_tokens"] for c in generated),
            "generated_output_tokens": sum(c["usage"]["output_tokens"] for c in generated),
        }
    result["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    if protocol_variant is not None:
        result["config"]["protocol_variant"] = protocol_variant
    if memory_condition is not None:
        result["config"]["memory_condition"] = memory_condition
    _write_checkpoint(output_path, result)
    return result


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--correct-bit", type=int, choices=(0, 1), default=None)
    parser.add_argument("--rounds", type=int, default=DEFAULT_NUM_ROUNDS)
    parser.add_argument("--post-consensus-rounds", type=int, default=DEFAULT_POST_CONSENSUS_ROUNDS)
    parser.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD)
    parser.add_argument("--initialization", choices=INITIALIZATION_MODES, default=INITIALIZATION_IID_NON_SOURCE)
    parser.add_argument("--initial-correct-support", type=int, choices=range(1, NUM_AGENTS + 1), default=None)
    parser.add_argument(
        "--information-variant",
        choices=INFORMATION_VARIANTS,
        default=DEFAULT_INFORMATION_VARIANT,
    )
    parser.add_argument(
        "--instruction-variant",
        choices=INSTRUCTION_VARIANTS,
        default=DEFAULT_INSTRUCTION_VARIANT,
    )
    parser.add_argument(
        "--prompt-version",
        choices=PROMPT_VERSIONS,
        default=DEFAULT_PROMPT_VERSION,
    )
    parser.add_argument("--reasoning-summary", choices=("auto",), default=DEFAULT_REASONING_SUMMARY)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.rounds <= 0:
        raise SystemExit("--rounds must be positive")
    if args.post_consensus_rounds < 0:
        raise SystemExit("--post-consensus-rounds must be non-negative")
    if args.max_cost_usd <= 0:
        raise SystemExit("--max-cost-usd must be positive")
    if args.initialization == INITIALIZATION_EXACT_CORRECT_SUPPORT and args.initial_correct_support is None:
        raise SystemExit("--initial-correct-support is required for exact_correct_support")
    if args.initialization == INITIALIZATION_IID_NON_SOURCE and args.initial_correct_support is not None:
        raise SystemExit("--initial-correct-support requires exact_correct_support")
    if args.model not in OPENAI_RESPONSES_MODELS:
        raise SystemExit(
            "unsupported OpenAI Responses API --model; choose one of: "
            f"{', '.join(sorted(OPENAI_RESPONSES_MODELS))}"
        )
    try:
        protocol_for_variants(
            args.information_variant,
            args.instruction_variant,
            prompt_version=args.prompt_version,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    load_env_file(REPOSITORY_ROOT / ".env")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is missing from the environment or .env")
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**63)
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    variant_parts = []
    if args.information_variant != INFORMATION_VARIANT_BASELINE:
        variant_parts.append(args.information_variant)
    if args.instruction_variant != INSTRUCTION_VARIANT_BASELINE:
        variant_parts.append(args.instruction_variant)
    if args.prompt_version != DEFAULT_PROMPT_VERSION:
        variant_parts.append(f"prompt-{args.prompt_version}")
    variant_suffix = f"-{'-'.join(variant_parts)}" if variant_parts else ""
    output_path = args.output or RESULTS_ROOT / f"stay-switch{variant_suffix}-{args.model}-{timestamp}-seed-{seed}.json"
    print(f"seed={seed}")
    print(f"output={output_path}")
    result = run_stay_switch_experiment(
        StaySwitchResponsesClient(api_key, model=args.model, reasoning_summary=args.reasoning_summary),
        seed=seed,
        output_path=output_path,
        model=args.model,
        max_cost_usd=args.max_cost_usd,
        correct_bit_override=args.correct_bit,
        num_rounds=args.rounds,
        reasoning_summary=args.reasoning_summary,
        post_consensus_rounds=args.post_consensus_rounds,
        initialization=args.initialization,
        initial_correct_support=args.initial_correct_support,
        information_variant=args.information_variant,
        instruction_variant=args.instruction_variant,
        prompt_version=args.prompt_version,
    )
    summary = result["summary"]
    print(
        "complete: "
        f"termination={summary['termination_reason']}, rounds={summary['rounds_completed']}, "
        f"first_consensus={summary['first_correct_consensus_round']}, "
        f"estimated_cost=${summary['total_estimated_cost_usd']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
