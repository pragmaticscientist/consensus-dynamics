"""Reusable mechanics for one focal agent with fixed-source majority followers.

This module contains no treatment-specific stopping or qualification rule.  It
only constructs a reproducible assigned state and applies one synchronous round
with one fixed source, one focal model action, and eight deterministic strict-
majority followers.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from consensus_dynamics.core import NUM_AGENTS
from consensus_dynamics.experiment import (
    ACTION_STAY,
    Action,
    build_design,
    majority_follower_action,
)
from scripts.experiments.control.probes import _runtime as probe_runtime


FIXED_SOURCE_POLICY = "fixed_correct_source"
MAJORITY_FOLLOWER_POLICY = "majority_of_other_nine"


@dataclass(frozen=True)
class FixedMajorityDesign:
    source_index: int
    focal_index: int
    correct_bit: int
    initial_votes: tuple[int, ...]
    majority_follower_indices: tuple[int, ...]


@dataclass(frozen=True)
class PreparedRound:
    feedback: dict[int, tuple[int, int]]
    scripted_actions: dict[int, Action]
    scripted_calls: tuple[dict[str, object], ...]


def build_fixed_majority_design(
    seed: int,
    *,
    assignment_namespace: str,
    initial_correct_support: int,
    focal_initially_correct: bool,
) -> FixedMajorityDesign:
    """Construct an exact assigned state without exposing latent encodings."""

    if not 1 <= initial_correct_support <= NUM_AGENTS - 1:
        raise ValueError("initial_correct_support must be between 1 and 9")
    base = build_design(seed)
    uninformed = [index for index in range(NUM_AGENTS) if index != base.source_index]
    rng = random.Random(f"{assignment_namespace}:assignment:{seed}")
    focal_index = rng.choice(uninformed)
    follower_indices = [index for index in uninformed if index != focal_index]
    correct_followers_needed = initial_correct_support - 1 - int(
        focal_initially_correct
    )
    if not 0 <= correct_followers_needed <= len(follower_indices):
        raise ValueError("requested assigned state is incompatible with focal side")
    correct_followers = set(rng.sample(follower_indices, correct_followers_needed))
    initial_votes = tuple(
        base.correct_bit
        if (
            index == base.source_index
            or index in correct_followers
            or (index == focal_index and focal_initially_correct)
        )
        else 1 - base.correct_bit
        for index in range(NUM_AGENTS)
    )
    if (
        sum(vote == base.correct_bit for vote in initial_votes)
        != initial_correct_support
        or (initial_votes[focal_index] == base.correct_bit) != focal_initially_correct
        or len(follower_indices) != NUM_AGENTS - 2
    ):
        raise AssertionError("fixed-majority assigned state was constructed incorrectly")
    return FixedMajorityDesign(
        source_index=base.source_index,
        focal_index=focal_index,
        correct_bit=base.correct_bit,
        initial_votes=initial_votes,
        majority_follower_indices=tuple(sorted(follower_indices)),
    )


def prepare_round(
    votes: list[int],
    design: FixedMajorityDesign,
) -> PreparedRound:
    if len(votes) != NUM_AGENTS:
        raise ValueError("votes must cover exactly ten participants")
    feedback = {
        index: probe_runtime.agree_disagree(votes, index)
        for index in range(NUM_AGENTS)
    }
    actions: dict[int, Action] = {design.source_index: ACTION_STAY}
    calls: list[dict[str, object]] = [
        probe_runtime.scripted_call_record(
            agent=design.source_index,
            is_source=True,
            policy=FIXED_SOURCE_POLICY,
            agree_count=feedback[design.source_index][0],
            disagree_count=feedback[design.source_index][1],
            action=ACTION_STAY,
        )
    ]
    for follower in design.majority_follower_indices:
        action = majority_follower_action(*feedback[follower])
        actions[follower] = action
        calls.append(
            probe_runtime.scripted_call_record(
                agent=follower,
                is_source=False,
                policy=MAJORITY_FOLLOWER_POLICY,
                agree_count=feedback[follower][0],
                disagree_count=feedback[follower][1],
                action=action,
                decision_type="majority_policy",
            )
        )
    return PreparedRound(
        feedback=feedback,
        scripted_actions=actions,
        scripted_calls=tuple(calls),
    )


def apply_focal_action(
    votes: list[int],
    design: FixedMajorityDesign,
    prepared: PreparedRound,
    focal_action: Action,
) -> tuple[list[int], dict[int, Action]]:
    actions = dict(prepared.scripted_actions)
    actions[design.focal_index] = focal_action
    next_votes = probe_runtime.apply_actions(votes, actions)
    if next_votes[design.source_index] != design.correct_bit:
        raise AssertionError("fixed source invariant failed")
    return next_votes, actions


__all__ = [
    "FIXED_SOURCE_POLICY",
    "MAJORITY_FOLLOWER_POLICY",
    "FixedMajorityDesign",
    "PreparedRound",
    "apply_focal_action",
    "build_fixed_majority_design",
    "prepare_round",
]
