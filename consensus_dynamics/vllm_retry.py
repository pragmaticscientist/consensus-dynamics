"""Explicit, provenance-visible retry policy for local vLLM requests."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Collection


REQUEST_RETRY_PROFILE_NONE = "none"
REQUEST_RETRY_PROFILE_FAILURE_AWARE_6 = "failure-aware-6-attempt-policy-1"
DEFAULT_REQUEST_RETRY_PROFILE = REQUEST_RETRY_PROFILE_FAILURE_AWARE_6
REQUEST_RETRY_PROFILES = (
    REQUEST_RETRY_PROFILE_NONE,
    REQUEST_RETRY_PROFILE_FAILURE_AWARE_6,
)
REQUEST_RETRY_CAMPAIGN_MARKER = "retry-fa6-policy1"

FAILURE_CLASS_TECHNICAL = "technical"
FAILURE_CLASS_UNUSABLE_GENERATION = "unusable_generation"


@dataclass(frozen=True)
class RequestRetryPolicy:
    profile: str
    max_attempts: int
    technical_backoff_seconds: tuple[int, ...]


def request_retry_policy(profile: str) -> RequestRetryPolicy:
    if profile == REQUEST_RETRY_PROFILE_NONE:
        return RequestRetryPolicy(profile, 1, ())
    if profile == REQUEST_RETRY_PROFILE_FAILURE_AWARE_6:
        return RequestRetryPolicy(profile, 6, (1, 2, 4, 8, 16))
    raise ValueError(f"unsupported request retry profile: {profile!r}")


def derive_resample_seed(
    *,
    sampling_seed: int,
    agent_index: int,
    round_number: int,
    resample_index: int,
    used_seeds: Collection[int] = (),
) -> int:
    """Derive one stable, collision-free 63-bit retry seed."""

    if type(sampling_seed) is not int or sampling_seed < 0:
        raise ValueError("sampling_seed must be a non-negative integer")
    if type(agent_index) is not int or agent_index < 0:
        raise ValueError("agent_index must be a non-negative integer")
    if type(round_number) is not int or round_number <= 0:
        raise ValueError("round_number must be a positive integer")
    if type(resample_index) is not int or resample_index <= 0:
        raise ValueError("resample_index must be a positive integer")
    if any(type(seed) is not int or seed < 0 for seed in used_seeds):
        raise ValueError("used_seeds must contain non-negative integers")
    material = json.dumps(
        [
            REQUEST_RETRY_PROFILE_FAILURE_AWARE_6,
            sampling_seed,
            agent_index,
            round_number - 1,
            resample_index,
        ],
        separators=(",", ":"),
    ).encode("utf-8")
    candidate = int.from_bytes(hashlib.sha256(material).digest()[:8], "big") >> 1
    used = set(used_seeds)
    while candidate in used:
        candidate = (candidate + 1) % (1 << 63)
    return candidate


def request_retry_metadata(profile: str) -> dict[str, object]:
    policy = request_retry_policy(profile)
    if profile == REQUEST_RETRY_PROFILE_NONE:
        return {"profile": profile, "max_attempts": 1}
    return {
        "profile": profile,
        "max_attempts": policy.max_attempts,
        "technical_failures": {
            "seed_policy": "reuse_current_seed",
            "backoff_seconds": list(policy.technical_backoff_seconds),
        },
        "unusable_generation_failures": {
            "seed_policy": "advance_to_deterministic_derived_seed",
            "derivation": (
                "sha256(profile, experiment seed, agent index, zero-based round, "
                "resample index), first 63 bits, deterministic collision probing"
            ),
        },
        "accepted_response_policy": "first_valid_response_only",
    }
