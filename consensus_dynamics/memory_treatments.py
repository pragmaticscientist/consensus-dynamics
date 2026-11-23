"""Scientific identities for the canonical-v2 memory treatments."""

from __future__ import annotations

import hashlib
import json


NO_THINKING_HISTORY = "no_thinking_history"
LAST_STATE_ONLY = "last_state_only"
MEMORY_TREATMENTS = (NO_THINKING_HISTORY, LAST_STATE_ONLY)
MEMORY_TREATMENT_CAMPAIGN_FAMILY = "prompt_v2_memory_treatments_50_v1"
MEMORY_TREATMENT_CAMPAIGN_TAG = "v2-memory-50-h100-r1"


class MemoryTreatmentContractError(ValueError):
    """A memory condition was combined with an incompatible scientific design."""


def protocol_id(objective: str, condition: str) -> str:
    if objective not in {"collective", "individual"}:
        raise MemoryTreatmentContractError(f"unsupported objective: {objective!r}")
    if condition not in MEMORY_TREATMENTS:
        raise MemoryTreatmentContractError(f"unsupported memory condition: {condition!r}")
    return f"relative_feedback_stay_switch_{objective}_objective_v2_{condition}_v1"


def treatment_fingerprint(prompt_fingerprints: dict[str, str]) -> str:
    """Pin treatment semantics alongside the untouched canonical-v2 prompts."""
    if set(prompt_fingerprints) != {"collective", "individual"}:
        raise MemoryTreatmentContractError("both canonical-v2 prompt fingerprints are required")
    descriptor = {
        "campaign_family": MEMORY_TREATMENT_CAMPAIGN_FAMILY,
        "protocol_ids": {
            condition: {
                objective: protocol_id(objective, condition)
                for objective in ("collective", "individual")
            }
            for condition in MEMORY_TREATMENTS
        },
        "prompt_fingerprints": dict(sorted(prompt_fingerprints.items())),
        "semantics": {
            NO_THINKING_HISTORY: {
                "visible_history": "prior observations and visible stay/switch actions",
                "reasoning_history": "current_turn only",
                "api_response_linkage": "per-agent previous_response_id",
                "local_vllm_reasoning_replay": False,
            },
            LAST_STATE_ONLY: {
                "visible_history": "canonical rules, private role, current relative counts only",
                "reasoning_history": "current_turn only",
                "api_response_linkage": "none",
                "local_vllm_reasoning_replay": False,
                "round_and_sampling_seed": "tracked locally with registered per-round seed function",
            },
        },
    }
    payload = json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()
