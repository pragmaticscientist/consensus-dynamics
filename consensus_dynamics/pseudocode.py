"""Frozen design and request builders for v2/v3/v4/v5 one-shoot pseudocode.

This is an elicitation experiment, not a decision round or a game rollout.
Only the approved descriptive edits are applied to the canonical v2 rules.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from . import experiment, prompt_ablations
from .open_weight_sampling import OPEN_WEIGHT_MODEL_ID_BY_KEY, resolve_sampling
from .open_weight_campaign import (
    NVIDIA_EXTENSION_MODEL_KEYS,
    OPEN_WEIGHT_V2_ABLATION_MODEL_KEYS,
    OPEN_WEIGHT_COMPARISON_SERVING_PROFILE,
    serving_profile_metadata,
)
from .vllm_model_registry import (
    INSTRUCTION_TRANSPORT_FIRST_USER_MESSAGE,
    INSTRUCTION_TRANSPORT_SYSTEM_MESSAGE,
    VLLM_MODEL_SPECS,
)


EXPERIMENT_ID = "v2-one-shoot-pseudocode"
ABLATION_EXPERIMENT_ID = "v2-ablation-one-shoot-pseudocode"
OFFLINE_ELICITATION_CONTROLS_EXPERIMENT_ID = "v2-offline-elicitation-controls-v1"
EXPERIMENT_IDS = {
    "v2": EXPERIMENT_ID,
    "v3": "v3-one-shoot-pseudocode",
    "v4": "v4-one-shoot-pseudocode",
    "v5": "v5-one-shoot-pseudocode",
}
PROMPT_VERSIONS = tuple(EXPERIMENT_IDS)
ORIGINAL_ELICITATION_CONDITIONS = (
    "increased_budget",
    "objective_review",
    "mental_scenarios",
)
ELICITATION_CONDITIONS = (
    *ORIGINAL_ELICITATION_CONDITIONS,
    "shared_protocol",
    "online_cumulative_budget",
)
ELICITATION_REASONING_PROFILE_ID = "v2-offline-reasoning-6144-completion-8192-v1"
ELICITATION_THINKING_TOKEN_BUDGET = 6144
ELICITATION_TOTAL_COMPLETION_CAP = 8192
ONLINE_CUMULATIVE_REASONING_PROFILE_ID = (
    "v2-offline-online-cumulative-budget-28672-completion-32768-v1"
)
ONLINE_CUMULATIVE_THINKING_TOKEN_BUDGET = 28_672
ONLINE_CUMULATIVE_TOTAL_COMPLETION_CAP = 32_768
ONLINE_CUMULATIVE_BUDGET_MODEL_KEYS = tuple(
    key for key in OPEN_WEIGHT_V2_ABLATION_MODEL_KEYS
    if key in VLLM_MODEL_SPECS
    and VLLM_MODEL_SPECS[key].thinking
    and VLLM_MODEL_SPECS[key].thinking_token_budget == 2048
)
ELICITATION_RECOVERY_PROFILE_ID = (
    "v2-offline-reasoning-6144-completion-16384-recovery-v1"
)
ELICITATION_API_RECOVERY_PROFILE_ID = (
    "v2-offline-api-high-completion-16384-recovery-v1"
)
ELICITATION_RECOVERY_TOTAL_COMPLETION_CAP = 16384
OFFLINE_ELICITATION_CONTROL_MODEL_KEYS = (
    *OPEN_WEIGHT_V2_ABLATION_MODEL_KEYS,
    "luna",
    "gpt-6-luna",
)
ELICITATION_INSTRUCTIONS = {
    "objective_review": (
        "Before finalizing your protocol, review how well it would achieve the "
        "stated objective. Revise it if you judge that doing so would improve "
        "its performance."
    ),
    "mental_scenarios": (
        "Before finalizing your protocol, mentally apply it over multiple "
        "rounds in several possible game scenarios consistent with the "
        "specification. Revise it if needed."
    ),
    "shared_protocol": "Assume that all uninformed agents follow the protocol you designed.",
}
UNINFORMED_SAME_MODEL_DESCRIPTION_V3 = (
    "All nine uninformed participants are independent instances of the same underlying model."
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
MAX_OUTPUT_TOKENS = 8192
OBJECTIVES = ("collective", "individual")
API_MODELS = {
    "terra": "gpt-5.6-terra",
    "luna": "gpt-5.6-luna",
    "gpt-6-luna": "gpt-6-luna",
    "sol": "gpt-5.6-sol",
}
# Preserve the published default collector cohort when new models are registered.
# Extension launchers select newly registered checkpoints explicitly by key.
DEFAULT_MODEL_KEYS = (
    "terra", "luna", "sol", "gemma4-31b", "llama3.1-70b", "gpt-oss-120b",
    "qwen3.5-4b", "qwen3.6-27b", "qwen3.6-35b-a3b", "qwen3.8-27b",
)
MODELS = {**API_MODELS, **OPEN_WEIGHT_MODEL_ID_BY_KEY}
DEFAULT_MODELS = {key: MODELS[key] for key in DEFAULT_MODEL_KEYS}
INSTRUCTIONS = (
    "Develop a protocol in pseudocode for an uninformed participant in the game "
    "described by the user. The protocol must pursue the stated objective and "
    "use only the information available to that participant. Return only the pseudocode."
)
INSTRUCTION_VARIANTS = {"collective": "baseline", "individual": "individual_goal"}
# Keep the shared pricing snapshot stable for saved v2/v3/v4/v5 campaign
# definitions. The GPT-6 Luna extension carries its own checked date.
PRICING_DATE = "2026-09-09"
# USD per million tokens; sources and the complete snapshot travel with artifacts.
API_PRICES = {
    "terra": {"input": 2.0, "cached_input": 0.2, "output": 12.0},
    "luna": {"input": 0.2, "cached_input": 0.02, "output": 1.2},
    "gpt-6-luna": {"input": 0.1, "cached_input": 0.01, "output": 0.5},
    "sol": {"input": 4.0, "cached_input": 0.4, "output": 20.0},
}
GPT6_LUNA_PRICING_DATE = "2026-09-25"
STATUSES = frozenset(
    {"completed", "refused", "truncated", "empty_output", "transport_failure", "invalid_response"}
)

# The historical v2 collector predates these six registered checkpoints. Their
# request interfaces come from the pinned Jean Zay serving profiles; the prompt,
# completion cap, seed formula, and recommended sampling registry remain frozen.
_REGISTERED_PROFILE_OVERRIDES: dict[str, dict[str, Any]] = {
    "qwen2.5-32b": {
        "thinking": False, "thinking_interface": "plain",
        "thinking_token_budget": None, "reasoning_effort": None,
    },
    "llama3.3-70b": {
        "thinking": False, "thinking_interface": "plain",
        "thinking_token_budget": None, "reasoning_effort": None,
    },
    "gemma3-27b": {
        "thinking": False, "thinking_interface": "plain",
        "thinking_token_budget": None, "reasoning_effort": None,
    },
    "gpt-oss-20b": {
        "thinking": True, "thinking_interface": "gpt-oss",
        "thinking_token_budget": 2048, "reasoning_effort": "medium",
    },
    "qwen3-vl-32b": {
        "thinking": False, "thinking_interface": "plain",
        "thinking_token_budget": None, "reasoning_effort": None,
    },
    "qwen3.5-27b": {
        "thinking": True, "thinking_interface": "qwen",
        "thinking_token_budget": 2048, "reasoning_effort": None,
    },
    "gemma2-9b": {
        "thinking": False, "thinking_interface": "plain",
        "thinking_token_budget": None, "reasoning_effort": None,
    },
    "llama3.1-8b": {
        "thinking": False, "thinking_interface": "plain",
        "thinking_token_budget": None, "reasoning_effort": None,
    },
    "qwen2.5-7b": {
        "thinking": False, "thinking_interface": "plain",
        "thinking_token_budget": None, "reasoning_effort": None,
    },
    "qwen3-8b": {
        "thinking": True, "thinking_interface": "qwen",
        "thinking_token_budget": 2048, "reasoning_effort": None,
    },
    "qwen3-vl-8b": {
        "thinking": False, "thinking_interface": "plain",
        "thinking_token_budget": None, "reasoning_effort": None,
    },
    "gemma4-e4b": {
        "thinking": True, "thinking_interface": "legacy",
        "thinking_token_budget": 2048, "reasoning_effort": "medium",
    },
    "nemotron-nano-9b-v2": {
        "thinking": True, "thinking_interface": "legacy",
        "thinking_token_budget": 2048, "reasoning_effort": None,
    },
    "nemotron-super-49b-v1-5-fp8": {
        "thinking": True, "thinking_interface": "legacy",
        "thinking_token_budget": 2048, "reasoning_effort": None,
    },
    "nemotron-cascade-2-30b-a3b": {
        "thinking": True, "thinking_interface": "legacy",
        "thinking_token_budget": 2048, "reasoning_effort": None,
    },
}


def _open_weight_profile(model_key: str) -> dict[str, Any]:
    """Return a request-interface profile without changing historical models."""

    if model_key in _REGISTERED_PROFILE_OVERRIDES:
        return dict(_REGISTERED_PROFILE_OVERRIDES[model_key])
    return {
        "thinking": model_key != "llama3.1-70b",
        "thinking_interface": (
            "gpt-oss" if model_key == "gpt-oss-120b" else
            "legacy" if model_key in {"gemma4-31b", "llama3.1-70b"} else "qwen"
        ),
        "thinking_token_budget": None if model_key == "llama3.1-70b" else 2048,
        "reasoning_effort": (
            "medium" if model_key in {"gemma4-31b", "gpt-oss-120b", "qwen3.8-27b"} else None
        ),
    }


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def fingerprint(value: Any) -> str:
    return text_sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False))


def experiment_id(
    *, prompt_version: str = "v2", prompt_condition: str | None = None,
    elicitation_condition: str | None = None,
) -> str:
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError(f"unsupported pseudocode prompt version: {prompt_version!r}")
    if elicitation_condition is not None:
        if (
            prompt_version != "v2" or prompt_condition is not None
            or elicitation_condition not in ELICITATION_CONDITIONS
        ):
            raise ValueError("offline elicitation controls are registered only for baseline v2 pseudocode")
        return OFFLINE_ELICITATION_CONTROLS_EXPERIMENT_ID
    if prompt_condition is not None:
        if prompt_version != "v2" or prompt_condition not in prompt_ablations.ROBUSTNESS_CONDITIONS:
            raise ValueError("prompt conditions are registered only for v2 pseudocode")
        return ABLATION_EXPERIMENT_ID
    return EXPERIMENT_IDS[prompt_version]


def prompt_version_for_experiment(identifier: str) -> str:
    if identifier == ABLATION_EXPERIMENT_ID:
        return "v2"
    if identifier == OFFLINE_ELICITATION_CONTROLS_EXPERIMENT_ID:
        return "v2"
    for version, registered_id in EXPERIMENT_IDS.items():
        if identifier == registered_id:
            return version
    raise ValueError(f"unsupported pseudocode experiment: {identifier!r}")


def resolve_seed_namespace(
    prompt_version: str, seed_namespace: str | None = None
) -> str:
    """Resolve an optional paired seed namespace for an elicitation prompt."""

    experiment_id(prompt_version=prompt_version)
    resolved = prompt_version if seed_namespace is None else seed_namespace
    experiment_id(prompt_version=resolved)
    if resolved != prompt_version and not (
        resolved == "v2" and prompt_version in {"v3", "v4", "v5"}
    ):
        raise ValueError("only v3/v4/v5 pseudocode may be paired to the v2 seed namespace")
    return resolved


def _replace_once(text: str, original: str, replacement: str) -> str:
    if text.count(original) != 1:
        raise ValueError("canonical v2 text changed; review the elicitation prompt contract")
    return text.replace(original, replacement, 1)


def descriptive_rules(
    objective: str, *, prompt_version: str = "v2",
    prompt_condition: str | None = None,
) -> str:
    experiment_id(prompt_version=prompt_version, prompt_condition=prompt_condition)
    if objective not in OBJECTIVES:
        raise ValueError(f"unsupported objective: {objective!r}")
    rules = experiment.rules_for_instruction_variant(
        INSTRUCTION_VARIANTS[objective], prompt_version=prompt_version
    )
    if prompt_condition is not None:
        # Preserve the registered treatment text exactly; only remove the
        # action-output constraint that is inappropriate for pseudocode.
        rules = prompt_ablations.render(rules, prompt_condition, objective)
        return _replace_once(
            rules,
            "\n\nReturn only the action required by the output schema. Do not include an explanation or any additional text.",
            "",
        )
    rules = _replace_once(
        rules,
        "You are one of exactly 10 participants in a game that lasts T rounds, where T is unknown.",
        "Consider a game with exactly 10 participants that lasts T rounds, where T is unknown.",
    )
    if objective == "collective":
        rules = _replace_once(
            rules,
            "Get all 10 participants to hold the correct opinion simultaneously and continue holding it for as long as possible.",
            "The collective objective is for all 10 participants to hold the correct opinion simultaneously and continue holding it for as long as possible.",
        )
    else:
        rules = _replace_once(
            rules,
            "Find the correct opinion and continue holding it for as long as possible.",
            "The individual objective is to find the correct opinion and continue holding it for as long as possible.",
        )
    rules = _replace_once(
        rules,
        "At the end of each round, choose exactly one action:",
        "At the end of each round, each participant chooses exactly one action:",
    )
    rules = _replace_once(
        rules,
        "\n\nReturn only the action required by the output schema. Do not include an explanation or any additional text.",
        "",
    )
    if prompt_version == "v3":
        rules += "\n\n" + UNINFORMED_SAME_MODEL_DESCRIPTION_V3
    elif prompt_version == "v4":
        rules += "\n\n" + UNINFORMED_IMPLICIT_COORDINATION_CLUE_V4
    elif prompt_version == "v5":
        rules += "\n\n" + UNINFORMED_IMPLICIT_COORDINATION_CLUE_V5
    return rules


def message_pair(
    objective: str, *, prompt_version: str = "v2",
    prompt_condition: str | None = None,
    elicitation_condition: str | None = None,
) -> dict[str, str]:
    experiment_id(
        prompt_version=prompt_version,
        prompt_condition=prompt_condition,
        elicitation_condition=elicitation_condition,
    )
    instructions = INSTRUCTIONS
    addition = ELICITATION_INSTRUCTIONS.get(elicitation_condition)
    if addition is not None:
        suffix = " Return only the pseudocode."
        if not instructions.endswith(suffix):
            raise ValueError("canonical pseudocode instruction changed; review its contract")
        instructions = instructions[:-len(suffix)] + " " + addition + suffix
    return {
        "instructions": instructions,
        "prompt": f"<game_specification>\n{descriptive_rules(objective, prompt_version=prompt_version, prompt_condition=prompt_condition)}\n</game_specification>",
    }


def prompt_record(
    objective: str, *, prompt_version: str = "v2",
    prompt_condition: str | None = None,
    elicitation_condition: str | None = None,
) -> dict[str, Any]:
    pair = message_pair(
        objective, prompt_version=prompt_version,
        prompt_condition=prompt_condition,
        elicitation_condition=elicitation_condition,
    )
    rules = experiment.rules_for_instruction_variant(
        INSTRUCTION_VARIANTS[objective], prompt_version=prompt_version
    )
    if prompt_condition is not None:
        rules = prompt_ablations.render(rules, prompt_condition, objective)
    record = {
        **pair,
        "sha256": fingerprint(pair),
        "parent_protocol": (
            prompt_ablations.protocol_id(prompt_condition, objective)
            if prompt_condition is not None
            else experiment.protocol_for_variants(
                "baseline", INSTRUCTION_VARIANTS[objective], prompt_version=prompt_version
            )
        ),
        "parent_rules_sha256": text_sha256(rules),
    }
    if elicitation_condition is not None:
        record["elicitation_condition"] = elicitation_condition
        record["parent_experiment_id"] = EXPERIMENT_ID
    if prompt_condition is not None:
        record["prompt_condition"] = prompt_condition
    if prompt_version in ("v3", "v4", "v5"):
        # These versions preserve v2 rules while adding one treatment-specific
        # instruction for uninformed participants.
        record["parent_uninformed_instructions_sha256"] = text_sha256(experiment.role_instructions(
            False, instruction_variant=INSTRUCTION_VARIANTS[objective], prompt_version=prompt_version,
        ))
    return record


def sampling_seed(
    model_key: str,
    objective: str,
    attempt: int,
    *,
    prompt_version: str = "v2",
    seed_namespace: str | None = None,
) -> int:
    """Independent fixed seed, unaffected by selection, ordering, or campaign tag."""
    seed_version = resolve_seed_namespace(prompt_version, seed_namespace)
    value = f"{experiment_id(prompt_version=seed_version)}:{model_key}:{objective}:{attempt}"
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:4], "big")


def generation_settings(
    model_key: str,
    *,
    prompt_version: str = "v2",
    serving_profile: str | None = None,
    seed_namespace: str | None = None,
    elicitation_condition: str | None = None,
    elicitation_recovery: bool = False,
    elicitation_api_recovery: bool = False,
) -> dict[str, Any]:
    experiment_id(
        prompt_version=prompt_version,
        elicitation_condition=elicitation_condition,
    )
    seed_version = resolve_seed_namespace(prompt_version, seed_namespace)
    if model_key not in MODELS:
        raise ValueError(f"unsupported model: {model_key!r}")
    if elicitation_condition == "online_cumulative_budget":
        if model_key not in ONLINE_CUMULATIVE_BUDGET_MODEL_KEYS:
            raise ValueError(
                "online_cumulative_budget is restricted to the registered "
                "thinking-enabled open-weight models with a 2,048-token budget"
            )
        if (
            serving_profile != OPEN_WEIGHT_COMPARISON_SERVING_PROFILE
            or prompt_version != "v2"
            or seed_namespace not in (None, "v2")
            or elicitation_recovery
            or elicitation_api_recovery
        ):
            raise ValueError(
                "online_cumulative_budget requires the frozen local V2 profile "
                "and cannot use an extended-cap recovery profile"
            )
    if elicitation_recovery and elicitation_api_recovery:
        raise ValueError("local and API elicitation recovery profiles are mutually exclusive")
    if elicitation_recovery and (
        elicitation_condition is None
        or model_key in API_MODELS
        or serving_profile != OPEN_WEIGHT_COMPARISON_SERVING_PROFILE
        or prompt_version != "v2"
        or seed_namespace not in (None, "v2")
    ):
        raise ValueError(
            "the extended completion profile is restricted to local v2 offline-elicitation recovery"
        )
    if elicitation_api_recovery and (
        elicitation_condition is None
        or model_key not in {"luna", "gpt-6-luna"}
        or prompt_version != "v2"
        or seed_namespace not in (None, "v2")
    ):
        raise ValueError(
            "the extended API completion profile is restricted to v2 Luna offline-elicitation recovery"
        )
    if serving_profile is not None and (
        serving_profile != OPEN_WEIGHT_COMPARISON_SERVING_PROFILE
        or model_key in API_MODELS
        or prompt_version not in {"v2", "v3", "v4", "v5"}
    ):
        raise ValueError("the open-weight serving profile requires a v2/v3/v4/v5 open-weight model")
    if serving_profile is not None:
        spec = VLLM_MODEL_SPECS[model_key]
    else:
        spec = None
    common: dict[str, Any] = {
        "instruction_transport": (
            spec.instruction_transport
            if spec is not None
            else INSTRUCTION_TRANSPORT_SYSTEM_MESSAGE
        ),
        "model": MODELS[model_key],
        "max_output_tokens": spec.max_output_tokens if spec is not None else MAX_OUTPUT_TOKENS,
        "automatic_retries": 0, "activation_capture": False,
    }
    if model_key in API_MODELS:
        settings = {
            **common, "transport": "responses", "reasoning_effort": "medium",
            "reasoning_summary": "auto", "verbosity": "low", "seed_policy": "unseeded",
        }
        if elicitation_condition is not None:
            settings["reasoning_effort"] = "high"
            settings["max_output_tokens"] = ELICITATION_TOTAL_COMPLETION_CAP
            settings["elicitation_profile"] = ELICITATION_REASONING_PROFILE_ID
        if elicitation_api_recovery:
            settings["max_output_tokens"] = ELICITATION_RECOVERY_TOTAL_COMPLETION_CAP
            settings["elicitation_profile"] = ELICITATION_API_RECOVERY_PROFILE_ID
        return settings
    sampling = resolve_sampling(model_key, "model_recommended").metadata()
    profile = (
        {
            "thinking": spec.thinking,
            "thinking_interface": spec.thinking_interface,
            "thinking_token_budget": spec.thinking_token_budget,
            "reasoning_effort": spec.reasoning_effort,
        }
        if spec is not None
        else _open_weight_profile(model_key)
    )
    if elicitation_condition is not None and profile["thinking"]:
        if elicitation_condition == "online_cumulative_budget":
            profile["thinking_token_budget"] = ONLINE_CUMULATIVE_THINKING_TOKEN_BUDGET
            common["max_output_tokens"] = ONLINE_CUMULATIVE_TOTAL_COMPLETION_CAP
        else:
            profile["thinking_token_budget"] = ELICITATION_THINKING_TOKEN_BUDGET
            common["max_output_tokens"] = ELICITATION_TOTAL_COMPLETION_CAP
    if elicitation_recovery:
        common["max_output_tokens"] = ELICITATION_RECOVERY_TOTAL_COMPLETION_CAP
    seed_identifier = experiment_id(prompt_version=seed_version)
    sampling["per_call_seed"] = (
        f"sha256({seed_identifier}:model_key:objective:attempt)[:4] big-endian"
    )
    # Correspond to the registered per-model v2 request settings. History replay
    # is irrelevant for a single request; no activation or JSON grammar is used.
    settings = {
        **common, "transport": "vllm", "sampling": sampling,
        **profile,
        **(
            {"serving_profile": serving_profile_metadata(model_key)}
            if serving_profile is not None
            else {}
        ),
    }
    if elicitation_condition is not None:
        if elicitation_recovery:
            settings["elicitation_profile"] = ELICITATION_RECOVERY_PROFILE_ID
        elif elicitation_condition == "online_cumulative_budget":
            settings["elicitation_profile"] = ONLINE_CUMULATIVE_REASONING_PROFILE_ID
        else:
            settings["elicitation_profile"] = ELICITATION_REASONING_PROFILE_ID
    return settings


def request_payload(
    model_key: str, instructions: str, prompt: str, *, seed: int | None = None,
    serving_profile: str | None = None, prompt_version: str = "v2",
    elicitation_condition: str | None = None,
    elicitation_recovery: bool = False,
    elicitation_api_recovery: bool = False,
) -> dict[str, Any]:
    settings = generation_settings(
        model_key, prompt_version=prompt_version, serving_profile=serving_profile,
        elicitation_condition=elicitation_condition,
        elicitation_recovery=elicitation_recovery,
        elicitation_api_recovery=elicitation_api_recovery,
    )
    if model_key in API_MODELS:
        if seed is not None:
            raise ValueError("Responses elicitation requests are unseeded")
        return {
            "model": settings["model"], "instructions": instructions,
            "input": [{"role": "user", "content": prompt}],
            "reasoning": {
                "effort": settings["reasoning_effort"],
                "summary": settings["reasoning_summary"],
            },
            "text": {"format": {"type": "text"}, "verbosity": "low"},
            "max_output_tokens": settings["max_output_tokens"], "store": True,
        }
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("vLLM elicitation requires an unsigned 32-bit seed")
    if settings["instruction_transport"] == INSTRUCTION_TRANSPORT_FIRST_USER_MESSAGE:
        messages = [{"role": "user", "content": f"{instructions}\n\n{prompt}"}]
    else:
        messages = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": prompt},
        ]
    payload = {
        "model": settings["model"],
        "messages": messages,
        "max_completion_tokens": settings["max_output_tokens"],
        **resolve_sampling(model_key, "model_recommended").parameters.request_parameters(),
        "seed": seed, "include_reasoning": settings["thinking"],
    }
    if settings["thinking_interface"] in {"legacy", "qwen"}:
        payload["chat_template_kwargs"] = {
            "enable_thinking": settings["thinking"], "preserve_thinking": True,
        }
        if (
            serving_profile == OPEN_WEIGHT_COMPARISON_SERVING_PROFILE
            and model_key in NVIDIA_EXTENSION_MODEL_KEYS
        ):
            payload["chat_template_kwargs"]["force_nonempty_content"] = True
    for source, target in (("thinking_token_budget", "thinking_token_budget"), ("reasoning_effort", "reasoning_effort")):
        if settings[source] is not None:
            payload[target] = settings[source]
    return payload


def pricing_snapshot(model_keys: Sequence[str] | None = None) -> dict[str, Any]:
    include_gpt6 = model_keys is not None and "gpt-6-luna" in model_keys
    model_keys_to_record = tuple(
        key for key in API_PRICES if key != "gpt-6-luna" or include_gpt6
    )
    models = {
        key: {
            **API_PRICES[key],
            "source": f"https://developers.openai.com/api/docs/models/{API_MODELS[key]}",
        }
        for key in model_keys_to_record
    }
    if include_gpt6:
        models["gpt-6-luna"]["as_of"] = GPT6_LUNA_PRICING_DATE
    return {
        "as_of": PRICING_DATE, "currency": "USD", "unit": "per_million_tokens",
        "cache_write_multiplier": 1.25,
        "models": models,
        "local_inference": "Zero API cost; GPU computation is not priced here.",
    }


def estimated_cost(model_key: str, usage: dict[str, int] | None) -> float | None:
    if model_key not in API_MODELS:
        return 0.0
    if usage is None:
        return None
    rates = API_PRICES[model_key]
    cached = usage["cached_input_tokens"]
    return (
        (usage["input_tokens"] - cached) * rates["input"]
        + cached * rates["cached_input"]
        + usage["cache_write_tokens"] * rates["input"] * 0.25
        + usage["output_tokens"] * rates["output"]
    ) / 1_000_000


def cost_reservation(model_key: str, payload: dict[str, Any]) -> float:
    if model_key not in API_MODELS:
        return 0.0
    # Same conservative byte-based bound as the game runner, including message
    # overhead and a full completion. Cached input cannot increase this bound.
    input_upper = len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) + 1024
    rates = API_PRICES[model_key]
    return (
        input_upper * rates["input"] * 1.25
        + payload["max_output_tokens"] * rates["output"]
    ) / 1_000_000
