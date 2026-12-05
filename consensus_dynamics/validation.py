#!/usr/bin/env python3
"""Validate artifacts produced by :mod:`consensus_dynamics.experiment`."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from . import v2_population_scaling as population_scaling
from .core import MODEL_PRICING, NUM_AGENTS, TokenPricing, Usage, pricing_for_model
from .experiment import (
    ACTION_STAY,
    ACTION_SWITCH,
    DEFAULT_INFORMATION_VARIANT,
    DEFAULT_INSTRUCTION_VARIANT,
    FIXED_SOURCE_POLICY,
    DEFAULT_PROMPT_VERSION,
    LEGACY_PROMPT_VERSION,
    LEGACY_INSTRUCTION_VARIANT,
    INITIALIZATION_EXACT_CORRECT_SUPPORT,
    INITIALIZATION_IID_NON_SOURCE,
    INITIALIZATION_MODES,
    INFORMATION_VARIANTS,
    INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
    INSTRUCTION_VARIANTS,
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
    PROMPT_VERSIONS,
    PROTOCOL,
    V2_SUBSAMPLE_SEED_SCHEME,
    V2_SUBSAMPLE_SIZE,
    assigned_initial_prompt,
    assigned_initial_subsample_prompt,
    build_design,
    build_initial_votes,
    build_majority_follower_indices,
    build_random_agent_indices,
    build_v2_subsample_indices,
    majority_follower_action,
    MAJORITY_FOLLOWER_POLICY,
    RANDOM_AGENT_POLICY,
    RANDOM_ROLE_SEED_SCHEME,
    RANDOM_ACTION_SEED_SCHEME,
    random_agent_action,
    observation_prompt,
    observation_subsample_prompt,
    protocol_for_variants,
    role_instructions,
    rules_for_instruction_variant,
)
from .vllm_activation import request_seed_for_round
from .vllm_retry import (
    FAILURE_CLASS_TECHNICAL,
    FAILURE_CLASS_UNUSABLE_GENERATION,
    REQUEST_RETRY_PROFILE_NONE,
    derive_resample_seed,
    request_retry_metadata,
    request_retry_policy,
)
from .memory_treatments import MEMORY_TREATMENTS, treatment_fingerprint
from .eleven_agent_campaign import (
    NUM_AGENTS as ELEVEN_AGENT_POPULATION,
    PROTOCOL_IDS as ELEVEN_AGENT_PROTOCOL_IDS,
    PROTOCOL_VARIANT as ELEVEN_AGENT_PROTOCOL_VARIANT,
    SUPPORT_LEVELS as ELEVEN_AGENT_SUPPORT_LEVELS,
)
from .gemma_online_mixture import PROTOCOL_VARIANT as GEMMA_MIXTURE_PROTOCOL_VARIANT
from . import gemma_risk_random_mixture as risk_random
from .gemma_online_disclosed_mixture import (
    CAMPAIGN_DESIGN as GEMMA_DISCLOSED_MIXTURE_PROTOCOL_VARIANT,
    NUM_ROUNDS as GEMMA_DISCLOSED_MIXTURE_NUM_ROUNDS,
    SEEDS as GEMMA_DISCLOSED_MIXTURE_SEEDS,
    SUPPORTS as GEMMA_DISCLOSED_MIXTURE_SUPPORTS,
)


class ValidationError(RuntimeError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _close(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12)


def load_artifact(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"{path}: could not read valid JSON: {exc}") from exc
    _require(type(value) is dict, f"{path}: artifact root must be an object")
    return value


def _validate_request_attempts(
    attempts: Any,
    *,
    experiment_seed: int,
    agent_index: int,
    round_number: int,
    retry_profile: str,
    expected_response_id: Any,
    expected_usage: Any,
    check: Any,
    prefix: str,
) -> None:
    policy = request_retry_policy(retry_profile)
    check(type(attempts) is list, f"{prefix}: request attempts are invalid")
    check(
        1 <= len(attempts) <= policy.max_attempts,
        f"{prefix}: request-attempt count is invalid",
    )
    registered_seed = request_seed_for_round(
        sampling_seed=experiment_seed,
        agent_index=agent_index,
        round_number=round_number,
    )
    expected_seed = registered_seed
    expected_resample_index = 0
    used_seeds = {registered_seed}
    request_ids: list[str] = []
    for index, attempt in enumerate(attempts, 1):
        item_prefix = f"{prefix}, attempt {index}"
        check(type(attempt) is dict, f"{item_prefix}: record is invalid")
        check(attempt.get("attempt") == index, f"{item_prefix}: ordinal mismatch")
        check(
            attempt.get("seed_mode")
            == ("registered" if expected_resample_index == 0 else "derived"),
            f"{item_prefix}: seed mode mismatch",
        )
        check(
            attempt.get("resample_index") == expected_resample_index,
            f"{item_prefix}: resample index mismatch",
        )
        check(
            attempt.get("request_seed") == expected_seed,
            f"{item_prefix}: request seed mismatch",
        )
        request_id = attempt.get("request_id")
        check(
            request_id is None or (type(request_id) is str and request_id),
            f"{item_prefix}: request id is invalid",
        )
        if type(request_id) is str:
            check(request_id not in request_ids, f"{item_prefix}: duplicate request id")
            request_ids.append(request_id)
        status = attempt.get("status")
        check(status in {"accepted", "rejected"}, f"{item_prefix}: invalid status")
        if status == "accepted":
            check(index == len(attempts), f"{item_prefix}: accepted attempt is not last")
            check(
                type(expected_response_id) is str
                and bool(expected_response_id)
                and attempt.get("response_id") == expected_response_id,
                f"{item_prefix}: accepted response id is invalid",
            )
            check(
                attempt.get("usage") == expected_usage,
                f"{item_prefix}: accepted usage mismatch",
            )
            continue
        classification = attempt.get("error_classification")
        check(
            classification
            in {FAILURE_CLASS_TECHNICAL, FAILURE_CLASS_UNUSABLE_GENERATION},
            f"{item_prefix}: invalid error classification",
        )
        check(
            type(attempt.get("message")) is str and bool(attempt.get("message")),
            f"{item_prefix}: error message is invalid",
        )
        check(type(attempt.get("evidence")) is dict, f"{item_prefix}: evidence missing")
        if index < len(attempts) and classification == FAILURE_CLASS_UNUSABLE_GENERATION:
            expected_resample_index += 1
            expected_seed = derive_resample_seed(
                sampling_seed=experiment_seed,
                agent_index=agent_index,
                round_number=round_number,
                resample_index=expected_resample_index,
                used_seeds=used_seeds,
            )
            used_seeds.add(expected_seed)
    check(
        attempts[-1].get("status") == "accepted",
        f"{prefix}: request ledger has no accepted response",
    )


def validate_artifact(result: dict[str, Any], *, label: str = "artifact") -> None:
    def check(condition: bool, message: str) -> None:
        _require(condition, f"{label}: {message}")

    check("pending_round" not in result, "contains an incomplete pending round")
    check("failure" not in result, "contains a recorded failure")
    config = result.get("config")
    check(type(config) is dict, "config is missing or invalid")
    information_variant = config.get("information_variant", DEFAULT_INFORMATION_VARIANT)
    check(information_variant in INFORMATION_VARIANTS, "invalid information variant")
    instruction_variant = config.get(
        "instruction_variant", LEGACY_INSTRUCTION_VARIANT
    )
    check(instruction_variant in INSTRUCTION_VARIANTS, "invalid instruction variant")
    prompt_version = config.get("prompt_version", LEGACY_PROMPT_VERSION)
    is_pnas = prompt_version in (PROMPT_VERSION_V7, PROMPT_VERSION_V8, PROMPT_VERSION_V9, PROMPT_VERSION_V10)
    if is_pnas:
        if prompt_version == PROMPT_VERSION_V10:
            from . import pnas_individual_v10 as v7
            v7.check_prompt_contract()
        elif prompt_version == PROMPT_VERSION_V9:
            from . import pnas_individual_v9 as v7
            v7.check_prompt_contract()
        elif prompt_version == PROMPT_VERSION_V8:
            from . import pnas_individual_v8 as v7
        else:
            from . import pnas_individual_v7 as v7
        check(config.get("instruction_variant") == "individual_goal", "V7 objective must be explicit and individual")
        check(config.get("num_rounds") == v7.NUM_ROUNDS and config.get("post_consensus_rounds") is None,
              "PNAS horizon must match its frozen version without early stopping")
        if prompt_version in (PROMPT_VERSION_V8, PROMPT_VERSION_V9, PROMPT_VERSION_V10):
            check(config.get("decision_rounds") == 15 and config.get("state_count") == 16,
                  f"{prompt_version.upper()} requires explicit 15-decision, 16-state metadata")
    prompt_condition = config.get("prompt_condition")
    memory_condition = config.get("memory_condition")
    population_size = config.get("num_agents")
    check(population_size in (NUM_AGENTS, ELEVEN_AGENT_POPULATION, *population_scaling.POPULATIONS), "unsupported population size")
    is_eleven_agent = population_size == ELEVEN_AGENT_POPULATION
    is_population_scaling = population_size in population_scaling.POPULATIONS
    if is_population_scaling and prompt_version in (PROMPT_VERSION_V8, PROMPT_VERSION_V10):
        check(
            config.get("population_size_protocol") == v7.POPULATION_DESIGNS[population_size]
            and config.get("protocol_variant") == v7.POPULATION_DESIGNS[population_size]
            and config.get("source_action_policy") == FIXED_SOURCE_POLICY
            and memory_condition is None and prompt_condition is None
            and type(config.get("agent_models")) is dict
            and set(config["agent_models"]) == {str(i) for i in range(population_size)}
            and all(model == config.get("model") for model in config["agent_models"].values()),
            f"{prompt_version.upper()} population-scaling identity mismatch",
        )
    if is_population_scaling and not is_pnas:
        check(
            config.get("population_size_protocol") == population_scaling.DESIGNS[population_size]
            and config.get("protocol_variant") == population_scaling.DESIGNS[population_size]
            and prompt_version == PROMPT_VERSION_V2
            and instruction_variant == INSTRUCTION_VARIANT_INDIVIDUAL_GOAL
            and memory_condition is None and prompt_condition is None
            and information_variant == DEFAULT_INFORMATION_VARIANT
            and config.get("num_rounds") == 15
            and config.get("post_consensus_rounds") is None
            and config.get("initialization") == INITIALIZATION_EXACT_CORRECT_SUPPORT
            and config.get("initial_correct_support") in population_scaling.support_levels(population_size)
            and result.get("seed") in population_scaling.SEEDS
            and config.get("correct_bit_condition") is None
            and not config.get("majority_follower_count", 0)
            and not config.get("random_agent_count", 0)
            and type(config.get("agent_models")) is dict
            and set(config["agent_models"]) == {str(i) for i in range(population_size)}
            and all(m == config.get("model") for m in config["agent_models"].values())
            and not config.get("majority_follower_indices")
            and not config.get("random_agent_indices"),
            "population-scaling artifact does not match the frozen individual V2 design",
        )
    if is_eleven_agent or is_population_scaling:
        from .prompt_ablations import fingerprint

        if is_eleven_agent:
            check(
                config.get("population_size_protocol") == ELEVEN_AGENT_PROTOCOL_VARIANT
                and config.get("protocol_variant") == ELEVEN_AGENT_PROTOCOL_VARIANT
                and prompt_version == PROMPT_VERSION_V2
                and memory_condition is None
                and prompt_condition is None
                and information_variant == DEFAULT_INFORMATION_VARIANT
                and config.get("num_rounds") == 15
                and config.get("post_consensus_rounds") is None
                and config.get("initial_correct_support") in ELEVEN_AGENT_SUPPORT_LEVELS,
                "11-agent artifact does not match its frozen canonical-v2 design",
            )
        check(
            config.get("population_prompt_sha256")
            == fingerprint(rules_for_instruction_variant(
                instruction_variant,
                prompt_version=prompt_version,
                population_size=population_size,
            )),
            "population rules fingerprint mismatch",
        )
        check(
            config.get("population_decision_prompt_sha256") == {
                "initial": fingerprint(assigned_initial_prompt(
                    0, population_size - 1, prompt_version=prompt_version, memory_condition=memory_condition, population_size=population_size
                )),
                "later": fingerprint(observation_prompt(
                    0, population_size - 1, prompt_version=prompt_version, memory_condition=memory_condition, population_size=population_size
                )),
            },
            "population decision prompt fingerprint mismatch",
        )
    else:
        check(
            "population_size_protocol" not in config
            and "population_prompt_sha256" not in config
            and "population_decision_prompt_sha256" not in config,
            "10-agent artifact has a population-size identity",
        )
    check(
        memory_condition is None or memory_condition in MEMORY_TREATMENTS,
        "invalid memory condition",
    )
    if memory_condition is not None and is_pnas:
        check(config.get("protocol_variant") == v7.MEMORY_DESIGN and prompt_condition is None,
              "V7 memory control must use the unclued V7 memory design")
        check(config.get("memory_treatment_fingerprint") == v7.memory_fingerprint(memory_condition),
              "V7 memory treatment fingerprint mismatch")
    elif memory_condition is not None:
        from .prompt_ablations import fingerprint

        check(
            prompt_version == PROMPT_VERSION_V2
            and information_variant == DEFAULT_INFORMATION_VARIANT
            and prompt_condition is None
            and config.get("protocol_variant") == "open_weight_comparison_50_v1",
            "memory treatment is not canonical v2",
        )
        expected_treatment_fingerprint = treatment_fingerprint(
            {
                "collective": fingerprint(
                    rules_for_instruction_variant(
                        "baseline", prompt_version=PROMPT_VERSION_V2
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
        check(
            config.get("memory_treatment_fingerprint")
            == expected_treatment_fingerprint,
            "memory treatment fingerprint mismatch",
        )
    if is_pnas:
        check(prompt_condition is None or prompt_condition in v7.CONDITIONS, "invalid V7 condition")
        check(config.get("prompt_sha256") == v7.fingerprint(rules_for_instruction_variant(
            instruction_variant, prompt_version=prompt_version,
            prompt_condition=prompt_condition, population_size=population_size)), "V7 prompt fingerprint mismatch")
        check(config.get("decision_prompt_sha256") == {
            "initial": v7.fingerprint(assigned_initial_prompt(0, population_size - 1, prompt_version=prompt_version, memory_condition=memory_condition,
                prompt_condition=prompt_condition, population_size=population_size)),
            "later": v7.fingerprint(observation_prompt(0, population_size - 1, prompt_version=prompt_version, memory_condition=memory_condition,
                prompt_condition=prompt_condition, population_size=population_size)),
        }, "V7 decision prompt fingerprint mismatch")
    elif prompt_condition is not None:
        from .prompt_ablations import CONDITIONS, fingerprint
        check(prompt_condition in CONDITIONS, "invalid prompt condition")
        check(prompt_version == PROMPT_VERSION_V2 and information_variant == DEFAULT_INFORMATION_VARIANT,
              "ablations require baseline information and v2")
        check(config.get("prompt_sha256") == fingerprint(rules_for_instruction_variant(
            instruction_variant, prompt_version=prompt_version, prompt_condition=prompt_condition)),
            "ablation prompt fingerprint mismatch")
        from .prompt_ablations import SUPPORTED_ROBUSTNESS_CONDITIONS
        if prompt_condition in SUPPORTED_ROBUSTNESS_CONDITIONS:
            check(config.get("decision_prompt_sha256") == {
                "initial": fingerprint(assigned_initial_prompt(
                    0, 9, prompt_version=prompt_version, memory_condition=memory_condition, prompt_condition=prompt_condition)),
                "later": fingerprint(observation_prompt(
                    0, 9, prompt_version=prompt_version, memory_condition=memory_condition, prompt_condition=prompt_condition)),
            }, "ablation decision-prompt fingerprint mismatch")
    check(prompt_version in PROMPT_VERSIONS, "invalid prompt version")
    check(
        instruction_variant != INSTRUCTION_VARIANT_INDIVIDUAL_GOAL
        or information_variant == DEFAULT_INFORMATION_VARIANT,
        "individual_goal requires the baseline information variant",
    )
    check(
        prompt_version
        not in (
            PROMPT_VERSION_V2,
            PROMPT_VERSION_V2_SUBSAMPLE,
            PROMPT_VERSION_V3,
            PROMPT_VERSION_V4,
            PROMPT_VERSION_V5,
            PROMPT_VERSION_V6,
        )
        or information_variant == DEFAULT_INFORMATION_VARIANT,
        f"{prompt_version} prompts require the baseline information variant",
    )
    check(
        result.get("protocol")
        == protocol_for_variants(
            information_variant,
            instruction_variant,
            prompt_version=prompt_version,
            prompt_condition=prompt_condition,
            protocol_variant=config.get("protocol_variant"),
            role_disclosure=config.get("disclosed_role"),
            role_disclosure_count=config.get("disclosed_role_count"),
            memory_condition=memory_condition,
            population_size=population_size,
        ),
        "unexpected protocol",
    )
    if prompt_version == PROMPT_VERSION_V2_SUBSAMPLE:
        check(
            config.get("feedback")
            == (
                "agree/disagree counts among three uniformly sampled other agents "
                "relative to current opinion"
            ),
            "subsample feedback description mismatch",
        )
        check(
            config.get("observation_sample_size") == V2_SUBSAMPLE_SIZE,
            "subsample size mismatch",
        )
        check(
            config.get("observation_sampling")
            == "uniform_without_replacement_per_agent_per_round",
            "subsample method mismatch",
        )
        check(
            config.get("observation_sampling_seed_scheme")
            == V2_SUBSAMPLE_SEED_SCHEME,
            "subsample seed scheme mismatch",
        )
    else:
        if "feedback" in config:
            accepted_feedback_descriptions = (
                (
                    "agree/disagree counts among other nine relative to current opinion",
                    "agree/disagree counts among other 9 relative to current opinion",
                )
                if population_size == NUM_AGENTS
                else (
                    ("agree/disagree counts among other ten relative to current opinion"
                     if population_size == ELEVEN_AGENT_POPULATION else
                     f"agree/disagree counts among other {population_size - 1} relative to current opinion"),
                )
            )
            check(
                config.get("feedback") in accepted_feedback_descriptions,
                "feedback description mismatch",
            )
        for field in (
            "observation_sample_size",
            "observation_sampling",
            "observation_sampling_seed_scheme",
        ):
            check(field not in config, f"unexpected subsample config field {field}")
    model = config.get("model")
    check(model in MODEL_PRICING, f"unsupported model {model!r}")
    pricing_profile = config.get("pricing_profile")
    try:
        model_pricing = pricing_for_model(model, pricing_profile)
    except ValueError as exc:
        raise ValidationError(f"{label}: {exc}") from exc
    num_rounds = config.get("num_rounds")
    post_rounds = config.get("post_consensus_rounds")
    check(type(num_rounds) is int and num_rounds > 0, "invalid round horizon")
    check(post_rounds is None or (type(post_rounds) is int and post_rounds >= 0), "invalid post-consensus horizon")
    max_output_tokens = config.get("max_output_tokens")
    check(
        type(max_output_tokens) is int and max_output_tokens > 0,
        "invalid output-token cap",
    )
    caps_by_agent = {index: max_output_tokens for index in range(population_size)}
    for field in ("agent_max_output_tokens", "agent_reasoning_summaries"):
        if field not in config:
            continue
        settings = config[field]
        check(type(settings) is dict, f"invalid {field}")
        check(set(settings) == {str(index) for index in range(population_size)},
              f"{field} coverage mismatch")
        if field == "agent_max_output_tokens":
            check(all(type(value) is int and value > 0 for value in settings.values()),
                  "invalid per-agent output-token cap")
            caps_by_agent = {index: settings[str(index)] for index in range(population_size)}
        else:
            check(all(value in (None, "auto") for value in settings.values()),
                  "invalid per-agent reasoning-summary setting")
    check(config.get("automatic_retries_per_call") == 0, "retries were enabled")
    execution_metadata = config.get("execution_metadata")
    retry_profile = REQUEST_RETRY_PROFILE_NONE
    if type(execution_metadata) is dict and "request_retry" in execution_metadata:
        retry_metadata = execution_metadata.get("request_retry")
        check(type(retry_metadata) is dict, "request-retry metadata is invalid")
        retry_profile = retry_metadata.get("profile")
        try:
            retry_policy = request_retry_policy(retry_profile)
        except ValueError as exc:
            raise ValidationError(f"{label}: {exc}") from exc
        check(
            retry_metadata.get("max_attempts") == retry_policy.max_attempts,
            "request-retry attempt limit mismatch",
        )
        check(
            retry_metadata == request_retry_metadata(retry_profile),
            "request-retry policy metadata mismatch",
        )
    initialization = config.get("initialization")
    target_support = config.get("initial_correct_support")
    check(initialization in INITIALIZATION_MODES, "invalid initialization mode")
    if initialization == INITIALIZATION_IID_NON_SOURCE:
        check(target_support is None, "iid initialization cannot have target support")
    else:
        check(
            type(target_support) is int and 1 <= target_support <= population_size,
            "exact initialization has invalid target support",
        )
    action_space = config.get("action_space")
    check(action_space == [ACTION_STAY, ACTION_SWITCH], "invalid action space")
    recorded_agent_models = config.get("agent_models")
    if recorded_agent_models is None:
        models_by_agent = {index: model for index in range(population_size)}
    else:
        check(type(recorded_agent_models) is dict, "agent models are invalid")
        check(
            set(recorded_agent_models) == {str(index) for index in range(population_size)},
            "agent-model coverage mismatch",
        )
        models_by_agent = {
            index: recorded_agent_models[str(index)] for index in range(population_size)
        }
        try:
            pricing_by_agent = {
                index: pricing_for_model(agent_model, pricing_profile)
                for index, agent_model in models_by_agent.items()
            }
        except ValueError as exc:
            raise ValidationError(f"{label}: {exc}") from exc
    if recorded_agent_models is None:
        pricing_by_agent = {
            index: model_pricing for index in range(population_size)
        }
    if is_pnas and config.get("protocol_variant") == v7.RISK_RANDOM_DESIGN:
        check(all(agent_model == model for agent_model in models_by_agent.values()),
              "V7 risk/random model roles must remain registered Gemma4-31B")
    recorded_prices = config.get("pricing_usd_per_million_tokens")
    expected_prices = {
        "input": model_pricing.input,
        "cached_input": model_pricing.cached_input,
        "output": model_pricing.output,
        "cache_write_multiplier": model_pricing.cache_write_multiplier,
    }
    check(recorded_prices == expected_prices, "pricing snapshot does not match model")
    recorded_prices_by_model = config.get("pricing_usd_per_million_tokens_by_model")
    if recorded_agent_models is not None:
        expected_prices_by_model = {
            agent_model: {
                "input": pricing_for_model(agent_model, pricing_profile).input,
                "cached_input": pricing_for_model(agent_model, pricing_profile).cached_input,
                "output": pricing_for_model(agent_model, pricing_profile).output,
                "cache_write_multiplier": pricing_for_model(
                    agent_model, pricing_profile
                ).cache_write_multiplier,
            }
            for agent_model in sorted(set(models_by_agent.values()))
        }
        check(
            recorded_prices_by_model == expected_prices_by_model,
            "per-model pricing snapshot does not match agent models",
        )

    seed = result.get("seed")
    check(type(seed) is int, "seed is missing or invalid")
    design = build_design(
        seed, config.get("correct_bit_condition"), population_size=population_size
    )
    check(result.get("source_index") == design.source_index, "source mismatch")
    check(result.get("correct_bit") == design.correct_bit, "correct-bit mismatch")
    if prompt_version == PROMPT_VERSION_V3:
        uninformed_models = {
            value for index, value in models_by_agent.items()
            if index != design.source_index
        }
        check(
            len(uninformed_models) == 1,
            "v3 prompts require the same model for all uninformed participants",
        )
    majority_indices = config.get("majority_follower_indices", [])
    check(
        type(majority_indices) is list
        and all(type(index) is int for index in majority_indices),
        "majority-follower indices are invalid",
    )
    check(
        majority_indices == sorted(set(majority_indices))
        and all(0 <= index < population_size for index in majority_indices),
        "majority-follower indices must be unique in range",
    )
    check(design.source_index not in majority_indices, "source cannot be a majority follower")
    expected_majority_indices = list(
        build_majority_follower_indices(
            seed, design, len(majority_indices), population_size=population_size
        )
    )
    check(
        majority_indices == expected_majority_indices,
        "majority-follower selection is not reproducible",
    )
    if prompt_version == PROMPT_VERSION_V3:
        check(not majority_indices, "v3 prompts do not support scripted majority followers")
    if prompt_version == PROMPT_VERSION_V2_SUBSAMPLE:
        check(
            not majority_indices,
            "v2-subsample prompts do not support scripted majority followers",
        )
    expected_policy = MAJORITY_FOLLOWER_POLICY if majority_indices else None
    check(
        config.get("majority_follower_policy") == expected_policy,
        "majority-follower policy mismatch",
    )
    source_action_policy = config.get("source_action_policy")
    check(
        source_action_policy in (None, FIXED_SOURCE_POLICY),
        "source-action policy mismatch",
    )
    fixed_source = source_action_policy == FIXED_SOURCE_POLICY
    if prompt_version == PROMPT_VERSION_V3:
        check(fixed_source, "v3 requires the fixed informed-source policy")
    majority_followers = set(majority_indices)
    random_indices = config.get("random_agent_indices", [])
    check(
        type(random_indices) is list
        and all(type(index) is int for index in random_indices)
        and random_indices == sorted(set(random_indices))
        and all(0 <= index < population_size for index in random_indices),
        "random-agent indices are invalid",
    )
    mixture_variant = config.get("protocol_variant")
    if mixture_variant == risk_random.PROTOCOL_VARIANT:
        try:
            risk_random.validate_settings(seed=seed, model=model, population_size=population_size,
                initialization=initialization, initial_correct_support=target_support, num_rounds=num_rounds,
                post_consensus_rounds=post_rounds, correct_bit_override=config.get("correct_bit_condition"),
                majority_follower_count=len(majority_indices), random_agent_count=len(random_indices))
        except ValueError as exc:
            raise ValidationError(f"{label}: {exc}") from exc
    mixture = mixture_variant in (
        risk_random.PROTOCOL_VARIANT, GEMMA_MIXTURE_PROTOCOL_VARIANT,
        GEMMA_DISCLOSED_MIXTURE_PROTOCOL_VARIANT,
    ) or (is_pnas and mixture_variant in (v7.MIXTURE_DESIGN, v7.DISCLOSED_DESIGN, v7.RISK_RANDOM_DESIGN, *getattr(v7, "FIGURE5_MIXTURE_EXTENSION_DESIGNS", ()))) or (
        prompt_version == PROMPT_VERSION_V10 and mixture_variant == v7.RISK_MAJORITY_DESIGN
    )
    if is_pnas:
        try:
            v7.validate_settings(seed=seed, model=model, family=mixture_variant,
                population_size=population_size, initialization=initialization,
                support=target_support, num_rounds=num_rounds, post_consensus_rounds=post_rounds,
                majority_count=len(majority_indices), random_count=len(random_indices),
                role_disclosure=config.get("disclosed_role"), role_disclosure_count=config.get("disclosed_role_count"),
                correct_bit_override=config.get("correct_bit_condition"),
                prompt_condition=prompt_condition)
        except ValueError as exc:
            raise ValidationError(f"{label}: {exc}") from exc
    if mixture:
        import hashlib
        from .gemma_online_mixture import NUM_ROUNDS, SEEDS, SUPPORTS
        from .gemma_online_mixture_remaining_seeds import seed_is_registered
        from .vllm_model_registry import VLLM_MODEL_SPECS
        disclosed = mixture_variant == GEMMA_DISCLOSED_MIXTURE_PROTOCOL_VARIANT or (is_pnas and mixture_variant in (v7.DISCLOSED_DESIGN, *getattr(v7, "FIGURE5_DISCLOSED_EXTENSION_DESIGNS", ())))
        expected_seeds = v7.SEEDS[:5] if is_pnas else GEMMA_DISCLOSED_MIXTURE_SEEDS if disclosed else SEEDS
        if is_pnas:
            if prompt_version == PROMPT_VERSION_V10 or mixture_variant in getattr(v7, "FIGURE5_MIXTURE_EXTENSION_DESIGNS", ()):
                expected_supports = v7.supports_for_design(mixture_variant)
            else:
                expected_supports = v7.SUPPORTS
        else:
            expected_supports = GEMMA_DISCLOSED_MIXTURE_SUPPORTS if disclosed else SUPPORTS
        expected_rounds = v7.NUM_ROUNDS if is_pnas else GEMMA_DISCLOSED_MIXTURE_NUM_ROUNDS if disclosed else NUM_ROUNDS
        seed_registered = (
            seed in expected_seeds if disclosed or is_pnas
            else seed_is_registered(seed, config.get("execution_metadata"))
        )
        check(
            population_size == NUM_AGENTS
            and config.get("initialization") == INITIALIZATION_EXACT_CORRECT_SUPPORT
            and config.get("initial_correct_support") in expected_supports
            and config.get("num_rounds") == expected_rounds
            and config.get("post_consensus_rounds") is None
            and seed_registered and fixed_source
            and config.get("correct_bit_condition") is None,
            "mixture schedule does not match its frozen baseline-seed design",
        )
        check(config.get("model") == VLLM_MODEL_SPECS["gemma4-31b"].served_model,
              "mixture requires the registered Gemma4-31B model")
        check(len(random_indices) + len(majority_indices) <= 8, "mixture requires G >= 1")
        check(
            random_indices == list(build_random_agent_indices(
                seed, design, len(random_indices),
                majority_follower_indices=tuple(majority_indices),
                population_size=population_size,
            )),
            "random-agent selection is not reproducible",
        )
        check(
            config.get("random_agent_policy") == RANDOM_AGENT_POLICY
            and config.get("random_role_seed_scheme") == RANDOM_ROLE_SEED_SCHEME
            and config.get("random_action_seed_scheme") == RANDOM_ACTION_SEED_SCHEME,
            "random-agent policy provenance mismatch",
        )
        check(
            config.get("gemma_agent_indices") == [
                index for index in range(population_size)
                if index not in {design.source_index, *majority_indices, *random_indices}
            ],
            "Gemma roles do not match the composition",
        )
        if disclosed:
            disclosed_role = config.get("disclosed_role")
            disclosed_count = config.get("disclosed_role_count")
            check(
                disclosed_role in ("random", "majority")
                and type(disclosed_count) is int
                and 1 <= disclosed_count <= 8,
                "scripted-role disclosure metadata is invalid",
            )
            check(
                (disclosed_role == "random"
                 and len(random_indices) == disclosed_count
                 and not majority_indices)
                or (disclosed_role == "majority"
                    and len(majority_indices) == disclosed_count
                    and not random_indices),
                "disclosed scripted-role count does not match assigned roles",
            )
            expected_instruction = role_instructions(
                False,
                information_variant=information_variant,
                instruction_variant=instruction_variant,
                prompt_version=prompt_version,
                protocol_variant=mixture_variant,
                role_disclosure=disclosed_role,
                role_disclosure_count=disclosed_count,
                population_size=population_size,
            )
            check(
                config.get("disclosure_prompt_sha256")
                == hashlib.sha256(expected_instruction.encode("utf-8")).hexdigest(),
                "informed mixture prompt fingerprint mismatch",
            )
            check("mixture_prompt_sha256" not in config,
                  "informed mixture has legacy prompt metadata")
        else:
            check(
                config.get("mixture_prompt_sha256") == hashlib.sha256(
                    rules_for_instruction_variant(
                        instruction_variant, prompt_version=prompt_version
                    ).encode("utf-8")
                ).hexdigest(),
                "mixture prompt fingerprint mismatch",
            )
            check(not any(key in config for key in (
                "disclosed_role", "disclosed_role_count", "disclosure_prompt_sha256",
            )), "legacy mixture has disclosure metadata")
    else:
        check(not random_indices, "random agents require the registered mixture protocol")
        check(not any(key in config for key in (
            "random_agent_indices", "random_agent_policy", "random_role_seed_scheme", "random_action_seed_scheme",
            "gemma_agent_indices", "mixture_prompt_sha256", "disclosed_role",
            "disclosed_role_count", "disclosure_prompt_sha256",
        )), "non-mixture artifact has mixture metadata")
    random_agents = set(random_indices)
    check("private_symbols_by_agent" not in result, "stay/switch protocol must not contain symbols")
    expected_initial = list(
        build_initial_votes(
            seed,
            design,
            initialization=initialization,
            initial_correct_support=target_support,
            population_size=population_size,
        )
    )

    rounds = result.get("rounds")
    check(type(rounds) is list and rounds, "rounds must be a non-empty list")
    initial = rounds[0]
    check(initial.get("round") == 0, "round zero index mismatch")
    check(initial.get("origin") == "external_assignment", "round zero must be assigned")
    check(initial.get("votes") == expected_initial, "round-zero votes mismatch")
    check(initial.get("calls") == [], "round zero must not call the model")
    initial_support = sum(vote == design.correct_bit for vote in expected_initial)
    check(initial.get("correct_support") == initial_support, "round-zero support mismatch")
    check(initial.get("switches") == 0, "round zero has switches")
    check(initial.get("unanimous") is (len(set(expected_initial)) == 1), "round-zero unanimity mismatch")
    check(initial.get("correct_consensus") is (initial_support == population_size), "round-zero consensus mismatch")
    check(_close(float(initial.get("cumulative_estimated_cost_usd", -1)), 0.0), "round-zero cost mismatch")
    check(expected_initial[design.source_index] == design.correct_bit, "round-zero source invariant failed")

    mask = None
    shadow_opinion = None
    from .gemma_masked_explorer import PROTOCOL_VARIANT as MASKED_VARIANT
    if config.get("protocol_variant") == MASKED_VARIANT:
        from .gemma_masked_explorer import validate_mask_metadata
        mask = validate_mask_metadata(result)
        shadow_opinion = mask["initial_shadow_opinion"]
    else:
        check("focal_observation_mask" not in config, "mask requires its registered protocol")
    prior_votes = expected_initial
    first_consensus: int | None = 0 if initial_support == population_size else None
    cumulative_cost = 0.0
    total_switches = 0
    llm_calls: list[dict[str, Any]] = []
    policy_action_count = 0
    for expected_round, round_result in enumerate(rounds[1:], 1):
        check(round_result.get("round") == expected_round, f"round {expected_round} index mismatch")
        expected_origin = "mixed_action" if fixed_source or majority_followers else "model_action"
        check(round_result.get("origin") == expected_origin, f"round {expected_round} origin mismatch")
        round_calls = round_result.get("calls")
        check(type(round_calls) is list and len(round_calls) == population_size, f"round {expected_round} needs {population_size} calls")
        check(sorted(call.get("agent") for call in round_calls) == list(range(population_size)), f"round {expected_round} agent coverage mismatch")
        call_by_agent = {call["agent"]: call for call in round_calls}
        actions: list[str] = []
        for agent_index in range(population_size):
            call = call_by_agent[agent_index]
            prefix = f"round {expected_round}, agent {agent_index}"
            is_source = agent_index == design.source_index
            own_vote = prior_votes[agent_index]
            if prompt_version == PROMPT_VERSION_V2_SUBSAMPLE:
                sampled_indices = list(
                    build_v2_subsample_indices(seed, expected_round, agent_index)
                )
                agree = sum(
                    prior_votes[index] == own_vote for index in sampled_indices
                )
                disagree = V2_SUBSAMPLE_SIZE - agree
                expected_prompt = (
                    assigned_initial_subsample_prompt(agree, disagree)
                    if expected_round == 1
                    else observation_subsample_prompt(agree, disagree)
                )
                check(
                    call.get("sampled_agent_indices") == sampled_indices,
                    f"{prefix}: sampled agent indices mismatch",
                )
            else:
                agree = sum(
                    vote == own_vote
                    for index, vote in enumerate(prior_votes)
                    if index != agent_index
                )
                disagree = population_size - 1 - agree
                if mask is not None and expected_round > mask["fork_round"]:
                    from .gemma_masked_explorer import observed_counts
                    check(call.get("true_agree_count") == agree and call.get("true_disagree_count") == disagree,
                          f"{prefix}: actual feedback audit mismatch")
                    agree, disagree = observed_counts(prior_votes, agent_index, focal=mask["focal_agent"],
                                                      source=design.source_index, shadow=shadow_opinion)
                expected_prompt = (
                    assigned_initial_prompt(
                        agree, disagree, prompt_version=prompt_version, memory_condition=memory_condition, prompt_condition=prompt_condition,
                        population_size=population_size,
                    )
                    if expected_round == 1
                    else observation_prompt(
                        agree, disagree, prompt_version=prompt_version, memory_condition=memory_condition, prompt_condition=prompt_condition,
                        population_size=population_size,
                    )
                )
                check(
                    "sampled_agent_indices" not in call,
                    f"{prefix}: unexpected sampled agent indices",
                )
            check(call.get("is_source") is is_source, f"{prefix}: source flag mismatch")
            check(call.get("agree_count") == agree, f"{prefix}: agree count mismatch")
            check(call.get("disagree_count") == disagree, f"{prefix}: disagree count mismatch")
            action = call.get("action")
            check(action in (ACTION_STAY, ACTION_SWITCH), f"{prefix}: invalid action")
            check(not is_source or action == ACTION_STAY, f"{prefix}: source switched")
            actions.append(action)
            if is_source and fixed_source:
                check(
                    call.get("decision_type") == "fixed_source_policy",
                    f"{prefix}: decision type mismatch",
                )
                check(
                    call.get("policy") == FIXED_SOURCE_POLICY,
                    f"{prefix}: source policy mismatch",
                )
                check("instructions" not in call and "prompt" not in call, f"{prefix}: source received a prompt")
                check("usage" not in call, f"{prefix}: source has model usage")
                check(_close(float(call.get("estimated_cost_usd", -1)), 0.0), f"{prefix}: source action has cost")
                check(call.get("reasoning_summaries") == [], f"{prefix}: source action has reasoning")
                policy_action_count += 1
                continue
            if agent_index in majority_followers:
                check(call.get("decision_type") == "majority_policy", f"{prefix}: decision type mismatch")
                check(call.get("policy") == MAJORITY_FOLLOWER_POLICY, f"{prefix}: policy mismatch")
                check(call.get("action") == majority_follower_action(agree, disagree), f"{prefix}: majority action mismatch")
                check("instructions" not in call and "prompt" not in call, f"{prefix}: policy agent received a prompt")
                check("usage" not in call, f"{prefix}: policy agent has model usage")
                check(_close(float(call.get("estimated_cost_usd", -1)), 0.0), f"{prefix}: policy action has cost")
                check(call.get("reasoning_summaries") == [], f"{prefix}: policy action has reasoning")
                policy_action_count += 1
                continue
            if agent_index in random_agents:
                check(call.get("decision_type") == "random_policy", f"{prefix}: decision type mismatch")
                check(call.get("policy") == RANDOM_AGENT_POLICY, f"{prefix}: random policy mismatch")
                check(
                    action == random_agent_action(seed, expected_round, agent_index),
                    f"{prefix}: random action is not reproducible",
                )
                check("instructions" not in call and "prompt" not in call, f"{prefix}: random agent received a prompt")
                check("usage" not in call, f"{prefix}: random agent has model usage")
                check(_close(float(call.get("estimated_cost_usd", -1)), 0.0), f"{prefix}: random action has cost")
                check(call.get("reasoning_summaries") == [], f"{prefix}: random action has reasoning")
                policy_action_count += 1
                continue
            check(call.get("decision_type", "llm") == "llm", f"{prefix}: decision type mismatch")
            if recorded_agent_models is not None:
                check(call.get("model") == models_by_agent[agent_index], f"{prefix}: model mismatch")
            check(
                call.get("instructions")
                == role_instructions(
                    is_source,
                    information_variant=information_variant,
                    instruction_variant=instruction_variant,
                    prompt_version=prompt_version,
                    prompt_condition=prompt_condition,
                    protocol_variant=config.get("protocol_variant"),
                    role_disclosure=config.get("disclosed_role"),
                    role_disclosure_count=config.get("disclosed_role_count"),
                    memory_condition=memory_condition,
                    population_size=population_size,
                ),
                f"{prefix}: instructions mismatch",
            )
            check(call.get("prompt") == expected_prompt, f"{prefix}: prompt mismatch")
            usage_record = call.get("usage")
            check(type(usage_record) is dict, f"{prefix}: usage missing")
            values = []
            for field in ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens"):
                value = usage_record.get(field)
                check(type(value) is int and value >= 0, f"{prefix}: invalid {field}")
                values.append(value)
            usage = Usage(*values)
            check(usage.cached_input_tokens <= usage.input_tokens, f"{prefix}: cached input exceeds input")
            check(usage.cache_write_tokens <= usage.input_tokens, f"{prefix}: cache-write input exceeds input")
            check(
                usage.output_tokens <= caps_by_agent[agent_index],
                f"{prefix}: output exceeds cap",
            )
            expected_cost = usage.cost_usd_for(pricing_by_agent[agent_index])
            check(_close(float(call.get("estimated_cost_usd", -1)), expected_cost), f"{prefix}: cost mismatch")
            summaries = call.get("reasoning_summaries")
            check(type(summaries) is list and all(type(text) is str and text.strip() for text in summaries), f"{prefix}: invalid reasoning summaries")
            if memory_condition is not None:
                if model in {"gpt-5.6-luna", "gpt-6-luna"}:
                    check(
                        call.get("reasoning_context") == "current_turn",
                        f"{prefix}: API reasoning context was not confirmed",
                    )
                else:
                    check(
                        call.get("reasoning_context") is None,
                        f"{prefix}: local vLLM call has API reasoning-context metadata",
                    )
            cumulative_cost += expected_cost
            llm_calls.append(call)
            request_attempts = call.get("request_attempts")
            if retry_profile == REQUEST_RETRY_PROFILE_NONE:
                check(
                    request_attempts is None,
                    f"{prefix}: historical call has request attempts",
                )
            else:
                _validate_request_attempts(
                    request_attempts,
                    experiment_seed=seed,
                    agent_index=agent_index,
                    round_number=expected_round,
                    retry_profile=retry_profile,
                    expected_response_id=call.get("response_id"),
                    expected_usage=call.get("usage"),
                    check=check,
                    prefix=prefix,
                )
        if mask is not None and expected_round > mask["fork_round"]:
            from .gemma_masked_explorer import shadow_next
            next_shadow = shadow_next(prior_votes, mask["focal_agent"])
            check(round_result.get("focal_shadow") == {"before": shadow_opinion, "after": next_shadow},
                  f"round {expected_round}: shadow transition mismatch")
            shadow_opinion = next_shadow
        else:
            check("focal_shadow" not in round_result, f"round {expected_round}: unexpected shadow")
        expected_votes = [
            vote if action == ACTION_STAY else 1 - vote
            for vote, action in zip(prior_votes, actions, strict=True)
        ]
        correct_support = sum(vote == design.correct_bit for vote in expected_votes)
        switches = sum(action == ACTION_SWITCH for action in actions)
        check(round_result.get("votes") == expected_votes, f"round {expected_round}: votes mismatch")
        check(round_result.get("correct_support") == correct_support, f"round {expected_round}: correct support mismatch")
        check(round_result.get("switches") == switches, f"round {expected_round}: switch count mismatch")
        check(round_result.get("unanimous") is (len(set(expected_votes)) == 1), f"round {expected_round}: unanimity mismatch")
        check(round_result.get("correct_consensus") is (correct_support == population_size), f"round {expected_round}: consensus mismatch")
        check(_close(float(round_result.get("cumulative_estimated_cost_usd", -1)), cumulative_cost), f"round {expected_round}: cumulative cost mismatch")
        check(expected_votes[design.source_index] == design.correct_bit, f"round {expected_round}: source invariant failed")
        if correct_support == population_size and first_consensus is None:
            first_consensus = expected_round
        total_switches += switches
        prior_votes = expected_votes

    if first_consensus is None:
        check(len(rounds) == num_rounds, "non-consensus run ended before the horizon")
        expected_termination = "max_rounds"
    elif post_rounds is None:
        check(len(rounds) == num_rounds, "unbounded-tail run ended before the horizon")
        expected_termination = "max_rounds"
    else:
        expected_length = first_consensus + post_rounds + 1
        check(len(rounds) == expected_length, "consensus verification tail has wrong length")
        expected_termination = "post_consensus_rounds"

    stable_from: int | None = None
    minimum_stable_suffix = (post_rounds or 0) + 1
    for candidate in range(len(rounds)):
        suffix = rounds[candidate:]
        if len(suffix) >= minimum_stable_suffix and all(item["correct_consensus"] for item in suffix):
            stable_from = candidate
            break
    post_completed = 0 if first_consensus is None else len(rounds) - first_consensus - 1
    stable_for_window: bool | None = None
    if first_consensus is not None and post_rounds is not None and post_completed >= post_rounds:
        stable_for_window = all(item["correct_consensus"] for item in rounds[first_consensus : first_consensus + post_rounds + 1])
    summary = result.get("summary")
    check(type(summary) is dict, "summary is missing")
    expected_summary = {
        "termination_reason": expected_termination,
        "rounds_completed": len(rounds),
        "model_decision_rounds_completed": len(rounds) - 1,
        "initial_correct_support": initial_support,
        "first_correct_consensus_round": first_consensus,
        "correct_consensus_at_final_round": rounds[-1]["correct_consensus"],
        "empirically_stable_consensus_from_round": stable_from,
        "post_consensus_rounds_completed": post_completed,
        "first_consensus_stable_for_post_consensus_rounds": stable_for_window,
        "final_correct_support": rounds[-1]["correct_support"],
        "total_switches_after_initial_round": total_switches,
        "total_calls": len(llm_calls),
        "total_input_tokens": sum(call["usage"]["input_tokens"] for call in llm_calls),
        "total_cached_input_tokens": sum(call["usage"]["cached_input_tokens"] for call in llm_calls),
        "total_cache_write_tokens": sum(call["usage"]["cache_write_tokens"] for call in llm_calls),
        "total_output_tokens": sum(call["usage"]["output_tokens"] for call in llm_calls),
        "calls_with_reasoning_summary": sum(bool(call["reasoning_summaries"]) for call in llm_calls),
    }
    if "majority_follower_indices" in config:
        expected_summary["total_policy_actions"] = policy_action_count
    for field, expected in expected_summary.items():
        check(summary.get(field) == expected, f"summary {field} mismatch")
    if mask is not None:
        generated = [call for row in rounds[mask["fork_round"] + 1:]
                     for call in row["calls"] if call.get("decision_type") == "llm"]
        check(summary.get("continuation_usage") == {
            "inherited_llm_calls": mask["fork_round"] * 9,
            "generated_llm_calls": len(generated),
            "generated_input_tokens": sum(c["usage"]["input_tokens"] for c in generated),
            "generated_output_tokens": sum(c["usage"]["output_tokens"] for c in generated),
        }, "continuation usage mismatch")
    else:
        check("continuation_usage" not in summary, "unexpected continuation usage")
    check(_close(float(summary.get("total_estimated_cost_usd", -1)), cumulative_cost), "summary total cost mismatch")
    if retry_profile == REQUEST_RETRY_PROFILE_NONE:
        check("request_retry" not in summary, "unexpected request-retry summary")
    else:
        attempts_by_call = [call["request_attempts"] for call in llm_calls]
        all_attempts = [attempt for attempts in attempts_by_call for attempt in attempts]
        rejected_prompt_tokens = sum(
            attempt.get("usage", {}).get("prompt_tokens", 0)
            for attempt in all_attempts
            if attempt.get("status") == "rejected"
            and type(attempt.get("usage")) is dict
            and type(attempt["usage"].get("prompt_tokens", 0)) is int
        )
        rejected_completion_tokens = sum(
            attempt.get("usage", {}).get("completion_tokens", 0)
            for attempt in all_attempts
            if attempt.get("status") == "rejected"
            and type(attempt.get("usage")) is dict
            and type(attempt["usage"].get("completion_tokens", 0)) is int
        )
        expected_retry_summary = {
            "profile": retry_profile,
            "total_request_attempts": len(all_attempts),
            "accepted_attempts": len(llm_calls),
            "rejected_attempts": len(all_attempts) - len(llm_calls),
            "seed_changes": sum(
                sum(
                    attempts[index].get("request_seed")
                    != attempts[index - 1].get("request_seed")
                    for index in range(1, len(attempts))
                )
                for attempts in attempts_by_call
            ),
            "rejected_attempt_usage": {
                "prompt_tokens": rejected_prompt_tokens,
                "completion_tokens": rejected_completion_tokens,
            },
        }
        check(
            summary.get("request_retry") == expected_retry_summary,
            "request-retry summary mismatch",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="+", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        for path in args.artifacts:
            validate_artifact(load_artifact(path), label=str(path))
            print(f"PASS {path}")
    except ValidationError as exc:
        print(f"FAIL {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
